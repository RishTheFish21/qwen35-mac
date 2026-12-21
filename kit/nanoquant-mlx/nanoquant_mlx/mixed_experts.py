"""Keep one bit width per routed expert and an int32 row map per layer.

Each bank has ordinary packed MLX weights and its own fitted grids. A
short-step Metal kernel dispatches by the router's original ID. The native
reference computes both widths with a safe placeholder index, then selects
the matching output on the GPU. Neither path reads codes during generation.
"""

import fcntl
from functools import lru_cache
import json
import os

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .expert_choice import precision_cost
from .expert_stream import _index, _ranges, _static, CODES, PROJECTIONS
from .nested import prepare_nested, repack


def validate(cfg, meta):
    plan = cfg.get("nq_high_experts")
    if (
        not cfg.get("nq_nested")
        or cfg.get("nq_high_layers")
        or meta.get("high_experts") != plan
        or len(meta["blocks"]) != cfg["num_hidden_layers"]
    ):
        raise ValueError("Invalid per-expert precision profile")
    saved = precision_cost(meta["blocks"], cfg["num_experts"], plan)
    if meta["parent_weight_bytes"] - saved != meta["weight_bytes"]:
        raise ValueError("Inconsistent per-expert byte count")
    for i in range(cfg["num_hidden_layers"]):
        for name in PROJECTIONS:
            q = cfg["quantization"][f"model.layers.{i}.experts.switch_glu.{name}"]
            if (q["bits"], q["group_size"], q.get("mode", "affine")) != (
                2,
                64 if name == "down_proj" else 128,
                "affine",
            ):
                raise ValueError("Expected nested two-bit base grids")
    return plan


@lru_cache(maxsize=1)
def _metal():
    return mx.fast.metal_kernel(
        name="nq_routed_matvec",
        input_names=["x", "ids", "map_ids", "w2", "s2", "z2", "w3", "s3", "z3"],
        output_names=["out"],
        source=r"""
        const uint lane = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint which = thread_position_in_grid.z;
        const int code = map_ids[ids[which]];
        const bool high = code >= 0;
        const uint base = uint(high ? code : ~code) * Rows + row;
        const device T *ss = (high ? s3 : s2) + base*(Cols / Group);
        const device T *zz = (high ? z3 : z2) + base*(Cols / Group);
        const device vec<T,4>* src =
            reinterpret_cast<const device vec<T,4>*>(x) + (which / Repeat) * (Cols/4);
        float value = 0;
        if (high) {
            const device uchar *p = reinterpret_cast<const device uchar*>(w3)
                                      + base * (Cols/8*3);
            for (uint j = lane; j < Cols/8; j+=32) {
                const uint b = j*3;
                uint word = uint(p[b]) | (uint(p[b+1]) << 8) | (uint(p[b+2]) << 16);
                float scale = float(ss[j/(Group/8)]);
                float bias = float(zz[j/(Group/8)]);
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 2; n++) {
                    uint4 q = (uint4(word) >> (uint4(0,3,6,9) + n*12)) & 7u;
                    value += dot(fma(float4(q),float4(scale),float4(bias)),float4(src[2*j+n]));
                }
            }
        } else {
            const device uint *p = w2 + base*(Cols/16);
            for (uint j = lane; j < Cols/16; j+=32) {
                uint word = p[j];
                float scale = float(ss[j/(Group/16)]);
                float bias = float(zz[j/(Group/16)]);
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 4; n++) {
                    uint4 q = (uint4(word) >> (uint4(0,2,4,6) + n*8)) & 3u;
                    value += dot(fma(float4(q),float4(scale),float4(bias)),float4(src[4*j+n]));
                }
            }
        }
        float sum = simd_sum(value);
        if (lane == 0) out[which*Rows+row] = T(sum);
        """,
    )


def projected(x, ids, remap, low, high, group, repeat):
    cols = x.shape[-1]
    rows = low[0].shape[1]
    if (
        cols % group
        or group not in (64, 128)
        or not rows
        or rows % 4
        or ids.size > 65535
        or x.size * repeat != ids.size * cols
        or x.dtype not in (mx.float16, mx.bfloat16, mx.float32)
        or remap.dtype != mx.int32
        or ids.dtype not in (mx.uint32, mx.int32)
        or high[0].shape[0] + low[0].shape[0] != remap.size
    ):
        raise ValueError("Invalid mixed projection input")
    for bits, (q, s, b) in ((2, low), (3, high)):
        if (
            q.dtype != mx.uint32
            or q.ndim != 3
            or not q.shape[0]
            or q.shape[1:] != (rows, cols * bits // 32)
            or q.nbytes >= 2**32
            or s.shape != (q.shape[0], rows, cols // group)
            or s.shape != b.shape
            or s.dtype != x.dtype
            or b.dtype != x.dtype
        ):
            raise ValueError("Invalid mixed projection tables")
    return _metal()(
        inputs=[x, ids, remap, *low, *high],
        template=[
            ("T", x.dtype),
            ("Rows", rows),
            ("Cols", cols),
            ("Group", group),
            ("Repeat", repeat),
        ],
        grid=(32, rows, ids.size),
        threadgroup=(32, 4, 1),
        output_shapes=[(*ids.shape, rows)],
        output_dtypes=[x.dtype],
    )[0]


class MixedExperts(nn.Module):
    def __init__(self, activation, mapping, low, high, *, metal):
        super().__init__()
        self.activation = activation
        self.remap = mx.array(mapping, mx.int32)
        self.low = low
        self.high = high
        self.metal = metal

    def bank(self, x, banks, bits, ids):
        # Match MLX-LM's expert sorting for long prompts.
        k = ids.shape[-1]
        v = mx.expand_dims(x, (-2, -3))
        sort = ids.size >= 64
        if sort:
            original = ids.shape
            ids = ids.flatten()
            order = mx.argsort(ids)
            undo = mx.argsort(order)
            v = v.flatten(0, -3)[order // k]
            ids = ids[order]

        def project(x, i):
            return mx.gather_qmm(
                x,
                *banks[i],
                rhs_indices=ids,
                transpose=True,
                group_size=64 if i == 2 else 128,
                bits=bits,
                mode="affine",
                sorted_indices=sort,
            )

        h = self.activation(project(v, 1), project(v, 0))
        y = project(h, 2).squeeze(-2)
        return mx.unflatten(y[undo], 0, original) if sort else y

    def __call__(self, x, indices, weights):
        if self.metal and self.low and self.high and indices.size < 64:

            def proj(x, i):
                return projected(
                    x,
                    indices,
                    self.remap,
                    self.low[i],
                    self.high[i],
                    64 if i == 2 else 128,
                    1 if i == 2 else indices.shape[-1],
                )

            y = proj(self.activation(proj(x, 1), proj(x, 0)), 2)
        else:
            loc = self.remap[indices]
            if self.low:
                low = self.bank(x, self.low, 2, mx.maximum(-1 - loc, 0).astype(mx.uint32))
            if self.high:
                high = self.bank(x, self.high, 3, mx.maximum(loc, 0).astype(mx.uint32))
            if self.low and self.high:
                y = mx.where((loc >= 0)[..., None], high, low)
            else:
                y = high if self.high else low
        return (weights[..., None] * y).sum(-2)


def prepare(path, budget=None):
    model, cfg, parent, count, kept = prepare_nested(path)
    validate(cfg, json.loads((path / "build.json").read_text()))
    if budget is not None and budget < kept:
        raise ValueError(
            f"Selected expert grids require {kept / 2**30:.3f} GiB of retained weights"
        )
    return model, cfg, parent, count, kept


def install(layer, path, index, selected, *, metal=None):
    """Read each source tensor once, retaining just the assigned expert rows."""
    prefix = f"model.layers.{index}."
    block = path.parent / "gemma26-sparse" / f"model-{index:03d}.safetensors"
    grid = path / f"grid-{index:03d}.safetensors"
    base, tables = _index(block, prefix), _index(grid, "")
    router = "router.proj.weight"
    projected_names = {
        k.removesuffix(".weight") + suffix for k in CODES for suffix in (".scales", ".biases")
    }
    tags = {k.removesuffix(".weight") + ".map" for k in CODES}
    params = dict(tree_flatten(layer.parameters()))
    if (
        set(tables) != projected_names | tags | {router}
        or base.keys() != params.keys()
        or any(base[k].shape != p.shape for k, p in params.items() if k not in CODES)
    ):
        raise ValueError("Invalid source tensor set")
    n = base[router].shape[0]
    if any(type(j) is not int or not 0 <= j < n for j in selected) or selected != sorted(
        set(selected)
    ):
        raise ValueError("Invalid expert indices")
    low = sorted(set(range(n)) - set(selected))
    remap = [None] * n
    for j, key in enumerate(selected):
        remap[key] = j
    for j, key in enumerate(low):
        remap[key] = -1 - j
    lo, hi = [], []
    with block.open("rb", buffering=0) as f, grid.open("rb", buffering=0) as g:
        if hasattr(fcntl, "F_NOCACHE"):
            for handle in f, g:
                fcntl.fcntl(handle.fileno(), fcntl.F_NOCACHE, 1)
        common = _static(f.fileno(), base, set(CODES) | projected_names | {router})
        source = _static(f.fileno(), base, set(common) | set(CODES))
        nested = _static(g.fileno(), tables, ())
        for key in projected_names | {router}:
            if (
                source[key].shape != nested[key].shape
                or source[key].dtype != mx.bfloat16
                or nested[key].dtype != mx.bfloat16
            ):
                raise ValueError("Incompatible expert grid")
        use = mx.array([k >= 0 for k in remap])
        common[router] = mx.where(use[:, None], source[router], nested[router])
        mx.eval(common)
        for key in CODES:
            extent = base[key]
            root = key.removesuffix(".weight")
            group = 64 if root.endswith(".down_proj") else 128
            p = params[key]
            if (
                extent.dtype != mx.uint32
                or extent.shape[0] != n
                or p.ndim != 3
                or extent.shape[:2] != p.shape[:2]
                or extent.shape[2] * 2 != p.shape[2] * 3
                or nested[root + ".map"].shape != nested[root + ".scales"].shape
            ):
                raise ValueError("Invalid nested weight shape")
            raw = _ranges(f.fileno(), [(extent.start, extent.size)])
            orig = mx.view(raw, mx.uint32).reshape(extent.shape)
            for rows, table, dest in ((low, nested, lo), (selected, source, hi)):
                if not rows:
                    continue
                ix = mx.array(rows)
                codes = orig[ix]
                if dest is lo:
                    codes = repack(codes, table[root + ".map"][ix], group)
                row = [codes, table[root + ".scales"][ix], table[root + ".biases"][ix]]
                mx.eval(row)
                dest.append(row)
            del raw, orig
    if metal is None:
        metal = os.getenv("NQ_MIXED_KERNEL", "native") == "metal"
    activation = layer.experts.switch_glu.activation
    layer.load_weights(list(common.items()), strict=False)
    layer.experts = MixedExperts(activation, remap, lo, hi, metal=metal)
    mx.eval(layer.parameters())


def load_mixed(path):
    from .mapped import own_shard

    model, cfg, parent, _, _ = prepare(path)
    own_shard(model, parent, -1)
    for index, keep in enumerate(cfg["nq_high_experts"]):
        install(model.layers[index], path, index, keep)
    return model, cfg
