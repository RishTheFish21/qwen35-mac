"""Recode groups of eight ordered affine levels into four levels on Apple GPUs.

A group contains many weights, but only eight possible input codes. Three
thresholds chosen from the seven internal boundaries define its 2-bit codes.
Store a one-byte partition ID per group and the fitted low-precision affine
parameters. Inference calls the same quantized MLX operators as ordinary 2-bit
weights. The original 3-bit codes are consumed once at load time.
"""
from functools import lru_cache
from itertools import combinations
import math

import mlx.core as mx

from .grids import pack_codes

PARTITIONS = tuple(tuple(sum(j>=c for c in cuts) for j in range(8))
                   for cuts in combinations(range(1,8),3))
LOOKUP = tuple(sum(x<<(2*j) for j,x in enumerate(row)) for row in PARTITIONS)


@lru_cache(maxsize=1)
def _repack_kernel():
    return mx.fast.metal_kernel(name="nq_merge_affine_levels",
        input_names=["source","choices","tables"], output_names=["repacked"],
        source=r"""
        const uint t = thread_position_in_grid.x;
        const device uchar* p = reinterpret_cast<const device uchar*>(source)+6*t;
        const uint id = choices[t/(Group/16)];
        const uint lut = tables[min(id,34u)];
        uint packed = 0;
        #pragma clang loop unroll(full)
        for (uint h=0; h<2; ++h) {
            uint w = uint(p[3*h]) | (uint(p[3*h+1])<<8) | (uint(p[3*h+2])<<16);
            #pragma clang loop unroll(full)
            for (uint j=0; j<8; ++j) {
                uint k = (w >> (3*j)) & 7u;
                packed |= ((lut >> (2*k)) & 3u) << (h*16+2*j);
            }
        }
        repacked[t] = packed;
        """)


def codes3(packed, group):
    shape = (*packed.shape[:-1],packed.shape[-1]*32//(3*group))
    return mx.dequantize(packed,mx.ones(shape),mx.zeros(shape),bits=3,group_size=group)


def repack(packed, choices, group, *, metal=True, check=True):
    """Apply a fitted per-group partition. Input and output use native MLX layout."""
    cols = packed.shape[-1]*32//3
    if (packed.dtype!=mx.uint32 or packed.shape[-1]%3 or group not in (32,64,128)
            or cols%group or not choices.size or choices.dtype!=mx.uint8
            or choices.shape!=(*packed.shape[:-1],cols//group)):
        raise ValueError("Incompatible 3-to-2-bit shape or group")
    if check and mx.max(choices).item()>=len(LOOKUP):
        raise ValueError("Unknown 3-to-2-bit partition")
    out = (*packed.shape[:-1],cols//16)
    if math.prod(out)*6 >= 2**32:
        raise ValueError("Split this tensor into smaller batches")
    if metal:
        return _repack_kernel()(
            inputs=[packed,choices,mx.array(LOOKUP,mx.uint32)],template=[("Group",group)],
            grid=(math.prod(out),1,1),threadgroup=(min(128,math.prod(out)),1,1),
            output_shapes=[out],output_dtypes=[mx.uint32])[0]
    ids=codes3(packed,group).astype(mx.uint32).reshape(-1,group)
    table=mx.array(PARTITIONS,dtype=mx.uint32)[choices.reshape(-1)]
    values=mx.take_along_axis(table,ids,axis=1)
    return pack_codes(values.reshape(*packed.shape[:-1],cols),2)


@lru_cache(maxsize=1)
def _moment_kernel():
    return mx.fast.metal_kernel(name="nq_weighted_bins",
        input_names=["weights","source","importance"],output_names=["mass","target"],
        source=r"""
        const uint g = thread_position_in_grid.x;
        const device uchar* p = reinterpret_cast<const device uchar*>(source)+g*(Group*3/8);
        float m[8] = {};
        float v[8] = {};
        const uint ebase = (g % GroupsPerRow)*Group;
        for (uint a=0; a<Group/8; ++a) {
            const uint w = uint(p[3*a]) | (uint(p[3*a+1])<<8) | (uint(p[3*a+2])<<16);
            #pragma clang loop unroll(full)
            for (uint j=0; j<8; ++j) {
                const uint index = (w >> (3*j)) & 7u;
                const uint col = a*8+j;
                const float energy = float(importance[ebase+col]);
                m[index] += energy;
                v[index] += energy*float(weights[g*Group+col]);
            }
        }
        for (uint j=0; j<8; ++j) {
            mass[g*8+j] = m[j];
            target[g*8+j] = v[j];
        }
        """)


def bins(w, packed, energy, group, *, metal=True):
    if (w.ndim!=2 or w.shape[0]==0 or w.shape[1]==0 or group not in (32,64,128)
            or w.shape[1]%group or packed.dtype!=mx.uint32
            or packed.shape!=(w.shape[0], w.shape[1]*3//32)
            or energy.shape!=(w.shape[1],) or w.size>=2**32):
        raise ValueError("Inconsistent matrix, code or channel dimensions")
    n=w.size//group
    if metal:
        return _moment_kernel()(
            inputs=[w,packed,energy],
            template=[("Group",group),("GroupsPerRow",w.shape[1]//group)],
            grid=(n,1,1),threadgroup=(min(128,n),1,1),
            output_shapes=[(n,8),(n,8)],output_dtypes=[mx.float32,mx.float32])
    ids=codes3(packed,group).reshape(-1,group)
    e=mx.broadcast_to(energy,w.shape).reshape(-1,group).astype(mx.float32)
    target=w.reshape(-1,group).astype(mx.float32)
    mass, weighted=[],[]
    for j in range(8):
        channels=mx.where(ids==j,e,0.)
        mass.append(mx.sum(channels,axis=1))
        weighted.append(mx.sum(channels*target,axis=1))
    return mx.stack(mass,axis=1),mx.stack(weighted,axis=1)


def merge(w, packed, energy, group, *, metal=True):
    """Fit the best monotone partition to the original high-precision matrix.

    Least squares needs two sufficient statistics per 3-bit code, the sum of
    the input energies and their weighted sum of original weights. The common
    target-square term cancels between partitions. Rank the deployed BF16 grids.
    """
    e = energy.astype(mx.float32)
    e = mx.maximum(e, .02*mx.mean(e)+1e-14)
    mass, weighted = bins(w,packed,e,group,metal=metal)
    total=mx.sum(mass,axis=1,keepdims=True)
    mass=mass/total
    weighted=weighted/total
    table=mx.array(PARTITIONS,mx.float32).T
    mean=mx.sum(weighted,axis=1,keepdims=True)
    mean_q=mass@table
    mean_q2=mass@mx.square(table)
    mean_qw=weighted@table
    var=mx.maximum(mean_q2-mx.square(mean_q),0.)
    cov=mean_qw-mean_q*mean
    slope=mx.where(var>1.e-6,mx.maximum(cov/mx.maximum(var,1.e-6),1.e-8),1.e-8)
    s=slope.astype(mx.bfloat16).astype(mx.float32)
    b=(mean-s*mean_q).astype(mx.bfloat16).astype(mx.float32)
    # Centered error minus a term common to all 35 candidates.
    loss=s*(s*var-2*cov)+mx.square(b+s*mean_q-mean)
    choice=mx.argmin(loss,axis=-1,keepdims=True)
    shape=(w.shape[0],w.shape[1]//group)
    scales,offsets=(mx.take_along_axis(v,choice,axis=-1).reshape(shape).astype(mx.bfloat16)
                    for v in (s,b))
    tags=choice.reshape(shape).astype(mx.uint8)
    result=repack(packed,tags,group,metal=metal,check=False)
    mx.eval(tags,result,scales,offsets)
    return result,scales,offsets,tags
def materialize(block_path, grid_path, index):
    """Read shared weights, new grids and original packed codes, then discard maps.

    The two temporary code representations never coexist for the whole model.
    Retained tensors do not alias either the 3-bit codes or the partition IDs.
    """
    import fcntl
    from .expert_stream import _index, _ranges, _static, CODES

    prefix=f"model.layers.{index}."
    parent=_index(block_path,prefix)
    tables=_index(grid_path,"")
    groups={k:64 if ".down_proj." in k else 128 for k in CODES}
    expected={k.removesuffix(".weight")+suffix
              for k in CODES for suffix in (".scales",".biases",".map")}
    if set(tables)!=expected|{"router.proj.weight"}:
        raise ValueError("Incomplete low-precision tables")
    replaced={k for k in parent if k.startswith("experts.") or k=="router.proj.weight"}
    with block_path.open("rb",buffering=0) as a, grid_path.open("rb",buffering=0) as b:
        if hasattr(fcntl,"F_NOCACHE"):
            for f in (a,b):
                fcntl.fcntl(f.fileno(),fcntl.F_NOCACHE,1)
        state=_static(a.fileno(),parent,exclude=replaced)
        state.update(_static(b.fileno(),tables,exclude={k for k in tables if k.endswith(".map")}))
        for key,group in groups.items():
            src=parent[key]
            addr=tables[key.removesuffix(".weight")+".map"]
            if src.dtype!=mx.uint32 or addr.dtype!=mx.uint8:
                raise ValueError("Incompatible packed codes or partition IDs")
            raw=_ranges(a.fileno(),[(src.start,src.size)])
            encoded=mx.view(raw,mx.uint32).reshape(src.shape)
            tags=_ranges(b.fileno(),[(addr.start,addr.size)]).reshape(addr.shape)
            state[key]=repack(encoded,tags,group)
            mx.eval(state[key])
            del raw,encoded,tags
    return {prefix+k:v for k,v in state.items()}


def nested_layer(net,path,index):
    parent=path.parent/"gemma26-sparse"
    block=parent/f"model-{index:03d}.safetensors"
    grid=path/f"grid-{index:03d}.safetensors"
    state=materialize(block,grid,index)
    prefix=f"model.layers.{index}."
    net.layers[index].load_weights([(k.removeprefix(prefix),v) for k,v in state.items()],strict=True)


def install_nested_stream(layer, block, grid, index):
    """Stream only the routed experts and map those codes as they are read."""
    import fcntl
    from mlx.utils import tree_flatten
    from .expert_stream import ActiveExperts, _index, _static, CODES
    prefix=f"model.layers.{index}."
    parent=_index(block,prefix)
    tables=_index(grid,"")
    discard={k for k in parent if k.startswith("experts.") or k=="router.proj.weight"}
    stream=block.open("rb",buffering=0)
    try:
        with grid.open("rb",buffering=0) as f:
            if hasattr(fcntl,"F_NOCACHE"):
                for handle in (stream,f):
                    fcntl.fcntl(handle.fileno(),fcntl.F_NOCACHE,1)
            state=_static(stream.fileno(),parent,exclude=discard)
            state.update(_static(f.fileno(),tables,exclude=()))
        tags=[state.pop(k.removesuffix(".weight")+".map") for k in CODES]
        params=dict(tree_flatten(layer.parameters()))
        if (state.keys()!=params.keys()-set(CODES) or any(v.shape!=params[k].shape
                for k,v in state.items())):
            raise ValueError("Invalid nested block metadata")
        for name,table in zip(CODES,tags):
            src=parent[name]
            dst=params[name]
            if (src.dtype!=mx.uint32 or src.shape[:2]!=dst.shape[:2] or
                    src.shape[-1]*2!=dst.shape[-1]*3 or
                    table.shape!=state[name.removesuffix(".weight")+".scales"].shape):
                raise ValueError("Invalid nested code shape")
        state.update({k:mx.zeros((0,),mx.uint32) for k in CODES})
        layer.load_weights(list(state.items()),strict=False)
        layer.experts=ActiveExperts(layer.experts,stream,tuple(parent[k] for k in CODES),tags)
    except BaseException:
        stream.close()
        raise
    return layer.experts.released_bytes


def prepare_nested(path,budget=None):
    """Build the lazy, correctly shaped 2-bit operators before reading each block."""
    import hashlib
    import json
    import mlx.nn as nn
    from .runtime import classes
    cfg=json.loads((path/"config.json").read_text())
    build=json.loads((path/"build.json").read_text())
    parent=path.parent/"gemma26-sparse"
    with (parent/"build.json").open("rb") as f:
        if (build["parent"]!=parent.name or
                hashlib.file_digest(f,"sha256").hexdigest()!=build["parent_build_sha256"]):
            raise ValueError("The 3-bit source for these tables changed")
    if not cfg["nq_nested"] or not cfg["enable_moe_block"] or cfg["num_kv_shared_layers"]:
        raise ValueError("Expected independent sparse Gemma blocks")
    model_class,args=classes(cfg)
    net=model_class(args.from_dict(cfg))
    quant=cfg["quantization"]
    def predicate(name,module):
        if name=="model.embed_tokens":
            return True
        return quant.get(name,False)
    nn.quantize(net,group_size=quant["group_size"],bits=quant["bits"],
                mode=quant["mode"],class_predicate=predicate)
    net.eval()
    kept=build["weight_bytes"]
    count=0
    head_bytes=(parent/"model-embed.safetensors").stat().st_size
    if budget is not None and budget<head_bytes:
        raise ValueError("Budget below the vocabulary size")
    if len(net.layers)!=len(build["blocks"]):
        raise ValueError("Incorrect number of grid records")
    for i,record in enumerate(build["blocks"]):
        if record["index"]!=i:
            raise ValueError("Grid records are out of order")
        block=parent/f"model-{i:03d}.safetensors"
        grid=path/f"grid-{i:03d}.safetensors"
        if grid.stat().st_size!=record["bytes"]:
            raise ValueError(f"Wrong size for {grid.name}")
        if budget is not None and kept>budget:
            kept-=install_nested_stream(net.layers[i],block,grid,i)
            count+=1
    if budget is not None and kept>budget:
        raise ValueError(f"Shared matrices and expert tables need at least {kept/2**30:.2f} GiB")
    return net,cfg,parent,count,kept


def load_nested(path):
    from .mapped import own_shard
    net,cfg,parent,_,_=prepare_nested(path)
    own_shard(net,parent,-1)
    for i in range(len(net.layers)):
        nested_layer(net,path,i)
    return net,cfg
