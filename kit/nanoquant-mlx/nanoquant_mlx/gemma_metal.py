"""Small-batch Apple Metal experiments for existing MLX affine weights.

The kernel computes all candidate positions for one output row in a SIMD group.
A lane reads a packed weight segment once and reuses it for each candidate.
"""

from functools import lru_cache
import math
import mlx.core as mx


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="nq_verify_rows",
        input_names=["inputs", "packed", "scales", "biases"],
        output_names=["output"],
        source=r"""
        constexpr uint lanes = 32;
        constexpr uint span = (Bits == 2) ? 16 : 8;
        const uint lane = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint stride = (Cols * Bits) / 32;
        float partial[Batch] = {};
        const device vec<T, 4>* xs = reinterpret_cast<const device vec<T, 4>*>(inputs);
        for (uint c = lane * span; c < Cols; c += span * lanes) {
            uint word;
            if (Bits == 3) {
                const device uchar* p = reinterpret_cast<const device uchar*>(packed + row * stride);
                const uint b = (c / 8) * 3;
                word = uint(p[b]) | (uint(p[b+1]) << 8) | (uint(p[b+2]) << 16);
            } else {
                word = packed[row * stride + c / span];
            }
            const uint group = row * (Cols / Group) + c / Group;
            const float s = float(scales[group]);
            const float z = float(biases[group]);
            constexpr uint mask = (1u << Bits)-1u;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < span; j += 4) {
                uint4 shifts = (uint4(0,1,2,3)+j) * uint(Bits);
                float4 w = fma(float4((uint4(word) >> shifts) & mask), float4(s), float4(z));
                #pragma clang loop unroll(full)
                for (uint t = 0; t < Batch; ++t) {
                    partial[t] += dot(w,float4(xs[(t * Cols + c + j)/4]));
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < Batch; ++t) {
            float result = simd_sum(partial[t]);
            if (lane == 0) output[t*Rows+row] = T(result);
        }
        """,
    )


def verify_rows(x, weight, scales, biases, bits, group_size, rows_per_group=4):
    """Return x @ W.T using packed affine codes. No custom layout or repacking."""
    if x.ndim < 1 or weight.ndim != 2:
        raise ValueError("Expected a dense input and an affine matrix")
    cols = x.shape[-1]
    batch = math.prod(x.shape[:-1])
    rows = weight.shape[0]
    if (
        bits not in (2, 3, 4)
        or group_size not in (32, 64, 128)
        or cols % group_size
        or not rows
        or not cols
        or weight.shape[1] * 32 != cols * bits
        or scales.shape != (rows, cols // group_size)
        or biases.shape != scales.shape
        or weight.dtype != mx.uint32
        or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or x.dtype != scales.dtype
        or x.dtype != biases.dtype
        or not 1 <= batch <= 8
        or rows_per_group not in (1, 2, 4, 8)
        or rows % rows_per_group
        or rows * cols * bits // 32 >= 2**32
    ):
        raise ValueError("Incompatible verification kernel layout")
    return _kernel()(
        inputs=[x, weight, scales, biases],
        template=[
            ("T", x.dtype),
            ("Batch", batch),
            ("Rows", rows),
            ("Cols", cols),
            ("Bits", bits),
            ("Group", group_size),
        ],
        grid=(32, rows, 1),
        threadgroup=(32, rows_per_group, 1),
        output_shapes=[(*x.shape[:-1], rows)],
        output_dtypes=[x.dtype],
    )[0]
