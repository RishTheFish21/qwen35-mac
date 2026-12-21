"""Optional bounded, packed rotating caches for batch-one Gemma 4 decoding."""

import mlx.core as mx
from mlx_lm.models.cache import KVCache, QuantizedKVCache, RotatingKVCache


class PackedWindow:
    """Use identical ring indices for packed values, scales, and offsets.

    The three stores use MLX-LM's own rotating-cache rules. Expose the tuple of
    three arrays that its native quantized attention implementation consumes.
    """

    def __init__(self, window, bits, group_size=64):
        if group_size not in (32, 64, 128) or bits not in (4, 8) or window < 2:
            raise ValueError("Unsupported rotating KV shape")
        self.parts = [RotatingKVCache(max_size=window) for _ in range(3)]
        self.bits = bits
        self.max_size = window
        self.group_size = group_size

    @property
    def offset(self):
        return self.parts[0].offset

    @property
    def state(self):
        return [p.state for p in self.parts]

    @property
    def nbytes(self):
        return sum(p.nbytes for p in self.parts)

    def make_mask(self, *args, **kwargs):
        return self.parts[0].make_mask(*args, **kwargs)

    def update_and_fetch(self, keys, values):
        if keys.shape != values.shape:
            raise ValueError("Expected matching K/V dimensions")
        k = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        v = mx.quantize(values, group_size=self.group_size, bits=self.bits)
        return tuple(zip(*(p.update_and_fetch(a, b) for p, a, b in zip(self.parts, k, v))))

    def keys_and_values(self):
        return tuple(zip(*(part.keys_and_values() for part in self.parts)))


def make_cache(net, bits=16, group_size=64):
    native = net.make_cache()
    if bits == 16:
        return native
    if (
        bits not in (4, 8)
        or net.args.num_kv_shared_layers
        or net.args.head_dim % group_size
        or net.args.global_head_dim % group_size
    ):
        raise ValueError("Unsupported quantized KV layout")
    packed = []
    for c in native:
        if isinstance(c, RotatingKVCache) and not c.keep:
            packed.append(PackedWindow(c.max_size, bits, group_size))
        elif isinstance(c, KVCache):
            packed.append(QuantizedKVCache(bits=bits, group_size=group_size))
        else:
            raise ValueError("Unsupported native cache")
    return packed


def dense_kv(c):
    kv = c.keys_and_values()
    if not hasattr(c, "bits"):
        return kv
    return tuple(mx.dequantize(*triple, group_size=c.group_size, bits=c.bits) for triple in kv)
