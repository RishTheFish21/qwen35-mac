import numpy as np


def representatives(lengths, k=16):
    if type(k) is not int or k < 1 or not lengths or min(lengths) < 1:
        raise ValueError("Empty calibration document")
    chunks = []
    start = 0
    for n in lengths:
        chunks.append(start + np.linspace(0, n - 1, min(n, k), dtype=int))
        start += n
    return np.concatenate(chunks)
