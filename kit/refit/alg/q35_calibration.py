import numpy as np


def supports(ids, probs, lengths):
    if (
        ids.ndim != 2
        or ids.shape != probs.shape
        or ids.shape[1] != 8
        or ids.dtype.kind not in "ui"
        or not lengths
        or min(lengths) < 1
        or sum(lengths) != len(ids)
        or np.min(ids) < 0
        or np.max(ids) >= 256
        or not np.isfinite(probs).all()
        or np.min(probs) < 0
        or not np.allclose(probs.sum(axis=1), 1.0, atol=0.002)
        or np.any(np.diff(np.sort(ids, axis=1).astype(int), axis=1) == 0)
    ):
        raise ValueError("Invalid top-eight data")
    count = np.zeros(256, dtype=np.int32)
    for doc in np.split(ids, np.cumsum(lengths)[:-1]):
        count[np.unique(doc)] += 1
    flat = ids.ravel()
    return (
        count,
        np.bincount(flat, minlength=256),
        np.bincount(flat, weights=probs.ravel(), minlength=256),
    )
