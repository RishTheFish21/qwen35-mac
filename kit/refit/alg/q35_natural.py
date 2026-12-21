import numpy as np
from . import q35_corpus as corpus
ROWS=128


def positions(length):
    if type(length) is not int or not ROWS <= length <= corpus.MAX_LENGTH:
        raise ValueError("Invalid natural input length")
    return np.linspace(0, length - 1, ROWS, dtype=int)


def groups(docs, *, limit=15000):
    start = n = 0
    for i, doc in enumerate(docs):
        size = len(doc["ids"])
        if not 0 < size <= limit:
            raise ValueError("Invalid prompt block size")
        if n + size > limit:
            yield range(start, i)
            start, n = i, 0
        n += size
    if n:
        yield range(start, len(docs))
