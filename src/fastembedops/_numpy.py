"""Vectorized kernels; the public engine applies bounded row blocks."""

import numpy as np

from fastembedops.types import Array, working


def cosine(x: Array, query: Array) -> Array:
    a, q = working(x), working(query)
    # Accumulate norms in float64 so subnormal float32 inputs remain meaningful.
    norms = np.sqrt(np.einsum("ij,ij->i", a, a, dtype=np.float64))
    qnorm = np.linalg.norm(q.astype(np.float64, copy=False))
    if (0 < qnorm < 1e-15) or np.any((norms > 0) & (norms < 1e-15)):
        a, q = a.astype(np.float64), q.astype(np.float64)
    norms *= qnorm
    out = np.zeros(len(a), dtype=a.dtype)
    np.matmul(a, q, out=out)
    np.divide(out, norms, out=out, where=norms != 0)
    out[norms == 0] = 0
    np.clip(out, -1, 1, out=out)
    return out


def topk(scores: Array, k: int) -> Array:
    # Partition is O(N); resolve boundary ties by original row index.
    if k == len(scores):
        candidates = np.arange(len(scores))
    else:
        partition = np.argpartition(-scores, k - 1)[:k]
        threshold = scores[partition].min()
        greater = np.flatnonzero(scores > threshold)
        equal = np.flatnonzero(scores == threshold)[: k - len(greater)]
        candidates = np.concatenate((greater, equal))
    return np.asarray(candidates[np.lexsort((candidates, -scores[candidates]))])


def assign(x: Array, centers: Array) -> tuple[Array, Array]:
    # B x K temporary, never N x K x D.
    a = working(x).astype(np.float64, copy=False)
    c = np.asarray(centers, dtype=np.float64)
    distances = a @ c.T
    distances *= -2
    distances += np.einsum("ij,ij->i", a, a)[:, None]
    distances += np.einsum("ij,ij->i", c, c)[None, :]
    np.maximum(distances, 0, out=distances)
    labels = np.argmin(distances, axis=1)
    return labels, distances[np.arange(len(x)), labels]


def group(x: Array, labels: Array, groups: int) -> tuple[Array, Array]:
    sums = np.zeros((groups, x.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, x)
    return sums, np.bincount(labels, minlength=groups)


def mmr(x: Array, query: Array, k: int, weight: float) -> Array:
    relevance = cosine(x, query)
    redundancy = np.full(len(x), -np.inf)
    available = np.ones(len(x), dtype=bool)
    selected = np.empty(k, dtype=np.int64)
    for step in range(k):
        scores = relevance.copy() if step == 0 else weight * relevance - (1 - weight) * redundancy
        scores[~available] = -np.inf
        best = int(np.argmax(scores))
        selected[step] = best
        available[best] = False
        np.maximum(redundancy, cosine(x, x[best]), out=redundancy)
    return selected
