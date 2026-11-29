"""Readable loop-based reference; no vectorized numerical reductions."""

import heapq
import math

import numpy as np

from fastembedops.types import Array


def cosine(x: Array, query: Array) -> Array:
    q = [float(v) for v in query]
    qnorm = math.sqrt(math.fsum(v * v for v in q))
    out = np.zeros(len(x), dtype=np.float64)
    for i, row in enumerate(x):
        values = [float(v) for v in row]
        norm = math.sqrt(math.fsum(v * v for v in values))
        if norm and qnorm:
            out[i] = math.fsum(a * b for a, b in zip(values, q, strict=True)) / (norm * qnorm)
    return out


def topk(scores: Array, k: int) -> Array:
    return np.array(heapq.nsmallest(k, range(len(scores)), key=lambda i: (-scores[i], i)))


def assign(x: Array, centers: Array) -> tuple[Array, Array]:
    labels = np.empty(len(x), dtype=np.int64)
    distances = np.empty(len(x), dtype=np.float64)
    for i, row in enumerate(x):
        ds = [
            math.fsum((float(a) - float(b)) ** 2 for a, b in zip(row, c, strict=True))
            for c in centers
        ]
        labels[i] = min(range(len(ds)), key=ds.__getitem__)
        distances[i] = ds[labels[i]]
    return labels, distances


def group(x: Array, labels: Array, groups: int) -> tuple[Array, Array]:
    sums = np.zeros((groups, x.shape[1]), dtype=np.float64)
    counts = np.zeros(groups, dtype=np.int64)
    for row, label in zip(x, labels, strict=True):
        counts[label] += 1
        for j, value in enumerate(row):
            sums[label, j] += float(value)
    return sums, counts


def mmr(x: Array, query: Array, k: int, weight: float) -> Array:
    relevance = cosine(x, query)
    selected: list[int] = []
    redundancy = [-math.inf] * len(x)
    for _ in range(k):
        remaining = [i for i in range(len(x)) if i not in selected]

        def score(i: int) -> float:
            return (
                float(relevance[i])
                if not selected
                else (weight * float(relevance[i]) - (1 - weight) * redundancy[i])
            )

        best = max(remaining, key=lambda i: (score(i), -i))
        selected.append(best)
        similarities = cosine(x, x[best])
        for i in remaining:
            redundancy[i] = max(redundancy[i], float(similarities[i]))
    return np.array(selected, dtype=np.int64)
