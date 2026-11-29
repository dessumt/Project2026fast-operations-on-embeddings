"""Typed adapters around optional Numba kernels."""

import numpy as np

from fastembedops import _numba_kernels as jit
from fastembedops.types import Array, working


def cosine(x: Array, query: Array) -> Array:
    return np.asarray(jit.cosine(working(x), working(query)))


def topk(scores: Array, k: int) -> Array:
    return np.asarray(jit.topk(scores, k))


def assign(x: Array, centers: Array) -> tuple[Array, Array]:
    labels, distances = jit.assign(working(x), centers)
    return np.asarray(labels), np.asarray(distances)


def group(x: Array, labels: Array, groups: int) -> tuple[Array, Array]:
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels, minlength=groups)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    return np.asarray(jit.group_sorted(working(x), order, offsets)), counts


def mmr(x: Array, query: Array, k: int, weight: float) -> Array:
    a = working(x)
    relevance = cosine(a, query)
    redundancy = np.full(len(a), -np.inf)
    available = np.ones(len(a), dtype=np.bool_)
    selected = np.empty(k, dtype=np.int64)
    for step in range(k):
        best = int(jit.mmr_select(relevance, redundancy, available, weight, step == 0))
        selected[step] = best
        available[best] = False
        np.maximum(redundancy, cosine(a, a[best]), out=redundancy)
    return selected
