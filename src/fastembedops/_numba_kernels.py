"""JIT kernels. Coverage tools cannot trace machine code: cross-backend tests cover it."""

import math

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def cosine(x, query):
    out = np.zeros(x.shape[0], dtype=np.float64)
    qnorm = 0.0
    for j in range(x.shape[1]):
        qnorm += np.float64(query[j]) ** 2
    for i in prange(x.shape[0]):
        dot, norm = 0.0, 0.0
        for j in range(x.shape[1]):
            value = np.float64(x[i, j])
            dot += value * np.float64(query[j])
            norm += value * value
        if norm > 0 and qnorm > 0:
            out[i] = max(-1.0, min(1.0, dot / math.sqrt(norm * qnorm)))
    return out


@njit(cache=True)
def topk(scores, k):
    # Compiled partition, then stable insertion sort of only k candidates.
    threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
    chosen = np.empty(k, dtype=np.int64)
    count = 0
    for i in range(len(scores)):
        if scores[i] > threshold:
            chosen[count] = i
            count += 1
    for i in range(len(scores)):
        if count == k:
            break
        if scores[i] == threshold:
            chosen[count] = i
            count += 1
    for i in range(1, k):
        value = chosen[i]
        j = i - 1
        while j >= 0 and (
            scores[chosen[j]] < scores[value]
            or (scores[chosen[j]] == scores[value] and chosen[j] > value)
        ):
            chosen[j + 1] = chosen[j]
            j -= 1
        chosen[j + 1] = value
    return chosen


@njit(parallel=True, cache=True)
def assign(x, centers):
    labels = np.zeros(len(x), dtype=np.int64)
    distances = np.empty(len(x), dtype=np.float64)
    for i in prange(len(x)):
        best_distance = math.inf
        best_label = 0
        for c in range(len(centers)):
            distance = 0.0
            for j in range(x.shape[1]):
                distance += (float(x[i, j]) - centers[c, j]) ** 2
            if distance < best_distance:
                best_distance = distance
                best_label = c
        labels[i] = best_label
        distances[i] = best_distance
    return labels, distances


@njit(parallel=True, cache=True)
def group_sorted(x, order, offsets):
    groups = len(offsets) - 1
    sums = np.zeros((groups, x.shape[1]), dtype=np.float64)
    for g in prange(groups):
        for p in range(offsets[g], offsets[g + 1]):
            row = order[p]
            for j in range(x.shape[1]):
                sums[g, j] += float(x[row, j])
    return sums


@njit(cache=True)
def mmr_select(relevance, redundancy, available, weight, first):
    best, best_score = -1, -math.inf
    for i in range(len(relevance)):
        if available[i]:
            score = relevance[i] if first else weight * relevance[i] - (1 - weight) * redundancy[i]
            if score > best_score:
                best, best_score = i, score
    return best
