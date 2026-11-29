"""Validated public API, shared semantics and bounded-memory orchestration."""

import importlib
import logging
import os
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from fastembedops.types import Array, Kernels

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KMeansResult:
    """Lloyd result; inertia is recomputed for final centers and labels."""

    centers: Array
    labels: Array
    inertia: float
    iterations: int


@dataclass(frozen=True)
class GroupResult:
    """Sorted original group identifiers, mean vectors and group sizes."""

    groups: Array
    means: Array
    counts: Array


def _integer(value: int, name: str, maximum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must not exceed {maximum}")


def _matrix(value: ArrayLike, block_size: int) -> Array:
    x = np.asarray(value)
    if x.ndim != 2 or min(x.shape) == 0 or x.dtype.kind not in "fi":
        raise ValueError("Expected a non-empty real numeric matrix (N, D)")
    if x.dtype not in (
        np.dtype("float16"),
        np.dtype("float32"),
        np.dtype("float64"),
        np.dtype("int8"),
        np.dtype("int32"),
        np.dtype("int64"),
    ):
        raise ValueError("Unsupported dtype")
    for start in range(0, len(x), block_size):
        block = x[start : start + block_size]
        if not np.isfinite(block).all():
            raise ValueError("Vectors must be finite")
        # Bound temporaries as well as arithmetic; avoid a full N x D float64 copy.
        if np.max(np.abs(block.astype(np.float64, copy=False)), initial=0) > 1e15:
            raise ValueError("Vector magnitude exceeds supported numerical range")
    return x


class Engine:
    """Five operations with one backend and a configurable row block size.

    Zero-vector cosine is defined as zero. Ties prefer the lower row index.
    Input arrays are never mutated. float16/int8 are promoted before arithmetic.
    """

    def __init__(self, name: str, kernels: Kernels, block_size: int = 4096) -> None:
        _integer(block_size, "block_size")
        self.name = name
        self.kernels = kernels
        self.block_size = block_size

    def _query(self, query: ArrayLike, dimensions: int) -> Array:
        q = np.asarray(query)
        if q.ndim != 1 or len(q) != dimensions:
            raise ValueError("Query must have shape (D,) matching the matrix")
        return np.asarray(_matrix(q[None, :], self.block_size)[0])

    def _cosine(self, x: Array, q: Array) -> Array:
        result = np.empty(len(x), dtype=np.float64)
        for start in range(0, len(x), self.block_size):
            result[start : start + self.block_size] = self.kernels.cosine(
                x[start : start + self.block_size], q
            )
        return result

    def cosine(self, vectors: ArrayLike, query: ArrayLike) -> Array:
        """Return N cosine similarities to one query, in [-1, 1]."""
        x = _matrix(vectors, self.block_size)
        return self._cosine(x, self._query(query, x.shape[1]))

    def topk(self, vectors: ArrayLike, query: ArrayLike, k: int = 10) -> tuple[Array, Array]:
        """Return nearest row indices and descending cosine scores; O(N) score storage."""
        x = _matrix(vectors, self.block_size)
        _integer(k, "k", len(x))
        scores = self._cosine(x, self._query(query, x.shape[1]))
        indices = self.kernels.topk(scores, k)
        return indices, scores[indices]

    def _assign(self, x: Array, centers: Array) -> tuple[Array, Array]:
        labels = np.empty(len(x), dtype=np.int64)
        distances = np.empty(len(x), dtype=np.float64)
        for start in range(0, len(x), self.block_size):
            stop = start + self.block_size
            labels[start:stop], distances[start:stop] = self.kernels.assign(x[start:stop], centers)
        return labels, distances

    def _group(self, x: Array, labels: Array, count: int) -> tuple[Array, Array]:
        sums = np.zeros((count, x.shape[1]), dtype=np.float64)
        counts = np.zeros(count, dtype=np.int64)
        for start in range(0, len(x), self.block_size):
            stop = start + self.block_size
            block_sums, block_counts = self.kernels.group(x[start:stop], labels[start:stop], count)
            sums += block_sums
            counts += block_counts
        return sums, counts

    def aggregate(self, vectors: ArrayLike, groups: ArrayLike) -> GroupResult:
        """Compute group means; group IDs must be integers (negative IDs are allowed)."""
        x = _matrix(vectors, self.block_size)
        ids = np.asarray(groups)
        if ids.shape != (len(x),) or ids.dtype.kind not in "iu":
            raise ValueError("groups must contain one integer ID per row")
        unique, labels = np.unique(ids, return_inverse=True)
        sums, counts = self._group(x, labels, len(unique))
        return GroupResult(unique, sums / counts[:, None], counts)

    def kmeans(
        self,
        vectors: ArrayLike,
        clusters: int = 8,
        *,
        max_iter: int = 30,
        tol: float = 1e-5,
        seed: int = 42,
        initial: ArrayLike | None = None,
    ) -> KMeansResult:
        """Lloyd Euclidean k-means; keep empty-cluster centers unchanged.

        Identical random initial centers are shared across all backends. Stopping
        uses the Frobenius norm of center movement, with a hard iteration limit.
        """
        x = _matrix(vectors, self.block_size)
        _integer(clusters, "clusters", len(x))
        _integer(max_iter, "max_iter")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and nonnegative")
        if initial is None:
            centers = x[np.random.default_rng(seed).choice(len(x), clusters, replace=False)]
        else:
            centers = _matrix(initial, self.block_size)
            if centers.shape != (clusters, x.shape[1]):
                raise ValueError("initial centers must have shape (clusters, D)")
        centers = centers.astype(np.float64, copy=True)
        for iteration in range(1, max_iter + 1):  # noqa: B007 - returned after convergence
            labels, _ = self._assign(x, centers)
            sums, counts = self._group(x, labels, clusters)
            updated = centers.copy()
            active = counts > 0
            updated[active] = sums[active] / counts[active, None]
            shift = np.linalg.norm(updated - centers)
            centers = updated
            if shift <= tol:
                break
        labels, distances = self._assign(x, centers)
        return KMeansResult(centers, labels, float(distances.sum()), iteration)

    def mmr(
        self,
        vectors: ArrayLike,
        query: ArrayLike,
        k: int = 10,
        weight: float = 0.5,
        candidate_count: int | None = None,
    ) -> Array:
        """Select diverse relevant rows using maximal marginal relevance.

        First select maximum relevance, then maximize weight * relevance minus
        (1-weight) * max cosine to selected rows. Restrict work to a top-candidate
        pool if candidate_count is supplied; no N x N similarity matrix is built.
        """
        x = _matrix(vectors, self.block_size)
        q = self._query(query, x.shape[1])
        _integer(k, "k", len(x))
        if not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("weight must be between 0 and 1")
        if candidate_count is None:
            # MMR kernels work on the candidate pool; use an explicit cap for large N.
            candidates = np.arange(len(x))
            pool = x
        else:
            _integer(candidate_count, "candidate_count", len(x))
            if candidate_count < k:
                raise ValueError("candidate_count must be >= k")
            scores = self._cosine(x, q)
            candidates = np.sort(self.kernels.topk(scores, candidate_count))
            pool = x[candidates]
        return candidates[self.kernels.mmr(pool, q, k, weight)]


def get_backend(
    name: str | None = None, *, block_size: int = 4096, fallback: bool = True
) -> Engine:
    """Choose python/numpy/numba; EMBEDOPS_BACKEND defaults to numpy.

    Missing Numba falls back to NumPy with a structured log event. Set fallback
    to False for benchmarks so an unavailable implementation is never mislabeled.
    """
    selected = name or os.getenv("EMBEDOPS_BACKEND", "numpy")
    if selected not in {"python", "numpy", "numba"}:
        raise ValueError(f"Unknown backend: {selected}")
    try:
        kernels = importlib.import_module(f"fastembedops._{selected}")
    except ImportError:
        if selected != "numba" or not fallback:
            raise
        logger.warning("numba_unavailable", extra={"event": "backend_fallback", "backend": "numpy"})
        selected = "numpy"
        kernels = importlib.import_module("fastembedops._numpy")
    return Engine(selected, kernels, block_size)
