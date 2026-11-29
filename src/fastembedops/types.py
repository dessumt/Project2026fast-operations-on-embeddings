"""Array types and the internal computational kernel contract."""

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


class Kernels(Protocol):
    def cosine(self, x: Array, query: Array) -> Array: ...
    def topk(self, scores: Array, k: int) -> Array: ...
    def assign(self, x: Array, centers: Array) -> tuple[Array, Array]: ...
    def group(self, x: Array, labels: Array, groups: int) -> tuple[Array, Array]: ...
    def mmr(self, x: Array, query: Array, k: int, weight: float) -> Array: ...


def working(x: Array) -> Array:
    """Promote float16/int8 before arithmetic; preserve float32/float64."""
    return np.asarray(x, dtype=np.float64 if x.dtype == np.float64 else np.float32)
