import importlib.util

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from fastembedops import get_backend

BACKENDS = ["python", "numpy"]
if importlib.util.find_spec("numba") is not None:
    BACKENDS.append("numba")


@pytest.fixture(scope="session", autouse=True)
def limit_threads():
    if "numba" in BACKENDS:
        import numba

        numba.set_num_threads(1)
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(params=BACKENDS)
def engine(request):
    return get_backend(request.param, block_size=7, fallback=False)


@pytest.fixture()
def vectors():
    return np.random.default_rng(19).normal(size=(29, 8)).astype(np.float32)


@pytest.fixture()
def api_response():
    return {"data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}]}
