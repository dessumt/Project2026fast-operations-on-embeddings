"""Explicit benchmark axes; defaults finish quickly and never call a model."""

import os

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from fastembedops import get_backend


def axis(name, default, cast=str):
    return [cast(item) for item in os.getenv(name, default).split(",")]


def pytest_generate_tests(metafunc):
    axes = {
        "n": ("BENCH_N", "1000", int),
        "d": ("BENCH_D", "64", int),
        "dtype": ("BENCH_DTYPE", "float32", str),
        "order": ("BENCH_ORDER", "C", str),
        "threads": ("BENCH_THREADS", "1", int),
        "backend_name": ("BENCH_BACKENDS", "python,numpy,numba", str),
        "operation": ("BENCH_OPERATIONS", "cosine,topk,kmeans,mmr,aggregate", str),
        "block_size": ("BENCH_BLOCK", "4096", int),
    }
    for name, (env, default, cast) in axes.items():
        if name in metafunc.fixturenames:
            metafunc.parametrize(name, axis(env, default, cast))


@pytest.fixture
def workload(n, d, dtype, order, threads, backend_name, block_size):
    try:
        engine = get_backend(backend_name, block_size=block_size, fallback=False)
    except ImportError:
        pytest.skip("Optional Numba not installed; no mislabeled NumPy measurements")
    rng = np.random.default_rng(42)
    raw = rng.standard_normal((n, d), dtype=np.float32)
    if dtype == "int8":
        raw = np.clip(np.rint(raw * 20), -127, 127)
    x = np.asarray(raw, dtype=dtype, order=order)
    del raw
    query = x[0].copy()
    groups = np.arange(n) % 8
    if backend_name == "numba":
        import numba

        numba.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        yield engine, x, query, groups, threadpool_info()
