"""Isolate k-means assignment to exhibit compiled loops versus tuned BLAS."""

import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from fastembedops import _numba, _numpy


def main():
    import numba

    rng = np.random.default_rng(42)
    x = rng.normal(size=(4096, 384)).astype(np.float64)
    centers = rng.normal(size=(64, 384))
    numba.set_num_threads(1)
    result = {
        "python": platform.python_version(),
        "shape": list(x.shape),
        "clusters": 64,
        "threads": 1,
        "rounds": 7,
        "timings": {},
    }
    with threadpool_limits(limits=1):
        result["blas"] = threadpool_info()
        expected = _numpy.assign(x, centers)
        actual = _numba.assign(x, centers)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1], rtol=1e-10)
        for name, module in [("numpy_blas", _numpy), ("numba_loops", _numba)]:
            samples = []
            for _ in range(7):
                start = time.perf_counter()
                module.assign(x, centers)
                samples.append(time.perf_counter() - start)
            result["timings"][name] = {
                "median_seconds": statistics.median(samples),
                "samples_seconds": samples,
            }
    Path("results").mkdir(exist_ok=True)
    Path("results/blas-case.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
