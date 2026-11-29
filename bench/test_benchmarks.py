"""Measure public API, including validation/casts; exclude data generation and JIT warmup."""

import os
import time

import pytest


@pytest.mark.benchmark
def test_operation(
    benchmark, workload, operation, n, d, dtype, order, threads, backend_name, block_size
):
    engine, x, query, groups, pools = workload
    calls = {
        "cosine": lambda: engine.cosine(x, query),
        "topk": lambda: engine.topk(x, query, 10),
        "kmeans": lambda: engine.kmeans(x, 8, max_iter=5, seed=42),
        "mmr": lambda: engine.mmr(x, query, 10, 0.5, candidate_count=min(n, 128)),
        "aggregate": lambda: engine.aggregate(x, groups),
    }
    call = calls[operation]
    started = time.perf_counter()
    call()
    warmup_seconds = time.perf_counter() - started
    benchmark.extra_info.update(
        {
            "backend": engine.name,
            "operation": operation,
            "n": n,
            "d": d,
            "dtype": dtype,
            "order": order,
            "threads": threads,
            "block_size": block_size,
            "warmup_seconds": warmup_seconds,
            "input_bytes": x.nbytes,
            "blas": pools,
            "kmeans_max_iter": 5,
            "mmr_candidate_count": min(n, 128),
        }
    )
    benchmark.group = operation
    benchmark.pedantic(call, rounds=int(os.getenv("BENCH_ROUNDS", "5")), iterations=1)
