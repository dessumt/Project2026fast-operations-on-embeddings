"""Portable presets: python bench/run_suite.py --profile quick --output results/quick.json."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROFILES = {
    "quick": {"BENCH_N": "1000", "BENCH_D": "64", "BENCH_BACKENDS": "python,numpy,numba"},
    "standard": {"BENCH_N": "10000", "BENCH_D": "384", "BENCH_BACKENDS": "python,numpy,numba"},
    "scale": {
        "BENCH_N": "10000,100000,1000000",
        "BENCH_D": "384",
        "BENCH_BACKENDS": "numpy,numba",
        "BENCH_OPERATIONS": "cosine,topk,aggregate",
    },
    "layout": {
        "BENCH_N": "10000",
        "BENCH_D": "384",
        "BENCH_BACKENDS": "numpy,numba",
        "BENCH_OPERATIONS": "cosine",
        "BENCH_DTYPE": "float32,float16,int8",
        "BENCH_ORDER": "C,F",
        "BENCH_THREADS": "1,2",
    },
    "blocks": {
        "BENCH_N": "10000",
        "BENCH_D": "384",
        "BENCH_BACKENDS": "numpy,numba",
        "BENCH_OPERATIONS": "cosine",
        "BENCH_BLOCK": "256,4096,16384",
    },
    "ci": {
        "BENCH_N": "10000",
        "BENCH_D": "384",
        "BENCH_BACKENDS": "numpy",
        "BENCH_OPERATIONS": "cosine,topk,aggregate",
        "BENCH_ROUNDS": "9",
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="quick")
    parser.add_argument("--output", type=Path, default=Path("results/quick.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key, value in PROFILES[args.profile].items():
        env.setdefault(key, value)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMBA_NUM_THREADS", "2")
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "pytest",
                "bench",
                "-o",
                "addopts=",
                "--benchmark-only",
                "--benchmark-json",
                str(args.output),
                "-q",
            ],
            env=env,
        )
    )


if __name__ == "__main__":
    main()
