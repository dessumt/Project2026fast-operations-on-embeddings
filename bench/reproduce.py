"""Reproduce the exact subset of experiments included in the submitted report."""

import os
import subprocess
import sys


def main():
    experiments = [
        ("quick", {}),
        ("standard", {"BENCH_OPERATIONS": "cosine,topk,mmr,aggregate"}),
        ("layout", {}),
        ("blocks", {}),
        ("scale", {"BENCH_OPERATIONS": "cosine,topk"}),
    ]
    base = {key: value for key, value in os.environ.items() if not key.startswith("BENCH_")}
    for profile, overrides in experiments:
        subprocess.run(
            [
                sys.executable,
                "bench/run_suite.py",
                "--profile",
                profile,
                "--output",
                f"results/{profile}.json",
            ],
            env=base | overrides,
            check=True,
        )
    for script in ("blas_case.py", "profile_ops.py"):
        subprocess.run([sys.executable, f"bench/{script}"], env=base, check=True)
    subprocess.run(
        [
            sys.executable,
            "bench/report.py",
            *[f"results/{profile}.json" for profile, _ in experiments],
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
