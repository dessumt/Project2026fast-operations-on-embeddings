"""Line profiles and memory-sharing checks, separate from timing benchmarks."""

import argparse
import json
from pathlib import Path

import numpy as np
from line_profiler import LineProfiler

from fastembedops import _numpy, get_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/profile.txt"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(10000, 384)).astype(np.float32)
    f = np.asfortranarray(x)
    copies = {
        "slice_shares_memory": bool(np.shares_memory(x, x[::2])),
        "advanced_index_shares_memory": bool(np.shares_memory(x, x[[0, 2]])),
        "fortran_conversion_shares_memory": bool(np.shares_memory(x, f)),
        "same_dtype_astype_copy_false_shares_memory": bool(
            np.shares_memory(x, x.astype(np.float32, copy=False))
        ),
        "float16_to_float32_shares_memory": bool(
            np.shares_memory(x, x.astype(np.float16).astype(np.float32))
        ),
    }
    profiler = LineProfiler(_numpy.cosine, _numpy.assign, _numpy.group)
    engine = get_backend("numpy")
    profiler.runcall(engine.cosine, x, x[0])
    profiler.runcall(engine.kmeans, x, 8, max_iter=3)
    with args.output.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(copies, indent=2) + "\n\n")
        profiler.print_stats(stream=stream)


if __name__ == "__main__":
    main()
