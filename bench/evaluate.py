"""Compare all backends against Python on a sample of an existing .npy dataset."""

import argparse
import json
from pathlib import Path

import numpy as np

from fastembedops import get_backend


def evaluate(x, backend):
    reference = get_backend("python")
    engine = get_backend(backend, fallback=False)
    query, k = x[0], min(10, len(x))
    groups = np.arange(len(x)) % min(8, len(x))
    ids, scores = engine.topk(x, query, k)
    expected_ids, expected_scores = reference.topk(x, query, k)
    actual_cluster = engine.kmeans(x, min(4, len(x)), max_iter=5)
    expected_cluster = reference.kmeans(x, min(4, len(x)), max_iter=5)
    return {
        "backend": engine.name,
        "cosine_max_abs_error": float(
            np.max(np.abs(engine.cosine(x, query) - reference.cosine(x, query)))
        ),
        "topk_same_order": bool(np.array_equal(ids, expected_ids)),
        "topk_scores_max_abs_error": float(np.max(np.abs(scores - expected_scores))),
        "kmeans_same_labels": bool(np.array_equal(actual_cluster.labels, expected_cluster.labels)),
        "kmeans_inertia_abs_error": abs(actual_cluster.inertia - expected_cluster.inertia),
        "mmr_same_order": bool(np.array_equal(engine.mmr(x, query, k), reference.mmr(x, query, k))),
        "group_means_max_abs_error": float(
            np.max(np.abs(engine.aggregate(x, groups).means - reference.aggregate(x, groups).means))
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    x = np.load(args.matrix, mmap_mode="r", allow_pickle=False)[: args.rows]
    results = [evaluate(x, "numpy")]
    try:
        results.append(evaluate(x, "numba"))
    except ImportError:
        results.append({"backend": "numba", "status": "not installed"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"source": args.matrix.name, "sample_shape": list(x.shape), "results": results},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
