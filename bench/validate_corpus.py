"""Validate a saved HTTP embedding corpus and run operations over every row."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fastembedops import get_backend
from fastembedops.data import read_texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("source", type=Path, help="Original JSONL in the same row order")
    parser.add_argument("--output", type=Path, default=Path("results/corpus-validation.json"))
    parser.add_argument("--backend", choices=["numpy", "numba"], default="numpy")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.backend == "numba":
        from numba import set_num_threads

        set_num_threads(args.threads)

    x = np.load(args.matrix, mmap_mode="r", allow_pickle=False)
    metadata = json.loads(args.matrix.with_suffix(".json").read_text(encoding="utf-8"))
    if x.ndim != 2 or x.dtype != np.float32 or x.shape[0] < 8:
        raise ValueError("Expected a float32 matrix with at least eight rows")
    if x.shape != (metadata["rows"], metadata["dimensions"]):
        raise ValueError("Matrix shape disagrees with metadata")
    digest = hashlib.sha256()
    rows = 0
    for text in read_texts(args.source):
        if rows == len(x):
            break
        digest.update((text + "\n").encode())
        rows += 1
    if rows != len(x) or metadata["text_sha256"] != digest.hexdigest():
        raise ValueError("Source rows or SHA256 disagree with metadata")
    norm_min, norm_max = float("inf"), 0.0
    for start in range(0, len(x), 4096):
        block = x[start : start + 4096]
        if not np.isfinite(block).all():
            raise ValueError("Non-finite vectors in corpus")
        norms = np.linalg.norm(block.astype(np.float64), axis=1)
        if (norms == 0).any():
            raise ValueError("Zero vectors in corpus")
        norm_min = min(norm_min, float(norms.min()))
        norm_max = max(norm_max, float(norms.max()))
    file_digest = hashlib.sha256()
    with args.matrix.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            file_digest.update(chunk)
    with threadpool_limits(limits=1):
        ops = get_backend(args.backend, fallback=False)
        indices, scores = ops.topk(x, x[0], 5)
        diverse = ops.mmr(x, x[0], 5, weight=0.3, candidate_count=min(128, len(x)))
        clusters = ops.kmeans(x, 8, max_iter=5)
        groups = ops.aggregate(x, clusters.labels)
    result = {
        "status": "passed",
        "rows": rows,
        "dimensions": x.shape[1],
        "dtype": str(x.dtype),
        "backend": ops.name,
        "all_finite": True,
        "nonzero_vectors": True,
        "norm_range": [norm_min, norm_max],
        "source_sha256_verified": True,
        "array_sha256": file_digest.hexdigest(),
        "file_bytes": args.matrix.stat().st_size,
        "model": metadata["model"],
        "prefix": metadata["prefix"],
        "full_corpus_topk": {
            "query_row": 0,
            "indices": indices.tolist(),
            "scores": scores.tolist(),
        },
        "full_corpus_mmr": {
            "weight": 0.3,
            "candidate_count": min(128, len(x)),
            "indices": diverse.tolist(),
        },
        "full_corpus_kmeans": {
            "clusters": 8,
            "iterations": clusters.iterations,
            "inertia": clusters.inertia,
            "group_counts": groups.counts.tolist(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
