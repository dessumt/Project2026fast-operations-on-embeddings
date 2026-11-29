"""Command-line experiments, data preparation and numerical operations."""

import json
import logging
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from fastembedops import get_backend
from fastembedops.data import prepare_embeddings
from fastembedops.http import APIConfig, EmbeddingClient, EmbeddingError
from fastembedops.logging import configure_logging

app = typer.Typer(no_args_is_help=True, help="Fast embedding operations: Python / NumPy / Numba.")
BackendOption = Annotated[
    str | None, typer.Option(help="python, numpy, numba; or EMBEDOPS_BACKEND")
]


def emit(result: object) -> None:
    """Machine-readable command result, distinct from diagnostic logging."""
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


@app.callback()
def setup() -> None:
    configure_logging()


@app.command()
def demo(backend: BackendOption = None, seed: int = 42) -> None:
    """Run all five operations on synthetic clustered vectors; no network/model needed."""
    engine = get_backend(backend)
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(4, 32)).astype(np.float32)
    labels = np.repeat(np.arange(4), 30)
    vectors = centers[labels] + rng.normal(0, 0.05, size=(120, 32)).astype(np.float32)
    indices, scores = engine.topk(vectors, centers[0], k=5)
    clusters = engine.kmeans(vectors, clusters=4, initial=centers)
    groups = engine.aggregate(vectors, labels)
    emit(
        {
            "data_kind": "synthetic_not_model_embeddings",
            "backend": engine.name,
            "shape": list(vectors.shape),
            "cosine_first_five": engine.cosine(vectors[:5], centers[0]).tolist(),
            "topk_indices": indices.tolist(),
            "topk_scores": scores.tolist(),
            "mmr_indices": engine.mmr(vectors, centers[0], k=5, weight=0.3).tolist(),
            "kmeans_inertia": clusters.inertia,
            "kmeans_iterations": clusters.iterations,
            "group_counts": groups.counts.tolist(),
            "group_means_shape": list(groups.means.shape),
        }
    )


@app.command()
def generate(
    output: Path,
    rows: int = typer.Option(10_000, min=1),
    dimensions: int = typer.Option(384, min=1),
    dtype: str = "float32",
    seed: int = 42,
) -> None:
    """Generate synthetic .npy in bounded blocks (supports float32/float16/int8)."""
    if dtype not in {"float32", "float16", "int8"}:
        raise typer.BadParameter("dtype must be float32, float16 or int8")
    if output.exists() or output.suffix != ".npy":
        raise typer.BadParameter("Choose a new .npy path")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    array = np.lib.format.open_memmap(  # type: ignore[no-untyped-call]
        output, mode="w+", dtype=dtype, shape=(rows, dimensions)
    )
    for start in range(0, rows, 4096):
        count = min(4096, rows - start)
        block = rng.standard_normal((count, dimensions), dtype=np.float32)
        array[start : start + count] = (
            np.clip(np.rint(block * 20), -127, 127) if dtype == "int8" else block
        )
    array.flush()
    emit({"path": str(output), "kind": "synthetic", "shape": [rows, dimensions], "dtype": dtype})


@app.command()
def run(
    matrix: Path,
    operation: str = "topk",
    backend: BackendOption = None,
    query_row: int = typer.Option(0, min=0),
    k: int = typer.Option(5, min=1),
    block_size: int = typer.Option(4096, min=1),
    groups: Path | None = None,
    weight: float = typer.Option(0.5, min=0, max=1),
) -> None:
    """Apply one operation to .npy; query-row remains in the candidate set."""
    try:
        x = np.load(matrix, mmap_mode="r", allow_pickle=False)
        engine = get_backend(backend, block_size=block_size)
        if x.ndim != 2 or query_row >= len(x):
            raise ValueError("Invalid matrix or query row")
        result: object
        if operation == "cosine":
            values = engine.cosine(x, x[query_row])
            result = {"first_ten": values[:10].tolist(), "count": len(values)}
        elif operation == "topk":
            indices, scores = engine.topk(x, x[query_row], k)
            result = {"indices": indices.tolist(), "scores": scores.tolist()}
        elif operation == "mmr":
            result = {
                "indices": engine.mmr(
                    x, x[query_row], k, weight, candidate_count=min(len(x), max(k, 256))
                ).tolist()
            }
        elif operation == "kmeans":
            clustered = engine.kmeans(x, clusters=k)
            result = {
                "inertia": clustered.inertia,
                "iterations": clustered.iterations,
                "counts": np.bincount(clustered.labels, minlength=k).tolist(),
            }
        elif operation == "aggregate":
            if groups is None:
                raise ValueError("aggregate requires --groups labels.npy")
            grouped = engine.aggregate(x, np.load(groups, allow_pickle=False))
            result = {
                "groups": grouped.groups.tolist(),
                "counts": grouped.counts.tolist(),
                "means": grouped.means.tolist(),
            }
        else:
            raise ValueError("operation must be cosine, topk, mmr, kmeans or aggregate")
        emit({"backend": engine.name, "operation": operation, "result": result})
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def embed(source: Path, output: Path, limit: int | None = typer.Option(None, min=1)) -> None:
    """Convert text JSONL to .npy through configured /v1/embeddings HTTP API."""
    try:
        emit(prepare_embeddings(source, output, EmbeddingClient(APIConfig.from_env()), limit))
    except (OSError, ValueError, EmbeddingError) as exc:
        logging.getLogger("fastembedops.cli").error("embedding_failed")
        raise typer.BadParameter(str(exc)) from exc


@app.command("fetch-data")
def fetch_data(
    output: Path,
    dataset: str = "fancyzhx/ag_news",
    split: str = "train",
    text_column: str = "text",
    limit: int = typer.Option(100_000, min=1),
) -> None:
    """Stream public Hugging Face texts to JSONL (requires the data extra)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise typer.BadParameter("Install the data extra: uv sync --extra data") from exc
    if output.exists():
        raise typer.BadParameter("Output exists; choose another path")
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset_rows = load_dataset(dataset, split=split, streaming=True)
    count = 0
    with output.open("w", encoding="utf-8") as stream:
        for row in dataset_rows:
            text = row[text_column]
            if not isinstance(text, str) or not text.strip():
                continue
            stream.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            count += 1
            if count == limit:
                break
    emit({"dataset": dataset, "split": split, "rows": count, "path": str(output)})


if __name__ == "__main__":
    app()
