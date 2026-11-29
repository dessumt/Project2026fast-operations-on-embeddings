"""Streaming JSONL -> HTTP API -> memory-mapped .npy, with provenance metadata."""

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from fastembedops.http import EmbeddingClient, EmbeddingError

logger = logging.getLogger(__name__)


def read_texts(path: Path, limit: int | None = None) -> Iterator[str]:
    """Read {text: ...} JSONL records with useful line-number errors."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if limit is not None and number > limit:
                break
            try:
                item = json.loads(line)
                text = item["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("empty text")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid text record at line {number}") from exc
            yield text


def prepare_embeddings(
    source: Path, output: Path, client: EmbeddingClient, limit: int | None = None
) -> dict[str, object]:
    """Embed each row once and atomically publish a new .npy (no overwrite).

    Only one HTTP batch and the memory-mapped output are held at once. Metadata
    records the input SHA256, prefix, model, count and dimension; no API secrets.
    """
    metadata_path = output.with_suffix(".json")
    if output.suffix != ".npy":
        raise ValueError("Output must have .npy extension")
    if output.exists() or metadata_path.exists():
        raise FileExistsError("Output already exists; choose a new path")
    digest = hashlib.sha256()
    count = 0
    for text in read_texts(source, limit):
        digest.update((text + "\n").encode())
        count += 1
    if count == 0:
        raise ValueError("Input is empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(suffix=".npy", dir=output.parent)
    os.close(fd)
    temporary = Path(name)
    matrix: np.memmap | None = None
    rows = iter(read_texts(source, limit))
    try:
        offset = 0
        while offset < count:
            batch = [next(rows) for _ in range(min(client.config.batch_size, count - offset))]
            vectors = client.embed(batch)
            if matrix is None:
                matrix = np.lib.format.open_memmap(  # type: ignore[no-untyped-call]
                    temporary, mode="w+", dtype="float32", shape=(count, vectors.shape[1])
                )
            if vectors.shape[1] != matrix.shape[1]:
                raise EmbeddingError("Embedding dimensions changed between batches")
            matrix[offset : offset + len(batch)] = vectors
            offset += len(batch)
            logger.info("embeddings_written", extra={"rows": offset})
        assert matrix is not None
        dimensions = matrix.shape[1]
        matrix.flush()
        del matrix
        matrix = None
        metadata: dict[str, object] = {
            "rows": count,
            "dimensions": dimensions,
            "dtype": "float32",
            "model": client.config.model,
            "prefix": client.config.prefix,
            "text_sha256": digest.hexdigest(),
            "source": source.name,
            "kind": "http_model_embeddings",
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(output)
        return metadata
    finally:
        if matrix is not None:
            del matrix
        temporary.unlink(missing_ok=True)
