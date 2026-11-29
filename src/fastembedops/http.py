"""OpenAI-compatible HTTP embeddings; no local model loading or training."""

import logging
import os
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx
import numpy as np

from fastembedops.types import Array

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Safe error message without credentials, request texts or provider response bodies."""


@dataclass(frozen=True)
class APIConfig:
    """Endpoint and model come from environment; API key is excluded from repr."""

    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    batch_size: int = 64
    timeout: float = 60
    retries: int = 2
    prefix: str = ""

    def __post_init__(self) -> None:
        parts = urlsplit(self.base_url)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("EMBEDDING_BASE_URL must be an HTTP(S) URL including /v1")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("Endpoint credentials and query parameters are not allowed")
        if not self.model.strip():
            raise ValueError("EMBEDDING_MODEL is required")
        if self.batch_size < 1 or not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Batch size and timeout must be positive")
        if not 0 <= self.retries <= 5:
            raise ValueError("Retries must be between 0 and 5")

    @classmethod
    def from_env(cls) -> "APIConfig":
        """Load explicit provider configuration; never default to a paid service."""
        return cls(
            base_url=os.getenv("EMBEDDING_BASE_URL", ""),
            model=os.getenv("EMBEDDING_MODEL", ""),
            api_key=os.getenv("EMBEDDING_API_KEY", ""),
            batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "64")),
            timeout=float(os.getenv("EMBEDDING_TIMEOUT", "60")),
            retries=int(os.getenv("EMBEDDING_RETRIES", "2")),
            prefix=os.getenv("EMBEDDING_PREFIX", ""),
        )


class EmbeddingClient:
    """Batched requests, bounded retries and strict response shape validation."""

    def __init__(self, config: APIConfig) -> None:
        self.config = config

    def _request(self, client: httpx.Client, texts: list[str]) -> Array:
        for attempt in range(self.config.retries + 1):
            try:
                response = client.post(
                    self.config.base_url.rstrip("/") + "/embeddings",
                    json={"model": self.config.model, "input": texts, "encoding_format": "float"},
                )
            except httpx.TransportError as exc:
                if attempt == self.config.retries:
                    raise EmbeddingError("Embedding service unavailable or timed out") from exc
            else:
                if response.is_success:
                    return self._parse(response, len(texts))
                if response.status_code not in {408, 429, 500, 502, 503, 504}:
                    raise EmbeddingError(f"Embedding service returned HTTP {response.status_code}")
                if attempt == self.config.retries:
                    raise EmbeddingError(f"Embedding service returned HTTP {response.status_code}")
            logger.warning("embedding_retry", extra={"attempt": attempt + 1})
            time.sleep(min(0.25 * 2**attempt, 4))
        raise AssertionError("unreachable")

    @staticmethod
    def _parse(response: httpx.Response, expected: int) -> Array:
        try:
            data = response.json()["data"]
            if not isinstance(data, list) or len(data) != expected:
                raise ValueError("Wrong row count")
            if any(type(item["index"]) is not int for item in data):
                raise ValueError("Invalid response index")
            ordered = sorted(data, key=lambda item: item["index"])
            if [item["index"] for item in ordered] != list(range(expected)):
                raise ValueError("Repeated or missing response indices")
            vectors = [item["embedding"] for item in ordered]
            if any(
                not isinstance(row, list)
                or not row
                or any(type(value) not in {int, float} for value in row)
                for row in vectors
            ):
                raise ValueError("Embeddings must be nonempty numeric lists")
            matrix = np.asarray(vectors, dtype=np.float32)
            if matrix.ndim != 2 or not np.isfinite(matrix).all():
                raise ValueError("Invalid embedding shape or values")
            return matrix
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise EmbeddingError("Malformed embeddings response") from exc

    def embed(self, texts: list[str]) -> Array:
        """Return float32 embeddings in input order, including duplicate texts."""
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain non-empty strings")
        headers = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
        chunks: list[Array] = []
        with httpx.Client(
            headers=headers, timeout=self.config.timeout, follow_redirects=False
        ) as client:
            for start in range(0, len(texts), self.config.batch_size):
                batch = [
                    self.config.prefix + text
                    for text in texts[start : start + self.config.batch_size]
                ]
                chunks.append(self._request(client, batch))
                if chunks[-1].shape[1] != chunks[0].shape[1]:
                    raise EmbeddingError("Embedding dimensions changed between batches")
        return np.concatenate(chunks)
