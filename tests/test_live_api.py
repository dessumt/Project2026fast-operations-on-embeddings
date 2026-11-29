import os

import numpy as np
import pytest

from fastembedops import get_backend
from fastembedops.http import APIConfig, EmbeddingClient


@pytest.mark.slow
def test_real_model_embeddings():
    if not os.getenv("EMBEDDING_BASE_URL") or not os.getenv("EMBEDDING_MODEL"):
        pytest.skip("Configure an OpenAI-compatible embeddings service first")
    texts = [
        "query: A cat sits on a warm sofa",
        "query: A cat sits on a warm sofa",
        "query: Технологии поиска по векторам",
    ]
    x = EmbeddingClient(APIConfig.from_env()).embed(texts)
    assert x.shape[0] == 3 and x.shape[1] > 1
    assert np.isfinite(x).all()
    assert get_backend().cosine(x, x[0])[1] == pytest.approx(1, abs=1e-5)
