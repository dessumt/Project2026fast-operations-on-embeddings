import json
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import respx

from fastembedops.data import prepare_embeddings, read_texts
from fastembedops.http import APIConfig, EmbeddingClient, EmbeddingError

URL = "http://test.invalid/v1/embeddings"


@respx.mock
def test_batch_order_payload_and_auth(api_response):
    config = APIConfig(
        "http://test.invalid/v1/", "test-model", "secret", batch_size=2, prefix="passage: "
    )
    route = respx.post(URL).mock(
        side_effect=[
            httpx.Response(200, json=api_response),
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 0.5]}]}),
        ]
    )
    result = EmbeddingClient(config).embed(["one", "two", "three"])
    np.testing.assert_array_equal(result, [[1, 0], [0, 1], [0.5, 0.5]])
    assert route.call_count == 2
    request = route.calls[0].request
    assert request.headers["Authorization"] == "Bearer secret"
    assert json.loads(request.content) == {
        "model": "test-model",
        "input": ["passage: one", "passage: two"],
        "encoding_format": "float",
    }
    assert "secret" not in repr(config)


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
@respx.mock
def test_retries_then_success(status, monkeypatch, api_response):
    sleep = Mock()
    monkeypatch.setattr("fastembedops.http.time.sleep", sleep)
    route = respx.post(URL).mock(
        side_effect=[httpx.Response(status), httpx.Response(200, json=api_response)]
    )
    EmbeddingClient(APIConfig("http://test.invalid/v1", "m")).embed(["a", "b"])
    assert route.call_count == 2
    sleep.assert_called_once_with(0.25)


@pytest.mark.parametrize("status,tries", [(401, 1), (400, 1), (503, 3)])
@respx.mock
def test_http_failure_is_safe(status, tries, monkeypatch):
    monkeypatch.setattr("fastembedops.http.time.sleep", lambda _: None)
    route = respx.post(URL).respond(status, text="secret provider body")
    with pytest.raises(EmbeddingError, match=f"HTTP {status}") as exc:
        EmbeddingClient(APIConfig("http://test.invalid/v1", "m")).embed(["private text"])
    assert "secret" not in str(exc.value)
    assert route.call_count == tries


@respx.mock
def test_transport_retry_exhausted(monkeypatch):
    monkeypatch.setattr("fastembedops.http.time.sleep", lambda _: None)
    route = respx.post(URL).mock(side_effect=httpx.ConnectError("sensitive endpoint"))
    with pytest.raises(EmbeddingError, match="unavailable"):
        EmbeddingClient(APIConfig("http://test.invalid/v1", "m", retries=1)).embed(["x"])
    assert route.call_count == 2


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"data": []},
        {"data": [{"index": 0, "embedding": []}]},
        {"data": [{"index": True, "embedding": [1]}]},
        {"data": [{"index": 1, "embedding": [1]}]},
        {"data": [{"index": 0, "embedding": ["1"]}]},
        {"data": [{"index": 0, "embedding": [True]}]},
        {"data": [{"index": 0, "embedding": [[1]]}]},
    ],
)
@respx.mock
def test_malformed_response(data):
    respx.post(URL).respond(200, json=data)
    with pytest.raises(EmbeddingError, match="Malformed"):
        EmbeddingClient(APIConfig("http://test.invalid/v1", "m")).embed(["a"])


@respx.mock
def test_dimensions_change_and_nonfinite():
    route = respx.post(URL).mock(
        side_effect=[
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2]}]}),
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [1]}]}),
        ]
    )
    with pytest.raises(EmbeddingError, match="dimensions"):
        EmbeddingClient(APIConfig("http://test.invalid/v1", "m", batch_size=1)).embed(["a", "b"])
    route.mock(
        return_value=httpx.Response(200, content=b'{"data":[{"index":0,"embedding":[1e999]}]}')
    )
    with pytest.raises(EmbeddingError, match="Malformed"):
        EmbeddingClient(APIConfig("http://test.invalid/v1", "m")).embed(["a"])


@pytest.mark.parametrize("texts", [[], [""], ["  "], [123]])
def test_empty_inputs(texts):
    with pytest.raises(ValueError):
        EmbeddingClient(APIConfig("http://test.invalid/v1", "m")).embed(texts)


def test_env_config(monkeypatch):
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.setenv("EMBEDDING_MODEL", "env-model")
    monkeypatch.setenv("EMBEDDING_PREFIX", "query: ")
    assert APIConfig.from_env().model == "env-model"
    assert APIConfig.from_env().prefix == "query: "


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_url": ""},
        {"base_url": "ftp://host"},
        {"base_url": "http://user:pass@host/v1"},
        {"model": ""},
        {"batch_size": 0},
        {"timeout": -1},
        {"retries": 6},
    ],
)
def test_bad_config(kwargs):
    values = {"base_url": "http://test.invalid/v1", "model": "m"} | kwargs
    with pytest.raises(ValueError):
        APIConfig(**values)


@respx.mock
def test_prepare_npy_and_metadata(tmp_path):
    source = tmp_path / "texts.jsonl"
    source.write_text('{"text":"one"}\n{"text":"two"}\n{"text":"three"}\n', encoding="utf-8")
    output = tmp_path / "vectors.npy"
    respx.post(URL).respond(200, json={"data": [{"index": 0, "embedding": [1, 2]}]})
    client = EmbeddingClient(APIConfig("http://test.invalid/v1", "m", batch_size=1))
    metadata = prepare_embeddings(source, output, client, limit=2)
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), [[1, 2], [1, 2]])
    assert metadata["rows"] == 2
    assert json.loads(output.with_suffix(".json").read_text())["kind"] == "http_model_embeddings"
    with pytest.raises(FileExistsError):
        prepare_embeddings(source, output, client)


@respx.mock
def test_failed_preparation_does_not_publish_partial(tmp_path):
    source = tmp_path / "texts.jsonl"
    source.write_text('{"text":"one"}\n{"text":"two"}\n', encoding="utf-8")
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2]}]}),
            httpx.Response(401),
        ]
    )
    with pytest.raises(EmbeddingError):
        prepare_embeddings(
            source,
            tmp_path / "out.npy",
            EmbeddingClient(APIConfig("http://test.invalid/v1", "m", batch_size=1)),
        )
    assert not list(tmp_path.glob("*.npy"))


@pytest.mark.parametrize("content", ["bad", "{}", '{"text":""}', "[]"])
def test_bad_jsonl(tmp_path, content):
    source = tmp_path / "bad.jsonl"
    source.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        list(read_texts(source))


def test_empty_and_bad_output(tmp_path):
    source = tmp_path / "empty.jsonl"
    source.write_text("", encoding="utf-8")
    client = EmbeddingClient(APIConfig("http://test.invalid/v1", "m"))
    with pytest.raises(ValueError, match="empty"):
        prepare_embeddings(source, tmp_path / "out.npy", client)
    with pytest.raises(ValueError, match="extension"):
        prepare_embeddings(source, tmp_path / "out.txt", client)
    with pytest.raises(ValueError, match="positive"):
        list(read_texts(source, 0))
