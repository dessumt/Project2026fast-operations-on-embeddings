import json
import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from fastembedops.cli import app
from fastembedops.logging import JsonFormatter

runner = CliRunner()


@pytest.mark.parametrize("backend", ["python", "numpy"])
def test_demo(backend):
    result = runner.invoke(app, ["demo", "--backend", backend])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["data_kind"] == "synthetic_not_model_embeddings"
    assert payload["group_counts"] == [30] * 4


@pytest.mark.parametrize("dtype", ["float32", "float16", "int8"])
def test_generate_and_run_all_operations(tmp_path, dtype):
    matrix = tmp_path / "vectors.npy"
    result = runner.invoke(
        app, ["generate", str(matrix), "--rows", "20", "--dimensions", "5", "--dtype", dtype]
    )
    assert result.exit_code == 0, result.output
    groups = tmp_path / "groups.npy"
    np.save(groups, np.arange(20) % 3)
    for op in ("cosine", "topk", "mmr", "kmeans", "aggregate"):
        args = ["run", str(matrix), "--operation", op, "--k", "3"]
        if op == "aggregate":
            args += ["--groups", str(groups)]
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["operation"] == op


def test_cli_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)
    assert runner.invoke(app, ["embed", "missing.jsonl", "x.npy"]).exit_code != 0
    assert (
        runner.invoke(app, ["generate", str(tmp_path / "x.npy"), "--dtype", "bad"]).exit_code != 0
    )
    path = tmp_path / "x.npy"
    np.save(path, np.ones((4, 3)))
    for args in (
        ["generate", str(path)],
        ["run", str(path), "--operation", "invalid"],
        ["run", str(path), "--query-row", "7"],
        ["run", str(path), "--operation", "aggregate"],
    ):
        assert runner.invoke(app, args).exit_code != 0


def test_fetch_data_is_mocked(tmp_path, monkeypatch):
    module = SimpleNamespace(
        load_dataset=lambda *a, **kw: [{"text": ""}, {"text": "hello"}, {"text": "world"}]
    )
    monkeypatch.setitem(sys.modules, "datasets", module)
    output = tmp_path / "texts.jsonl"
    result = runner.invoke(app, ["fetch-data", str(output), "--limit", "1"])
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text())["text"] == "hello"
    assert runner.invoke(app, ["fetch-data", str(output)]).exit_code != 0


def test_json_logs_do_not_include_extra_secrets():
    record = logging.LogRecord("fastembedops.test", logging.INFO, "", 0, "done", (), None)
    record.rows = 12
    record.api_key = "secret"
    payload = json.loads(JsonFormatter().format(record))
    assert payload["rows"] == 12
    assert payload["event"] == "done"
    assert "secret" not in json.dumps(payload)
