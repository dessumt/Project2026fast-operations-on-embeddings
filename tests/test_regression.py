import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "regression", Path(__file__).parents[1] / "bench/check_regression.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample(median):
    return {"benchmarks": [{"name": "cosine", "params": {"n": 100}, "stats": {"median": median}}]}


def test_regression_gate_detects_slowdown():
    assert module.compare(sample(1), sample(1.4)) == []
    assert len(module.compare(sample(1), sample(1.6))) == 1
    with pytest.raises(ValueError):
        module.compare({"benchmarks": []}, sample(1))
