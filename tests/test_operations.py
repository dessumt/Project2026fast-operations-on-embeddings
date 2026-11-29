import importlib

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from fastembedops import get_backend


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int8])
@pytest.mark.parametrize("order", ["C", "F"])
def test_all_backends_match_reference(engine, vectors, dtype, order):
    x = np.array(vectors * 12, dtype=dtype, order=order)
    before = x.copy()
    query = x[3].copy()
    reference = get_backend("python")
    np.testing.assert_allclose(engine.cosine(x, query), reference.cosine(x, query), atol=2e-6)
    expected_ids, expected_scores = reference.topk(x, query, 7)
    actual_ids, actual_scores = engine.topk(x, query, 7)
    np.testing.assert_array_equal(actual_ids, expected_ids)
    np.testing.assert_allclose(actual_scores, expected_scores, atol=2e-6)
    ids = np.arange(len(x)) % 4 - 2
    actual, expected = engine.aggregate(x, ids), reference.aggregate(x, ids)
    np.testing.assert_array_equal(actual.groups, expected.groups)
    np.testing.assert_array_equal(actual.counts, expected.counts)
    np.testing.assert_allclose(actual.means, expected.means, atol=1e-7)
    for weight in (0.0, 0.3, 1.0):
        np.testing.assert_array_equal(
            engine.mmr(x, query, 5, weight), reference.mmr(x, query, 5, weight)
        )
    np.testing.assert_array_equal(x, before)


def test_kmeans_known_clusters_and_final_inertia(engine):
    x = np.array([[-5, -5], [-4, -4], [5, 5], [6, 6]], dtype=np.float32)
    result = engine.kmeans(x, 2, initial=x[[0, 2]])
    np.testing.assert_array_equal(result.labels, [0, 0, 1, 1])
    np.testing.assert_allclose(result.centers, [[-4.5, -4.5], [5.5, 5.5]])
    assert result.inertia == pytest.approx(2.0)
    assert result.iterations == 2


def test_kmeans_random_start_and_iteration_limit(engine, vectors):
    actual = engine.kmeans(vectors, 3, max_iter=1, seed=7)
    expected = get_backend("python").kmeans(vectors, 3, max_iter=1, seed=7)
    np.testing.assert_allclose(actual.centers, expected.centers)
    np.testing.assert_array_equal(actual.labels, expected.labels)
    distances = ((vectors.astype(float) - actual.centers[actual.labels]) ** 2).sum()
    assert actual.inertia == pytest.approx(distances)


def test_empty_cluster_keeps_center(engine):
    x = np.array([[1.0, 1.0], [1.0, 1.0], [3.0, 3.0]])
    result = engine.kmeans(x, 3, initial=x)
    assert np.isfinite(result.centers).all()
    np.testing.assert_allclose(result.centers[1], x[1])


def test_zero_vectors_ties_and_anticorrelation(engine):
    x = np.array([[1.0, 0], [1.0, 0], [0, 0], [-1, 0]])
    np.testing.assert_allclose(engine.cosine(x, x[0]), [1, 1, 0, -1])
    np.testing.assert_array_equal(engine.topk(x, x[0], 1)[0], [0])
    np.testing.assert_array_equal(engine.topk(x, [0.0, 0], 4)[0], [0, 1, 2, 3])
    np.testing.assert_array_equal(engine.mmr(x, x[0], 3, weight=1), [0, 1, 2])
    np.testing.assert_array_equal(engine.mmr(x, x[0], 2, weight=0), [0, 3])
    np.testing.assert_array_equal(engine.mmr(x, x[0], 2, candidate_count=2), [0, 1])


def test_strided_and_readonly_input(engine, vectors):
    x = vectors[::2, ::2]
    x.flags.writeable = False
    np.testing.assert_allclose(
        engine.cosine(x, x[0]), get_backend("python").cosine(x, x[0]), atol=1e-6
    )


def test_subnormal_float32(engine):
    x = np.full((3, 5), np.nextafter(np.float32(0), np.float32(1)), dtype=np.float32)
    np.testing.assert_allclose(engine.cosine(x, x[0]), [1, 1, 1], atol=1e-6)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[]],
        [1, 2],
        [[np.nan]],
        [[np.inf]],
        [["a"]],
        [[True]],
        [[1e30]],
        np.ones((2, 2), dtype=np.uint8),
    ],
)
def test_invalid_matrices(engine, bad):
    with pytest.raises(ValueError):
        engine.cosine(bad, [1])


@pytest.mark.parametrize("k", [0, -1, 30, 1.5, True])
def test_invalid_k(engine, vectors, k):
    with pytest.raises(ValueError):
        engine.topk(vectors, vectors[0], k)


@pytest.mark.parametrize("query", [[1], [[1] * 8], [np.nan] * 8])
def test_invalid_query(engine, vectors, query):
    with pytest.raises(ValueError):
        engine.cosine(vectors, query)


@pytest.mark.parametrize(
    "kwargs",
    [{"clusters": 0}, {"max_iter": 0}, {"tol": -1}, {"tol": np.nan}, {"initial": [[1.0, 2.0]]}],
)
def test_invalid_kmeans(engine, vectors, kwargs):
    with pytest.raises(ValueError):
        engine.kmeans(vectors, **kwargs)


@pytest.mark.parametrize("kwargs", [{"weight": -1}, {"weight": np.nan}, {"candidate_count": 1}])
def test_invalid_mmr(engine, vectors, kwargs):
    with pytest.raises(ValueError):
        engine.mmr(vectors, vectors[0], 2, **kwargs)


def test_invalid_groups(engine, vectors):
    for groups in ([1], np.zeros(len(vectors), dtype=float)):
        with pytest.raises(ValueError):
            engine.aggregate(vectors, groups)


def test_backend_selection_and_fallback(monkeypatch, caplog):
    monkeypatch.setenv("EMBEDOPS_BACKEND", "python")
    assert get_backend().name == "python"
    with pytest.raises(ValueError):
        get_backend("unknown")
    with pytest.raises(ValueError):
        get_backend(block_size=0)
    original = importlib.import_module

    def fake_import(name):
        if name == "fastembedops._numba":
            raise ImportError("not installed")
        return original(name)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    assert get_backend("numba").name == "numpy"
    assert "numba_unavailable" in caplog.text
    with pytest.raises(ImportError):
        get_backend("numba", fallback=False)


@settings(max_examples=40, deadline=None)
@given(
    arrays(
        np.float32,
        (8, 5),
        elements=st.floats(-10, 10, width=32, allow_nan=False, allow_infinity=False),
    )
)
def test_hypothesis_cosine_and_groups(x):
    reference = get_backend("python")
    actual = get_backend("numpy", block_size=3)
    np.testing.assert_allclose(actual.cosine(x, x[0]), reference.cosine(x, x[0]), atol=3e-6)
    groups = np.arange(len(x)) % 3
    np.testing.assert_allclose(
        actual.aggregate(x, groups).means, reference.aggregate(x, groups).means, atol=1e-6
    )


@settings(max_examples=35, deadline=None)
@given(st.lists(st.integers(-5, 5), min_size=1, max_size=40), st.data())
def test_hypothesis_topk_tie_boundary(values, data):
    from fastembedops import _numpy, _python

    scores = np.asarray(values, dtype=float)
    k = data.draw(st.integers(1, len(values)))
    np.testing.assert_array_equal(_numpy.topk(scores, k), _python.topk(scores, k))
