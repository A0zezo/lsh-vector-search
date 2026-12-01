import numpy as np, pytest
from lsh import LSHIndex, brute_force, normalize


def data(n=500, d=16, seed=0):
    return np.random.default_rng(seed).standard_normal((n, d))


def test_normalize_unit_and_zero():
    out = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8]) and np.allclose(out[1], 0)


def test_exact_item_is_found():
    X = data(); idx = LSHIndex(16, 8, 8, seed=2); idx.add(X)
    ids, n = idx.search(X[7], 1)
    assert ids == [7] and n >= 1


def test_candidates_are_subset():
    X = data(2000); idx = LSHIndex(16, 4, 12, seed=3); idx.add(X)
    assert len(idx.candidates(X[0])) < len(X)


def test_more_tables_more_candidates():
    X = data(2000); q = X[0] + 0.1
    a = LSHIndex(16, 2, 10, seed=4); a.add(X)
    b = LSHIndex(16, 16, 10, seed=4); b.add(X)
    assert len(b.candidates(q)) >= len(a.candidates(q))


def test_incremental_add_matches_single_add():
    X = data(300)
    a = LSHIndex(16, 4, 8, seed=5); a.add(X)
    b = LSHIndex(16, 4, 8, seed=5); b.add(X[:100]); b.add(X[100:])
    assert a.candidates(X[3]) == b.candidates(X[3])


def test_brute_force_orders_by_cosine():
    X = np.array([[1.0, 0], [0.9, 0.1], [0, 1.0]])
    assert brute_force(X, np.array([1.0, 0]), 3).tolist() == [0, 1, 2]


def test_invalid_params():
    with pytest.raises(ValueError):
        LSHIndex(4, 0, 8)
    with pytest.raises(ValueError):
        LSHIndex(4, 2, 0)


def test_empty_candidates():
    idx = LSHIndex(4, 2, 4); assert idx.search(np.ones(4)) == ([], 0)
