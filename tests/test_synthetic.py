"""Tests for the parent-tracking oversamplers and the imbalanced dataset suite."""
import numpy as np
import pytest

from data_loaders import SMOTE, RandomDuplicate, balance_count
from data_loaders.imbalance import load_problem


def test_smote_points_lie_on_parent_segments(imbalanced_data):
    X, y = imbalanced_data['X'], imbalanced_data['y']
    syn = SMOTE(k_neighbours=5).generate(X, y, n_samples=50, seed=0)
    a, b = X[syn.parents[:, 0]], X[syn.parents[:, 1]]
    t = ((syn.X - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1)
    assert np.all((t >= 0) & (t <= 1))
    np.testing.assert_allclose(a + t[:, None] * (b - a), syn.X, atol=1e-10)
    assert np.all(y[syn.parents] == 1)


def test_duplicates_are_copies(imbalanced_data):
    X, y = imbalanced_data['X'], imbalanced_data['y']
    syn = RandomDuplicate().generate(X, y, n_samples=30, seed=0)
    np.testing.assert_array_equal(syn.X, X[syn.parents[:, 0]])


@pytest.mark.parametrize('n', [0, 1, 17, 60])
def test_any_synthetic_count(imbalanced_data, n):
    X, y = imbalanced_data['X'], imbalanced_data['y']
    syn = SMOTE().generate(X, y, n_samples=n, seed=3)
    assert len(syn) == n and syn.X.shape == (n, X.shape[1])


def test_balance_count(imbalanced_data):
    assert balance_count(imbalanced_data['y']) == 60


def test_seeded_draws_differ_across_seeds(imbalanced_data):
    X, y = imbalanced_data['X'], imbalanced_data['y']
    a = SMOTE().generate(X, y, 20, seed=0).X
    b = SMOTE().generate(X, y, 20, seed=0).X
    c = SMOTE().generate(X, y, 20, seed=1).X
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_load_problem_ratios():
    p = load_problem('Banknote Authentication', n_majority=100, imbalance=10, seed=0)
    assert (p.n_majority, p.n_minority) == (100, 10)
    test_ratio = (p.y_test == 0).sum() / (p.y_test == 1).sum()
    assert test_ratio == pytest.approx(10, rel=0.05)


def test_load_problem_validation_split():
    full = load_problem('Banknote Authentication', n_majority=100, imbalance=10, seed=0)
    p = load_problem('Banknote Authentication', n_majority=100, imbalance=10, seed=0,
                     validation=1 / 3)
    assert len(p.y_val) + len(p.y_test) == len(full.y_test)
    assert p.y_val.sum() == round(full.y_test.sum() / 3)
    assert full.X_val is None
    np.testing.assert_array_equal(p.X, full.X)
