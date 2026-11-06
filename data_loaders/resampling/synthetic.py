"""Minority-class oversamplers that record the parents of each synthetic point.

``imblearn``'s samplers do not expose parents, so the two standard methods are
reimplemented here; ``generate`` takes any synthetic count, not only "balance".
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class Synthetic:
    """Synthetic minority samples plus their provenance.

    Attributes
    ----------
    X : np.ndarray
        Synthetic feature rows, shape ``(n_synthetic, n_features)``.
    y : np.ndarray
        Labels, all equal to the minority class, shape ``(n_synthetic,)``.
    parents : np.ndarray
        Integer indices into the *source* arrays the sampler was given, shape
        ``(n_synthetic, 2)``.  Column 0 is the seed point, column 1 the
        neighbour it was interpolated towards; duplication samplers set both
        columns to the same index.
    """

    X: np.ndarray
    y: np.ndarray
    parents: np.ndarray

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> 'Synthetic':
        """Keep only the synthetic rows selected by a boolean mask."""
        return Synthetic(self.X[mask], self.y[mask], self.parents[mask])


class Oversampler(ABC):
    """Generates synthetic minority samples from a pool of real ones."""

    name: str

    @abstractmethod
    def generate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_samples: int,
        minority_class: int = 1,
        seed: int = 0,
    ) -> Synthetic:
        """Draw ``n_samples`` synthetic minority points from the pool ``(X, y)``.

        Parameters
        ----------
        X, y : np.ndarray
            The pool the minority distribution is estimated from.  Parent
            indices in the result index into these arrays.
        n_samples : int
            How many synthetic points to return.
        minority_class : int, default=1
            Label of the class to oversample.
        seed : int, default=0
            Seed for the random draws.
        """

    def __repr__(self) -> str:
        return self.name


class RandomDuplicate(Oversampler):
    """Replicate existing minority rows at random.

    The degenerate case: every synthetic point is an exact copy of a real one,
    so any copy landing on the other side of a fold boundary is a verbatim
    duplicate of a training row.
    """

    name = 'RandomDuplicate'

    def generate(self, X, y, n_samples, minority_class=1, seed=0) -> Synthetic:
        rng = np.random.default_rng(seed)
        pool = np.where(np.asarray(y) == minority_class)[0]
        if len(pool) == 0 or n_samples <= 0:
            return _empty(X, minority_class)
        picks = rng.choice(pool, size=n_samples, replace=True)
        return Synthetic(
            X=X[picks].copy(),
            y=np.full(n_samples, minority_class, dtype=int),
            parents=np.stack([picks, picks], axis=1),
        )


class SMOTE(Oversampler):
    """SMOTE: interpolate between a minority point and one of its k neighbours.

    Follows Chawla et al. (2002): pick a minority row at random, pick one of its
    ``k`` nearest minority neighbours, and place the new point uniformly on the
    segment between them.  ``k`` is clipped to the pool size, so it degrades
    gracefully when only a handful of minority rows are available — which is
    exactly the regime the fold-level protocols are being compared in.
    """

    name = 'SMOTE'

    def __init__(self, k_neighbours: int = 5) -> None:
        self.k_neighbours = k_neighbours

    def __repr__(self) -> str:
        return f'SMOTE(k={self.k_neighbours})'

    def generate(self, X, y, n_samples, minority_class=1, seed=0) -> Synthetic:
        rng = np.random.default_rng(seed)
        pool = np.where(np.asarray(y) == minority_class)[0]
        if n_samples <= 0 or len(pool) == 0:
            return _empty(X, minority_class)
        if len(pool) == 1:
            # nothing to interpolate with; fall back to duplication
            picks = np.repeat(pool, n_samples)
            return Synthetic(X[picks].copy(),
                             np.full(n_samples, minority_class, dtype=int),
                             np.stack([picks, picks], axis=1))

        X_pool = X[pool]
        k = min(self.k_neighbours, len(pool) - 1)
        # +1 because the query point is its own nearest neighbour
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X_pool)
        neighbours = nn.kneighbors(X_pool, return_distance=False)[:, 1:]

        seeds = rng.integers(0, len(pool), size=n_samples)
        mates = neighbours[seeds, rng.integers(0, k, size=n_samples)]
        gaps = rng.random((n_samples, 1))
        X_new = X_pool[seeds] + gaps * (X_pool[mates] - X_pool[seeds])
        return Synthetic(
            X=X_new,
            y=np.full(n_samples, minority_class, dtype=int),
            parents=np.stack([pool[seeds], pool[mates]], axis=1),
        )


def _empty(X: np.ndarray, minority_class: int) -> Synthetic:
    return Synthetic(
        X=np.empty((0, X.shape[1]), dtype=X.dtype),
        y=np.empty(0, dtype=int),
        parents=np.empty((0, 2), dtype=int),
    )


def balance_count(y: np.ndarray, minority_class: int = 1) -> int:
    """How many synthetic points are needed to bring ``minority_class`` level."""
    y = np.asarray(y)
    n_minority = int((y == minority_class).sum())
    n_majority = int((y != minority_class).sum())
    return max(n_majority - n_minority, 0)


OVERSAMPLERS: dict[str, Oversampler] = {
    'SMOTE': SMOTE(k_neighbours=5),
    'RandomDuplicate': RandomDuplicate(),
}
