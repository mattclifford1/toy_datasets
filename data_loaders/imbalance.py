"""A suite of real imbalanced binary datasets, each carved into a small dev set and a real test set.

The dev set caps the majority at ``n_majority`` and thins the minority to
``n_majority / imbalance``; the test set is thinned to the same class ratio so
prevalence-sensitive metrics (F1, average precision) stay comparable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from data_loaders.main import get_dataset

#: Binary datasets whose *own* half of the split can realise the default
#: development set (200 majority, 20 minority) and still leave a real test set
#: behind.  Selection was mechanical, not by result: every binary dataset in the
#: loader library was surveyed (``cross-val/scripts/survey_datasets.py``) and kept if it
#: had two classes, class 1 as the minority, and enough of both classes left.
SUITE = [
    'Diabetes Pima Indian',
    'German Credit',
    'Breast Cancer Wisconsin',
    'Mammographic Mass',
    'Abalone Gender',
    'Framingham CHD',
    'Thyroid Sick',
    'Stroke Prediction',
    'Banknote Authentication',
    'Thoracic Surgery',
    'Cervical Cancer',
    'Costcla Credit Scoring Kaggle 2011',
    'Costcla Direct Marketing',
]

#: The subset of :data:`SUITE` that can realise the *whole* imbalance sweep, not
#: just the default point: 2:1 needs 100 minority instances in the development
#: set, which most of the suite does not have.  Sweeping over a dataset that
#: cannot supply them silently runs it at a milder imbalance than the axis
#: claims, which is exactly the confound the sweep is trying to measure.
SWEEP_SUITE = [
    'Diabetes Pima Indian',
    'German Credit',
    'Mammographic Mass',
    'Abalone Gender',
    'Framingham CHD',
    'Stroke Prediction',
    'Banknote Authentication',
    'Costcla Credit Scoring Kaggle 2011',
    'Costcla Direct Marketing',
]

#: shorter names for figures
SHORT_NAMES = {
    'Diabetes Pima Indian': 'Diabetes',
    'German Credit': 'German Credit',
    'Breast Cancer Wisconsin': 'Breast Cancer W.',
    'Mammographic Mass': 'Mammographic',
    'Abalone Gender': 'Abalone',
    'Framingham CHD': 'Framingham',
    'Thyroid Sick': 'Thyroid',
    'Stroke Prediction': 'Stroke',
    'Banknote Authentication': 'Banknote',
    'Thoracic Surgery': 'Thoracic',
    'Cervical Cancer': 'Cervical Cancer',
    'Costcla Credit Scoring Kaggle 2011': 'Credit Scoring',
    'Costcla Direct Marketing': 'Direct Marketing',
    'Blood Transfusion': 'Blood Transfusion',
    'Costcla Credit Scoring PAKDD 2009': 'PAKDD Credit',
    'Default of Credit Card Clients': 'Credit Default',
    'EEG Eye State': 'EEG Eye State',
    'Hill-Valley': 'Hill-Valley',
    'KC1 Software Defects': 'KC1 Defects',
    'MAGIC Gamma Telescope': 'MAGIC Gamma',
    'Ozone Level 8hr': 'Ozone',
    'Phoneme': 'Phoneme',
    'QSAR Biodegradation': 'QSAR Biodeg.',
    'Spambase': 'Spambase',
    'Steel Plates Fault': 'Steel Plates',
}

#: Where each dataset actually comes from, and what the positive (minority)
#: class means there.  The experiments are run through a loader library, but the
#: data is not the library's — these are the primary sources, and they are what
#: the write-up cites.
DATASET_SOURCES = {
    'Diabetes Pima Indian': dict(
        source='NIDDK, via UCI / Kaggle',
        url='https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database',
        positive='diabetes diagnosis'),
    'German Credit': dict(
        source='UCI Statlog (German Credit Data)',
        url='https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data',
        positive='bad credit risk'),
    'Breast Cancer Wisconsin': dict(
        source='UCI Breast Cancer Wisconsin (Diagnostic)',
        url='https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic',
        positive='malignant'),
    'Mammographic Mass': dict(
        source='UCI Mammographic Mass',
        url='https://archive.ics.uci.edu/dataset/161/mammographic+mass',
        positive='malignant'),
    'Abalone Gender': dict(
        source='UCI Abalone',
        url='https://archive.ics.uci.edu/dataset/1/abalone',
        # the loader codes Male as 0 and Female as 1, infants removed
        positive='female'),
    'Framingham CHD': dict(
        source='Framingham Heart Study, via Kaggle',
        url='https://www.kaggle.com/datasets/dileep070/heart-disease-prediction-using-logistic-regression',
        positive='CHD within ten years'),
    'Thyroid Sick': dict(
        source='UCI Thyroid Disease (sick)',
        url='https://archive.ics.uci.edu/dataset/102/thyroid+disease',
        positive='sick'),
    'Stroke Prediction': dict(
        source='Stroke Prediction Dataset, Kaggle (fedesoriano)',
        url='https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset',
        positive='stroke'),
    'Banknote Authentication': dict(
        source='UCI Banknote Authentication',
        url='https://archive.ics.uci.edu/dataset/267/banknote+authentication',
        positive='forged note'),
    'Thoracic Surgery': dict(
        source='UCI Thoracic Surgery Data',
        url='https://archive.ics.uci.edu/dataset/277/thoracic+surgery+data',
        positive='death within one year'),
    'Cervical Cancer': dict(
        source='UCI Cervical Cancer (Risk Factors)',
        url='https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors',
        positive='positive biopsy'),
    'Costcla Credit Scoring Kaggle 2011': dict(
        source='Kaggle Give Me Some Credit (2011), via costcla; 5% random sample',
        url='https://www.kaggle.com/c/GiveMeSomeCredit',
        positive='serious delinquency'),
    'Costcla Direct Marketing': dict(
        source='Bank direct-marketing campaign data, via costcla; 5% random sample',
        url='https://albahnsen.github.io/CostSensitiveClassification/',
        positive='responded to campaign'),
    'Blood Transfusion': dict(
        source='OpenML dataset 1464',
        url='https://www.openml.org/d/1464',
        positive='donated blood'),
    'Costcla Credit Scoring PAKDD 2009': dict(
        source='PAKDD 2009 data-mining competition credit data, via costcla',
        url='https://albahnsen.github.io/CostSensitiveClassification/',
        positive='bad credit'),
    'Default of Credit Card Clients': dict(
        source='OpenML dataset 42477',
        url='https://www.openml.org/d/42477',
        positive='default next month'),
    'EEG Eye State': dict(
        source='OpenML dataset 1471',
        url='https://www.openml.org/d/1471',
        positive='eyes closed'),
    'Hill-Valley': dict(
        source='OpenML dataset 1479',
        url='https://www.openml.org/d/1479',
        positive='hill'),
    'KC1 Software Defects': dict(
        source='OpenML dataset 1067',
        url='https://www.openml.org/d/1067',
        positive='defective module'),
    'MAGIC Gamma Telescope': dict(
        source='OpenML dataset 1120',
        url='https://www.openml.org/d/1120',
        positive='hadron background'),
    'Ozone Level 8hr': dict(
        source='OpenML dataset 1487',
        url='https://www.openml.org/d/1487',
        positive='ozone alert day'),
    'Phoneme': dict(
        source='OpenML dataset 1489',
        url='https://www.openml.org/d/1489',
        positive='oral vowel'),
    'QSAR Biodegradation': dict(
        source='OpenML dataset 1494',
        url='https://www.openml.org/d/1494',
        positive='ready biodegradable'),
    'Spambase': dict(
        source='OpenML dataset 44',
        url='https://www.openml.org/d/44',
        positive='spam'),
    'Steel Plates Fault': dict(
        source='OpenML dataset 1504',
        url='https://www.openml.org/d/1504',
        positive='other fault type'),
}


@dataclass
class Problem:
    """A development set and the held-out truth it is trying to generalise to."""

    name: str
    X: np.ndarray
    y: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    seed: int
    X_val: np.ndarray | None = None
    y_val: np.ndarray | None = None

    @property
    def n_minority(self) -> int:
        return int((self.y == 1).sum())

    @property
    def n_majority(self) -> int:
        return int((self.y == 0).sum())

    @property
    def imbalance(self) -> float:
        return self.n_majority / max(self.n_minority, 1)

    def __repr__(self) -> str:
        return (f'Problem({self.name}, dev={self.n_majority}:{self.n_minority}, '
                f'test={len(self.y_test)}, seed={self.seed})')


def load_problem(name: str, n_majority: int = 200, imbalance: int = 10,
                 seed: int = 0, match_test_prior: bool = True,
                 validation: float = 0.0) -> Problem:
    """Carve a small imbalanced development set and a large real test set.

    Parameters
    ----------
    name : str
        Dataset name from :data:`SUITE` (any ``data_loaders`` binary dataset).
    n_majority : int, default=200
        Majority-class size of the development set.
    imbalance : int, default=10
        Majority-to-minority ratio of the development set, so the minority gets
        ``n_majority // imbalance`` instances.
    seed : int, default=0
        Controls the shuffle and which instances land in the development set.
        Re-running with a different seed gives an independent draw of ``D``.
    match_test_prior : bool, default=True
        Thin the test set to the development set's class ratio, so both halves
        share a class prior and prevalence-sensitive metrics mean what they say.
    validation : float, default=0.0
        Fraction of the test set moved, stratified, into ``X_val``/``y_val``
        (e.g. for picking a threshold).
    """
    loader = get_dataset(name, set_seed=seed, scale=True)
    train, test = loader.get_train_test_split(
        train_size=0.5, majority_max=n_majority, minority_reduce_scaler=imbalance)
    X, y = train['X'], train['y'].astype(int)
    X_test, y_test = test['X'], test['y'].astype(int)
    if match_test_prior:
        X_test, y_test = _thin_to_ratio(
            X_test, y_test, ratio=(y == 0).sum() / max((y == 1).sum(), 1),
            seed=seed)
    if validation:
        val = _stratified_mask(y_test, validation, seed)
        return Problem(name, X, y, X_test[~val], y_test[~val], seed, X_test[val], y_test[val])
    return Problem(name, X, y, X_test, y_test, seed)


def _stratified_mask(y: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Boolean mask selecting ``fraction`` of each class at random."""
    rng = np.random.default_rng(seed + 7919)
    mask = np.zeros(len(y), dtype=bool)
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        mask[rng.choice(idx, size=int(round(fraction * len(idx))), replace=False)] = True
    return mask


def _thin_to_ratio(X: np.ndarray, y: np.ndarray, ratio: float,
                   seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Drop rows until the majority:minority ratio matches, keeping as many as possible.

    Whichever class is in surplus is the one that gets cut, so the test set stays
    as large as the requested ratio allows.
    """
    rng = np.random.default_rng(seed)
    majority = np.where(y == 0)[0]
    minority = np.where(y == 1)[0]
    if len(minority) == 0 or len(majority) == 0:
        return X, y
    if len(majority) / len(minority) >= ratio:
        majority = rng.choice(majority, size=max(int(round(len(minority) * ratio)), 1),
                              replace=False)
    else:
        minority = rng.choice(minority, size=max(int(round(len(majority) / ratio)), 1),
                              replace=False)
    keep = np.sort(np.concatenate([majority, minority]))
    return X[keep], y[keep]
