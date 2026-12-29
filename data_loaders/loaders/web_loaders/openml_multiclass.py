'''
Multi-class tabular benchmarks fetched from OpenML: https://www.openml.org
'''
from __future__ import annotations

import os
from typing import Any

import numpy as np

from data_loaders.loaders.abstract_loader import AbstractLoader, DataDict

# name -> OpenML data id, class names in the order of the sorted raw labels, and a one-line description.
OPENML_MULTICLASS: dict[str, dict[str, Any]] = {
    'Covertype': dict(data_id=1596, short='Cartographic variables of forest cells — seven cover types',
                      classes=['Spruce/Fir', 'Lodgepole Pine', 'Ponderosa Pine', 'Cottonwood/Willow', 'Aspen',
                               'Douglas-fir', 'Krummholz']),
    'Letter Recognition': dict(data_id=6, short='Sixteen shape statistics of printed capitals — 26 letters',
                               classes=[chr(ord('A') + i) for i in range(26)]),
}


class OpenMLMulticlassLoader(AbstractLoader):
    """Load a multi-class numeric dataset from OpenML by its name in :data:`OPENML_MULTICLASS`.

    Downloads once to ``data_loaders/loaders/datasets/OpenML/``. In the default
    binary mode the chosen classes are labelled 1 and the rest 0.

    Parameters
    ----------
    name : str
        Key of :data:`OPENML_MULTICLASS`, e.g. ``'Covertype'``.
    shuffle : bool, default=True
        Shuffle the dataset after loading.
    train_size : float, default=0.5
        Fraction of data used for training in train/test splits.
    minority_id : list[int] or None, default=None
        Classes labelled 1 in binary mode. Defaults to ``[0]``.
    binary : bool, default=True
        If False, keep every class.
    **kwargs
        Additional keyword arguments forwarded to :class:`AbstractLoader`.
    """

    def __init__(self,
                 name: str,
                 shuffle: bool = True,
                 train_size: float = 0.5,
                 minority_id: list[int] | None = None,
                 binary: bool = True,
                 **kwargs: Any) -> None:
        if name not in OPENML_MULTICLASS:
            raise ValueError(f'Unknown OpenML dataset {name!r}. Choose from: {list(OPENML_MULTICLASS)}')
        self.spec = OPENML_MULTICLASS[name]
        super().__init__(shuffle=shuffle,
                         train_size=train_size,
                         dataset_name=name,
                         short_description=self.spec['short'],
                         **kwargs)
        self.minority_id = minority_id if minority_id is not None else [0]
        self.binary = binary

    def load_data(self) -> DataDict:
        """Fetch (or read the cached copy of) the dataset.

        Returns
        -------
        DataDict
            Dict with keys ``'X'``, ``'y'``, ``'feature_names'``,
            ``'label_names'``, and ``'description'``.
        """
        from sklearn.datasets import fetch_openml

        this_dir = os.path.dirname(os.path.abspath(__file__))
        bunch = fetch_openml(data_id=self.spec['data_id'], as_frame=True, parser='auto',
                             data_home=os.path.join(this_dir, '..', 'datasets', 'OpenML'))
        raw = bunch.target.astype(str).to_numpy()
        y = np.searchsorted(np.unique(raw), raw).astype(np.int64)
        label_names = list(self.spec['classes'])
        if self.binary:
            y = np.isin(y, self.minority_id).astype(np.int64)
            label_names = ['Other classes', ', '.join(self.spec['classes'][i] for i in self.minority_id)]
        return {
            'X': bunch.data.astype(np.float64).to_numpy(),
            'y': y,
            'feature_names': bunch.data.columns.to_list(),
            'label_names': label_names,
            'description': bunch.DESCR,
        }
