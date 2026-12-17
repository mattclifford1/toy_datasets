"""Loader for HyperKvasir, gastrointestinal endoscopy images (3.9 GB, not shipped)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_loaders.loaders.external_loaders.image_folder import ImageFolderLoader


class HyperKvasirLoader(ImageFolderLoader):
    """Load the labelled images of HyperKvasir: 10 662 images in 23 classes, 6 to 1 148 images each.

    The release names no patient, so images of one patient may fall on both sides of a split.

    Source: https://osf.io/mh9sj/

    Parameters
    ----------
    positive : str or list[str], default='esophagitis-b-d'
        Finding(s) of class 1; every other image is class 0.
    **kwargs
        Additional keyword arguments forwarded to :class:`ImageFolderLoader`.
    """

    display_name = 'HyperKvasir'
    short_description = 'Gastrointestinal endoscopy images — RGB, 23 classes made one-vs-rest'
    env_var = 'HYPER_KVASIR_DATA_DIR'
    folders = ('HyperKvasir', 'hyper-kvasir')
    n_channels = 3
    download_help = (
        "Download hyper-kvasir-labeled-images.zip (no registration needed) from either:\n"
        "  - https://huggingface.co/datasets/SimulaMet-HOST/HyperKvasir\n"
        "  - https://datasets.simula.no/hyper-kvasir/\n"
        "and extract it so that HyperKvasir/labeled-images/image-labels.csv exists."
    )

    def __init__(self, positive: str | list[str] = 'esophagitis-b-d', **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.positive = [positive] if isinstance(positive, str) else list(positive)

    def read_table(self, root: Path) -> pd.DataFrame:
        raw = pd.read_csv(root / 'labeled-images' / 'image-labels.csv')
        return pd.DataFrame({'file': raw['Video file'] + '.jpg', 'finding': raw['Finding'], 'organ': raw['Organ']})

    def locate(self, root: Path, files: pd.Series) -> list[Path | None]:
        on_disk = {path.name: path for path in (root / 'labeled-images').rglob('*.jpg')}
        return [on_disk.get(name) for name in files]

    def select(self, table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        unknown = sorted(set(self.positive) - set(table['finding']))
        if unknown:
            raise ValueError(f"{self.name}: unknown finding(s) {unknown}; choose from {sorted(set(table['finding']))}")
        return table, table['finding'].isin(self.positive).to_numpy().astype(np.int64)

    def class_names(self) -> list[str]:
        return ['Rest', ' or '.join(self.positive)]
