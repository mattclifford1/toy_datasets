"""Loader for the ISIC 2020 (SIIM-ISIC) melanoma dataset (25 GB of JPEGs, not shipped)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_loaders.loaders.external_loaders.image_folder import ImageFolderLoader


class ISIC2020Loader(ImageFolderLoader):
    """Load the ISIC 2020 training set: dermoscopic images of over 2 000 patients, 1.8% of them melanoma.

    The second image of each pair in the official list of duplicates is dropped.

    Source: https://doi.org/10.34970/2020-ds01

    Parameters
    ----------
    **kwargs
        Keyword arguments forwarded to :class:`ImageFolderLoader`.
    """

    display_name = 'ISIC 2020'
    short_description = 'Dermoscopic images, melanoma against benign — RGB, binary, about 56:1'
    env_var = 'ISIC_DATA_DIR'
    folders = ('ISIC-2020',)
    n_channels = 3
    download_help = (
        "Download the 2020 training JPEGs, ground truth (v2) and duplicates list from\n"
        "  - https://challenge.isic-archive.com/data/#2020\n"
        "into ISIC-2020/, with the JPEGs extracted to ISIC-2020/train/."
    )

    def read_table(self, root: Path) -> pd.DataFrame:
        raw = pd.read_csv(root / 'ISIC_2020_Training_GroundTruth_v2.csv')
        repeats = set(pd.read_csv(root / 'ISIC_2020_Training_Duplicates.csv')['image_name_2'])
        table = pd.DataFrame({'file': raw['image_name'] + '.jpg', 'patient': raw['patient_id'],
                              'lesion': raw['lesion_id'], 'diagnosis': raw['diagnosis'], 'melanoma': raw['target']})
        return table[~raw['image_name'].isin(repeats)].reset_index(drop=True)

    def locate(self, root: Path, files: pd.Series) -> list[Path | None]:
        return [root / 'train' / name for name in files]

    def select(self, table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        return table, table['melanoma'].to_numpy().astype(np.int64)

    def class_names(self) -> list[str]:
        return ['Benign', 'Melanoma']
