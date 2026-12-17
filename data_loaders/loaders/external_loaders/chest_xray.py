'''
Loaders for the multi-label chest X-ray datasets NIH ChestX-ray14 and CheXpert.

N.B. the images are not shipped (45 GB and 11 GB). By default the loaders look
under ``~/datasets``; override with the ``data_path`` argument or the
``CHEST_XRAY_DATA_DIR`` environment variable.

Each image carries several findings, so a loader builds one binary problem from
them: ``positive`` names the finding(s) of class 1 and ``negative`` names class 0.
'''
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_loaders.loaders.external_loaders.image_folder import ImageFolderLoader


class ChestXrayLoader(ImageFolderLoader):
    """Base loader turning a multi-label chest X-ray dataset into a binary problem.

    Subclasses implement :meth:`read_table` and :meth:`locate`. Images are read
    as greyscale, squashed to ``resolution x resolution``, scaled to ``[0, 1]``
    and flattened. Resized pixels are cached under ``<dataset folder>/cache``, so
    only the first load at a resolution touches the original images.

    Parameters
    ----------
    data_path : str or None, default=None
        Base directory containing the dataset folder. When None, falls back to
        the ``CHEST_XRAY_DATA_DIR`` env var then ``~/datasets``.
    positive : str or list[str] or None, default=None
        Finding(s) of class 1; an image with any of them is positive. Defaults
        to the subclass's :attr:`default_positive`.
    negative : str or list[str], default='rest'
        Class 0: ``'rest'`` for every other image (one-vs-rest),
        ``'No Finding'`` for healthy images only, or other finding(s) for a
        disease-vs-disease problem. Images in neither class, or in both, are removed.
    exclusive : bool, default=False
        If True, remove images that also carry a finding outside their own
        class's list, leaving single-condition images.
    view : str or None, default=None
        Keep only images of this view (e.g. ``'PA'``, ``'AP'``, ``'Frontal'``).
    one_per_patient : bool, default=True
        Keep each patient's first image, so a random train/test split cannot
        put the same patient on both sides.
    size : int or None, default=None
        Cap on the number of images, drawn at random with a fixed seed after
        the class filtering. None keeps them all.
    resolution : int, default=64
        Side length in pixels of the resized square image.
    **kwargs
        Additional keyword arguments forwarded to :class:`AbstractLoader`.
    """

    display_name = 'Chest X-ray'
    env_var = 'CHEST_XRAY_DATA_DIR'
    #: Pathology labels.
    findings: tuple[str, ...] = ()
    #: Non-pathology labels that can still be named in ``positive``/``negative``.
    other_labels: tuple[str, ...] = ('No Finding',)
    default_positive: str = 'Cardiomegaly'
    #: What to do with an uncertain (-1) positive finding: 'drop', 'positive' or 'negative'.
    uncertain: str = 'drop'

    def __init__(self,
                 data_path: str | None = None,
                 positive: str | list[str] | None = None,
                 negative: str | list[str] = 'rest',
                 exclusive: bool = False,
                 view: str | None = None,
                 one_per_patient: bool = True,
                 size: int | None = None,
                 resolution: int = 64,
                 **kwargs: Any) -> None:
        super().__init__(data_path=data_path, size=size, resolution=resolution, **kwargs)
        self.positive = _as_list(positive if positive is not None else self.default_positive)
        self.negative = negative if negative == 'rest' else _as_list(negative)
        self.exclusive = exclusive
        self.view = view
        self.one_per_patient = one_per_patient

    # ------------------------------------------------------------------
    # dataset-specific parts
    # ------------------------------------------------------------------
    def read_table(self, root: Path) -> pd.DataFrame:
        """Return one row per image, patients' images in chronological order.

        Columns: ``file``, ``patient``, ``view``, and one per label holding
        1 (present), 0 (absent) or -1 (uncertain).
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # shared parts
    # ------------------------------------------------------------------
    @property
    def labels(self) -> tuple[str, ...]:
        """Every label that ``positive`` and ``negative`` may name."""
        return self.findings + self.other_labels

    def binary_labels(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(y, keep)``: the class of every row and which rows are in a class."""
        named = self.positive + ([] if self.negative == 'rest' else self.negative)
        unknown = sorted(set(named) - set(self.labels))
        if unknown:
            raise ValueError(f"{self.name}: unknown label(s) {unknown}; choose from {list(self.labels)}")
        if self.uncertain not in ('drop', 'positive', 'negative'):
            raise ValueError(f"uncertain must be 'drop', 'positive' or 'negative', not {self.uncertain!r}")

        pos = (table[self.positive] == 1).any(axis=1)
        unsure = (table[self.positive] == -1).any(axis=1) & ~pos
        if self.uncertain == 'positive':
            pos |= unsure
        neg = ~pos if self.negative == 'rest' else (table[self.negative] == 1).any(axis=1)
        keep = pos ^ neg
        if self.uncertain == 'drop':
            keep &= ~unsure
        if self.exclusive:
            keep &= ~(pos & self._has_other(table, self.positive))
            if self.negative != 'rest':
                keep &= ~(neg & self._has_other(table, self.negative))
        return pos.to_numpy().astype(np.int64), keep.to_numpy()

    def _has_other(self, table: pd.DataFrame, own: list[str]) -> pd.Series:
        others = [f for f in self.findings if f not in own]
        return (table[others] == 1).any(axis=1)

    def select(self, table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        if self.view is not None:
            match = table['view'].str.contains(self.view, regex=False)
            if not match.any():
                raise ValueError(f"{self.name}: no images with view {self.view!r}; "
                                 f"views are {sorted(table['view'].unique())}")
            table = table[match]
        if self.one_per_patient:
            table = table.drop_duplicates('patient')
        y, keep = self.binary_labels(table)
        return table[keep], y[keep]

    def class_names(self) -> list[str]:
        return ['Rest' if self.negative == 'rest' else ' or '.join(self.negative), ' or '.join(self.positive)]

    def read_image(self, path: Path) -> np.ndarray:
        from PIL import Image

        side = self.resolution
        with Image.open(path) as image:
            image.draft('L', (side, side))  # lets JPEGs decode at reduced size
            image = image.convert('L').resize((side, side), Image.BILINEAR)
            return np.asarray(image, dtype=np.uint8)


class NIHChestXray14Loader(ChestXrayLoader):
    """Load NIH ChestX-ray14: 112 120 frontal X-rays of 30 805 patients, 14 text-mined findings.

    Expects ``NIH-ChestXray14/`` holding ``Data_Entry_2017*.csv`` and the PNGs
    in any sub-folders.

    Source: https://nihcc.app.box.com/v/ChestXray-NIHCC

    Parameters
    ----------
    view : str or None, default='PA'
        Keep only ``'PA'`` or ``'AP'`` images; None keeps both. Bedside AP
        films magnify the heart and their share tracks several findings.
    **kwargs
        Additional keyword arguments forwarded to :class:`ChestXrayLoader`.
    """

    display_name = 'NIH ChestX-ray14'
    short_description = 'Frontal chest X-rays with 14 report-mined findings — greyscale, multi-label made binary'
    folders = ('NIH-ChestXray14',)
    findings = (
        'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion',
        'Emphysema', 'Fibrosis', 'Hernia', 'Infiltration', 'Mass', 'Nodule',
        'Pleural Thickening', 'Pneumonia', 'Pneumothorax',
    )
    download_help = (
        "Download NIH ChestX-ray14 (no registration needed) into NIH-ChestXray14/:\n"
        "  - https://nihcc.app.box.com/v/ChestXray-NIHCC\n"
        "  - https://www.kaggle.com/datasets/nih-chest-xrays/data\n"
        "It needs Data_Entry_2017*.csv and the extracted PNG images."
    )

    def __init__(self, view: str | None = 'PA', **kwargs: Any) -> None:
        super().__init__(view=view, **kwargs)

    def read_table(self, root: Path) -> pd.DataFrame:
        entries = sorted(root.glob('Data_Entry_2017*.csv'))
        if not entries:
            raise FileNotFoundError(f"No Data_Entry_2017*.csv in {root}.\n\n{self.download_help}")
        raw = pd.read_csv(entries[-1]).sort_values(['Patient ID', 'Follow-up #'])
        found = raw['Finding Labels'].str.replace('_', ' ').str.get_dummies('|')
        table = found.reindex(columns=self.labels, fill_value=0)
        table['file'] = raw['Image Index']
        table['patient'] = raw['Patient ID']
        table['view'] = raw['View Position']
        return table.reset_index(drop=True)

    def locate(self, root: Path, files: pd.Series) -> list[Path | None]:
        # os.walk rather than rglob: the image folder may be a symlink to another disk
        on_disk = {name: Path(folder) / name
                   for folder, _, names in os.walk(root, followlinks=True)
                   for name in names if name.endswith('.png')}
        return [on_disk.get(name) for name in files]


class CheXpertLoader(ChestXrayLoader):
    """Load the CheXpert training set: 223 414 X-rays of 64 540 patients, 14 report-mined observations.

    Expects ``CheXpert-v1.0-small/`` (or ``CheXpert-v1.0/``) holding
    ``train.csv`` and the ``train/`` image folders. ``view`` is ``'Frontal'``,
    ``'Lateral'``, ``'AP'`` or ``'PA'``. Unmentioned observations count as absent.

    Source: https://stanfordmlgroup.github.io/competitions/chexpert/

    Parameters
    ----------
    uncertain : str, default='drop'
        Treatment of images whose positive finding is labelled uncertain:
        ``'drop'`` removes them, ``'positive'`` and ``'negative'`` assign them
        to that class.
    view : str or None, default='Frontal'
        Keep only images of this view.
    **kwargs
        Additional keyword arguments forwarded to :class:`ChestXrayLoader`.
    """

    display_name = 'CheXpert'
    short_description = 'Chest X-rays with 14 report-mined observations, some uncertain — greyscale, multi-label made binary'
    folders = ('CheXpert-v1.0-small', 'CheXpert-v1.0')
    findings = (
        'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion',
        'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax',
        'Pleural Effusion', 'Pleural Other', 'Fracture',
    )
    other_labels = ('No Finding', 'Support Devices')
    download_help = (
        "CheXpert needs a (free) registration and research use agreement with Stanford AIMI:\n"
        "  - https://stanfordmlgroup.github.io/competitions/chexpert/\n"
        "Download the downsampled CheXpert-v1.0-small (11 GB) and extract it so that\n"
        "CheXpert-v1.0-small/train.csv and CheXpert-v1.0-small/train/ exist."
    )

    def __init__(self,
                 uncertain: str = 'drop',
                 view: str | None = 'Frontal',
                 **kwargs: Any) -> None:
        super().__init__(view=view, **kwargs)
        self.uncertain = uncertain

    def read_table(self, root: Path) -> pd.DataFrame:
        raw = pd.read_csv(root / 'train.csv')
        table = raw[list(self.labels)].fillna(0).astype(np.int8)
        # paths start with the release's own folder name, whatever ours is called
        table['file'] = raw['Path'].str.split('/', n=1).str[1]
        table['patient'] = raw['Path'].str.extract(r'(patient\d+)', expand=False)
        table['view'] = raw['Frontal/Lateral'] + ' ' + raw['AP/PA'].fillna('')
        study = raw['Path'].str.extract(r'study(\d+)', expand=False).astype(int)
        order = np.lexsort((table['file'], study, table['patient']))
        return table.iloc[order].reset_index(drop=True)

    def locate(self, root: Path, files: pd.Series) -> list[Path | None]:
        return [root / name for name in files]


def _as_list(names: str | list[str]) -> list[str]:
    return [names] if isinstance(names, str) else list(names)
