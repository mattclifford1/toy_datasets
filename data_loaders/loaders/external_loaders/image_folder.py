"""Base of the loaders for image datasets the user provides as a folder of images and a table of labels."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from data_loaders.loaders.abstract_loader import AbstractLoader, DataDict
from data_loaders.loaders.external_loaders import resolve_data_dir

#: Threads used to decode and resize images that are not yet cached.
RESIZE_WORKERS = 4
#: Seed of the ``size`` subsample, fixed so the same images are cached every run.
SUBSAMPLE_SEED = 42


class ImageFolderLoader(AbstractLoader):
    """Base loader making a binary problem from a folder of images.

    Subclasses implement :meth:`read_table`, :meth:`locate`, :meth:`select` and
    :meth:`class_names`. Resized pixels are cached under ``<dataset folder>/cache``,
    so only the first load at a resolution touches the original images.

    Parameters
    ----------
    data_path : str or None, default=None
        Base directory containing the dataset folder. When None, falls back to
        the :attr:`env_var` environment variable then ``~/datasets``.
    size : int or None, default=None
        Cap on the number of images, drawn at random with a fixed seed after
        the class filtering. None keeps them all.
    resolution : int, default=64
        Side length in pixels of the resized square image.
    **kwargs
        Additional keyword arguments forwarded to :class:`AbstractLoader`.
    """

    default_dim_reducer: str = 'TSNE'
    is_image: bool = True
    channels_first: bool = True

    #: Registry-style display name (set by subclasses).
    display_name: str = 'Image folder'
    #: One-line description shown in get_info output (set by subclasses).
    short_description: str | None = None
    #: Environment variable naming the base directory (set by subclasses).
    env_var: str = ''
    #: Candidate dataset folder names under the base directory, first match wins.
    folders: tuple[str, ...] = ()
    #: 1 for greyscale images, 3 for RGB.
    n_channels: int = 1
    #: Shown when the dataset folder or an image is missing (set by subclasses).
    download_help: str = ''

    def __init__(self,
                 data_path: str | None = None,
                 size: int | None = None,
                 resolution: int = 64,
                 **kwargs: Any) -> None:
        kwargs.setdefault('short_description', type(self).short_description)
        super().__init__(dataset_name=self.display_name, **kwargs)
        self.data_path = data_path
        self.size = size
        self.resolution = resolution
        self.image_shape = (resolution, resolution) if self.n_channels == 1 else (self.n_channels, resolution, resolution)

    def read_table(self, root: Path) -> pd.DataFrame:
        """One row per image, with its name in ``file``."""
        raise NotImplementedError

    def locate(self, root: Path, files: pd.Series) -> list[Path | None]:
        """Map the ``file`` column to image paths, None where the image is absent."""
        raise NotImplementedError

    def select(self, table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """The rows of ``table`` in the binary problem, and their classes."""
        raise NotImplementedError

    def class_names(self) -> list[str]:
        """Names of class 0 and class 1."""
        raise NotImplementedError

    def read_image(self, path: Path) -> np.ndarray:
        """The central square of an image, resized, as uint8 with the channel axis first."""
        from PIL import Image

        side = self.resolution
        with Image.open(path) as image:
            image.draft('RGB', (2 * side, 2 * side))  # lets JPEGs decode at reduced size
            square = min(image.size)
            left, top = (image.width - square) // 2, (image.height - square) // 2
            image = image.convert('RGB').crop((left, top, left + square, top + square))
            return np.asarray(image.resize((side, side), Image.LANCZOS), dtype=np.uint8).transpose(2, 0, 1)

    def root(self) -> Path:
        """The dataset folder, or raise with download instructions."""
        base = Path(resolve_data_dir(self.data_path, self.env_var))
        for folder in self.folders:
            if (base / folder).is_dir():
                return base / folder
        raise FileNotFoundError(
            f"Could not find {self.name} under {base} "
            f"(looked for {', '.join(self.folders)}).\n\n{self.download_help}")

    def images(self) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """The problem's images as uint8 ``(n, *image_shape)``, their classes, and their rows of the table."""
        root = self.root()
        table = self.read_table(root)
        table['row'] = np.arange(len(table))
        n_rows = len(table)
        table, y = self.select(table)
        if self.size is not None and self.size < len(table):
            pick = np.sort(np.random.default_rng(SUBSAMPLE_SEED).choice(
                len(table), size=self.size, replace=False))
            table, y = table.iloc[pick], y[pick]
        pixels = self._pixels(root, table, n_rows)
        return pixels.reshape(-1, *self.image_shape), y, table.drop(columns='row').reset_index(drop=True)

    def load_data(self) -> DataDict:
        """Select the images of the binary problem and load them, resizing any not yet cached.

        Returns
        -------
        DataDict
            Dict with keys ``'X'`` (flattened images scaled to ``[0, 1]``),
            ``'y'``, ``'description'``, and ``'label_names'``.
        """
        pixels, y, _ = self.images()
        return {
            'X': pixels.reshape(len(pixels), -1).astype(np.float32) / 255.0,
            'y': y,
            'description': f"{self.name}: {type(self).short_description}",
            'label_names': self.class_names(),
        }

    def _pixels(self, root: Path, table: pd.DataFrame, n_rows: int) -> np.ndarray:
        """Read the table's images from the cache, filling in the rows it lacks."""
        cache = root / 'cache'
        cache.mkdir(exist_ok=True)
        pixels_file = cache / f'{self.resolution}px.npy'
        done_file = cache / f'{self.resolution}px_done.npy'
        shape = (n_rows, int(np.prod(self.image_shape)))
        done = np.load(done_file) if done_file.exists() else np.zeros(n_rows, dtype=bool)
        rows = table['row'].to_numpy()
        if pixels_file.exists():
            pixels = np.load(pixels_file, mmap_mode='r')
            if pixels.shape == shape and len(done) == n_rows and done[rows].all():
                return pixels[rows]
        else:
            pixels = None
        if pixels is None or pixels.shape != shape:
            pixels = np.lib.format.open_memmap(pixels_file, mode='w+', dtype=np.uint8, shape=shape)
            done = np.zeros(n_rows, dtype=bool)
        else:
            pixels = np.load(pixels_file, mmap_mode='r+')

        todo = ~done[rows]
        paths = self.locate(root, table['file'][todo])
        missing = sum(p is None or not p.is_file() for p in paths)
        if missing:
            raise FileNotFoundError(
                f"{missing} of the {len(paths)} {self.name} images needed are not "
                f"under {root}.\n\n{self.download_help}")
        with ThreadPoolExecutor(RESIZE_WORKERS) as pool:
            resized = tqdm(pool.map(self.read_image, paths), total=len(paths),
                           desc=f'{self.name}: resizing to {self.resolution}px')
            for row, image in zip(rows[todo], resized):
                pixels[row] = image.ravel()
        pixels.flush()
        done[rows] = True
        np.save(done_file, done)
        return pixels[rows]
