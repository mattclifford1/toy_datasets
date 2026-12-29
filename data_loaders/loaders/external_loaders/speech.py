'''
Speech Commands v0.02: one-second spoken words as log-mel spectrograms.
'''
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from data_loaders.loaders.abstract_loader import AbstractLoader, DataDict
from data_loaders.loaders.external_loaders import resolve_data_dir

RATE = 16000
N_FFT = 1024
#: quietest level kept, in decibels below the loudest cell of a clip
FLOOR_DB = -80.0
URL = 'http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz'


def mel_filters(n_mels: int, n_fft: int = N_FFT, rate: int = RATE, low: float = 20.0) -> np.ndarray:
    """Triangular filters ``(n_mels, n_fft // 2 + 1)`` evenly spaced on the mel scale up to half the sampling rate."""
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    edges = 700 * (10 ** (np.linspace(mel(low), mel(rate / 2), n_mels + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(n_fft, 1 / rate)
    rising = (bins - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
    falling = (edges[2:, None] - bins) / (edges[2:, None] - edges[1:-1, None])
    return np.clip(np.minimum(rising, falling), 0, None)


def log_mel(wave: np.ndarray, n_mels: int = 32, n_frames: int = 32) -> np.ndarray:
    """A clip as ``(n_mels, n_frames)`` log-mel power on a 0 to 1 scale, cut or zero-padded to one second."""
    wave = np.pad(wave[:RATE].astype(np.float32), (0, max(0, RATE - len(wave))))
    hop = RATE // n_frames
    padded = np.pad(wave, (N_FFT - hop) // 2)
    frames = padded[np.arange(n_frames)[:, None] * hop + np.arange(N_FFT)]
    power = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1)) ** 2
    db = 10 * np.log10(np.maximum(power @ mel_filters(n_mels).T, 1e-10)).T
    return (np.clip(db - db.max(), FLOOR_DB, 0) - FLOOR_DB) / -FLOOR_DB


class SpeechCommandsLoader(AbstractLoader):
    """Load Speech Commands v0.02 as log-mel spectrograms.

    105 829 one-second clips of 35 spoken words, each a ``(1, n_mels, n_frames)``
    spectrogram flattened to a vector. In the default binary mode the chosen
    words are labelled 1 and the rest 0.

    Source: Warden (2018), https://arxiv.org/abs/1804.03209

    Parameters
    ----------
    shuffle : bool, default=True
        Shuffle the dataset after loading.
    train_size : float, default=0.5
        Fraction of data used for training in train/test splits.
    data_path : str or None, default=None
        Base directory containing ``SpeechCommands/``. When None, falls back to
        the ``SPEECH_COMMANDS_DATA_DIR`` environment variable then ``~/datasets``.
    split : str, default='train'
        Official split to load: ``'train'``, ``'validation'`` or ``'test'``.
    minority_id : list[int] or None, default=None
        Word classes labelled 1 in binary mode. Defaults to ``[0]``.
    binary : bool, default=True
        If False, keep all 35 word classes.
    n_mels, n_frames : int, default=32
        Mel bands and time frames of each spectrogram.
    **kwargs
        Additional keyword arguments forwarded to :class:`AbstractLoader`.
    """

    default_dim_reducer: str = 'TSNE'
    is_image: bool = True
    channels_first: bool = True
    env_var = 'SPEECH_COMMANDS_DATA_DIR'
    folder = Path('SpeechCommands') / 'speech_commands_v0.02'

    def __init__(self,
                 shuffle: bool = True,
                 train_size: float = 0.5,
                 data_path: str | None = None,
                 split: str = 'train',
                 minority_id: list[int] | None = None,
                 binary: bool = True,
                 n_mels: int = 32,
                 n_frames: int = 32,
                 **kwargs: Any) -> None:
        super().__init__(shuffle=shuffle,
                         train_size=train_size,
                         dataset_name='Speech Commands',
                         short_description='One-second spoken words as log-mel spectrograms — 35 words',
                         **kwargs)
        self.data_path = data_path
        self.split = self.official_split(split, ('train', 'validation', 'test'))
        self.minority_id = minority_id if minority_id is not None else [0]
        self.binary = binary
        self.n_mels, self.n_frames = n_mels, n_frames
        self.image_shape = (1, n_mels, n_frames)

    def root(self) -> Path:
        """The folder of word folders, or raise with download instructions."""
        root = Path(resolve_data_dir(self.data_path, self.env_var)) / self.folder
        if not (root / 'testing_list.txt').is_file():
            raise FileNotFoundError(f'Could not find Speech Commands under {root}.\n\nDownload {URL} and extract it there.')
        return root

    def clips(self) -> tuple[np.ndarray, list[str], list[str]]:
        """Every clip's spectrogram ``(n, n_mels, n_frames)`` as uint8, its path relative to the root, and the sorted words."""
        root = self.root()
        paths = sorted(str(p.relative_to(root)) for p in root.glob('*/*.wav') if not p.parent.name.startswith('_'))
        words = sorted({p.split('/')[0] for p in paths})
        cache = root / 'cache' / f'logmel_{self.n_mels}x{self.n_frames}.npy'
        if cache.exists() and len(pixels := np.load(cache)) == len(paths):
            return pixels, paths, words
        from scipy.io import wavfile

        def spectrogram(path: str) -> np.ndarray:
            return np.rint(255 * log_mel(wavfile.read(root / path)[1] / 32768, self.n_mels, self.n_frames)).astype(np.uint8)
        with ThreadPoolExecutor(8) as pool:
            pixels = np.stack(list(tqdm(pool.map(spectrogram, paths), total=len(paths), desc='Speech Commands: spectrograms')))
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, pixels)
        return pixels, paths, words

    def load_data(self) -> DataDict:
        """Load the spectrograms of the chosen split.

        Returns
        -------
        DataDict
            Dict with keys ``'X'`` (flat, 0 to 1), ``'y'``, ``'description'`` and ``'label_names'``.
        """
        root = self.root()
        pixels, paths, words = self.clips()
        held = {name: set((root / f'{name}_list.txt').read_text().split()) for name in ('validation', 'testing')}
        part = np.array(['test' if p in held['testing'] else 'validation' if p in held['validation'] else 'train' for p in paths])
        keep = part == self.split
        y = np.array([words.index(p.split('/')[0]) for p in paths])[keep]
        label_names = list(words)
        if self.binary:
            y = np.isin(y, self.minority_id).astype(np.int64)
            label_names = ['Other words', ', '.join(words[i] for i in self.minority_id)]
        return {
            'X': pixels[keep].reshape(int(keep.sum()), -1).astype(np.float32) / 255,
            'y': y,
            'description': 'Speech Commands v0.02: log-mel spectrograms of one-second spoken words.',
            'label_names': label_names,
        }
