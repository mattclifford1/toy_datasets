from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
from data_loaders.loaders.abstract_loader import AbstractLoader, DataDict

CIFAR100_CLASSES = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
    'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
    'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
    'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
    'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose', 'sea',
    'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
    'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
    'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
    'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman',
    'worm',
]

#: superclass -> the fine-label indices it holds, for ``minority_id``
CIFAR100_SUPERCLASSES = {
    'aquatic_mammals': [4, 30, 55, 72, 95],
    'fish': [1, 32, 67, 73, 91],
    'flowers': [54, 62, 70, 82, 92],
    'food_containers': [9, 10, 16, 28, 61],
    'fruit_and_vegetables': [0, 51, 53, 57, 83],
    'household_electrical_devices': [22, 39, 40, 86, 87],
    'household_furniture': [5, 20, 25, 84, 94],
    'insects': [6, 7, 14, 18, 24],
    'large_carnivores': [3, 42, 43, 88, 97],
    'large_man-made_outdoor_things': [12, 17, 37, 68, 76],
    'large_natural_outdoor_scenes': [23, 33, 49, 60, 71],
    'large_omnivores_and_herbivores': [15, 19, 21, 31, 38],
    'medium_mammals': [34, 63, 64, 66, 75],
    'non-insect_invertebrates': [26, 45, 77, 79, 99],
    'people': [2, 11, 35, 46, 98],
    'reptiles': [27, 29, 44, 78, 93],
    'small_mammals': [36, 50, 65, 74, 80],
    'trees': [47, 52, 56, 59, 96],
    'vehicles_1': [8, 13, 48, 58, 90],
    'vehicles_2': [41, 69, 81, 85, 89],
}


class Cifar100Loader(AbstractLoader):
    """Load the CIFAR-100 image dataset.

    Images (32×32 RGB pixels) are flattened to 3072-dimensional vectors.
    In the default binary mode a specified minority class is labelled 1
    and all remaining classes are labelled 0.

    Dataset stats: up to 50 000 training samples, 3072 features per sample.

    Parameters
    ----------
    shuffle : bool, default=True
        Shuffle the dataset after loading.
    train_size : float, default=0.1
        Fraction of data used for training in train/test splits.
    minority_reduce_scaler : int or None, default=None
        If set, reduce the minority class in the train set by this factor.
    size : int, default=50000
        Number of samples to load from the training split (max 50 000).
    minority_id : list[int] or None, default=None
        Fine-label indices (0–99) to treat as the minority class (class 1) in
        binary mode.  Defaults to ``[0]`` (apple).
    binary : bool, default=True
        If True, convert to binary classification (minority class vs. rest).
        If False, keep all 100 fine classes.
    classes_remove : list[int] or None, default=None
        Fine-label classes to remove entirely before creating the split.
    equal_test : bool, default=False
        If True, balance the test set classes.
    split : str, default='train'
        Official split to load, ``'train'`` or ``'test'``.
    **kwargs
        Additional keyword arguments forwarded to :class:`AbstractLoader`.
    """

    default_dim_reducer: str = 'TSNE'
    is_image: bool = True
    image_shape: tuple[int, ...] = (3, 32, 32)
    channels_first: bool = True

    def __init__(self,
                 shuffle: bool = True,
                 train_size: float = 0.1,
                 minority_reduce_scaler: int | None = None,
                 size: int = 50000,
                 minority_id: list[int] | None = None,
                 binary: bool = True,
                 classes_remove: list[int] | None = None,
                 equal_test: bool = False,
                 split: str = 'train',
                 **kwargs: Any) -> None:
        super().__init__(shuffle=shuffle,
                         train_size=train_size,
                         minority_reduce_scaler=minority_reduce_scaler,
                         dataset_name='CIFAR-100',
                         short_description='Fine-grained object recognition — 32×32 RGB, 100 classes',
                         **kwargs)
        self.size = size
        self.minority_id = minority_id if minority_id is not None else [0]
        self.binary = binary
        self.classes_remove = classes_remove if classes_remove is not None else []
        self.equal_test = equal_test
        self.split = self.official_split(split, ('train', 'test'))

    def load_data(self) -> DataDict:
        """Download (if needed) and load CIFAR-100 images.

        Returns
        -------
        DataDict
            Dict with keys ``'X'`` (shape ``(size, 3072)``), ``'y'``,
            ``'description'``, and ``'label_names'``.
        """
        # torch and torchvision are needed only by the image loaders. Importing them
        # here rather than at module scope keeps `import data_loaders` - and every
        # tabular loader in this package - free of a ~3 GB deep-learning dependency.
        from torchvision import transforms, datasets
        from torch.utils import data as torch_data

        this_dir = os.path.dirname(os.path.abspath(__file__))
        download_dir = os.path.join(this_dir, '..', 'datasets', 'CIFAR-100')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', np.exceptions.VisibleDeprecationWarning)
            cifar_dataset = datasets.CIFAR100(download_dir, train=self.split == 'train', download=True,
                                              transform=transforms.ToTensor())
            size = min(self.size, len(cifar_dataset))
            loader = torch_data.DataLoader(
                cifar_dataset, batch_size=256, shuffle=False, drop_last=False)

            X = np.empty([size, 32 * 32 * 3], dtype=np.float32)
            y = np.zeros(size, dtype=np.int64)
            counter = 0
            for _, (d, t) in enumerate(loader):
                n = min(d.shape[0], size - counter)
                X[counter:counter + n] = d.numpy()[:n].reshape(n, -1)
                y[counter:counter + n] = t.numpy()[:n]
                counter += n
                if counter >= size:
                    break

        for cls in self.classes_remove:
            mask = y != cls
            X, y = X[mask], y[mask]

        if self.binary:
            binary_y = np.zeros(len(y), dtype=np.int64)
            for id_ in self.minority_id:
                binary_y[y == id_] = 1
            y = binary_y
            minority_names = ', '.join(CIFAR100_CLASSES[i] for i in self.minority_id)
            label_names = ['Other classes', minority_names]
        else:
            label_names = list(CIFAR100_CLASSES)

        return {
            'X': X,
            'y': y,
            'description': 'CIFAR-100: 32×32 RGB images across 100 fine-grained object categories.',
            'label_names': label_names,
        }


if __name__ == '__main__':
    loader = Cifar100Loader()
    print(loader.get_info(long=True))
