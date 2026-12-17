"""
Tests for the ISIC 2020 and HyperKvasir loaders, run against tiny fake copies of each dataset.
"""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from data_loaders.main import get_dataset


def _save_image(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((40, 60, 3), value, dtype=np.uint8)).save(path)


@pytest.fixture
def isic_dir(tmp_path):
    root = tmp_path / 'ISIC-2020'
    names = [f'ISIC_{i}' for i in range(5)]
    for i, name in enumerate(names):
        _save_image(root / 'train' / f'{name}.jpg', 40 * i)
    pd.DataFrame({'image_name': names, 'patient_id': ['a', 'a', 'b', 'c', 'c'], 'lesion_id': list('vwxyz'),
                  'diagnosis': 'unknown', 'target': [0, 0, 1, 0, 0]}).to_csv(
        root / 'ISIC_2020_Training_GroundTruth_v2.csv', index=False)
    pd.DataFrame({'image_name_1': ['ISIC_0'], 'image_name_2': ['ISIC_4']}).to_csv(
        root / 'ISIC_2020_Training_Duplicates.csv', index=False)
    return tmp_path


@pytest.fixture
def kvasir_dir(tmp_path):
    root = tmp_path / 'HyperKvasir' / 'labeled-images'
    findings = ['polyps', 'polyps', 'barretts', 'cecum']
    for i, finding in enumerate(findings):
        _save_image(root / 'gi' / finding / f'image{i}.jpg', 40 * i)
    pd.DataFrame({'Video file': [f'image{i}' for i in range(4)], 'Organ': 'Lower GI', 'Finding': findings}).to_csv(
        root / 'image-labels.csv', index=False)
    return tmp_path


def test_isic_drops_listed_duplicates_and_keeps_patients(isic_dir):
    images, y, table = get_dataset('ISIC 2020', data_path=str(isic_dir), resolution=16).images()
    assert images.shape == (4, 3, 16, 16) and images.dtype == np.uint8
    assert y.tolist() == [0, 0, 1, 0]
    assert table['patient'].tolist() == ['a', 'a', 'b', 'c']


def test_images_match_the_flat_features(isic_dir):
    loader = get_dataset('ISIC 2020', data_path=str(isic_dir), resolution=16, shuffle=False)
    np.testing.assert_allclose(loader.get_X(), loader.images()[0].reshape(4, -1) / 255, atol=1e-6)


def test_second_load_reads_the_cache(isic_dir):
    kwargs = dict(data_path=str(isic_dir), resolution=16)
    first = get_dataset('ISIC 2020', **kwargs).images()[0]
    for path in (isic_dir / 'ISIC-2020' / 'train').iterdir():
        path.unlink()
    np.testing.assert_array_equal(first, get_dataset('ISIC 2020', **kwargs).images()[0])


@pytest.mark.parametrize('positive,expected', [('barretts', [0, 0, 1, 0]), (['polyps', 'barretts'], [1, 1, 1, 0])])
def test_kvasir_is_one_vs_rest(kvasir_dir, positive, expected):
    _, y, _ = get_dataset('HyperKvasir', data_path=str(kvasir_dir), resolution=16, positive=positive).images()
    assert y.tolist() == expected


def test_kvasir_unknown_finding(kvasir_dir):
    with pytest.raises(ValueError, match='unknown finding'):
        get_dataset('HyperKvasir', data_path=str(kvasir_dir), positive='tonsils').images()


def test_unpublished_split_is_rejected():
    with pytest.raises(ValueError, match='unknown split'):
        get_dataset('SVHN', split='val')
