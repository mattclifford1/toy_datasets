"""
Tests for the chest X-ray loaders, run against tiny fake copies of each dataset.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from data_loaders.main import get_dataset

# (patient, follow-up, findings, view); patient 1's first image is healthy
NIH_ROWS = [
    (1, 0, 'No Finding', 'PA'),
    (1, 1, 'Cardiomegaly', 'AP'),
    (2, 0, 'Cardiomegaly|Effusion', 'PA'),
    (3, 0, 'Cardiomegaly', 'AP'),
    (4, 0, 'Effusion', 'PA'),
    (5, 0, 'No Finding', 'PA'),
    (6, 0, 'Pleural_Thickening', 'AP'),
    (7, 0, 'No Finding', 'AP'),
]

# (patient, study, view, AP/PA, Cardiomegaly, Edema, No Finding)
CHEXPERT_ROWS = [
    (1, 1, 'Frontal', 'AP', 1, None, None),
    (1, 1, 'Lateral', None, 1, None, None),
    (1, 2, 'Frontal', 'AP', None, 1, None),
    (2, 1, 'Frontal', 'PA', -1, None, None),
    (3, 1, 'Frontal', 'PA', None, None, 1),
    (4, 1, 'Frontal', 'AP', 0, 1, None),
    (5, 10, 'Frontal', 'AP', 1, 1, None),
    (5, 2, 'Frontal', 'AP', None, None, 1),
]


def _save_image(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((40, 48), value, dtype=np.uint8)).save(path)


@pytest.fixture
def nih_dir(tmp_path):
    root = tmp_path / 'NIH-ChestXray14'
    entries = []
    for i, (patient, follow_up, findings, view) in enumerate(NIH_ROWS):
        name = f'{patient:08d}_{follow_up:03d}.png'
        _save_image(root / 'images_001' / 'images' / name, value=i * 30)
        entries.append({'Image Index': name, 'Finding Labels': findings,
                        'Follow-up #': follow_up, 'Patient ID': patient,
                        'View Position': view})
    pd.DataFrame(entries).to_csv(root / 'Data_Entry_2017.csv', index=False)
    return tmp_path


@pytest.fixture
def chexpert_dir(tmp_path):
    root = tmp_path / 'CheXpert-v1.0-small'
    from data_loaders.loaders.external_loaders.chest_xray import CheXpertLoader
    entries = []
    for i, (patient, study, view, ap_pa, cardiomegaly, edema, no_finding) in enumerate(CHEXPERT_ROWS):
        file = f'train/patient{patient:05d}/study{study}/view{i}_{view.lower()}.jpg'
        _save_image(root / file, value=i * 30)
        entry = dict.fromkeys(CheXpertLoader.findings + CheXpertLoader.other_labels)
        entry.update({'Path': f'CheXpert-v1.0-small/{file}', 'Frontal/Lateral': view,
                      'AP/PA': ap_pa, 'Cardiomegaly': cardiomegaly, 'Edema': edema,
                      'No Finding': no_finding})
        entries.append(entry)
    pd.DataFrame(entries).to_csv(root / 'train.csv', index=False)
    return tmp_path


def _counts(loader) -> list[int]:
    return np.bincount(loader.get_y(), minlength=2).tolist()


class TestNIHChestXray14:

    def test_default_is_cardiomegaly_vs_rest_on_first_pa_images(self, nih_dir):
        loader = get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), resolution=16)
        X = loader.get_X()
        assert X.shape == (4, 16 * 16)
        assert X.dtype == np.float32 and 0 <= X.min() and X.max() <= 1
        assert _counts(loader) == [3, 1]
        assert loader.get_label_names() == ['Rest', 'Cardiomegaly']
        assert loader.as_image(X[0]).shape == (16, 16)

    def test_all_images_per_patient(self, nih_dir):
        loader = get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), view=None, one_per_patient=False)
        assert _counts(loader) == [5, 3]

    def test_no_finding_as_negative_removes_other_diseases(self, nih_dir):
        loader = get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), view=None, negative='No Finding')
        assert _counts(loader) == [3, 2]

    def test_exclusive_removes_images_with_a_second_finding(self, nih_dir):
        loader = get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), view=None, exclusive=True)
        assert _counts(loader) == [5, 1]

    def test_disease_negative_removes_images_in_both_classes(self, nih_dir):
        loader = get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), view=None,
                             positive=['Effusion', 'Pleural Thickening'], negative='Cardiomegaly')
        assert _counts(loader) == [1, 2]
        assert loader.get_label_names() == ['Cardiomegaly', 'Effusion or Pleural Thickening']

    def test_view_filter(self, nih_dir):
        assert _counts(get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), view='AP')) == [2, 2]
        assert _counts(get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), view=None)) == [5, 2]
        with pytest.raises(ValueError, match='no images with view'):
            get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), view='Lateral').get_X()

    def test_size_caps_the_number_of_images(self, nih_dir):
        loader = get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), size=3)
        assert len(loader.get_y()) == 3

    def test_unknown_finding(self, nih_dir):
        with pytest.raises(ValueError, match='unknown label'):
            get_dataset('NIH ChestX-ray14', data_path=str(nih_dir), positive='Fracture').get_X()

    def test_resized_images_are_cached(self, nih_dir):
        kwargs = dict(data_path=str(nih_dir), view=None, resolution=16, shuffle=False)
        first = get_dataset('NIH ChestX-ray14', **kwargs).get_X()
        for image in nih_dir.rglob('*.png'):
            image.unlink()
        np.testing.assert_array_equal(get_dataset('NIH ChestX-ray14', **kwargs).get_X(), first)
        with pytest.raises(FileNotFoundError, match='1 of the 1'):
            get_dataset('NIH ChestX-ray14', one_per_patient=False, **kwargs).get_X()

    def test_image_folder_may_be_a_symlink(self, nih_dir, tmp_path_factory):
        elsewhere = tmp_path_factory.mktemp('other_disk') / 'images_001'
        (nih_dir / 'NIH-ChestXray14' / 'images_001').rename(elsewhere)
        (nih_dir / 'NIH-ChestXray14' / 'images_001').symlink_to(elsewhere, target_is_directory=True)
        assert len(get_dataset('NIH ChestX-ray14', data_path=str(nih_dir)).get_y()) == 4

    def test_missing_dataset_gives_download_instructions(self, tmp_path):
        with pytest.raises(FileNotFoundError, match='nihcc.app.box.com'):
            get_dataset('NIH ChestX-ray14', data_path=str(tmp_path)).get_X()


class TestCheXpert:

    def test_default_is_frontal_first_study_with_uncertain_dropped(self, chexpert_dir):
        loader = get_dataset('CheXpert', data_path=str(chexpert_dir), resolution=16)
        assert loader.get_X().shape == (4, 16 * 16)
        # patient 2 is uncertain; patient 5's first study is study 2, not study 10
        assert _counts(loader) == [3, 1]

    @pytest.mark.parametrize('uncertain,counts', [('positive', [3, 2]), ('negative', [4, 1])])
    def test_uncertain_policies(self, chexpert_dir, uncertain, counts):
        loader = get_dataset('CheXpert', data_path=str(chexpert_dir), uncertain=uncertain)
        assert _counts(loader) == counts

    def test_all_views_and_studies(self, chexpert_dir):
        loader = get_dataset('CheXpert', data_path=str(chexpert_dir), view=None, one_per_patient=False)
        assert _counts(loader) == [4, 3]

    def test_healthy_as_the_minority(self, chexpert_dir):
        loader = get_dataset('CheXpert', data_path=str(chexpert_dir), positive='No Finding')
        assert _counts(loader) == [3, 2]

    def test_missing_dataset_gives_download_instructions(self, tmp_path):
        with pytest.raises(FileNotFoundError, match='Stanford AIMI'):
            get_dataset('CheXpert', data_path=str(tmp_path)).get_X()


@pytest.mark.slow
def test_real_nih_label_counts():
    """The first-PA-image-per-patient counts of the real metadata (skipped without the download)."""
    if not (Path.home() / 'datasets' / 'NIH-ChestXray14' / 'images').is_dir():
        pytest.skip('NIH ChestX-ray14 is not downloaded')
    loader = get_dataset('NIH ChestX-ray14')
    assert loader.get_X().shape == (28868, 64 * 64)
    assert _counts(loader) == [28139, 729]
