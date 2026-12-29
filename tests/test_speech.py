"""
Tests for the Speech Commands loader, run against a tiny fake copy of the dataset.
"""
import numpy as np
import pytest
from scipy.io import wavfile

from data_loaders.loaders.external_loaders.speech import RATE, log_mel, mel_filters
from data_loaders.main import get_dataset


@pytest.fixture
def speech_dir(tmp_path):
    root = tmp_path / 'SpeechCommands' / 'speech_commands_v0.02'
    for word, pitch in (('cat', 300), ('dog', 2000)):
        (root / word).mkdir(parents=True)
        for i in range(3):
            tone = np.sin(2 * np.pi * pitch * np.arange(RATE - 1000 * i) / RATE)
            wavfile.write(root / word / f'clip{i}.wav', RATE, (20000 * tone).astype(np.int16))
    (root / '_background_noise_').mkdir()
    wavfile.write(root / '_background_noise_' / 'noise.wav', RATE, np.zeros(RATE, dtype=np.int16))
    (root / 'testing_list.txt').write_text('cat/clip0.wav\ndog/clip0.wav\n')
    (root / 'validation_list.txt').write_text('cat/clip1.wav\n')
    return tmp_path


def test_filters_peak_in_order_of_frequency():
    peaks = mel_filters(8).argmax(axis=1)
    assert (np.diff(peaks) > 0).all()


def test_a_tone_lights_the_band_at_its_pitch():
    low, high = (log_mel(np.sin(2 * np.pi * pitch * np.arange(RATE) / RATE)) for pitch in (300, 2000))
    assert low.shape == (32, 32) and low.min() >= 0 and low.max() == 1
    assert low.mean(axis=1).argmax() < high.mean(axis=1).argmax()


def test_splits_follow_the_official_lists(speech_dir):
    sizes = {split: len(get_dataset('Speech Commands', data_path=str(speech_dir), split=split).get_y())
             for split in ('train', 'validation', 'test')}
    assert sizes == {'train': 3, 'validation': 1, 'test': 2}


def test_words_are_classes_and_noise_is_left_out(speech_dir):
    loader = get_dataset('Speech Commands', data_path=str(speech_dir), binary=False, shuffle=False, n_mels=8, n_frames=16)
    data = loader.load_data()
    assert data['label_names'] == ['cat', 'dog'] and data['y'].tolist() == [0, 1, 1]
    assert data['X'].shape == (3, 8 * 16) and loader.image_shape == (1, 8, 16)


def test_missing_folder_says_where_to_download(tmp_path):
    with pytest.raises(FileNotFoundError, match='speech_commands_v0.02.tar.gz'):
        get_dataset('Speech Commands', data_path=str(tmp_path)).load_data()


def test_multiclass_openml_names_are_registered():
    from data_loaders.loaders.web_loaders.openml_multiclass import OPENML_MULTICLASS
    from data_loaders.main import AVAILABLE_DATASETS
    assert set(OPENML_MULTICLASS) <= set(AVAILABLE_DATASETS)
