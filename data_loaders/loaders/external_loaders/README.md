# data_loaders.loaders.external_loaders

Datasets whose data is not shipped: the MIMIC ICU tables, two chest X-ray image sets, skin lesions and endoscopy.

## Chest X-rays

| Registered name | Loader class | Images | Data folder |
| --- | --- | --- | --- |
| `NIH ChestX-ray14` | `NIHChestXray14Loader` | 112 120 frontal X-rays, 30 805 patients, 14 findings | `NIH-ChestXray14/` |
| `CheXpert` | `CheXpertLoader` | 223 414 X-rays, 64 540 patients, 14 observations | `CheXpert-v1.0-small/` |

The folder is looked for under the `data_path` argument, then the
`CHEST_XRAY_DATA_DIR` environment variable, then `~/datasets`. NIH ChestX-ray14
downloads freely from the [NIH Box folder](https://nihcc.app.box.com/v/ChestXray-NIHCC)
or [Kaggle](https://www.kaggle.com/datasets/nih-chest-xrays/data); CheXpert needs a
registration with [Stanford AIMI](https://stanfordmlgroup.github.io/competitions/chexpert/).

Every image carries several findings, so the loader builds one binary problem:

| Option | Default | Effect |
| --- | --- | --- |
| `positive` | `'Cardiomegaly'` | Finding, or list of findings merged, that makes class 1. |
| `negative` | `'rest'` | Class 0: `'rest'` (every other image), `'No Finding'` (healthy only), or other finding(s). Images in neither class, or in both, are removed. |
| `exclusive` | `False` | Remove images that also carry a finding outside their own class. |
| `uncertain` | `'drop'` | CheXpert only: `'drop'`, `'positive'` or `'negative'` for an uncertain positive finding. |
| `view` | `'PA'` / `'Frontal'` | Keep one view: `'PA'`, `'AP'`, and for CheXpert `'Frontal'`, `'Lateral'`; `None` keeps every view. |
| `one_per_patient` | `True` | Keep each patient's first image, so a random split cannot leak patients. |
| `size` | `None` | Cap on the number of images. |
| `resolution` | `64` | Side of the resized greyscale image; resized pixels are cached in the data folder. |

```python
from data_loaders import get_dataset

get_dataset('NIH ChestX-ray14')                                    # cardiomegaly vs rest on PA films, 39:1
get_dataset('NIH ChestX-ray14', positive='Effusion', negative='No Finding')
get_dataset('NIH ChestX-ray14', positive=['Mass', 'Nodule'], exclusive=True)
get_dataset('CheXpert', positive='Pleural Effusion', uncertain='positive')
get_dataset('CheXpert', positive='No Finding')                     # healthy as the minority
```

The scripts behind the datasets report (statistics, learnability of each binary problem) are in `scripts/chest_xray/`.

## Skin lesions and endoscopy

| Registered name | Loader class | Images | Data folder |
| --- | --- | --- | --- |
| `ISIC 2020` | `ISIC2020Loader` | 32 701 dermoscopic images after duplicates, melanoma against benign | `ISIC-2020/` |
| `HyperKvasir` | `HyperKvasirLoader` | 10 662 endoscopy images, 23 findings, one-vs-rest | `HyperKvasir/` |

A missing folder raises an error that says where to download the data.
`loader.images()` on any image-folder dataset returns uint8 images, classes and the table of patients or findings.

## Sound

| Registered name | Loader class | Clips | Data folder |
| --- | --- | --- | --- |
| `Speech Commands` | `SpeechCommandsLoader` | 105 829 one-second clips of 35 words, as log-mel spectrograms | `SpeechCommands/speech_commands_v0.02/` |

## MIMIC

These loaders target MIMIC-III and MIMIC-IV datasets from PhysioNet. The CSV
files are **not** included in the repository due to MIMIC licensing
restrictions — you must download and preprocess the data yourself.

The loaders look for the CSVs in this order:

1. an explicit `data_path` argument passed to the loader,
2. the `MIMIC_DATA_DIR` environment variable,
3. the default `~/datasets`.

The resolved directory must contain `MIMIC-III/` and/or `MIMIC-IV/` sub-folders
holding the preprocessed CSVs. If a file is missing the loader raises a
`FileNotFoundError` with download instructions.

## API

These datasets are registered like any other and can be loaded by name:

| Registered name | Loader class | Task |
| --- | --- | --- |
| `MIMIC-III Mortality` | `MIMICIIIMortalityLoader` | mortality (death/readmission vs discharge) |
| `MIMIC-III Sepsis` | `MIMICIIISepsisLoader` | sepsis label (2019 challenge) |
| `MIMIC-IV Ready for Discharge` | `MIMICIVReadyForDischargeLoader` | ready-for-discharge |

`MIMIC-III Mortality` accepts `complete=False` (default, imputed data) or
`complete=True` (complete-case data).

For backwards compatibility, function-based helpers returning a pre-split
`(train_dict, test_dict)` tuple are still available:
`MIMIC_III.get_mortality(seed, complete, data_path)`,
`MIMIC_III.get_sepsis(seed, data_path)`, and
`MIMIC_IV.get_ready_for_discharge(seed, data_path)`.

## Data access

MIMIC data is available through PhysioNet after completing a credentialed
access application:
- [PhysioNet MIMIC-III](https://physionet.org/content/mimiciii/)
- [PhysioNet MIMIC-IV](https://physionet.org/content/mimiciv/)

Or email Matt Clifford <matt.clifford@bristol.ac.uk> for the preprocessed CSVs.

## Usage

```python
from data_loaders import get_dataset

# Uses the default path, MIMIC_DATA_DIR, or an explicit data_path=...
loader = get_dataset('MIMIC-III Mortality', data_path='~/path/to/mimic/data')

X, y = loader.get_X(), loader.get_y()
train, test = loader.get_train_test_split()
X_train, y_train = train['X'], train['y']
X_test,  y_test  = test['X'],  test['y']
```
