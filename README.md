# toy_datasets

Python package providing a unified interface for loading synthetic and real-world toy datasets for ML experimentation.

Built around a **deep-module** philosophy: a tiny, consistent interface
(`get_dataset(name)` → `get_X()`, `get_train_test_split()`, `plot_dataset()`)
that works the same for every dataset, backed by a powerful base class that
handles splitting, balancing, scaling, dimensionality reduction and plotting for
you. The simple case stays simple, but deep customisation is there when you need
it.

## Features

- Unified API for 60+ datasets via `get_dataset(name)`
- Consistent dict format: `{'X': features, 'y': labels}`
- Built-in train/test splitting with class balance preservation
- MinMax normalization to [-1, 1] range
- Dimensionality reduction (PCA, UMAP, t-SNE)
- Classifier visualization: decision boundary shading and misclassification markers
- Train/test overlay mode with configurable test transparency
- Example-image previews for image datasets (`plot_class_samples()`)
- Terminal-based plotting (sixel/kitty protocols)
- `noise_features` and `label_noise` options add irrelevant features or flip a fraction of train labels
- `ArrayLoader(X, y)` gives in-memory arrays the same interface


## Available Datasets

**Synthetic:**
- `XOR`, `Moons`, `Blobs`, `Circles`, `Gaussian`, `Sklearn Normal`

**Classic (sklearn):**
- `Iris`, `Wine`, `Breast Cancer`

**Medical (incl. imbalanced / rare-disease):**
- `Diabetes Pima Indian`, `Heart Disease`, `Breast Cancer Wisconsin`
- `Habermans Breast Cancer`, `Chronic Kidney Disease`, `Hepatitis`
- `Parkinsons`, `Indian Liver Patient`, `Cervical Cancer`, `Arrhythmia`

**OpenML (binary, numeric, no missing values):**
- `Spambase`, `Phoneme`, `MAGIC Gamma Telescope`, `EEG Eye State`
- `Default of Credit Card Clients`, `QSAR Biodegradation`, `Bioresponse`, `Hill-Valley`
- `Steel Plates Fault`, `KC1 Software Defects`, `Blood Transfusion`, `Ozone Level 8hr`
- `Credit Card Fraud` (578:1), `Mammography` (42:1)

**OpenML (multi-class, one-vs-rest with `minority_id=`):**
- `Covertype`, `Letter Recognition`

**Image:**
- `MNIST`, `Fashion-MNIST`, `SVHN`, `EuroSAT`, `CIFAR-10`, `CIFAR-100`, `CIFAR-10N`

**Medical image (MedMNIST):**
- `PneumoniaMNIST`, `BreastMNIST`, `DermaMNIST`
- `BloodMNIST`, `PathMNIST`, `OCTMNIST`, `OrganAMNIST`, `TissueMNIST`

**Medical image (images not shipped):**
- `ISIC 2020` — melanoma against benign at its natural 56:1
- `HyperKvasir` — endoscopy findings, one-vs-rest with `positive=`
- `NIH ChestX-ray14`, `CheXpert` — multi-label, made binary with `positive=` / `negative=`; see [external_loaders](data_loaders/loaders/external_loaders/README.md)

**Sound (clips not shipped):**
- `Speech Commands` — 35 spoken words as log-mel spectrograms, with `split=` for the official validation and test lists

**Other:**
- `Banknote Authentication`, `Wheat Seeds`, `Ionosphere`
- `Sonar Rocks vs Mines`, `Abalone Gender`
- `German Credit`
- `Costcla Credit Scoring Kaggle 2011`, `Costcla Credit Scoring PAKDD 2009`
- `Costcla Direct Marketing`

`Fashion-MNIST`, `SVHN`, `CIFAR-100` and the MedMNIST sets take `split='test'` for their official test images.

List all available datasets:
```python
from data_loaders.main import AVAILABLE_DATASETS
print(list(AVAILABLE_DATASETS.keys()))
```

### Dataset Preview

The **Moons** dataset — two interleaved half-circles, a classic benchmark for non-linear classifiers:

![Moons](assets/figures/moons.png)

#### All Datasets (click to expand)
<details>
<summary><strong>Synthetic</strong></summary>

#### XOR

```
XOR Synthetic — 2D XOR-patterned binary classification (4 quadrants)

 Label Names:
    - Label 0: 0
    - Label 1: 1
    - Label 2: 2
    - Label 3: 3

 Dataset Info:
    - Number of features: 2
    - Total instances: 200
      - Class 0: 100 instances (0)
      - Class 1: 100 instances (1)
```

![XOR](assets/figures/xor.png)

#### Moons

```
Moons Synthetic — Two interleaving half-moons, non-linearly separable

 Label Names:
    - Label 0: 0
    - Label 1: 1
    - Label 2: 2
    - Label 3: 3

 Dataset Info:
    - Number of features: 2
    - Total instances: 200
      - Class 0: 100 instances (0)
      - Class 1: 100 instances (1)
```

![Moons](assets/figures/moons.png)

#### Blobs

```
Blobs Synthetic — Isotropic Gaussian blobs at random centres

 Label Names:
    - Label 0: 0
    - Label 1: 1
    - Label 2: 2
    - Label 3: 3

 Dataset Info:
    - Number of features: 2
    - Total instances: 200
      - Class 0: 100 instances (0)
      - Class 1: 100 instances (1)
```

![Blobs](assets/figures/blobs.png)

#### Circles

```
Circles Synthetic — Concentric circles, non-linearly separable

 Label Names:
    - Label 0: 0
    - Label 1: 1
    - Label 2: 2
    - Label 3: 3

 Dataset Info:
    - Number of features: 2
    - Total instances: 200
      - Class 0: 100 instances (0)
      - Class 1: 100 instances (1)
```

![Circles](assets/figures/circles.png)

#### Sklearn Normal

```
Sklearn Synthetic Classification (Normal) — Sklearn make_classification with Gaussian cluster features

 Label Names:
    - Label 0: 0
    - Label 1: 1
    - Label 2: 2
    - Label 3: 3

 Dataset Info:
    - Number of features: 20
    - Total instances: 200
      - Class 0: 102 instances (0)
      - Class 1: 98 instances (1)
```

![Sklearn Normal](assets/figures/sklearn_normal.png)

#### Gaussian

```
Gaussian Synthetic — Multi-class overlapping Gaussian distributions

 Feature Names:
    - Feature 0: Feature 1
    - Feature 1: Feature 2

 Label Names:
    - Label 0: Class 0
    - Label 1: Class 1

 Dataset Info:
    - Number of features: 2
    - Total instances: 200
      - Class 0: 100 instances (Class 0)
      - Class 1: 100 instances (Class 1)
```

![Gaussian](assets/figures/gaussian.png)

</details>

<details>
<summary><strong>Classic (sklearn)</strong></summary>

#### Iris

```
Iris — Fisher's iris flower classification — 3 species, 4 morphological features

 Feature Names:
    - Feature 0: sepal length (cm)
    - Feature 1: sepal width (cm)
    - Feature 2: petal length (cm)
    - Feature 3: petal width (cm)

 Label Names:
    - Label 0: setosa and virginica
    - Label 1: versicolor

 Dataset Info:
    - Number of features: 4
    - Total instances: 150
      - Class 0: 100 instances (setosa and virginica)
      - Class 1: 50 instances (versicolor)
```

![Iris](assets/figures/iris.png)

#### Wine

```
Wine — Wine cultivar classification from chemical analysis — 3 classes, 13 features

 Feature Names:
    - Feature 0: alcohol
    - Feature 1: malic_acid
    - Feature 2: ash
    - Feature 3: alcalinity_of_ash
    - Feature 4: magnesium
    - Feature 5: total_phenols
    - Feature 6: flavanoids
    - Feature 7: nonflavanoid_phenols
    - Feature 8: proanthocyanins
    - Feature 9: color_intensity
    - Feature 10: hue
    - Feature 11: od280/od315_of_diluted_wines
    - Feature 12: proline

 Label Names:
    - Label 0: class_0
    - Label 1: class_1 and class_2

 Dataset Info:
    - Number of features: 13
    - Total instances: 178
      - Class 0: 59 instances (class_0)
      - Class 1: 119 instances (class_1 and class_2)
```

![Wine](assets/figures/wine.png)

#### Breast Cancer

```
Breast Cancer — Digitised FNA cell-nuclei features — binary malignant/benign, 30 features

 Feature Names:
    - Feature 0: mean radius
    - Feature 1: mean texture
    - Feature 2: mean perimeter
    - Feature 3: mean area
    - Feature 4: mean smoothness
    - Feature 5: mean compactness
    - Feature 6: mean concavity
    - Feature 7: mean concave points
    - Feature 8: mean symmetry
    - Feature 9: mean fractal dimension
    - Feature 10: radius error
    - Feature 11: texture error
    - Feature 12: perimeter error
    - Feature 13: area error
    - Feature 14: smoothness error
    - Feature 15: compactness error
    - Feature 16: concavity error
    - Feature 17: concave points error
    - Feature 18: symmetry error
    - Feature 19: fractal dimension error
    - ... (10 more features)

 Label Names:
    - Label 0: benign
    - Label 1: malignant

 Dataset Info:
    - Number of features: 30
    - Total instances: 569
      - Class 0: 357 instances (benign)
      - Class 1: 212 instances (malignant)
```

![Breast Cancer](assets/figures/breast_cancer.png)

</details>

<details>
<summary><strong>Medical</strong></summary>

#### Diabetes Pima Indian

```
Diabetes Pima Indians — Pima Indians 8 clinical indicators for diabetes onset — binary

 Feature Names:
    - Feature 0: Pregnancies
    - Feature 1: Glucose
    - Feature 2: BloodPressure
    - Feature 3: SkinThickness
    - Feature 4: Insulin
    - Feature 5: BMI
    - Feature 6: DiabetesPedigreeFunction
    - Feature 7: Age

 Label Names:
    - Label 0: No Diabetes
    - Label 1: Diabetes

 Dataset Info:
    - Number of features: 8
    - Total instances: 768
      - Class 0: 500 instances (No Diabetes)
      - Class 1: 268 instances (Diabetes)
```

![Diabetes Pima Indian](assets/figures/diabetes_pima_indian.png)

#### Heart Disease

```
Heart Disease — Cleveland Clinic ECG/clinical indicators for heart disease — binary

 Label Names:
    - Label 0: no heart disease
    - Label 1: heart disease

 Dataset Info:
    - Number of features: 11
    - Total instances: 212
      - Class 0: 164 instances (no heart disease)
      - Class 1: 48 instances (heart disease)
```

![Heart Disease](assets/figures/heart_disease.png)

#### Breast Cancer Wisconsin

```
Wisconsin Breast Cancer — Cell nucleus features for malignant/benign breast cancer classification — binary

 Feature Names:
    - Feature 0: radius1
    - Feature 1: texture1
    - Feature 2: perimeter1
    - Feature 3: area1
    - Feature 4: smoothness1
    - Feature 5: compactness1
    - Feature 6: concavity1
    - Feature 7: concave_points1
    - Feature 8: symmetry1
    - Feature 9: fractal_dimension1
    - Feature 10: radius2
    - Feature 11: texture2
    - Feature 12: perimeter2
    - Feature 13: area2
    - Feature 14: smoothness2
    - Feature 15: compactnes2
    - Feature 16: concavity2
    - Feature 17: concave_points2
    - Feature 18: symmetry2
    - Feature 19: fractal_dimension2
    - ... (10 more features)

 Label Names:
    - Label 0: Benign
    - Label 1: Malignant

 Dataset Info:
    - Number of features: 30
    - Total instances: 569
      - Class 0: 357 instances (Benign)
      - Class 1: 212 instances (Malignant)
```

![Breast Cancer Wisconsin](assets/figures/breast_cancer_wisconsin.png)

#### Habermans Breast Cancer

```
Habermans Breast Cancer — Post-operative survival of breast cancer patients (1958-1970) — binary

 Feature Names:
    - Feature 0: Age
    - Feature 1: Operation_Year
    - Feature 2: Positive_Aux_Nodes

 Label Names:
    - Label 0: survived 5 years or longer
    - Label 1: died within 5 year

 Dataset Info:
    - Number of features: 3
    - Total instances: 306
      - Class 0: 225 instances (survived 5 years or longer)
      - Class 1: 81 instances (died within 5 year)
```

![Habermans Breast Cancer](assets/figures/habermans_breast_cancer.png)

#### Chronic Kidney Disease

```
Chronic Kidney Disease — Clinical indicators for chronic kidney disease detection — binary

 Feature Names:
    - Feature 0: age
    - Feature 1: blood pressure
    - Feature 2: specific gravity
    - Feature 3: pus cell
    - Feature 4: pus cell clumps
    - Feature 5: bacteria
    - Feature 6: blood urea
    - Feature 7: serum creatinine
    - Feature 8: hemoglobin
    - Feature 9: hypertension
    - Feature 10: diabetes mellitus
    - Feature 11: coronary artery disease
    - Feature 12: appetite
    - Feature 13: pedal edema
    - Feature 14: anemia

 Label Names:
    - Label 0: Chronic Kidney Disease
    - Label 1: Not Chronic Kidney Disease

 Dataset Info:
    - Number of features: 15
    - Total instances: 268
      - Class 0: 121 instances (Chronic Kidney Disease)
      - Class 1: 147 instances (Not Chronic Kidney Disease)
```

![Chronic Kidney Disease](assets/figures/chronic_kidney_disease.png)

#### Hepatitis

```
Hepatitis — Clinical features for hepatitis patient survival prediction — binary

 Feature Names:
    - Feature 0: AGE
    - Feature 1: SEX
    - Feature 2: STEROID
    - Feature 3: ANTIVIRALS
    - Feature 4: FATIGUE
    - Feature 5: MALAISE
    - Feature 6: ANOREXIA
    - Feature 7: LIVERBIG
    - Feature 8: LIVERFIRM
    - Feature 9: SPLEENPALPABLE
    - Feature 10: SPIDERS
    - Feature 11: ASCITES
    - Feature 12: VARICES
    - Feature 13: BILIRUBIN
    - Feature 14: SGOT
    - Feature 15: HISTOLOGY

 Label Names:
    - Label 0: Survived
    - Label 1: Died

 Dataset Info:
    - Number of features: 16
    - Total instances: 137
      - Class 0: 111 instances (Survived)
      - Class 1: 26 instances (Died)
```

![Hepatitis](assets/figures/hepatitis.png)

#### Parkinsons

```
Parkinsons — Biomedical voice measures for Parkinson's disease diagnosis — binary

 Feature Names:
    - Feature 0: MDVP:Fo
    - Feature 1: MDVP:Fhi
    - Feature 2: MDVP:Flo
    - Feature 3: MDVP:Jitter
    - Feature 4: MDVP:Jitter
    - Feature 5: MDVP:RAP
    - Feature 6: MDVP:PPQ
    - Feature 7: Jitter:DDP
    - Feature 8: MDVP:Shimmer
    - Feature 9: MDVP:Shimmer
    - Feature 10: Shimmer:APQ3
    - Feature 11: Shimmer:APQ5
    - Feature 12: MDVP:APQ
    - Feature 13: Shimmer:DDA
    - Feature 14: NHR
    - Feature 15: HNR
    - Feature 16: RPDE
    - Feature 17: DFA
    - Feature 18: spread1
    - Feature 19: spread2
    - ... (2 more features)

 Label Names:
    - Label 0: Healthy
    - Label 1: Parkinson's

 Dataset Info:
    - Number of features: 22
    - Total instances: 195
      - Class 0: 48 instances (Healthy)
      - Class 1: 147 instances (Parkinson's)
```

![Parkinsons](assets/figures/parkinsons.png)

#### Indian Liver Patient

```
Indian Liver Patient — Blood/enzyme test results for liver disease detection — binary

 Feature Names:
    - Feature 0: Age
    - Feature 1: Gender
    - Feature 2: TB
    - Feature 3: DB
    - Feature 4: Alkphos
    - Feature 5: Sgpt
    - Feature 6: Sgot
    - Feature 7: TP
    - Feature 8: ALB
    - Feature 9: A/G Ratio

 Label Names:
    - Label 0: No liver disease
    - Label 1: Liver disease

 Dataset Info:
    - Number of features: 10
    - Total instances: 583
      - Class 0: 167 instances (No liver disease)
      - Class 1: 416 instances (Liver disease)
```

![Indian Liver Patient](assets/figures/indian_liver_patient.png)

#### Cervical Cancer

```
Cervical Cancer — Risk factors and test results for cervical cancer biopsy prediction — binary

 Feature Names:
    - Feature 0: Age
    - Feature 1: Number of sexual partners
    - Feature 2: First sexual intercourse
    - Feature 3: Num of pregnancies
    - Feature 4: Smokes
    - Feature 5: Smokes (years)
    - Feature 6: Smokes (packs/year)
    - Feature 7: Hormonal Contraceptives
    - Feature 8: Hormonal Contraceptives (years)
    - Feature 9: IUD
    - Feature 10: IUD (years)
    - Feature 11: STDs
    - Feature 12: STDs (number)
    - Feature 13: STDs:condylomatosis
    - Feature 14: STDs:cervical condylomatosis
    - Feature 15: STDs:vaginal condylomatosis
    - Feature 16: STDs:vulvo-perineal condylomatosis
    - Feature 17: STDs:syphilis
    - Feature 18: STDs:pelvic inflammatory disease
    - Feature 19: STDs:genital herpes
    - ... (12 more features)

 Label Names:
    - Label 0: Healthy
    - Label 1: Cervical cancer

 Dataset Info:
    - Number of features: 32
    - Total instances: 858
      - Class 0: 803 instances (Healthy)
      - Class 1: 55 instances (Cervical cancer)
```

![Cervical Cancer](assets/figures/cervical_cancer.png)

#### Arrhythmia

```
Arrhythmia — ECG-derived features across cardiac arrhythmia classes (279 features)

 Label Names:
    - Label 0: Normal
    - Label 1: Arrhythmia

 Dataset Info:
    - Number of features: 279
    - Total instances: 452
      - Class 0: 245 instances (Normal)
      - Class 1: 207 instances (Arrhythmia)
```

![Arrhythmia](assets/figures/arrhythmia.png)

#### Thyroid Sick

```
Thyroid Sick — Clinical and lab measurements for thyroid disorder detection — binary

 Feature Names:
    - Feature 0: age
    - Feature 1: sex
    - Feature 2: on_thyroxine
    - Feature 3: query_on_thyroxine
    - Feature 4: on_antithyroid_medication
    - Feature 5: sick
    - Feature 6: pregnant
    - Feature 7: thyroid_surgery
    - Feature 8: I131_treatment
    - Feature 9: query_hypothyroid
    - Feature 10: query_hyperthyroid
    - Feature 11: lithium
    - Feature 12: goitre
    - Feature 13: tumor
    - Feature 14: hypopituitary
    - Feature 15: psych
    - Feature 16: TSH_measured
    - Feature 17: TSH
    - Feature 18: T3_measured
    - Feature 19: T3
    - ... (8 more features)

 Label Names:
    - Label 0: negative
    - Label 1: sick

 Dataset Info:
    - Number of features: 28
    - Total instances: 2800
      - Class 0: 2629 instances (negative)
      - Class 1: 171 instances (sick)
```

![Thyroid Sick](assets/figures/thyroid_sick.png)

#### Stroke Prediction

```
Stroke — Patient clinical and demographic data for stroke prediction — binary

 Feature Names:
    - Feature 0: gender
    - Feature 1: age
    - Feature 2: hypertension
    - Feature 3: heart_disease
    - Feature 4: ever_married
    - Feature 5: work_type
    - Feature 6: Residence_type
    - Feature 7: avg_glucose_level
    - Feature 8: bmi
    - Feature 9: smoking_status

 Label Names:
    - Label 0: No stroke
    - Label 1: Stroke

 Dataset Info:
    - Number of features: 10
    - Total instances: 5110
      - Class 0: 4861 instances (No stroke)
      - Class 1: 249 instances (Stroke)
```

![Stroke Prediction](assets/figures/stroke_prediction.png)

#### Framingham CHD

```
Framingham — 10-year coronary heart disease risk — Framingham Heart Study, binary

 Feature Names:
    - Feature 0: male
    - Feature 1: age
    - Feature 2: education
    - Feature 3: currentSmoker
    - Feature 4: cigsPerDay
    - Feature 5: BPMeds
    - Feature 6: prevalentStroke
    - Feature 7: prevalentHyp
    - Feature 8: diabetes
    - Feature 9: totChol
    - Feature 10: sysBP
    - Feature 11: diaBP
    - Feature 12: BMI
    - Feature 13: heartRate
    - Feature 14: glucose

 Label Names:
    - Label 0: No CHD
    - Label 1: CHD within 10yr

 Dataset Info:
    - Number of features: 15
    - Total instances: 4240
      - Class 0: 3596 instances (No CHD)
      - Class 1: 644 instances (CHD within 10yr)
```

![Framingham CHD](assets/figures/framingham_chd.png)

#### Thoracic Surgery

```
Thoracic Surgery — Pre-op features for post-thoracotomy survival prediction — binary

 Feature Names:
    - Feature 0: DGN
    - Feature 1: PRE4
    - Feature 2: PRE5
    - Feature 3: PRE6
    - Feature 4: PRE7
    - Feature 5: PRE8
    - Feature 6: PRE9
    - Feature 7: PRE10
    - Feature 8: PRE11
    - Feature 9: PRE14
    - Feature 10: PRE17
    - Feature 11: PRE19
    - Feature 12: PRE25
    - Feature 13: PRE30
    - Feature 14: PRE32
    - Feature 15: AGE

 Label Names:
    - Label 0: Survived
    - Label 1: Died within 1yr

 Dataset Info:
    - Number of features: 16
    - Total instances: 470
      - Class 0: 400 instances (Survived)
      - Class 1: 70 instances (Died within 1yr)
```

![Thoracic Surgery](assets/figures/thoracic_surgery.png)

#### SPECTF Heart

```
SPECTF Heart — SPECT cardiac imaging features for heart disease diagnosis — binary

 Feature Names:
    - Feature 0: F1R
    - Feature 1: F1S
    - Feature 2: F2R
    - Feature 3: F2S
    - Feature 4: F3R
    - Feature 5: F3S
    - Feature 6: F4R
    - Feature 7: F4S
    - Feature 8: F5R
    - Feature 9: F5S
    - Feature 10: F6R
    - Feature 11: F6S
    - Feature 12: F7R
    - Feature 13: F7S
    - Feature 14: F8R
    - Feature 15: F8S
    - Feature 16: F9R
    - Feature 17: F9S
    - Feature 18: F10R
    - Feature 19: F10S
    - ... (24 more features)

 Label Names:
    - Label 0: Normal
    - Label 1: Abnormal

 Dataset Info:
    - Number of features: 44
    - Total instances: 267
      - Class 0: 55 instances (Normal)
      - Class 1: 212 instances (Abnormal)
```

![SPECTF Heart](assets/figures/spectf_heart.png)

#### Heart Failure

```
Heart Failure — Clinical records for heart failure event survival prediction — binary

 Feature Names:
    - Feature 0: age
    - Feature 1: anaemia
    - Feature 2: creatinine_phosphokinase
    - Feature 3: diabetes
    - Feature 4: ejection_fraction
    - Feature 5: high_blood_pressure
    - Feature 6: platelets
    - Feature 7: serum_creatinine
    - Feature 8: serum_sodium
    - Feature 9: sex
    - Feature 10: smoking
    - Feature 11: time

 Label Names:
    - Label 0: Survived
    - Label 1: Died

 Dataset Info:
    - Number of features: 12
    - Total instances: 299
      - Class 0: 203 instances (Survived)
      - Class 1: 96 instances (Died)
```

![Heart Failure](assets/figures/heart_failure.png)

#### Mammographic Mass

```
Mammographic Mass — Mammography BI-RADS attributes and patient age for mass malignancy — binary

 Feature Names:
    - Feature 0: BI-RADS
    - Feature 1: Age
    - Feature 2: Shape
    - Feature 3: Margin
    - Feature 4: Density

 Label Names:
    - Label 0: Benign
    - Label 1: Malignant

 Dataset Info:
    - Number of features: 5
    - Total instances: 961
      - Class 0: 516 instances (Benign)
      - Class 1: 445 instances (Malignant)
```

![Mammographic Mass](assets/figures/mammographic_mass.png)

#### Breast Cancer Prognostic

```
Breast Cancer Prognostic — FNA features for breast cancer recurrence prediction — binary

 Feature Names:
    - Feature 0: Time
    - Feature 1: radius1
    - Feature 2: texture1
    - Feature 3: perimeter1
    - Feature 4: area1
    - Feature 5: smoothness1
    - Feature 6: compactness1
    - Feature 7: concavity1
    - Feature 8: concave_points1
    - Feature 9: symmetry1
    - Feature 10: fractal_dimension1
    - Feature 11: radius2
    - Feature 12: texture2
    - Feature 13: perimeter2
    - Feature 14: area2
    - Feature 15: smoothness2
    - Feature 16: compactness2
    - Feature 17: concavity2
    - Feature 18: concave_points2
    - Feature 19: symmetry2
    - ... (13 more features)

 Label Names:
    - Label 0: Non-recurrent
    - Label 1: Recurrent

 Dataset Info:
    - Number of features: 33
    - Total instances: 198
      - Class 0: 151 instances (Non-recurrent)
      - Class 1: 47 instances (Recurrent)
```

![Breast Cancer Prognostic](assets/figures/breast_cancer_prognostic.png)

#### Breast Cancer Coimbra

```
Breast Cancer Coimbra — Anthropometric and blood biomarkers for breast cancer diagnosis — binary

 Feature Names:
    - Feature 0: Age
    - Feature 1: BMI
    - Feature 2: Glucose
    - Feature 3: Insulin
    - Feature 4: HOMA
    - Feature 5: Leptin
    - Feature 6: Adiponectin
    - Feature 7: Resistin
    - Feature 8: MCP.1

 Label Names:
    - Label 0: Healthy control
    - Label 1: Patient

 Dataset Info:
    - Number of features: 9
    - Total instances: 116
      - Class 0: 52 instances (Healthy control)
      - Class 1: 64 instances (Patient)
```

![Breast Cancer Coimbra](assets/figures/breast_cancer_coimbra.png)

#### HCC Survival

```
HCC Survival — Hepatocellular carcinoma patient survival from clinical features — binary

 Feature Names:
    - Feature 0: Gender
    - Feature 1: Symptoms
    - Feature 2: Alcohol
    - Feature 3: HBsAg
    - Feature 4: HBeAg
    - Feature 5: HBcAb
    - Feature 6: HCVAb
    - Feature 7: Cirrhosis
    - Feature 8: Endemic
    - Feature 9: Smoking
    - Feature 10: Diabetes
    - Feature 11: Obesity
    - Feature 12: Hemochromatosis
    - Feature 13: AHT
    - Feature 14: CRI
    - Feature 15: HIV
    - Feature 16: NASH
    - Feature 17: Varices
    - Feature 18: Splenomegaly
    - Feature 19: PHT
    - ... (29 more features)

 Label Names:
    - Label 0: Lives
    - Label 1: Dies

 Dataset Info:
    - Number of features: 49
    - Total instances: 165
      - Class 0: 102 instances (Lives)
      - Class 1: 63 instances (Dies)
```

![HCC Survival](assets/figures/hcc_survival.png)

#### Z-Alizadeh Sani CAD

```
Z-Alizadeh Sani CAD — Coronary artery disease diagnosis from clinical features — binary

 Feature Names:
    - Feature 0: Age
    - Feature 1: Weight
    - Feature 2: Length
    - Feature 3: Sex
    - Feature 4: BMI
    - Feature 5: DM
    - Feature 6: HTN
    - Feature 7: Current Smoker
    - Feature 8: EX-Smoker
    - Feature 9: FH
    - Feature 10: Obesity
    - Feature 11: CRF
    - Feature 12: CVA
    - Feature 13: Airway disease
    - Feature 14: Thyroid Disease
    - Feature 15: CHF
    - Feature 16: DLP
    - Feature 17: BP
    - Feature 18: PR
    - Feature 19: Edema
    - ... (35 more features)

 Label Names:
    - Label 0: Normal
    - Label 1: CAD

 Dataset Info:
    - Number of features: 55
    - Total instances: 303
      - Class 0: 87 instances (Normal)
      - Class 1: 216 instances (CAD)
```

![Z-Alizadeh Sani CAD](assets/figures/z-alizadeh_sani_cad.png)

</details>

<details>
<summary><strong>Other</strong></summary>

#### Banknote Authentication

```
Banknote Authentication — Wavelet-transform features from banknote images — binary authentic/forged

 Feature Names:
    - Feature 0: variance of Wavelet Transformed image
    - Feature 1: skewness of Wavelet Transformed image
    - Feature 2: curtosis of Wavelet Transformed image
    - Feature 3: entropy of image

 Label Names:
    - Label 0: Authentic
    - Label 1: Counterfeit

 Dataset Info:
    - Number of features: 4
    - Total instances: 1372
      - Class 0: 762 instances (Authentic)
      - Class 1: 610 instances (Counterfeit)
```

![Banknote Authentication](assets/figures/banknote_authentication.png)

#### Wheat Seeds

```
Wheat Seeds — Geometric grain measurements for wheat variety classification — 3 classes

 Feature Names:
    - Feature 0: area
    - Feature 1: perimeter
    - Feature 2: compactness
    - Feature 3: length of kernel
    - Feature 4: width of kernel
    - Feature 5: asymmetry coefficient
    - Feature 6: length of kernel groove

 Label Names:
    - Label 0: Rosa or Canadian
    - Label 1: Kama

 Dataset Info:
    - Number of features: 7
    - Total instances: 210
      - Class 0: 140 instances (Rosa or Canadian)
      - Class 1: 70 instances (Kama)
```

![Wheat Seeds](assets/figures/wheat_seeds.png)

#### Ionosphere

```
Ionosphere — Radar signal classification for ionosphere quality — binary

 Feature Names:
    - Feature 0: Pulse 1 real
    - Feature 1: Pulse 1 imaginary
    - Feature 2: Pulse 2 real
    - Feature 3: Pulse 2 imaginary
    - Feature 4: Pulse 3 real
    - Feature 5: Pulse 3 imaginary
    - Feature 6: Pulse 4 real
    - Feature 7: Pulse 4 imaginary
    - Feature 8: Pulse 5 real
    - Feature 9: Pulse 5 imaginary
    - Feature 10: Pulse 6 real
    - Feature 11: Pulse 6 imaginary
    - Feature 12: Pulse 7 real
    - Feature 13: Pulse 7 imaginary
    - Feature 14: Pulse 8 real
    - Feature 15: Pulse 8 imaginary
    - Feature 16: Pulse 9 real
    - Feature 17: Pulse 9 imaginary
    - Feature 18: Pulse 10 real
    - Feature 19: Pulse 10 imaginary
    - ... (14 more features)

 Label Names:
    - Label 0: bad
    - Label 1: good

 Dataset Info:
    - Number of features: 34
    - Total instances: 351
      - Class 0: 126 instances (bad)
      - Class 1: 225 instances (good)
```

![Ionosphere](assets/figures/ionosphere.png)

#### Sonar Rocks vs Mines

```
Sonar Rocks vs Mines — Sonar frequency-response features for rock/mine classification — binary

 Feature Names:
    - Feature 0: 0
    - Feature 1: 1
    - Feature 2: 2
    - Feature 3: 3
    - Feature 4: 4
    - Feature 5: 5
    - Feature 6: 6
    - Feature 7: 7
    - Feature 8: 8
    - Feature 9: 9
    - Feature 10: 10
    - Feature 11: 11
    - Feature 12: 12
    - Feature 13: 13
    - Feature 14: 14
    - Feature 15: 15
    - Feature 16: 16
    - Feature 17: 17
    - Feature 18: 18
    - Feature 19: 19
    - ... (40 more features)

 Label Names:
    - Label 0: Rock
    - Label 1: Mine

 Dataset Info:
    - Number of features: 60
    - Total instances: 208
      - Class 0: 97 instances (Rock)
      - Class 1: 111 instances (Mine)
```

![Sonar Rocks vs Mines](assets/figures/sonar_rocks_vs_mines.png)

#### Abalone Gender

```
Abalone Gender — Physical measurements for abalone sex classification — 3 classes

 Feature Names:
    - Feature 0: Length
    - Feature 1: Diameter
    - Feature 2: Height
    - Feature 3: Whole weight
    - Feature 4: Shucked weight
    - Feature 5: Viscera weight
    - Feature 6: Shell weight
    - Feature 7: Rings

 Label Names:
    - Label 0: Male
    - Label 1: Female

 Dataset Info:
    - Number of features: 8
    - Total instances: 2835
      - Class 0: 1528 instances (Male)
      - Class 1: 1307 instances (Female)
```

![Abalone Gender](assets/figures/abalone_gender.png)

</details>

<details>
<summary><strong>OpenML</strong></summary>

#### Spambase

```
Spambase — Word and character frequencies of emails — spam vs ham

 Feature Names:
    - Feature 0: word_freq_make
    - Feature 1: word_freq_address
    - Feature 2: word_freq_all
    - Feature 3: word_freq_3d
    - Feature 4: word_freq_our
    - Feature 5: word_freq_over
    - Feature 6: word_freq_remove
    - Feature 7: word_freq_internet
    - Feature 8: word_freq_order
    - Feature 9: word_freq_mail
    - Feature 10: word_freq_receive
    - Feature 11: word_freq_will
    - Feature 12: word_freq_people
    - Feature 13: word_freq_report
    - Feature 14: word_freq_addresses
    - Feature 15: word_freq_free
    - Feature 16: word_freq_business
    - Feature 17: word_freq_email
    - Feature 18: word_freq_you
    - Feature 19: word_freq_credit
    - ... (37 more features)

 Label Names:
    - Label 0: Ham
    - Label 1: Spam

 Dataset Info:
    - Number of features: 57
    - Total instances: 4601
      - Class 0: 2788 instances (Ham)
      - Class 1: 1813 instances (Spam)
```

![Spambase](assets/figures/spambase.png)

#### Phoneme

```
Phoneme — Five harmonic amplitudes of spoken vowels — nasal vs oral

 Feature Names:
    - Feature 0: V1
    - Feature 1: V2
    - Feature 2: V3
    - Feature 3: V4
    - Feature 4: V5

 Label Names:
    - Label 0: Nasal
    - Label 1: Oral

 Dataset Info:
    - Number of features: 5
    - Total instances: 5404
      - Class 0: 3818 instances (Nasal)
      - Class 1: 1586 instances (Oral)
```

![Phoneme](assets/figures/phoneme.png)

#### MAGIC Gamma Telescope

```
MAGIC Gamma Telescope — Cherenkov telescope image moments — gamma signal vs hadron background

 Feature Names:
    - Feature 0: fLength:
    - Feature 1: fWidth:
    - Feature 2: fSize:
    - Feature 3: fConc:
    - Feature 4: fConc1:
    - Feature 5: fAsym:
    - Feature 6: fM3Long:
    - Feature 7: fM3Trans:
    - Feature 8: fAlpha:
    - Feature 9: fDist:

 Label Names:
    - Label 0: Gamma
    - Label 1: Hadron

 Dataset Info:
    - Number of features: 10
    - Total instances: 19020
      - Class 0: 12332 instances (Gamma)
      - Class 1: 6688 instances (Hadron)
```

![MAGIC Gamma Telescope](assets/figures/magic_gamma_telescope.png)

#### EEG Eye State

```
EEG Eye State — 14-channel EEG readings — eyes open vs closed

 Feature Names:
    - Feature 0: V1
    - Feature 1: V2
    - Feature 2: V3
    - Feature 3: V4
    - Feature 4: V5
    - Feature 5: V6
    - Feature 6: V7
    - Feature 7: V8
    - Feature 8: V9
    - Feature 9: V10
    - Feature 10: V11
    - Feature 11: V12
    - Feature 12: V13
    - Feature 13: V14

 Label Names:
    - Label 0: Eyes open
    - Label 1: Eyes closed

 Dataset Info:
    - Number of features: 14
    - Total instances: 14980
      - Class 0: 8257 instances (Eyes open)
      - Class 1: 6723 instances (Eyes closed)
```

![EEG Eye State](assets/figures/eeg_eye_state.png)

#### Default of Credit Card Clients

```
Default of Credit Card Clients — Taiwanese credit card payment history — default next month

 Feature Names:
    - Feature 0: x1
    - Feature 1: x2
    - Feature 2: x3
    - Feature 3: x4
    - Feature 4: x5
    - Feature 5: x6
    - Feature 6: x7
    - Feature 7: x8
    - Feature 8: x9
    - Feature 9: x10
    - Feature 10: x11
    - Feature 11: x12
    - Feature 12: x13
    - Feature 13: x14
    - Feature 14: x15
    - Feature 15: x16
    - Feature 16: x17
    - Feature 17: x18
    - Feature 18: x19
    - Feature 19: x20
    - ... (3 more features)

 Label Names:
    - Label 0: No default
    - Label 1: Default

 Dataset Info:
    - Number of features: 23
    - Total instances: 30000
      - Class 0: 23364 instances (No default)
      - Class 1: 6636 instances (Default)
```

![Default of Credit Card Clients](assets/figures/default_of_credit_card_clients.png)

#### QSAR Biodegradation

```
QSAR Biodegradation — Molecular descriptors of chemicals — ready biodegradability

 Feature Names:
    - Feature 0: V1
    - Feature 1: V2
    - Feature 2: V3
    - Feature 3: V4
    - Feature 4: V5
    - Feature 5: V6
    - Feature 6: V7
    - Feature 7: V8
    - Feature 8: V9
    - Feature 9: V10
    - Feature 10: V11
    - Feature 11: V12
    - Feature 12: V13
    - Feature 13: V14
    - Feature 14: V15
    - Feature 15: V16
    - Feature 16: V17
    - Feature 17: V18
    - Feature 18: V19
    - Feature 19: V20
    - ... (21 more features)

 Label Names:
    - Label 0: Not biodegradable
    - Label 1: Ready biodegradable

 Dataset Info:
    - Number of features: 41
    - Total instances: 1055
      - Class 0: 699 instances (Not biodegradable)
      - Class 1: 356 instances (Ready biodegradable)
```

![QSAR Biodegradation](assets/figures/qsar_biodegradation.png)

#### Bioresponse

```
Bioresponse — 1776 molecular descriptors — biological response, high-dimensional

 Feature Names:
    - Feature 0: D1
    - Feature 1: D2
    - Feature 2: D3
    - Feature 3: D4
    - Feature 4: D5
    - Feature 5: D6
    - Feature 6: D7
    - Feature 7: D8
    - Feature 8: D9
    - Feature 9: D10
    - Feature 10: D11
    - Feature 11: D12
    - Feature 12: D13
    - Feature 13: D14
    - Feature 14: D15
    - Feature 15: D16
    - Feature 16: D17
    - Feature 17: D18
    - Feature 18: D19
    - Feature 19: D20
    - ... (1756 more features)

 Label Names:
    - Label 0: Response
    - Label 1: No response

 Dataset Info:
    - Number of features: 1776
    - Total instances: 3751
      - Class 0: 2034 instances (Response)
      - Class 1: 1717 instances (No response)
```

![Bioresponse](assets/figures/bioresponse.png)

#### Hill-Valley

```
Hill-Valley — 100-point noiseless series — hill vs valley shape

 Feature Names:
    - Feature 0: V1
    - Feature 1: V2
    - Feature 2: V3
    - Feature 3: V4
    - Feature 4: V5
    - Feature 5: V6
    - Feature 6: V7
    - Feature 7: V8
    - Feature 8: V9
    - Feature 9: V10
    - Feature 10: V11
    - Feature 11: V12
    - Feature 12: V13
    - Feature 13: V14
    - Feature 14: V15
    - Feature 15: V16
    - Feature 16: V17
    - Feature 17: V18
    - Feature 18: V19
    - Feature 19: V20
    - ... (80 more features)

 Label Names:
    - Label 0: Valley
    - Label 1: Hill

 Dataset Info:
    - Number of features: 100
    - Total instances: 1212
      - Class 0: 606 instances (Valley)
      - Class 1: 606 instances (Hill)
```

![Hill-Valley](assets/figures/hill-valley.png)

#### Steel Plates Fault

```
Steel Plates Fault — Geometric and luminosity features of steel plate faults — other vs named type

 Feature Names:
    - Feature 0: V1
    - Feature 1: V2
    - Feature 2: V3
    - Feature 3: V4
    - Feature 4: V5
    - Feature 5: V6
    - Feature 6: V7
    - Feature 7: V8
    - Feature 8: V9
    - Feature 9: V10
    - Feature 10: V11
    - Feature 11: V12
    - Feature 12: V13
    - Feature 13: V14
    - Feature 14: V15
    - Feature 15: V16
    - Feature 16: V17
    - Feature 17: V18
    - Feature 18: V19
    - Feature 19: V20
    - ... (7 more features)

 Label Names:
    - Label 0: Named fault
    - Label 1: Other fault

 Dataset Info:
    - Number of features: 27
    - Total instances: 1941
      - Class 0: 1268 instances (Named fault)
      - Class 1: 673 instances (Other fault)
```

![Steel Plates Fault](assets/figures/steel_plates_fault.png)

#### KC1 Software Defects

```
KC1 Software Defects — McCabe and Halstead code metrics of NASA modules — defect prediction

 Feature Names:
    - Feature 0: loc
    - Feature 1: v(g)
    - Feature 2: ev(g)
    - Feature 3: iv(g)
    - Feature 4: n
    - Feature 5: v
    - Feature 6: l
    - Feature 7: d
    - Feature 8: i
    - Feature 9: e
    - Feature 10: b
    - Feature 11: t
    - Feature 12: lOCode
    - Feature 13: lOComment
    - Feature 14: lOBlank
    - Feature 15: locCodeAndComment
    - Feature 16: uniq_Op
    - Feature 17: uniq_Opnd
    - Feature 18: total_Op
    - Feature 19: total_Opnd
    - ... (1 more features)

 Label Names:
    - Label 0: No defect
    - Label 1: Defect

 Dataset Info:
    - Number of features: 21
    - Total instances: 2109
      - Class 0: 1783 instances (No defect)
      - Class 1: 326 instances (Defect)
```

![KC1 Software Defects](assets/figures/kc1_software_defects.png)

#### Blood Transfusion

```
Blood Transfusion — Donor recency, frequency and volume — donated in March 2007

 Feature Names:
    - Feature 0: V1
    - Feature 1: V2
    - Feature 2: V3
    - Feature 3: V4

 Label Names:
    - Label 0: No donation
    - Label 1: Donated

 Dataset Info:
    - Number of features: 4
    - Total instances: 748
      - Class 0: 570 instances (No donation)
      - Class 1: 178 instances (Donated)
```

![Blood Transfusion](assets/figures/blood_transfusion.png)

#### Ozone Level 8hr

```
Ozone Level 8hr — Weather measurements — 8-hour ozone alert days, highly imbalanced

 Feature Names:
    - Feature 0: V1
    - Feature 1: V2
    - Feature 2: V3
    - Feature 3: V4
    - Feature 4: V5
    - Feature 5: V6
    - Feature 6: V7
    - Feature 7: V8
    - Feature 8: V9
    - Feature 9: V10
    - Feature 10: V11
    - Feature 11: V12
    - Feature 12: V13
    - Feature 13: V14
    - Feature 14: V15
    - Feature 15: V16
    - Feature 16: V17
    - Feature 17: V18
    - Feature 18: V19
    - Feature 19: V20
    - ... (52 more features)

 Label Names:
    - Label 0: Normal day
    - Label 1: Ozone day

 Dataset Info:
    - Number of features: 72
    - Total instances: 2534
      - Class 0: 2374 instances (Normal day)
      - Class 1: 160 instances (Ozone day)
```

![Ozone Level 8hr](assets/figures/ozone_level_8hr.png)

</details>

<details>
<summary><strong>Image</strong></summary>

#### MNIST

```
MNIST — Handwritten digit recognition — 28×28 greyscale, 10 classes

 Label Names:
    - Label 0: Other digits
    - Label 1: Digit 0

 Dataset Info:
    - Number of features: 784
    - Total instances: 3000
      - Class 0: 2715 instances (Other digits)
      - Class 1: 285 instances (Digit 0)
```

![MNIST](assets/figures/mnist.png)

#### Fashion-MNIST

```
Fashion-MNIST — Clothing item recognition — 28×28 greyscale, 10 categories (Zalando)

 Label Names:
    - Label 0: Other classes
    - Label 1: T-shirt/top

 Dataset Info:
    - Number of features: 784
    - Total instances: 3000
      - Class 0: 2718 instances (Other classes)
      - Class 1: 282 instances (T-shirt/top)
```

![Fashion-MNIST](assets/figures/fashion-mnist.png)

#### SVHN

```
SVHN — Real-world house-number digit recognition — 32×32 RGB (Google Street View)

 Label Names:
    - Label 0: Other digits
    - Label 1: 0

 Dataset Info:
    - Number of features: 3072
    - Total instances: 3000
      - Class 0: 2806 instances (Other digits)
      - Class 1: 194 instances (0)
```

![SVHN](assets/figures/svhn.png)

#### EuroSAT

```
EuroSAT — Satellite land-use/cover classification — 64×64 RGB, 10 classes

 Label Names:
    - Label 0: Other classes
    - Label 1: Highway

 Dataset Info:
    - Number of features: 12288
    - Total instances: 3000
      - Class 0: 2694 instances (Other classes)
      - Class 1: 306 instances (Highway)
```

![EuroSAT](assets/figures/eurosat.png)

#### CIFAR-10

```
CIFAR-10 — Object recognition — 32×32 RGB, 10 classes (Krizhevsky 2009)

 Label Names:
    - Label 0: Other classes
    - Label 1: airplane

 Dataset Info:
    - Number of features: 3072
    - Total instances: 3000
      - Class 0: 2701 instances (Other classes)
      - Class 1: 299 instances (airplane)
```

![CIFAR-10](assets/figures/cifar-10.png)

#### CIFAR-100

```
CIFAR-100 — Fine-grained object recognition — 32×32 RGB, 100 classes

 Label Names:
    - Label 0: Other classes
    - Label 1: apple

 Dataset Info:
    - Number of features: 3072
    - Total instances: 3000
      - Class 0: 2976 instances (Other classes)
      - Class 1: 24 instances (apple)
```

![CIFAR-100](assets/figures/cifar-100.png)

</details>

<details>
<summary><strong>Medical Image (MedMNIST)</strong></summary>

#### PneumoniaMNIST

```
PneumoniaMNIST — Chest X-ray images for pneumonia detection — 28×28 greyscale, binary

 Label Names:
    - Label 0: Other classes
    - Label 1: pneumonia

 Dataset Info:
    - Number of features: 784
    - Total instances: 2824
      - Class 0: 728 instances (Other classes)
      - Class 1: 2096 instances (pneumonia)
```

![PneumoniaMNIST](assets/figures/pneumoniamnist.png)

#### BreastMNIST

```
BreastMNIST — Breast ultrasound images for malignancy classification — 28×28 greyscale, binary

 Label Names:
    - Label 0: Other classes
    - Label 1: malignant

 Dataset Info:
    - Number of features: 784
    - Total instances: 546
      - Class 0: 399 instances (Other classes)
      - Class 1: 147 instances (malignant)
```

![BreastMNIST](assets/figures/breastmnist.png)

#### DermaMNIST

```
DermaMNIST — Dermatoscopic skin lesion images — 28×28 RGB, 7 classes

 Label Names:
    - Label 0: Other classes
    - Label 1: melanoma

 Dataset Info:
    - Number of features: 2352
    - Total instances: 2802
      - Class 0: 2491 instances (Other classes)
      - Class 1: 311 instances (melanoma)
```

![DermaMNIST](assets/figures/dermamnist.png)

#### BloodMNIST

```
BloodMNIST — Peripheral blood cell microscopy images — 28×28 RGB, 8 classes

 Label Names:
    - Label 0: Other classes
    - Label 1: basophil

 Dataset Info:
    - Number of features: 2352
    - Total instances: 2989
      - Class 0: 2776 instances (Other classes)
      - Class 1: 213 instances (basophil)
```

![BloodMNIST](assets/figures/bloodmnist.png)

#### PathMNIST

```
PathMNIST — Colorectal cancer histology tissue patches — 28×28 RGB, 9 classes

 Label Names:
    - Label 0: Other classes
    - Label 1: colorectal adenocarcinoma epithelium

 Dataset Info:
    - Number of features: 2352
    - Total instances: 2699
      - Class 0: 2313 instances (Other classes)
      - Class 1: 386 instances (colorectal adenocarcinoma epithelium)
```

![PathMNIST](assets/figures/pathmnist.png)

#### OCTMNIST

```
OCTMNIST — Retinal optical coherence tomography images — 28×28 greyscale, 4 classes

 Label Names:
    - Label 0: Other classes
    - Label 1: choroidal neovascularization

 Dataset Info:
    - Number of features: 784
    - Total instances: 2923
      - Class 0: 1919 instances (Other classes)
      - Class 1: 1004 instances (choroidal neovascularization)
```

![OCTMNIST](assets/figures/octmnist.png)

</details>

<details>
<summary><strong>Chest X-ray</strong></summary>

#### NIH ChestX-ray14

```
NIH ChestX-ray14 — Frontal chest X-rays with 14 report-mined findings — greyscale, multi-label made binary

 Label Names:
    - Label 0: Rest
    - Label 1: Cardiomegaly

 Dataset Info:
    - Number of features: 4096
    - Total instances: 3000
      - Class 0: 2931 instances (Rest)
      - Class 1: 69 instances (Cardiomegaly)
```

![NIH ChestX-ray14](assets/figures/nih_chestx-ray14.png)

</details>

<details>
<summary><strong>Loader options — visual demos</strong></summary>

### `get_train_test_split(train_size=...)`

Splits data into train and test sets while preserving class proportions.
`train_size` controls the fraction used for training (default `0.5`).

```python
train, test = get_dataset('Moons', train_size=0.7).get_train_test_split()
```

![train_test_split](assets/figures/options/train_test_split.png)

---

### `scale=True`

Applies MinMax normalisation fitted on the train set, scaling all features to `[−1, 1]`.
Shown here on the Diabetes Pima Indian dataset — note the axis ranges before and after.

```python
dataset = get_dataset('Diabetes Pima Indian', scale=True)
train, test = dataset.get_train_test_split()
```

![scale](assets/figures/options/scale.png)

---

### `percent_of_data`

Subsamples the full dataset to the given percentage while preserving class proportions.

```python
dataset = get_dataset('Moons', percent_of_data=50)  # keep 50% of data
```

![percent_of_data](assets/figures/options/percent_of_data.png)

---

### `minority_reduce_scaler`

Reduces the minority class in the **train** split by the given factor,
creating a class-imbalanced training set (useful for cost-sensitive learning).

```python
dataset = get_dataset('Moons', minority_reduce_scaler=2)
train, test = dataset.get_train_test_split()
```

![minority_reduce](assets/figures/options/minority_reduce.png)

---

### `noise_features`

Appends the given number of irrelevant N(0, 1) features to every instance, seeded
from `set_seed`, so a low-dimensional generator can be swept along dimensionality.

```python
dataset = get_dataset('Moons', noise_features=20)
```

![noise_features](assets/figures/options/noise_features.png)

---

### `label_noise`

Moves the given fraction of **train** labels to a different class; the test split
keeps its true labels.

```python
dataset = get_dataset('Moons', label_noise=0.2)
train, test = dataset.get_train_test_split()
```

![label_noise](assets/figures/options/label_noise.png)

---

### `dim_reducer`

Applies dimensionality reduction to the split output.
Supported methods: `PCA`, `kernelPCA`, `TSNE`, `UMAP`, `UMAP_supervised`.
Shown on the Wine dataset (13 features projected to 2D).

```python
dataset = get_dataset('Wine', dim_reducer='UMAP', reduce_to_dim=2)
train, test = dataset.get_train_test_split()
```

![dim_reducer](assets/figures/options/dim_reducer.png)

---

### `clf` — classifier decision boundary

Pass a trained classifier to overlay its decision boundary and highlight misclassified
points (marked with **×**). The classifier must accept inputs in the **original feature
space**. Decision boundary regions are drawn when the data is already 2D (no dim
reduction needed); for high-dim data, only misclassification markers are shown.

```python
from sklearn.linear_model import LogisticRegression

train, test = get_dataset("Moons").get_train_test_split()
clf = LogisticRegression().fit(train["X"], train["y"])

# Pass clf to see boundary + misclassification markers
plot_dataset(train["X"], train["y"], clf=clf.predict)

# Or use pre-computed predictions (no boundary, just markers)
plot_dataset(train["X"], train["y"], y_pred=clf.predict(train["X"]))
```

![clf](assets/figures/options/clf.png)

---

### `overlay_train_test` — train and test on one plot

By default, train and test are shown in separate side-by-side subplots.
Set `overlay_train_test=True` to plot both on one axes: train as filled circles,
test as open circles at `test_alpha` opacity (default `0.3`).
Combine with `clf` to show the decision boundary and misclassifications together.

```python
train, test = get_dataset("Moons").get_train_test_split()
clf = LogisticRegression().fit(train["X"], train["y"])

# Overlay with custom test transparency and classifier boundary
plot_dataset(train["X"], train["y"], X_test=test["X"], y_test=test["y"],
             overlay_train_test=True, test_alpha=0.4, clf=clf.predict)

# Also available on AbstractLoader:
loader.plot_train_test_split(overlay_train_test=True, clf=clf.predict)
```

![overlay_train_test](assets/figures/options/overlay_train_test.png)

</details>

<details>
<summary><strong>Classifier benchmarks</strong></summary>

Balanced accuracy (test set) for 5 sklearn classifiers across all non-image datasets.
Train/test split: 50/50 (default). Seed: 42.

Classifiers: Logistic Regression, Random Forest, SVC (RBF), KNN, Gaussian NB.

### Summary heatmap

![benchmark_heatmap](assets/figures/benchmark_heatmap.png)

### Synthetic

![benchmark_synthetic](assets/figures/benchmark_synthetic.png)

![benchmark_clf_plots_synthetic](assets/figures/benchmark_clf_plots_synthetic.png)

### Classic

![benchmark_classic](assets/figures/benchmark_classic.png)

![benchmark_clf_plots_classic](assets/figures/benchmark_clf_plots_classic.png)

### Medical

![benchmark_medical](assets/figures/benchmark_medical.png)

![benchmark_clf_plots_medical](assets/figures/benchmark_clf_plots_medical.png)

### Other

![benchmark_other](assets/figures/benchmark_other.png)

![benchmark_clf_plots_other](assets/figures/benchmark_clf_plots_other.png)

### OpenML

![benchmark_openml](assets/figures/benchmark_openml.png)

![benchmark_clf_plots_openml](assets/figures/benchmark_clf_plots_openml.png)

</details>

## Installation

Requires Python 3.11+. Uses uv for dependency management.

```bash
# Clone and install
git clone https://github.com/your-username/toy_datasets.git
cd toy_datasets
uv sync

# Or install with dev dependencies
uv sync --group dev
```

The base install covers every synthetic and tabular dataset. The image datasets and the
non-linear embeddings need extras, which are kept out of the base set because they pull
in torch and CUDA:

```bash
uv sync --extra image        # MNIST, Fashion-MNIST, SVHN, EuroSAT, CIFAR-10/100/10N
uv sync --extra medmnist     # the MedMNIST family
uv sync --extra embeddings   # UMAP and openTSNE for DimReducer
uv sync --all-extras         # all of the above
```

## Quick Start

```python
import data_loaders

# Load a dataset
loader = data_loaders.get_dataset('Iris')

# Get features and labels
X = loader.get_X()
y = loader.get_y()

# Get train/test split (preserves class proportions)
train, test = loader.get_train_test_split()

# With options
loader = data_loaders.get_dataset(
    'Moons',
    scale=True,           # Normalize to [-1, 1]
    train_size=0.8,       # 80% train, 20% test
    dim_reducer='PCA',    # Apply PCA
    reduce_to_dim=2       # Reduce to 2 dimensions
)
```

## Loader API

All loaders inherit from `AbstractLoader` and provide:

```python
loader.get_X()                  # Feature array (numpy)
loader.get_y()                  # Label array (numpy)
loader.get_train_test_split()   # Returns (train_dict, test_dict)
loader.get_cross_validation_folds(n_splits=5)
                                # Returns ([(train_dict, val_dict), ...], test_dict)
loader.get_description()        # Dataset description
loader.get_feature_names()      # List of feature names
loader.get_label_names()        # List of class names
loader.get_info()               # Full dataset info string

# Visualize the full dataset (supports clf, y_pred)
loader.plot_dataset()
# Visualize train/test split (supports clf, y_pred, y_pred_test,
#                             overlay_train_test, test_alpha)
loader.plot_train_test_split()
```

## Common Options

```python
loader = data_loaders.get_dataset(
    'Iris',
    shuffle=True,            # Shuffle data (default: True)
    set_seed=42,             # Random seed for reproducibility
    train_size=0.5,          # Train set proportion (default: 0.5)
                             # The rest is used for the test set
    minority_reduce_scaler=2,# Reduce minority class in train set to 1/2 
                             # (default: None, no reduction)
    minority_reduce_scaler_test=2,# Reduce minority class in test set to 1/2 
                             # (default: None, no reduction)    
    equal_test=False,        # Whether to make the test set 
                             # perfectly balanced (overrides 
                             # minority_reduce_scaler_test)                   
    scale=True,              # Apply MinMax scaling
    percent_of_data=50,      # Use only 50% of data
    equal_test=True,         # Balance test set classes
    dim_reducer='PCA',       # 'PCA', 'UMAP', 'TSNE', 'kernelPCA'
    reduce_to_dim=2,         # Target dimensions
)
```

## Testing

```bash
uv run pytest                     # Run all tests
uv run pytest -m "not slow"       # Skip slow tests (MNIST, t-SNE)
uv run pytest --cov=data_loaders  # With coverage report
```

## Sub-packages

Each sub-package has its own README with full details.

| Sub-package | Description |
|---|---|
| [`data_loaders/utils/`](data_loaders/utils/README.md) | Normalization, shuffling, seeding, train/test splitting |
| [`data_loaders/resampling/`](data_loaders/resampling/README.md) | Upsampling, SMOTE, and downsampling for class imbalance |
| [`data_loaders/embeddings/`](data_loaders/embeddings/README.md) | PCA, kernel PCA, t-SNE, UMAP dimensionality reduction |
| [`data_loaders/plotting/`](data_loaders/plotting/README.md) | Dataset visualisation and terminal rendering |
| [`data_loaders/loaders/synthetic_generators/`](data_loaders/loaders/synthetic_generators/README.md) | XOR, Moons, Blobs, Circles, Gaussian generators |
| [`data_loaders/loaders/web_loaders/`](data_loaders/loaders/web_loaders/README.md) | Iris, Wine, Breast Cancer, Heart Disease, Parkinsons, Indian Liver, Arrhythmia, MNIST, Fashion-MNIST, SVHN, EuroSAT, CIFAR-10/100/10N, MedMNIST |
| [`data_loaders/loaders/local_loaders/`](data_loaders/loaders/local_loaders/readme.md) | CSV-backed loaders (diabetes, banknote, cervical cancer, costcla, etc.) |
| [`data_loaders/loaders/external_loaders/`](data_loaders/loaders/external_loaders/README.md) | MIMIC-III/IV medical datasets and the NIH ChestX-ray14 / CheXpert chest X-rays (data not shipped) |

## Project Structure

```
toy_datasets/
├── data_loaders/
│   ├── main.py                   # Registry and get_dataset()
│   ├── utils/                    # Normalization, splitting utilities
│   ├── resampling/               # Upsampling and downsampling
│   ├── embeddings/               # PCA, UMAP, t-SNE wrappers
│   ├── plotting/                 # Visualisation and terminal rendering
│   └── loaders/
│       ├── abstract_loader.py    # Base class for all loaders
│       ├── synthetic_generators/ # XOR, Moons, Blobs, etc.
│       ├── web_loaders/          # Iris, Wine, MNIST, CIFAR-10/100/10N, etc.
│       ├── local_loaders/        # CSV-based datasets
│       └── external_loaders/     # MIMIC, chest X-rays (data not shipped)
├── data_loaders/datasets/        # Bundled CSV files
├── tests/                        # pytest test suite
└── pyproject.toml                # Project configuration
```

## License

MIT
