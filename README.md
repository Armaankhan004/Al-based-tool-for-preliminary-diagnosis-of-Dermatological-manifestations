# AI-Based Tool for Preliminary Diagnosis of Dermatological Manifestations

A multimodal deep learning system for preliminary classification of pigmented skin lesions using the **HAM10000** (*Human Against Machine with 10,000 training images*) dermoscopic dataset.

> **Clinical Disclaimer:** This repository is built for research and preliminary decision-support prototyping only. It is **not** a certified medical device and must not be used as a substitute for evaluation by a qualified dermatologist.

---

## Architecture Overview

Dermatologists rarely rely on lesion appearance alone—patient age, biological sex, and anatomical site provide essential clinical context. This project uses a **multimodal late-fusion architecture**:

```text
Dermoscopic Image (380x380x3)              Clinical Metadata (age, sex, localization)
            │                                                  │
            ▼                                                  ▼
   EfficientNetB4 Backbone                          ColumnTransformer Artifact
   (ImageNet pretrained +                           (Median Impute + StandardScaler;
    GlobalAveragePooling)                            'unknown' Impute + OneHotEncoder)
            │                                                  │
            ▼                                                  ▼
     Visual Embedding                                  Tabular MLP Branch
            └──────────────────► Feature Fusion ◄──────────────┘
                                       │
                                       ▼
                        Dense Classification Head (7 Classes)
```

### Target Diagnostic Categories (HAM10000)

| Class Index | Code | Clinical Diagnosis | Risk Group |
| :---: | :---: | :--- | :---: |
| `0` | `akiec` | Actinic keratoses and intraepithelial carcinoma (Bowen's disease) | Malignant / Pre-malignant |
| `1` | `bcc` | Basal cell carcinoma | Malignant |
| `2` | `bkl` | Benign keratosis-like lesions | Benign |
| `3` | `df` | Dermatofibroma | Benign |
| `4` | `mel` | Melanoma | Malignant |
| `5` | `nv` | Melanocytic nevi | Benign |
| `6` | `vasc` | Vascular lesions | Benign |

---

## Project Structure

```text
.
├── data/                       # Git-ignored local dataset directory
│   ├── raw/                    # Raw HAM10000 CSV and dermoscopic images
│   └── processed/              # Generated splits, .npy matrices, and preprocessor.joblib
├── models/                     # Saved model weights & checkpoints (git-ignored except .gitkeep)
├── notebooks/                  # Exploratory data analysis and prototyping notebooks
├── src/
│   ├── __init__.py
│   ├── config.py               # Centralized paths, 380x380 image config, and class mappings
│   └── data_preprocessing.py   # Leakage-free lesion-grouped split & tabular preprocessing CLI
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Create a Virtual Environment

TensorFlow 2.17–2.19 supports **Python 3.10 – 3.12**. Create and activate an isolated environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Downloading & Placing the HAM10000 Dataset

1. Download the dataset from one of the official sources:
   - **Kaggle:** [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
   - **Harvard Dataverse (Original):** [The HAM10000 Dataset](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
2. Extract the archive into `data/raw/` using either the standard two-part Kaggle layout or a single unified image folder:

```text
data/raw/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
│   ├── ISIC_0024306.jpg
│   └── ...
└── HAM10000_images_part_2/
    ├── ISIC_0029306.jpg
    └── ...
```

*(Alternatively, place all `.jpg` files in a single `data/raw/HAM10000_images/` folder or configure custom locations via the `HAM10000_DATA_DIR`, `HAM10000_METADATA_PATH`, and `HAM10000_IMAGES_DIR` environment variables.)*

---

## Running the Data Preprocessing Pipeline

HAM10000 contains multiple dermoscopic captures of the **same physical lesion** (sharing a `lesion_id`). Splitting randomly at the image level causes severe data leakage and inflates validation metrics.

`src/data_preprocessing.py` prevents leakage by:
1. Verifying every image path across `HAM10000_images_part_1`, `HAM10000_images_part_2`, or a unified directory.
2. Performing a **lesion-aware stratified split** (`70% train / 15% val / 15% test`) grouped by `lesion_id` and explicitly asserting zero lesion or image overlap across splits.
3. Fitting a scikit-learn `ColumnTransformer` **strictly on the training split**:
   - `age`: median imputation + `StandardScaler`
   - `sex`, `localization`: constant `'unknown'` imputation + `OneHotEncoder(handle_unknown="ignore")`

Run the pipeline via CLI:

```bash
python -m src.data_preprocessing
```

Optional flags:

```bash
python -m src.data_preprocessing \
  --metadata-csv data/raw/HAM10000_metadata.csv \
  --image-dirs data/raw/HAM10000_images_part_1 data/raw/HAM10000_images_part_2 \
  --output-dir data/processed \
  --seed 42
```

### Generated Artifacts (`data/processed/`)

| Artifact | Description |
| :--- | :--- |
| `preprocessor.joblib` | Fitted scikit-learn `ColumnTransformer` (fit on `train` split only) for training and inference |
| `train.csv`, `val.csv`, `test.csv` | Leakage-free split manifests with verified `image_path`, integer `label`, and cleaned metadata |
| `X_train_meta.npy`, `X_val_meta.npy`, `X_test_meta.npy` | `float32` transformed tabular feature matrices aligned row-for-row with the CSVs |
| `y_train.npy`, `y_val.npy`, `y_test.npy` | `int64` class index arrays aligned row-for-row with the CSVs |
| `feature_names.json` | Ordered list of encoded tabular feature column names |
| `split_summary.json` | Reproducibility report with split counts, lesion counts, and per-class distributions |
