# AI-Based Tool for Preliminary Diagnosis of Dermatological Manifestations

An end-to-end multimodal deep learning system for preliminary classification of pigmented skin lesions using **EfficientNetB4**, patient clinical metadata fusion, and the **HAM10000** (*Human Against Machine with 10,000 training images*) dermoscopic dataset—complete with a leakage-free data pipeline, class-imbalance handling, two-stage fine-tuning, diagnostic evaluation plots, CLI inference, and an interactive **Streamlit** clinical screening app.

> **Clinical Disclaimer:** This software is an AI-assisted research and preliminary screening prototype built on the HAM10000 dataset. It is **not** a certified medical device and must **not** be used as a substitute for in-person clinical evaluation, dermoscopy, or biopsy by a board-certified dermatologist.

---

## End-to-End Architecture

Dermatologists interpret lesion morphology alongside patient demographics and anatomical site. This system implements a **two-branch late-fusion Keras Functional model** aligned with a leakage-free preprocessing and `tf.data` pipeline:

```text
Dermoscopic Image (380x380x3 RGB)             Clinical Metadata (age, sex, localization)
            │                                                    │
            ▼                                                    ▼
   tf.data Augmentation (Train Only)                 ColumnTransformer (Train-Fit Only)
   Flips • 90°/Affine Rot • Zoom • Jitter            Median+StandardScaler • OneHotEncoder
            │                                                    │
            ▼                                                    ▼
   EfficientNetB4 (ImageNet, include_top=False)       Tabular Clinical MLP Branch
   GAP -> BN -> Dropout(0.3) -> Dense(256, relu)      Dense(64) -> BN -> Drop(0.2) -> Dense(32)
            │                                                    │
            └───────────────► Concatenate (288-d) ◄──────────────┘
                                      │
                                      ▼
                     Dense(128, relu) -> BN -> Dropout(0.3)
                                      │
                                      ▼
                Dense(7, activation="softmax", dtype="float32")
```

### Training & Evaluation Highlights
- **Zero Data Leakage:** Two-stage lesion-aware stratified split (`70% train / 15% val / 15% test`) grouped by `lesion_id` with explicit overlap assertions; tabular imputation/scaling/encoding (`ColumnTransformer`) is fit strictly on `train`.
- **Class Imbalance Handling:** Supports both inverse-frequency `'balanced'` and power-tempered `'smoothed'` (`w^0.5`) class weights computed strictly from training labels.
- **Two-Stage Transfer Learning:**
  - **Stage 1 (Warmup):** Freezes all 473 EfficientNetB4 backbone layers (`lr=1e-3`) to train the projection, tabular, and fusion heads.
  - **Stage 2 (Fine-Tuning):** Unfreezes the top `30` backbone layers while keeping all backbone `BatchNormalization` layers frozen (`lr=1e-4`), with cross-stage `ModelCheckpoint` continuity, `EarlyStopping`, and `ReduceLROnPlateau`.

### Target Diagnostic Categories (HAM10000)

| Class Index | Code | Clinical Diagnosis | Clinical Risk Triage |
| :---: | :---: | :--- | :---: |
| `0` | `akiec` | Actinic keratoses and intraepithelial carcinoma (Bowen's disease) | Moderate |
| `1` | `bcc` | Basal cell carcinoma | High |
| `2` | `bkl` | Benign keratosis-like lesions | Low |
| `3` | `df` | Dermatofibroma | Low |
| `4` | `mel` | Melanoma | High |
| `5` | `nv` | Melanocytic nevi | Low |
| `6` | `vasc` | Vascular lesions | Low |

---

## Project Structure

```text
.
├── app.py                          # Interactive Streamlit preliminary screening web app
├── data/                           # Git-ignored local dataset directory
│   ├── raw/                        # Raw HAM10000 CSV and dermoscopic images
│   └── processed/                  # Generated splits, .npy matrices, and preprocessor.joblib
├── models/                         # Saved .keras checkpoints, reports, and plots (git-ignored)
│   └── plots/                      # confusion_matrix.png, roc_curves.png, training_curves.png
├── notebooks/                      # Exploratory data analysis notebooks
├── src/
│   ├── __init__.py
│   ├── config.py                   # Centralized paths, 380x380 specs, input keys & class maps
│   ├── data_preprocessing.py       # Stage 1: Lesion-grouped split & tabular preprocessing CLI
│   ├── dataset.py                  # Multimodal tf.data pipeline & dermoscopy augmentations
│   ├── class_weights.py            # Balanced & smoothed training-only class weights
│   ├── model.py                    # EfficientNetB4 + Tabular MLP fusion model & Stage 1/2 helper
│   ├── train.py                    # Stage 2: Two-stage training pipeline with --dry-run support
│   ├── evaluate.py                 # Stage 3: Test metrics report & diagnostic plots generator
│   └── predict.py                  # Stage 4: Reusable DermatologyPredictor engine & CLI
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py            # Unit tests for class_weights.py & dataset.py
│   ├── test_model.py               # Unit tests for model.py architecture & fine-tuning toggle
│   ├── test_train_eval.py          # End-to-end tests for train.py & evaluate.py
│   └── test_predict.py             # Unit tests for predict.py (including edge cases)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Create a Virtual Environment

TensorFlow 2.17–2.19 supports **Python 3.10 – 3.12**:

```bash
python3.11 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download & Place the HAM10000 Dataset

Download HAM10000 from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) or [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) and place files under `data/raw/`:

```text
data/raw/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
│   └── ISIC_*.jpg
└── HAM10000_images_part_2/
    └── ISIC_*.jpg
```

*(A single unified `data/raw/HAM10000_images/` folder is also supported, or override paths via `HAM10000_DATA_DIR`, `HAM10000_METADATA_PATH`, and `HAM10000_IMAGES_DIR`.)*

---

## Running the 4-Stage Pipeline

### Stage 1 — Leakage-Free Data Preprocessing

Generates lesion-grouped `train`/`val`/`test` CSVs, aligned `float32` tabular matrices (`X_*_meta.npy`), label arrays (`y_*.npy`), `preprocessor.joblib`, and `split_summary.json` under `data/processed/`:

```bash
python -m src.data_preprocessing
```

### Stage 2 — Two-Stage Multimodal Training

Trains the EfficientNetB4 + clinical metadata fusion model (Stage 1 warmup + Stage 2 top-30 fine-tuning) and saves `models/best_multimodal_efficientnetb4.keras` and `models/training_history.json`:

```bash
# Full HAM10000 training (recommended smoothed class weights)
python -m src.train \
  --stage1-epochs 8 \
  --stage2-epochs 15 \
  --batch-size 16 \
  --weight-strategy smoothed

# End-to-end synthetic dry-run (verifies training loop offline without the full dataset)
python -m src.train --dry-run
```

### Stage 3 — Held-Out Test Evaluation & Diagnostic Plots

Evaluates `models/best_multimodal_efficientnetb4.keras` on the held-out test split and saves `models/evaluation_report.json` alongside `models/plots/confusion_matrix.png`, `models/plots/roc_curves.png`, and `models/plots/training_curves.png`:

```bash
# Evaluate trained model on HAM10000 test split
python -m src.evaluate

# Synthetic verification of evaluation metrics & plotting pipeline
python -m src.evaluate --synthetic
```

### Stage 4 — CLI Inference & Interactive Streamlit App

Run single-lesion inference from the command line:

```bash
# Run with trained artifacts
python -m src.predict \
  --image path/to/dermoscopic_lesion.jpg \
  --age 52 \
  --sex male \
  --localization back

# Quick offline demo check (no trained weights or image required)
python -m src.predict --demo
```

Launch the interactive Streamlit preliminary screening application:

```bash
streamlit run app.py
```

*(If trained model weights or `preprocessor.joblib` are not present locally yet, the Streamlit app automatically displays a clear **Demo Mode** banner and allows full UI testing using the built-in **Load Sample Synthetic Lesion** button.)*

---

## Running the Automated Test Suite

Run all unit and integration tests across preprocessing, `tf.data`, class weights, model architecture, two-stage training, evaluation, and inference:

```bash
python -m unittest discover -s tests -v
```
