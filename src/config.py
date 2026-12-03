"""Centralized configuration for the HAM10000 dermatological diagnosis pipeline.

All paths can be overridden via environment variables so the same codebase runs
cleanly across local development, cloud VMs, and containerized environments:
    - HAM10000_DATA_DIR: Base directory for raw and processed datasets.
    - HAM10000_RAW_DIR: Directory containing HAM10000 raw files.
    - HAM10000_PROCESSED_DIR: Directory for processed splits and preprocessor artifacts.
    - HAM10000_METADATA_PATH: Explicit path to HAM10000_metadata.csv.
    - HAM10000_IMAGES_DIR: Optional unified directory containing all HAM10000 images.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Tuple

# ---------------------------------------------------------------------------
# Project & Data Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = Path(os.getenv("HAM10000_DATA_DIR", str(PROJECT_ROOT / "data")))
RAW_DATA_DIR: Path = Path(os.getenv("HAM10000_RAW_DIR", str(DATA_DIR / "raw")))
PROCESSED_DATA_DIR: Path = Path(
    os.getenv("HAM10000_PROCESSED_DIR", str(DATA_DIR / "processed"))
)
MODELS_DIR: Path = PROJECT_ROOT / "models"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

METADATA_CSV_PATH: Path = Path(
    os.getenv("HAM10000_METADATA_PATH", str(RAW_DATA_DIR / "HAM10000_metadata.csv"))
)

# Default directories searched for HAM10000 dermoscopic images.
# Supports both the two-part Kaggle archive layout and a single unified folder.
_custom_images_dir = os.getenv("HAM10000_IMAGES_DIR")
DEFAULT_IMAGE_DIRS: Tuple[Path, ...] = tuple(
    dict.fromkeys(
        path
        for path in (
            Path(_custom_images_dir) if _custom_images_dir else None,
            RAW_DATA_DIR / "HAM10000_images_part_1",
            RAW_DATA_DIR / "HAM10000_images_part_2",
            RAW_DATA_DIR / "HAM10000_images",
            RAW_DATA_DIR,
        )
        if path is not None
    )
)

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")

# ---------------------------------------------------------------------------
# Image & Training Hyperparameter Defaults (EfficientNetB4)
# ---------------------------------------------------------------------------
IMG_HEIGHT: int = 380
IMG_WIDTH: int = 380
IMG_CHANNELS: int = 3
IMG_SIZE: Tuple[int, int] = (IMG_HEIGHT, IMG_WIDTH)
IMG_SHAPE: Tuple[int, int, int] = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# Canonical Keras Functional API multimodal input keys
IMAGE_INPUT_KEY: str = "image_input"
TABULAR_INPUT_KEY: str = "tabular_input"

BATCH_SIZE: int = 16
RANDOM_SEED: int = 42

# Lesion-grouped split proportions (must sum to 1.0)
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# ---------------------------------------------------------------------------
# HAM10000 Class Definitions (7 Diagnostic Categories)
# ---------------------------------------------------------------------------
CLASS_FULL_NAMES: Dict[str, str] = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma (Bowen's disease)",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}

CLASS_NAMES: Tuple[str, ...] = tuple(sorted(CLASS_FULL_NAMES.keys()))
NUM_CLASSES: int = len(CLASS_NAMES)

CLASS_TO_IDX: Dict[str, int] = {
    class_code: idx for idx, class_code in enumerate(CLASS_NAMES)
}
IDX_TO_CLASS: Dict[int, str] = {
    idx: class_code for class_code, idx in CLASS_TO_IDX.items()
}

# Subset of HAM10000 categories representing malignant or pre-malignant lesions.
MALIGNANT_CLASSES: FrozenSet[str] = frozenset({"akiec", "bcc", "mel"})

# ---------------------------------------------------------------------------
# Tabular Metadata Schema
# ---------------------------------------------------------------------------
LESION_ID_COL: str = "lesion_id"
IMAGE_ID_COL: str = "image_id"
TARGET_COL: str = "dx"
TARGET_IDX_COL: str = "label"
IMAGE_PATH_COL: str = "image_path"

NUMERIC_FEATURES: Tuple[str, ...] = ("age",)
CATEGORICAL_FEATURES: Tuple[str, ...] = ("sex", "localization")
REQUIRED_METADATA_COLUMNS: Tuple[str, ...] = (
    LESION_ID_COL,
    IMAGE_ID_COL,
    TARGET_COL,
    *NUMERIC_FEATURES,
    *CATEGORICAL_FEATURES,
)

UNKNOWN_CATEGORY: str = "unknown"

# ---------------------------------------------------------------------------
# Output Artifact Filenames
# ---------------------------------------------------------------------------
PREPROCESSOR_FILENAME: str = "preprocessor.joblib"
FEATURE_NAMES_FILENAME: str = "feature_names.json"
SPLIT_SUMMARY_FILENAME: str = "split_summary.json"

TRAIN_CSV_FILENAME: str = "train.csv"
VAL_CSV_FILENAME: str = "val.csv"
TEST_CSV_FILENAME: str = "test.csv"

TRAIN_META_NPY_FILENAME: str = "X_train_meta.npy"
VAL_META_NPY_FILENAME: str = "X_val_meta.npy"
TEST_META_NPY_FILENAME: str = "X_test_meta.npy"

TRAIN_LABELS_NPY_FILENAME: str = "y_train.npy"
VAL_LABELS_NPY_FILENAME: str = "y_val.npy"
TEST_LABELS_NPY_FILENAME: str = "y_test.npy"

BEST_MODEL_FILENAME: str = "best_multimodal_efficientnetb4.keras"
TRAINING_HISTORY_FILENAME: str = "training_history.json"
EVALUATION_REPORT_FILENAME: str = "evaluation_report.json"
PLOTS_SUBDIR_NAME: str = "plots"


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration bundle for running the data preprocessing pipeline."""

    metadata_csv: Path = METADATA_CSV_PATH
    image_dirs: Tuple[Path, ...] = field(default_factory=lambda: DEFAULT_IMAGE_DIRS)
    output_dir: Path = PROCESSED_DATA_DIR
    img_size: Tuple[int, int] = IMG_SIZE
    batch_size: int = BATCH_SIZE
    random_seed: int = RANDOM_SEED
    train_ratio: float = TRAIN_RATIO
    val_ratio: float = VAL_RATIO
    test_ratio: float = TEST_RATIO
    strict_images: bool = True

    def validate(self) -> None:
        """Validate split ratios and core hyperparameters."""
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if not abs(ratio_sum - 1.0) < 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {ratio_sum:.6f} "
                f"(train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio})."
            )
        for name, value in (
            ("train_ratio", self.train_ratio),
            ("val_ratio", self.val_ratio),
            ("test_ratio", self.test_ratio),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be strictly between 0 and 1, got {value}.")

        if self.img_size[0] <= 0 or self.img_size[1] <= 0:
            raise ValueError(f"img_size dimensions must be positive, got {self.img_size}.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
