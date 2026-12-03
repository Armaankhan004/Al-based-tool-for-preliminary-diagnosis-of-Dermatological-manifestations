"""Leakage-free data preprocessing pipeline for the HAM10000 dataset.

This module prepares the HAM10000 dermoscopic dataset for multimodal training
(EfficientNetB4 image backbone + tabular clinical metadata):
  1. Loads and validates ``HAM10000_metadata.csv``.
  2. Resolves and verifies image paths across ``HAM10000_images_part_1``,
     ``HAM10000_images_part_2``, or a unified image directory.
  3. Performs a lesion-aware stratified split (70% train / 15% val / 15% test)
     grouped by ``lesion_id`` to guarantee zero physical lesion overlap across splits.
  4. Fits a scikit-learn ``ColumnTransformer`` strictly on the training split
     (median imputation + ``StandardScaler`` for ``age``; constant ``'unknown'``
     imputation + ``OneHotEncoder`` for ``sex`` and ``localization``).
  5. Persists ``preprocessor.joblib``, processed split CSVs, NumPy tabular feature
     matrices, NumPy label arrays, feature names, and a JSON split summary report.

Usage:
    python -m src.data_preprocessing
    python -m src.data_preprocessing --metadata-csv data/raw/HAM10000_metadata.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Support both `python -m src.data_preprocessing` and `python src/data_preprocessing.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_IMAGE_DIRS,
    FEATURE_NAMES_FILENAME,
    IMAGE_ID_COL,
    IMAGE_PATH_COL,
    LESION_ID_COL,
    METADATA_CSV_PATH,
    NUMERIC_FEATURES,
    PREPROCESSOR_FILENAME,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REQUIRED_METADATA_COLUMNS,
    SPLIT_SUMMARY_FILENAME,
    SUPPORTED_IMAGE_EXTENSIONS,
    TARGET_COL,
    TARGET_IDX_COL,
    TEST_CSV_FILENAME,
    TEST_LABELS_NPY_FILENAME,
    TEST_META_NPY_FILENAME,
    TEST_RATIO,
    TRAIN_CSV_FILENAME,
    TRAIN_LABELS_NPY_FILENAME,
    TRAIN_META_NPY_FILENAME,
    TRAIN_RATIO,
    UNKNOWN_CATEGORY,
    VAL_CSV_FILENAME,
    VAL_LABELS_NPY_FILENAME,
    VAL_META_NPY_FILENAME,
    VAL_RATIO,
    PipelineConfig,
)

logger = logging.getLogger(__name__)

_NULL_LIKE_STRINGS = frozenset({"", "nan", "none", "null", "na", "n/a"})


def configure_logging(level: str = "INFO") -> None:
    """Configure structured console logging for CLI and module execution."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _clean_categorical_series(series: pd.Series) -> pd.Series:
    """Apply stateless text normalization to a categorical metadata column.

    Strips whitespace, lowercases non-null values, and converts empty or
    null-like string tokens into ``np.nan`` so downstream imputers handle all
    missing values consistently without fitting on full-dataset statistics.
    """

    def _normalize(value: Any) -> Any:
        if pd.isna(value):
            return np.nan
        cleaned = str(value).strip().lower()
        return np.nan if cleaned in _NULL_LIKE_STRINGS else cleaned

    return series.map(_normalize).astype("object")


def load_metadata(metadata_csv: Path) -> pd.DataFrame:
    """Load, validate, and apply stateless cleaning to ``HAM10000_metadata.csv``.

    Args:
        metadata_csv: Path to the raw HAM10000 metadata CSV file.

    Returns:
        Validated DataFrame containing normalized columns and integer class ``label``.

    Raises:
        FileNotFoundError: If ``metadata_csv`` does not exist.
        ValueError: If required columns, IDs, or diagnostic labels are invalid.
    """
    if not metadata_csv.is_file():
        raise FileNotFoundError(
            f"Metadata CSV not found at '{metadata_csv}'. "
            "Download HAM10000 and place HAM10000_metadata.csv under data/raw/ "
            "or pass --metadata-csv."
        )

    logger.info("Loading metadata from %s", metadata_csv)
    df = pd.read_csv(metadata_csv)
    logger.info("Loaded %d raw metadata rows with columns: %s", len(df), list(df.columns))

    missing_cols = [col for col in REQUIRED_METADATA_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Metadata CSV is missing required columns: {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.copy()

    # Validate non-null identifiers
    for id_col in (LESION_ID_COL, IMAGE_ID_COL):
        if df[id_col].isna().any():
            null_count = int(df[id_col].isna().sum())
            raise ValueError(f"Column '{id_col}' contains {null_count} null values.")
        df[id_col] = df[id_col].astype(str).str.strip()

    # Deduplicate image IDs if duplicated entries exist
    duplicate_mask = df.duplicated(subset=[IMAGE_ID_COL], keep="first")
    if duplicate_mask.any():
        dup_count = int(duplicate_mask.sum())
        logger.warning(
            "Found %d duplicate '%s' rows; keeping first occurrence.",
            dup_count,
            IMAGE_ID_COL,
        )
        df = df.loc[~duplicate_mask].reset_index(drop=True)

    # Validate and encode diagnostic labels
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().str.lower()
    unknown_labels = sorted(set(df[TARGET_COL].unique()) - set(CLASS_TO_IDX.keys()))
    if unknown_labels:
        raise ValueError(
            f"Unexpected diagnostic classes in '{TARGET_COL}': {unknown_labels}. "
            f"Expected subset of {list(CLASS_NAMES)}."
        )
    df[TARGET_IDX_COL] = df[TARGET_COL].map(CLASS_TO_IDX).astype(np.int64)

    # Stateless numeric and categorical cleaning (no dataset-wide statistics computed)
    for num_col in NUMERIC_FEATURES:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        invalid_negative = df[num_col] < 0
        if invalid_negative.any():
            logger.warning(
                "Replacing %d negative values in '%s' with NaN for training-set imputation.",
                int(invalid_negative.sum()),
                num_col,
            )
            df.loc[invalid_negative, num_col] = np.nan

    for cat_col in CATEGORICAL_FEATURES:
        df[cat_col] = _clean_categorical_series(df[cat_col])

    missing_summary = {
        col: int(df[col].isna().sum())
        for col in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
    }
    logger.info(
        "Metadata validated: %d images across %d unique lesions. Missing feature counts: %s",
        len(df),
        df[LESION_ID_COL].nunique(),
        missing_summary,
    )
    return df


def index_image_files(image_dirs: Sequence[Path]) -> Dict[str, Path]:
    """Scan configured image directories and map ``image_id`` stems to file paths.

    Supports HAM10000's standard two-folder layout (``HAM10000_images_part_1`` and
    ``HAM10000_images_part_2``) as well as a single unified directory.

    Args:
        image_dirs: Ordered sequence of directories to search.

    Returns:
        Dictionary mapping image stem (e.g. ``ISIC_0027419``) to resolved ``Path``.
    """
    valid_exts = {ext.lower() for ext in SUPPORTED_IMAGE_EXTENSIONS}
    image_index: Dict[str, Path] = {}
    searched_existing: List[Path] = []
    duplicate_files = 0

    for directory in image_dirs:
        if not directory.is_dir():
            logger.debug("Skipping non-existent image directory: %s", directory)
            continue

        searched_existing.append(directory)
        found_in_dir = 0
        for entry in sorted(directory.iterdir()):
            if not entry.is_file() or entry.suffix.lower() not in valid_exts:
                continue
            image_id = entry.stem
            if image_id in image_index:
                duplicate_files += 1
                continue
            image_index[image_id] = entry.resolve()
            found_in_dir += 1

        logger.info("Indexed %d image files from %s", found_in_dir, directory)

    if not searched_existing:
        logger.warning(
            "None of the configured image directories exist: %s",
            [str(d) for d in image_dirs],
        )
    if duplicate_files > 0:
        logger.warning(
            "Encountered %d duplicate image IDs across directories; kept first occurrence.",
            duplicate_files,
        )

    logger.info("Total unique image files indexed: %d", len(image_index))
    return image_index


def attach_and_verify_image_paths(
    df: pd.DataFrame,
    image_dirs: Sequence[Path],
    strict: bool = True,
) -> pd.DataFrame:
    """Match metadata rows to dermoscopic image files and verify readability.

    Args:
        df: Metadata DataFrame containing ``image_id``.
        image_dirs: Directories to search for image files.
        strict: If True, raise ``FileNotFoundError`` when any metadata row lacks
            a valid non-empty image file. If False, drop missing rows with a warning.

    Returns:
        Copy of ``df`` with a verified ``image_path`` column.
    """
    image_index = index_image_files(image_dirs)
    result = df.copy()

    resolved_paths: List[str | None] = []
    missing_ids: List[str] = []
    empty_ids: List[str] = []

    for image_id in result[IMAGE_ID_COL]:
        img_path = image_index.get(image_id)
        if img_path is None or not img_path.is_file():
            resolved_paths.append(None)
            missing_ids.append(image_id)
            continue
        if img_path.stat().st_size == 0:
            resolved_paths.append(None)
            empty_ids.append(image_id)
            continue
        resolved_paths.append(img_path.as_posix())

    result[IMAGE_PATH_COL] = resolved_paths
    total_invalid = len(missing_ids) + len(empty_ids)

    if total_invalid > 0:
        sample_missing = (missing_ids + empty_ids)[:5]
        msg = (
            f"Image verification failed for {total_invalid}/{len(result)} rows "
            f"(missing={len(missing_ids)}, zero-byte={len(empty_ids)}). "
            f"Examples: {sample_missing}. "
            f"Searched directories: {[str(d) for d in image_dirs]}"
        )
        if strict:
            raise FileNotFoundError(msg)
        logger.warning("%s Dropping unmatched rows because strict=False.", msg)
        result = result.dropna(subset=[IMAGE_PATH_COL]).reset_index(drop=True)

    if result.empty:
        raise FileNotFoundError(
            "No valid image files matched metadata rows. Verify that HAM10000 images "
            f"are placed under one of: {[str(d) for d in image_dirs]}"
        )

    logger.info("Verified image paths for all %d retained samples.", len(result))
    return result


def _split_lesion_ids(
    lesion_ids: np.ndarray,
    lesion_labels: np.ndarray,
    test_size: float,
    random_seed: int,
    stage_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split unique lesion IDs with stratification, falling back to GroupShuffleSplit.

    Stratifying on unique lesions preserves both zero lesion leakage and class
    balance across rare HAM10000 categories (such as ``df`` and ``vasc``). If a
    tiny synthetic dataset has fewer than 2 lesions in any class, safely falls
    back to ``GroupShuffleSplit``.
    """
    unique_classes, class_counts = np.unique(lesion_labels, return_counts=True)
    n_lesions = len(lesion_ids)
    n_classes = len(unique_classes)
    n_second = math.ceil(n_lesions * test_size)
    n_first = n_lesions - n_second
    can_stratify = (
        n_lesions >= 2
        and int(class_counts.min()) >= 2
        and n_first >= n_classes
        and n_second >= n_classes
    )

    if can_stratify:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_seed,
        )
        first_idx, second_idx = next(splitter.split(lesion_ids, lesion_labels))
    else:
        logger.warning(
            "Stage '%s': stratified split infeasible (lesions=%d, classes=%d, "
            "min_class_count=%d); falling back to unstratified GroupShuffleSplit.",
            stage_name,
            n_lesions,
            n_classes,
            int(class_counts.min()) if len(class_counts) else 0,
        )
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_seed,
        )
        first_idx, second_idx = next(
            splitter.split(lesion_ids, lesion_labels, groups=lesion_ids)
        )

    return lesion_ids[first_idx], lesion_ids[second_idx]


def _verify_no_data_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    expected_total_rows: int,
) -> None:
    """Assert strict lesion-level and image-level isolation across all splits."""
    splits = {"train": train_df, "val": val_df, "test": test_df}

    for col in (LESION_ID_COL, IMAGE_ID_COL):
        split_sets = {name: set(frame[col].unique()) for name, frame in splits.items()}
        for left_name, right_name in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = split_sets[left_name] & split_sets[right_name]
            if overlap:
                raise RuntimeError(
                    f"Data leakage detected! {len(overlap)} shared '{col}' values "
                    f"between {left_name} and {right_name}: {sorted(overlap)[:5]}"
                )

    actual_total = len(train_df) + len(val_df) + len(test_df)
    if actual_total != expected_total_rows:
        raise RuntimeError(
            f"Split row count mismatch: expected {expected_total_rows}, got {actual_total}."
        )

    logger.info(
        "Leakage check PASSED: zero shared '%s' or '%s' values across train, val, and test.",
        LESION_ID_COL,
        IMAGE_ID_COL,
    )


def lesion_aware_stratified_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform a leakage-free lesion-grouped stratified split (train / val / test).

    All images sharing a ``lesion_id`` are assigned to the exact same split so the
    same physical lesion never appears in both training and evaluation sets.

    Args:
        df: Verified metadata DataFrame.
        train_ratio: Fraction of unique lesions assigned to training (default 0.70).
        val_ratio: Fraction of unique lesions assigned to validation (default 0.15).
        test_ratio: Fraction of unique lesions assigned to testing (default 0.15).
        random_seed: Random seed for reproducible splitting.

    Returns:
        Tuple of ``(train_df, val_df, test_df)`` with reset indices.
    """
    if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    # Build a unique lesion table; verify diagnosis consistency within each lesion_id
    lesion_dx_nunique = df.groupby(LESION_ID_COL)[TARGET_IDX_COL].nunique()
    inconsistent_lesions = lesion_dx_nunique[lesion_dx_nunique > 1]
    if not inconsistent_lesions.empty:
        logger.warning(
            "Found %d lesion_id groups with multiple diagnostic labels; "
            "using modal label per lesion for stratification.",
            len(inconsistent_lesions),
        )

    lesion_table = (
        df.groupby(LESION_ID_COL, sort=True)[TARGET_IDX_COL]
        .agg(lambda s: int(s.mode().iloc[0]))
        .reset_index()
    )
    lesion_ids = lesion_table[LESION_ID_COL].to_numpy()
    lesion_labels = lesion_table[TARGET_IDX_COL].to_numpy()

    # Stage 1: train vs. holdout (val + test)
    holdout_ratio = val_ratio + test_ratio
    train_lesions, holdout_lesions = _split_lesion_ids(
        lesion_ids=lesion_ids,
        lesion_labels=lesion_labels,
        test_size=holdout_ratio,
        random_seed=random_seed,
        stage_name="train_vs_holdout",
    )

    # Stage 2: val vs. test within holdout
    holdout_mask = lesion_table[LESION_ID_COL].isin(holdout_lesions)
    holdout_table = lesion_table.loc[holdout_mask]
    relative_test_ratio = test_ratio / holdout_ratio
    val_lesions, test_lesions = _split_lesion_ids(
        lesion_ids=holdout_table[LESION_ID_COL].to_numpy(),
        lesion_labels=holdout_table[TARGET_IDX_COL].to_numpy(),
        test_size=relative_test_ratio,
        random_seed=random_seed + 1,
        stage_name="val_vs_test",
    )

    train_set = set(train_lesions.tolist())
    val_set = set(val_lesions.tolist())
    test_set = set(test_lesions.tolist())

    train_df = df.loc[df[LESION_ID_COL].isin(train_set)].reset_index(drop=True)
    val_df = df.loc[df[LESION_ID_COL].isin(val_set)].reset_index(drop=True)
    test_df = df.loc[df[LESION_ID_COL].isin(test_set)].reset_index(drop=True)

    _verify_no_data_leakage(train_df, val_df, test_df, expected_total_rows=len(df))
    return train_df, val_df, test_df


def build_metadata_preprocessor() -> ColumnTransformer:
    """Construct the tabular metadata preprocessing pipeline.

    Numeric features (``age``):
        Median imputation -> ``StandardScaler``.
    Categorical features (``sex``, ``localization``):
        Constant ``'unknown'`` imputation -> ``OneHotEncoder(handle_unknown='ignore')``.

    Imputation is embedded inside the ``ColumnTransformer`` so that fitting ONLY on
    the training split automatically prevents target/feature statistic leakage from
    validation and test splits.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value=UNKNOWN_CATEGORY),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("cat", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_transform_metadata(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[
    ColumnTransformer,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
]:
    """Fit the tabular preprocessor strictly on ``train_df`` and transform all splits.

    Also applies the training-set-derived imputation values to copies of the split
    DataFrames so exported CSVs contain zero missing values without leaking any
    statistics from validation or test splits.

    Returns:
        Tuple containing:
          - fitted ``ColumnTransformer``
          - ``X_train_meta`` (float32 ndarray)
          - ``X_val_meta`` (float32 ndarray)
          - ``X_test_meta`` (float32 ndarray)
          - cleaned ``(train_clean, val_clean, test_clean)`` DataFrames
    """
    preprocessor = build_metadata_preprocessor()
    feature_cols = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]

    logger.info(
        "Fitting metadata ColumnTransformer strictly on training split (%d rows)...",
        len(train_df),
    )
    X_train = np.asarray(preprocessor.fit_transform(train_df[feature_cols]), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(val_df[feature_cols]), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(test_df[feature_cols]), dtype=np.float32)

    # Extract training-only median values for leakage-free CSV imputation
    num_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    train_medians = {
        col: float(stat)
        for col, stat in zip(NUMERIC_FEATURES, num_imputer.statistics_)
    }
    logger.info("Training-set numeric medians learned for imputation: %s", train_medians)

    cleaned_splits: List[pd.DataFrame] = []
    for frame in (train_df, val_df, test_df):
        clean_frame = frame.copy()
        for col, median_val in train_medians.items():
            clean_frame[col] = clean_frame[col].fillna(median_val)
        for col in CATEGORICAL_FEATURES:
            clean_frame[col] = clean_frame[col].fillna(UNKNOWN_CATEGORY)
        cleaned_splits.append(clean_frame)

    feature_names = preprocessor.get_feature_names_out().tolist()
    logger.info(
        "Transformed tabular features -> dim=%d | X_train=%s, X_val=%s, X_test=%s",
        len(feature_names),
        X_train.shape,
        X_val.shape,
        X_test.shape,
    )

    return (
        preprocessor,
        X_train,
        X_val,
        X_test,
        (cleaned_splits[0], cleaned_splits[1], cleaned_splits[2]),
    )


def build_split_summary(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preprocessor: ColumnTransformer,
    config: PipelineConfig,
) -> Dict[str, Any]:
    """Build a structured JSON-serializable audit summary of the dataset splits."""
    total_images = len(train_df) + len(val_df) + len(test_df)
    total_lesions = (
        train_df[LESION_ID_COL].nunique()
        + val_df[LESION_ID_COL].nunique()
        + test_df[LESION_ID_COL].nunique()
    )

    num_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    train_medians = {
        col: float(stat)
        for col, stat in zip(NUMERIC_FEATURES, num_imputer.statistics_)
    }

    split_stats: Dict[str, Any] = {}
    for split_name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        counts = frame[TARGET_COL].value_counts().to_dict()
        per_class = {
            cls: {
                "count": int(counts.get(cls, 0)),
                "pct": round(100.0 * counts.get(cls, 0) / max(len(frame), 1), 2),
            }
            for cls in CLASS_NAMES
        }
        split_stats[split_name] = {
            "num_images": int(len(frame)),
            "image_share_pct": round(100.0 * len(frame) / max(total_images, 1), 2),
            "num_lesions": int(frame[LESION_ID_COL].nunique()),
            "lesion_share_pct": round(
                100.0 * frame[LESION_ID_COL].nunique() / max(total_lesions, 1), 2
            ),
            "class_distribution": per_class,
        }

    feature_names = preprocessor.get_feature_names_out().tolist()
    return {
        "random_seed": config.random_seed,
        "img_size": list(config.img_size),
        "target_ratios": {
            "train": config.train_ratio,
            "val": config.val_ratio,
            "test": config.test_ratio,
        },
        "total_images": int(total_images),
        "total_unique_lesions": int(total_lesions),
        "leakage_verified": True,
        "num_tabular_features": len(feature_names),
        "tabular_feature_names": feature_names,
        "train_numeric_medians": train_medians,
        "class_to_idx": CLASS_TO_IDX,
        "splits": split_stats,
    }


def log_split_summary(summary: Dict[str, Any]) -> None:
    """Log a compact, human-readable summary of split sizes and class balance."""
    logger.info(
        "Dataset Summary: %d images across %d unique lesions (tabular dim=%d)",
        summary["total_images"],
        summary["total_unique_lesions"],
        summary["num_tabular_features"],
    )
    for split_name in ("train", "val", "test"):
        info = summary["splits"][split_name]
        dist_str = ", ".join(
            f"{cls}:{info['class_distribution'][cls]['count']} "
            f"({info['class_distribution'][cls]['pct']:.1f}%)"
            for cls in CLASS_NAMES
        )
        logger.info(
            "  %-5s | images=%5d (%5.2f%%) | lesions=%4d (%5.2f%%) | %s",
            split_name.upper(),
            info["num_images"],
            info["image_share_pct"],
            info["num_lesions"],
            info["lesion_share_pct"],
            dist_str,
        )


def save_artifacts(
    output_dir: Path,
    preprocessor: ColumnTransformer,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    summary: Dict[str, Any],
) -> Dict[str, Path]:
    """Persist fitted preprocessor, processed CSVs, NumPy arrays, and metadata reports."""
    output_dir.mkdir(parents=True, exist_ok=True)

    artifact_paths: Dict[str, Path] = {
        "preprocessor": output_dir / PREPROCESSOR_FILENAME,
        "train_csv": output_dir / TRAIN_CSV_FILENAME,
        "val_csv": output_dir / VAL_CSV_FILENAME,
        "test_csv": output_dir / TEST_CSV_FILENAME,
        "X_train_meta": output_dir / TRAIN_META_NPY_FILENAME,
        "X_val_meta": output_dir / VAL_META_NPY_FILENAME,
        "X_test_meta": output_dir / TEST_META_NPY_FILENAME,
        "y_train": output_dir / TRAIN_LABELS_NPY_FILENAME,
        "y_val": output_dir / VAL_LABELS_NPY_FILENAME,
        "y_test": output_dir / TEST_LABELS_NPY_FILENAME,
        "feature_names": output_dir / FEATURE_NAMES_FILENAME,
        "split_summary": output_dir / SPLIT_SUMMARY_FILENAME,
    }

    joblib.dump(preprocessor, artifact_paths["preprocessor"])

    train_df.to_csv(artifact_paths["train_csv"], index=False)
    val_df.to_csv(artifact_paths["val_csv"], index=False)
    test_df.to_csv(artifact_paths["test_csv"], index=False)

    np.save(artifact_paths["X_train_meta"], X_train)
    np.save(artifact_paths["X_val_meta"], X_val)
    np.save(artifact_paths["X_test_meta"], X_test)

    np.save(artifact_paths["y_train"], train_df[TARGET_IDX_COL].to_numpy(dtype=np.int64))
    np.save(artifact_paths["y_val"], val_df[TARGET_IDX_COL].to_numpy(dtype=np.int64))
    np.save(artifact_paths["y_test"], test_df[TARGET_IDX_COL].to_numpy(dtype=np.int64))

    feature_names = preprocessor.get_feature_names_out().tolist()
    artifact_paths["feature_names"].write_text(
        json.dumps(feature_names, indent=2) + "\n", encoding="utf-8"
    )
    artifact_paths["split_summary"].write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    logger.info("Saved all preprocessing artifacts to %s", output_dir)
    for name, path in artifact_paths.items():
        logger.debug("  %-14s -> %s", name, path)

    return artifact_paths


def run_preprocessing_pipeline(config: PipelineConfig) -> Dict[str, Path]:
    """Execute the full HAM10000 preprocessing pipeline end to end.

    Args:
        config: Validated ``PipelineConfig`` instance.

    Returns:
        Dictionary mapping logical artifact names to their saved file paths.
    """
    config.validate()
    logger.info(
        "Starting HAM10000 preprocessing pipeline (seed=%d, splits=%.2f/%.2f/%.2f)",
        config.random_seed,
        config.train_ratio,
        config.val_ratio,
        config.test_ratio,
    )

    raw_df = load_metadata(config.metadata_csv)
    verified_df = attach_and_verify_image_paths(
        df=raw_df,
        image_dirs=config.image_dirs,
        strict=config.strict_images,
    )

    train_df, val_df, test_df = lesion_aware_stratified_split(
        df=verified_df,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        random_seed=config.random_seed,
    )

    (
        preprocessor,
        X_train,
        X_val,
        X_test,
        (train_clean, val_clean, test_clean),
    ) = fit_transform_metadata(train_df, val_df, test_df)

    summary = build_split_summary(
        train_df=train_clean,
        val_df=val_clean,
        test_df=test_clean,
        preprocessor=preprocessor,
        config=config,
    )
    log_split_summary(summary)

    artifacts = save_artifacts(
        output_dir=config.output_dir,
        preprocessor=preprocessor,
        train_df=train_clean,
        val_df=val_clean,
        test_df=test_clean,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        summary=summary,
    )
    logger.info("HAM10000 preprocessing pipeline completed successfully.")
    return artifacts


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for running the data preprocessing pipeline."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the leakage-free HAM10000 preprocessing pipeline "
            "(lesion-grouped stratified split + tabular metadata encoding)."
        )
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=METADATA_CSV_PATH,
        help=f"Path to HAM10000_metadata.csv (default: {METADATA_CSV_PATH}).",
    )
    parser.add_argument(
        "--image-dirs",
        type=Path,
        nargs="+",
        default=list(DEFAULT_IMAGE_DIRS),
        help=(
            "One or more directories containing HAM10000 dermoscopic images "
            "(supports part_1/part_2 or a unified folder)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help=f"Directory to save processed outputs (default: {PROCESSED_DATA_DIR}).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=TRAIN_RATIO,
        help=f"Training split proportion by lesion (default: {TRAIN_RATIO}).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=VAL_RATIO,
        help=f"Validation split proportion by lesion (default: {VAL_RATIO}).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=TEST_RATIO,
        help=f"Test split proportion by lesion (default: {TEST_RATIO}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for deterministic splitting (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--allow-missing-images",
        action="store_true",
        help="Drop metadata rows with missing images instead of failing.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity level (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the HAM10000 preprocessing pipeline."""
    args = parse_args(argv)
    configure_logging(args.log_level)

    config = PipelineConfig(
        metadata_csv=args.metadata_csv,
        image_dirs=tuple(args.image_dirs),
        output_dir=args.output_dir,
        random_seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        strict_images=not args.allow_missing_images,
    )

    try:
        run_preprocessing_pipeline(config)
    except Exception as exc:
        logger.error("Preprocessing pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
