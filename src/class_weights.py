"""Class imbalance handling utilities for HAM10000 multimodal training.

HAM10000 exhibits severe class imbalance (~67% melanocytic nevi vs. ~1.1%
dermatofibroma). This module computes Keras-ready ``{class_index: weight}``
dictionaries strictly from training split labels, supporting both:
  - ``balanced``: standard inverse-frequency weighting via scikit-learn's
    ``compute_class_weight('balanced', ...)``.
  - ``smoothed``: power-tempered balanced weighting (``w_c ** alpha`` with
    ``0 < alpha <= 1``), optionally mean-normalized and capped, to prevent
    extreme minority-class weights from destabilizing early gradients.

Usage:
    python -m src.class_weights
    python -m src.class_weights --strategy smoothed --smoothing-power 0.5
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# Support both `python -m src.class_weights` and `python src/class_weights.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (  # noqa: E402
    CLASS_FULL_NAMES,
    IDX_TO_CLASS,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    TRAIN_LABELS_NPY_FILENAME,
)

logger = logging.getLogger(__name__)

WeightStrategy = Literal["balanced", "smoothed"]


def _to_integer_labels(y: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Validate and convert integer or one-hot encoded labels into 1D int64."""
    arr = np.asarray(y)
    if arr.size == 0:
        raise ValueError("Training label array is empty; cannot compute class weights.")

    if arr.ndim == 2:
        if arr.shape[1] != num_classes:
            raise ValueError(
                f"Expected one-hot labels with {num_classes} columns, got shape {arr.shape}."
            )
        labels = np.argmax(arr, axis=1).astype(np.int64)
    elif arr.ndim == 1:
        if not np.issubdtype(arr.dtype, np.integer):
            if np.all(np.isfinite(arr)) and np.all(np.equal(np.mod(arr, 1), 0)):
                labels = arr.astype(np.int64)
            else:
                raise ValueError(
                    f"1D labels must contain integer class indices, got dtype {arr.dtype}."
                )
        else:
            labels = arr.astype(np.int64)
    else:
        raise ValueError(
            f"Labels must be 1D integer indices or 2D one-hot vectors, got shape {arr.shape}."
        )

    min_label = int(labels.min())
    max_label = int(labels.max())
    if min_label < 0 or max_label >= num_classes:
        raise ValueError(
            f"Label indices out of bounds [0, {num_classes - 1}]: "
            f"observed range [{min_label}, {max_label}]."
        )
    return labels


def compute_class_weights(
    y_train: np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
    strategy: WeightStrategy = "balanced",
    smoothing_power: float = 0.5,
    max_weight: Optional[float] = None,
    normalize_mean: bool = True,
    strict_all_classes: bool = True,
    log_table: bool = True,
) -> Dict[int, float]:
    """Compute Keras-compatible class weights strictly from training labels.

    Args:
        y_train: Training split labels (1D integer indices or 2D one-hot).
            Must come ONLY from the training split to prevent data leakage.
        num_classes: Total number of diagnostic classes (default: 7 for HAM10000).
        strategy: Weighting mode:
            - ``'balanced'``: ``N / (K * count_c)`` via scikit-learn.
            - ``'smoothed'``: raises balanced weights to ``smoothing_power``
              (e.g., 0.5 = square-root tempering) to stabilize early gradients
              on extreme minority classes such as ``df`` and ``vasc``.
        smoothing_power: Exponent in ``(0, 1]`` used when ``strategy='smoothed'``.
        max_weight: Optional upper cap applied to individual class weights.
        normalize_mean: When ``strategy='smoothed'``, rescales weights so the
            mean weight across present classes equals ``1.0`` (preserving
            effective learning-rate scale).
        strict_all_classes: If True, raise ``ValueError`` if any class in
            ``0..num_classes-1`` is absent from ``y_train``. If False, assign
            neutral weight ``1.0`` to absent classes with a warning.
        log_table: Whether to log a formatted class-count and weight table.

    Returns:
        Dictionary ``{class_index: weight}`` with Python ``int`` keys and
        ``float`` values suitable for ``model.fit(..., class_weight=...)``.
    """
    if strategy not in ("balanced", "smoothed"):
        raise ValueError(f"Unsupported strategy '{strategy}'. Choose 'balanced' or 'smoothed'.")
    if strategy == "smoothed" and not (0.0 < smoothing_power <= 1.0):
        raise ValueError(
            f"smoothing_power must be in (0, 1], got {smoothing_power}."
        )
    if max_weight is not None and max_weight <= 0.0:
        raise ValueError(f"max_weight must be positive, got {max_weight}.")

    labels = _to_integer_labels(y_train, num_classes=num_classes)
    present_classes = np.unique(labels)
    expected_classes = np.arange(num_classes, dtype=np.int64)
    missing_classes = sorted(set(expected_classes.tolist()) - set(present_classes.tolist()))

    if missing_classes:
        missing_codes = [IDX_TO_CLASS.get(idx, str(idx)) for idx in missing_classes]
        if strict_all_classes:
            raise ValueError(
                f"Training labels are missing classes {missing_classes} ({missing_codes}). "
                "Verify stratified splitting or pass strict_all_classes=False."
            )
        logger.warning(
            "Training labels are missing classes %s (%s); assigning neutral weight 1.0.",
            missing_classes,
            missing_codes,
        )

    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=labels,
    ).astype(np.float64)

    if strategy == "smoothed":
        weights = np.power(raw_weights, smoothing_power)
        if normalize_mean:
            weights = weights / float(np.mean(weights))
    else:
        weights = raw_weights

    if max_weight is not None:
        weights = np.minimum(weights, float(max_weight))

    class_weight_map: Dict[int, float] = {idx: 1.0 for idx in range(num_classes)}
    for cls_idx, weight in zip(present_classes.tolist(), weights.tolist()):
        class_weight_map[int(cls_idx)] = float(weight)

    if log_table:
        log_class_weights(
            y_train=labels,
            class_weights=class_weight_map,
            strategy=strategy,
            smoothing_power=smoothing_power if strategy == "smoothed" else None,
        )

    return class_weight_map


def format_class_weights_table(
    y_train: np.ndarray,
    class_weights: Dict[int, float],
    *,
    strategy: str = "balanced",
    smoothing_power: Optional[float] = None,
) -> str:
    """Format a readable summary table of class counts, shares, and weights."""
    labels = _to_integer_labels(y_train, num_classes=len(class_weights))
    total = len(labels)
    counts = np.bincount(labels, minlength=len(class_weights))

    strategy_desc = (
        f"{strategy} (alpha={smoothing_power:.2f})"
        if smoothing_power is not None
        else strategy
    )
    header = (
        f"Training Class Weights Summary [strategy={strategy_desc}, N={total}]\n"
        f"{'Idx':>3} | {'Code':<6} | {'Count':>6} | {'Share':>7} | {'Weight':>8} | Clinical Diagnosis\n"
        f"{'-' * 3}-+-{'-' * 6}-+-{'-' * 6}-+-{'-' * 7}-+-{'-' * 8}-+-{'-' * 42}"
    )

    rows = [header]
    for idx in sorted(class_weights.keys()):
        code = IDX_TO_CLASS.get(idx, f"cls_{idx}")
        full_name = CLASS_FULL_NAMES.get(code, "Unknown")
        count = int(counts[idx])
        share_pct = 100.0 * count / max(total, 1)
        weight = class_weights[idx]
        rows.append(
            f"{idx:>3} | {code:<6} | {count:>6d} | {share_pct:>6.2f}% | {weight:>8.4f} | {full_name}"
        )

    return "\n".join(rows)


def log_class_weights(
    y_train: np.ndarray,
    class_weights: Dict[int, float],
    *,
    strategy: str = "balanced",
    smoothing_power: Optional[float] = None,
) -> None:
    """Log the formatted class weight table at INFO level."""
    table = format_class_weights_table(
        y_train=y_train,
        class_weights=class_weights,
        strategy=strategy,
        smoothing_power=smoothing_power,
    )
    logger.info("\n%s", table)


def load_training_labels(processed_dir: Path = PROCESSED_DATA_DIR) -> np.ndarray:
    """Load training-only label array (``y_train.npy``) from ``processed_dir``."""
    labels_path = Path(processed_dir) / TRAIN_LABELS_NPY_FILENAME
    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Training labels not found at '{labels_path}'. "
            "Run `python -m src.data_preprocessing` first."
        )
    return np.load(labels_path)


def compute_class_weights_from_dir(
    processed_dir: Path = PROCESSED_DATA_DIR,
    *,
    strategy: WeightStrategy = "balanced",
    smoothing_power: float = 0.5,
    max_weight: Optional[float] = None,
    normalize_mean: bool = True,
    strict_all_classes: bool = True,
    log_table: bool = True,
) -> Dict[int, float]:
    """Load ``y_train.npy`` from ``processed_dir`` and compute Keras class weights."""
    y_train = load_training_labels(processed_dir)
    return compute_class_weights(
        y_train=y_train,
        strategy=strategy,
        smoothing_power=smoothing_power,
        max_weight=max_weight,
        normalize_mean=normalize_mean,
        strict_all_classes=strict_all_classes,
        log_table=log_table,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute and display HAM10000 training class weights for Keras."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help=f"Directory containing y_train.npy (default: {PROCESSED_DATA_DIR}).",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="balanced",
        choices=("balanced", "smoothed"),
        help="Weighting strategy: 'balanced' or power-tempered 'smoothed' (default: balanced).",
    )
    parser.add_argument(
        "--smoothing-power",
        type=float,
        default=0.5,
        help="Tempering exponent in (0, 1] when --strategy=smoothed (default: 0.5).",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=None,
        help="Optional upper bound cap for class weights.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for inspecting training-split class weights."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    args = _parse_args(argv)
    try:
        compute_class_weights_from_dir(
            processed_dir=args.processed_dir,
            strategy=args.strategy,
            smoothing_power=args.smoothing_power,
            max_weight=args.max_weight,
        )
    except Exception as exc:
        logger.error("Failed to compute class weights: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
