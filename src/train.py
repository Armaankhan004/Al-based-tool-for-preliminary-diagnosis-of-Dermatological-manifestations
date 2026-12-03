"""Two-stage training pipeline for the multimodal EfficientNetB4 HAM10000 classifier.

Orchestrates transfer learning in two disciplined stages:
  - **Stage 1 (Feature Extraction / Warmup):** Freezes the EfficientNetB4 backbone
    and trains only the visual projection head, tabular clinical MLP, and fusion
    head at a higher learning rate (default ``1e-3``).
  - **Stage 2 (Fine-Tuning):** Unfreezes the top ``N`` EfficientNetB4 layers
    (keeping all backbone ``BatchNormalization`` layers frozen for stability) and
    fine-tunes end to end at a lower learning rate (default ``1e-4``).

Saves:
  - ``models/best_multimodal_efficientnetb4.keras`` (best checkpoint across both stages)
  - ``models/training_history.json`` (combined Stage 1 + Stage 2 metrics & metadata)

Usage:
    python -m src.train --stage1-epochs 8 --stage2-epochs 15 --weight-strategy smoothed
    python -m src.train --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

# Support both `python -m src.train` and `python src/train.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.class_weights import WeightStrategy, compute_class_weights  # noqa: E402
from src.config import (  # noqa: E402
    BATCH_SIZE,
    BEST_MODEL_FILENAME,
    IMG_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TRAINING_HISTORY_FILENAME,
)
from src.dataset import (  # noqa: E402
    _create_synthetic_samples,
    create_multimodal_dataset,
    load_split_arrays,
)
from src.model import (  # noqa: E402
    build_multimodal_model,
    compile_multimodal_model,
    count_parameters,
    set_backbone_trainable,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for two-stage multimodal EfficientNetB4 training."""

    processed_dir: Path = PROCESSED_DATA_DIR
    models_dir: Path = MODELS_DIR
    stage1_epochs: int = 8
    stage2_epochs: int = 15
    stage1_lr: float = 1e-3
    stage2_lr: float = 1e-4
    unfreeze_top_n: int = 30
    batch_size: int = BATCH_SIZE
    img_size: Tuple[int, int] = IMG_SIZE
    weight_strategy: WeightStrategy = "balanced"
    smoothing_power: float = 0.5
    max_class_weight: Optional[float] = None
    one_hot: bool = False
    weights: Optional[str] = "imagenet"
    monitor_metric: str = "val_loss"
    early_stopping_patience: int = 5
    reduce_lr_patience: int = 2
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-7
    cache_train: bool = False
    cache_eval: bool = False
    random_seed: int = RANDOM_SEED
    dry_run: bool = False
    verbose: int = 1

    def validate(self) -> None:
        """Validate training hyperparameters."""
        if self.stage1_epochs < 0 or self.stage2_epochs < 0:
            raise ValueError("stage1_epochs and stage2_epochs must be non-negative.")
        if self.stage1_epochs == 0 and self.stage2_epochs == 0:
            raise ValueError("At least one of stage1_epochs or stage2_epochs must be > 0.")
        if self.stage1_lr <= 0.0 or self.stage2_lr <= 0.0:
            raise ValueError("Learning rates must be strictly positive.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.unfreeze_top_n < 0:
            raise ValueError(
                f"unfreeze_top_n must be non-negative, got {self.unfreeze_top_n}."
            )
        if self.weight_strategy not in ("balanced", "smoothed"):
            raise ValueError(
                f"weight_strategy must be 'balanced' or 'smoothed', got '{self.weight_strategy}'."
            )
        if self.monitor_metric not in ("val_loss", "val_auc", "val_accuracy"):
            raise ValueError(
                f"Unsupported monitor_metric '{self.monitor_metric}'. "
                "Choose from 'val_loss', 'val_auc', or 'val_accuracy'."
            )

    @property
    def monitor_mode(self) -> str:
        """Return 'min' for loss metrics and 'max' for score metrics."""
        return "min" if "loss" in self.monitor_metric else "max"


def _set_global_seeds(seed: int) -> None:
    """Seed NumPy and TensorFlow RNGs for reproducible runs."""
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _normalize_history_dict(raw_history: Dict[str, Sequence[Any]]) -> Dict[str, List[float]]:
    """Convert Keras History metric lists into JSON-serializable Python floats."""
    normalized: Dict[str, List[float]] = {}
    for key, values in raw_history.items():
        # Standardize Keras 3 'learning_rate' / legacy 'lr' naming
        clean_key = "learning_rate" if key == "lr" else str(key)
        normalized[clean_key] = [float(v) for v in values]
    return normalized


def _merge_stage_histories(
    stage1_hist: Dict[str, List[float]],
    stage2_hist: Dict[str, List[float]],
) -> Dict[str, List[float]]:
    """Concatenate Stage 1 and Stage 2 metric histories epoch-by-epoch."""
    all_keys = list(dict.fromkeys([*stage1_hist.keys(), *stage2_hist.keys()]))
    merged: Dict[str, List[float]] = {}
    for key in all_keys:
        merged[key] = [*stage1_hist.get(key, []), *stage2_hist.get(key, [])]
    return merged


def _extract_best_monitored_value(
    history_dict: Dict[str, List[float]],
    monitor_metric: str,
    mode: str,
) -> Optional[float]:
    """Return the best observed monitored metric from a stage history, if present."""
    values = history_dict.get(monitor_metric)
    if not values:
        return None
    return float(min(values) if mode == "min" else max(values))


def _build_callbacks(
    checkpoint_path: Path,
    config: TrainingConfig,
    *,
    initial_value_threshold: Optional[float] = None,
) -> List[tf.keras.callbacks.Callback]:
    """Create ModelCheckpoint, EarlyStopping, and ReduceLROnPlateau callbacks."""
    mode = config.monitor_mode
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor=config.monitor_metric,
        mode=mode,
        save_best_only=True,
        save_weights_only=False,
        initial_value_threshold=initial_value_threshold,
        verbose=config.verbose,
    )
    early_stop_cb = tf.keras.callbacks.EarlyStopping(
        monitor=config.monitor_metric,
        mode=mode,
        patience=config.early_stopping_patience,
        restore_best_weights=True,
        verbose=config.verbose,
    )
    reduce_lr_cb = tf.keras.callbacks.ReduceLROnPlateau(
        monitor=config.monitor_metric,
        mode=mode,
        factor=config.reduce_lr_factor,
        patience=config.reduce_lr_patience,
        min_lr=config.min_lr,
        verbose=config.verbose,
    )
    return [checkpoint_cb, early_stop_cb, reduce_lr_cb]


def _run_two_stage_fit(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    y_train: np.ndarray,
    num_tabular_features: int,
    config: TrainingConfig,
) -> Dict[str, Any]:
    """Execute Stage 1 warmup + Stage 2 fine-tuning and persist model & history."""
    config.models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = config.models_dir / BEST_MODEL_FILENAME
    history_path = config.models_dir / TRAINING_HISTORY_FILENAME

    # Remove stale checkpoint from a prior run in this output directory so
    # Stage 1/2 checkpoint comparisons are strictly scoped to this run.
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    class_weights = compute_class_weights(
        y_train=y_train,
        num_classes=NUM_CLASSES,
        strategy=config.weight_strategy,
        smoothing_power=config.smoothing_power,
        max_weight=config.max_class_weight,
        strict_all_classes=not config.dry_run,
        log_table=True,
    )

    backbone_weights = None if config.dry_run else config.weights
    model = build_multimodal_model(
        num_tabular_features=num_tabular_features,
        img_size=config.img_size,
        num_classes=NUM_CLASSES,
        weights=backbone_weights,
        freeze_backbone=True,
    )

    stage1_hist: Dict[str, List[float]] = {}
    stage2_hist: Dict[str, List[float]] = {}
    stage1_best: Optional[float] = None

    # ------------------------------------------------------------------
    # Stage 1: Feature Extraction / Warmup (Frozen EfficientNetB4)
    # ------------------------------------------------------------------
    if config.stage1_epochs > 0:
        set_backbone_trainable(model, trainable=False)
        s1_params = count_parameters(model)
        logger.info(
            "=== Stage 1: Feature Extraction Warmup (%d epochs, lr=%g, trainable=%s) ===",
            config.stage1_epochs,
            config.stage1_lr,
            f"{s1_params['trainable']:,}",
        )
        compile_multimodal_model(
            model,
            learning_rate=config.stage1_lr,
            one_hot=config.one_hot,
            num_classes=NUM_CLASSES,
        )
        stage1_callbacks = _build_callbacks(
            checkpoint_path=checkpoint_path,
            config=config,
            initial_value_threshold=None,
        )
        s1_result = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.stage1_epochs,
            class_weight=class_weights,
            callbacks=stage1_callbacks,
            shuffle=False,
            verbose=config.verbose,
        )
        stage1_hist = _normalize_history_dict(s1_result.history)
        stage1_best = _extract_best_monitored_value(
            stage1_hist,
            monitor_metric=config.monitor_metric,
            mode=config.monitor_mode,
        )
        logger.info(
            "Stage 1 complete (%d epochs run) | best %s=%s",
            len(stage1_hist.get("loss", [])),
            config.monitor_metric,
            f"{stage1_best:.4f}" if stage1_best is not None else "N/A",
        )

    # ------------------------------------------------------------------
    # Stage 2: Fine-Tuning (Top N Backbone Layers Unfrozen, BN Frozen)
    # ------------------------------------------------------------------
    if config.stage2_epochs > 0:
        s2_info = set_backbone_trainable(
            model,
            trainable=True,
            unfreeze_top_n=config.unfreeze_top_n,
        )
        logger.info(
            "=== Stage 2: Fine-Tuning (%d epochs, lr=%g, unfrozen=%d layers, trainable=%s) ===",
            config.stage2_epochs,
            config.stage2_lr,
            s2_info["unfrozen_layers"],
            f"{s2_info['trainable']:,}",
        )
        compile_multimodal_model(
            model,
            learning_rate=config.stage2_lr,
            one_hot=config.one_hot,
            num_classes=NUM_CLASSES,
        )
        stage2_callbacks = _build_callbacks(
            checkpoint_path=checkpoint_path,
            config=config,
            initial_value_threshold=stage1_best,
        )
        s2_result = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.stage2_epochs,
            class_weight=class_weights,
            callbacks=stage2_callbacks,
            shuffle=False,
            verbose=config.verbose,
        )
        stage2_hist = _normalize_history_dict(s2_result.history)
        stage2_best = _extract_best_monitored_value(
            stage2_hist,
            monitor_metric=config.monitor_metric,
            mode=config.monitor_mode,
        )
        logger.info(
            "Stage 2 complete (%d epochs run) | best %s=%s",
            len(stage2_hist.get("loss", [])),
            config.monitor_metric,
            f"{stage2_best:.4f}" if stage2_best is not None else "N/A",
        )

    # Guarantee checkpoint artifact exists even if validation metrics were NaN in an edge case
    if not checkpoint_path.is_file():
        logger.warning(
            "Best checkpoint was not written by ModelCheckpoint; saving final model to %s.",
            checkpoint_path,
        )
        model.save(checkpoint_path)

    merged_history = _merge_stage_histories(stage1_hist, stage2_hist)
    stage1_epochs_run = len(stage1_hist.get("loss", []))
    stage2_epochs_run = len(stage2_hist.get("loss", []))

    serializable_config = {
        k: (str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v)
        for k, v in asdict(config).items()
    }
    history_payload: Dict[str, Any] = {
        "config": serializable_config,
        "num_tabular_features": int(num_tabular_features),
        "class_weights": {str(k): float(v) for k, v in class_weights.items()},
        "stage1_epochs_run": stage1_epochs_run,
        "stage2_epochs_run": stage2_epochs_run,
        "stage2_start_epoch": stage1_epochs_run,
        "total_epochs_run": stage1_epochs_run + stage2_epochs_run,
        "stage1_history": stage1_hist,
        "stage2_history": stage2_hist,
        "history": merged_history,
        "checkpoint_path": str(checkpoint_path),
    }

    history_path.write_text(
        json.dumps(history_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Saved best model checkpoint -> %s", checkpoint_path)
    logger.info("Saved combined training history -> %s", history_path)

    return {
        "checkpoint_path": checkpoint_path,
        "history_path": history_path,
        "history_payload": history_payload,
    }


def run_training(config: TrainingConfig) -> Dict[str, Any]:
    """Run the full two-stage training pipeline (real data or synthetic ``--dry-run``)."""
    config.validate()
    _set_global_seeds(config.random_seed)

    if config.dry_run:
        logger.info(
            "Running training in --dry-run mode on temporary synthetic data "
            "(weights=None, stage1_epochs=%d, stage2_epochs=%d).",
            config.stage1_epochs,
            config.stage2_epochs,
        )
        with tempfile.TemporaryDirectory(prefix="ham10000_train_dryrun_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / "train").mkdir(parents=True, exist_ok=True)
            train_paths, X_train, y_train = _create_synthetic_samples(
                tmp_path / "train",
                num_samples=14,
                num_tabular_features=19,
                seed=config.random_seed,
            )
            (tmp_path / "val").mkdir(parents=True, exist_ok=True)
            val_paths, X_val, y_val = _create_synthetic_samples(
                tmp_path / "val",
                num_samples=7,
                num_tabular_features=19,
                seed=config.random_seed + 1,
            )
            train_ds = create_multimodal_dataset(
                train_paths,
                X_train,
                y_train,
                is_training=True,
                batch_size=config.batch_size,
                img_size=config.img_size,
                one_hot=config.one_hot,
                cache=config.cache_train,
                seed=config.random_seed,
            )
            val_ds = create_multimodal_dataset(
                val_paths,
                X_val,
                y_val,
                is_training=False,
                batch_size=config.batch_size,
                img_size=config.img_size,
                one_hot=config.one_hot,
                cache=config.cache_eval,
                seed=config.random_seed,
            )
            return _run_two_stage_fit(
                train_ds=train_ds,
                val_ds=val_ds,
                y_train=y_train,
                num_tabular_features=int(X_train.shape[1]),
                config=config,
            )

    train_paths, X_train, y_train = load_split_arrays(
        "train", processed_dir=config.processed_dir, verify_image_files=True
    )
    val_paths, X_val, y_val = load_split_arrays(
        "val", processed_dir=config.processed_dir, verify_image_files=True
    )
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(
            f"Tabular feature dimension mismatch: train={X_train.shape[1]}, val={X_val.shape[1]}."
        )

    train_ds = create_multimodal_dataset(
        train_paths,
        X_train,
        y_train,
        is_training=True,
        batch_size=config.batch_size,
        img_size=config.img_size,
        one_hot=config.one_hot,
        cache=config.cache_train,
        seed=config.random_seed,
    )
    val_ds = create_multimodal_dataset(
        val_paths,
        X_val,
        y_val,
        is_training=False,
        batch_size=config.batch_size,
        img_size=config.img_size,
        one_hot=config.one_hot,
        cache=config.cache_eval,
        seed=config.random_seed,
    )
    return _run_two_stage_fit(
        train_ds=train_ds,
        val_ds=val_ds,
        y_train=y_train,
        num_tabular_features=int(X_train.shape[1]),
        config=config,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the two-stage training script."""
    parser = argparse.ArgumentParser(
        description="Two-stage training pipeline for HAM10000 multimodal EfficientNetB4."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help=f"Processed split directory (default: {PROCESSED_DATA_DIR}).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help=f"Directory to store model checkpoints and history (default: {MODELS_DIR}).",
    )
    parser.add_argument(
        "--stage1-epochs",
        type=int,
        default=None,
        help="Epochs for Stage 1 frozen-backbone warmup (default: 8; 1 in --dry-run).",
    )
    parser.add_argument(
        "--stage2-epochs",
        type=int,
        default=None,
        help="Epochs for Stage 2 fine-tuning (default: 15; 1 in --dry-run).",
    )
    parser.add_argument(
        "--stage1-lr",
        type=float,
        default=1e-3,
        help="Stage 1 Adam learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--stage2-lr",
        type=float,
        default=1e-4,
        help="Stage 2 fine-tuning Adam learning rate (default: 1e-4).",
    )
    parser.add_argument(
        "--unfreeze-top-n",
        type=int,
        default=30,
        help="Number of top EfficientNetB4 layers to unfreeze in Stage 2 (default: 30).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Mini-batch size (default: {BATCH_SIZE}; 4 in --dry-run).",
    )
    parser.add_argument(
        "--weight-strategy",
        type=str,
        default="balanced",
        choices=("balanced", "smoothed"),
        help="Class weighting strategy (default: balanced).",
    )
    parser.add_argument(
        "--smoothing-power",
        type=float,
        default=0.5,
        help="Exponent for --weight-strategy=smoothed (default: 0.5).",
    )
    parser.add_argument(
        "--monitor",
        type=str,
        default="val_loss",
        choices=("val_loss", "val_auc", "val_accuracy"),
        help="Validation metric monitored by callbacks (default: val_loss).",
    )
    parser.add_argument(
        "--one-hot",
        action="store_true",
        help="Use one-hot labels and CategoricalCrossentropy instead of sparse labels.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="imagenet",
        help="Backbone pretrained weights ('imagenet' or 'none'; forced to None in --dry-run).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 1 epoch Stage 1 + 1 epoch Stage 2 on temporary synthetic data (weights=None).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce Keras fit progress output verbosity.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for two-stage multimodal training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    args = parse_args(argv)

    stage1_epochs = (
        args.stage1_epochs if args.stage1_epochs is not None else (1 if args.dry_run else 8)
    )
    stage2_epochs = (
        args.stage2_epochs if args.stage2_epochs is not None else (1 if args.dry_run else 15)
    )
    batch_size = (
        args.batch_size if args.batch_size is not None else (4 if args.dry_run else BATCH_SIZE)
    )
    weights = None if args.dry_run or args.weights.lower() == "none" else args.weights

    config = TrainingConfig(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        stage1_epochs=stage1_epochs,
        stage2_epochs=stage2_epochs,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        unfreeze_top_n=args.unfreeze_top_n,
        batch_size=batch_size,
        weight_strategy=args.weight_strategy,
        smoothing_power=args.smoothing_power,
        one_hot=args.one_hot,
        weights=weights,
        monitor_metric=args.monitor,
        random_seed=args.seed,
        dry_run=args.dry_run,
        verbose=0 if args.quiet else 1,
    )

    try:
        results = run_training(config)
    except Exception as exc:
        logger.error("Training pipeline failed: %s", exc)
        return 1

    payload = results["history_payload"]
    logger.info(
        "Training finished cleanly | epochs=%d (S1=%d, S2=%d) | checkpoint=%s",
        payload["total_epochs_run"],
        payload["stage1_epochs_run"],
        payload["stage2_epochs_run"],
        results["checkpoint_path"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
