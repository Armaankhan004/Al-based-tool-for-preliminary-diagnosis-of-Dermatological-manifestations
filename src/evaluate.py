"""Comprehensive evaluation and visualization suite for the HAM10000 multimodal model.

Evaluates a trained multimodal EfficientNetB4 model on the held-out test split,
computes clinical classification metrics across all 7 HAM10000 lesion classes,
and produces publication-clean diagnostic figures:
  - ``models/evaluation_report.json``: Overall accuracy, top-2 accuracy, macro &
    weighted Precision/Recall/F1, One-vs-Rest macro/weighted/per-class ROC-AUC,
    per-class classification report, and raw/normalized confusion matrices.
  - ``models/plots/confusion_matrix.png``: Side-by-side raw and row-normalized heatmaps.
  - ``models/plots/roc_curves.png``: Multi-class One-vs-Rest + macro-average ROC curves.
  - ``models/plots/training_curves.png``: Stage 1 + Stage 2 loss, accuracy, and AUC
    curves with a vertical dashed marker at the Stage 2 backbone-unfreeze boundary.

Usage:
    python -m src.evaluate
    python -m src.evaluate --synthetic
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend before pyplot/seaborn import

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.preprocessing import label_binarize  # noqa: E402

# Support both `python -m src.evaluate` and `python src/evaluate.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (  # noqa: E402
    BATCH_SIZE,
    BEST_MODEL_FILENAME,
    CLASS_FULL_NAMES,
    CLASS_NAMES,
    EVALUATION_REPORT_FILENAME,
    IMG_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    PLOTS_SUBDIR_NAME,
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
    SparseMulticlassAUC,
    build_multimodal_model,
)

logger = logging.getLogger(__name__)

CONFUSION_MATRIX_PLOT = "confusion_matrix.png"
ROC_CURVES_PLOT = "roc_curves.png"
TRAINING_CURVES_PLOT = "training_curves.png"


def load_trained_model(model_path: Path) -> tf.keras.Model:
    """Load a saved Keras multimodal model with custom metric registration."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Run `python -m src.train` first or pass --model-path."
        )
    logger.info("Loading trained model from %s", model_path)
    return tf.keras.models.load_model(
        model_path,
        custom_objects={"SparseMulticlassAUC": SparseMulticlassAUC},
    )


def collect_predictions(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference on ``dataset`` and return aligned ``(y_true, y_prob)``.

    Args:
        model: Trained multimodal Keras model.
        dataset: Deterministic test ``tf.data.Dataset`` yielding ``(inputs, labels)``.

    Returns:
        Tuple ``(y_true, y_prob)`` where ``y_true`` is 1D ``int64`` of shape ``(N,)``
        and ``y_prob`` is 2D ``float32`` probability array of shape ``(N, NUM_CLASSES)``.
    """
    true_batches: List[np.ndarray] = []
    prob_batches: List[np.ndarray] = []

    for batch_inputs, batch_labels in dataset:
        labels_np = batch_labels.numpy()
        if labels_np.ndim == 2:
            labels_np = np.argmax(labels_np, axis=1)
        true_batches.append(labels_np.astype(np.int64))

        preds = model(batch_inputs, training=False).numpy().astype(np.float32)
        prob_batches.append(preds)

    if not true_batches:
        raise ValueError("Evaluation dataset is empty; no batches yielded.")

    y_true = np.concatenate(true_batches, axis=0)
    y_prob = np.concatenate(prob_batches, axis=0)

    if y_prob.ndim != 2 or y_prob.shape[1] != NUM_CLASSES:
        raise ValueError(
            f"Expected prediction probabilities of shape (N, {NUM_CLASSES}), got {y_prob.shape}."
        )
    if not np.all(np.isfinite(y_prob)):
        raise ValueError("Model predictions contain NaN or infinite values.")

    return y_true, y_prob


def compute_evaluation_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Any]:
    """Compute comprehensive clinical classification metrics across all 7 classes."""
    num_classes = len(class_names)
    labels_range = list(range(num_classes))
    y_true_int = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = np.argmax(y_prob_arr, axis=1)

    overall_acc = float(accuracy_score(y_true_int, y_pred))
    top2_acc = float(
        top_k_accuracy_score(y_true_int, y_prob_arr, k=2, labels=labels_range)
    )

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_int, y_pred, average="macro", labels=labels_range, zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_int, y_pred, average="weighted", labels=labels_range, zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true_int, y_pred, average=None, labels=labels_range, zero_division=0
    )

    # One-vs-Rest per-class and macro/weighted ROC-AUC
    y_true_bin = label_binarize(y_true_int, classes=labels_range)
    per_class_auc: Dict[str, Optional[float]] = {}
    valid_aucs: List[float] = []
    valid_weights: List[int] = []

    for idx, code in enumerate(class_names):
        positives = int(np.sum(y_true_bin[:, idx] == 1))
        negatives = int(np.sum(y_true_bin[:, idx] == 0))
        if positives > 0 and negatives > 0:
            cls_auc = float(roc_auc_score(y_true_bin[:, idx], y_prob_arr[:, idx]))
            per_class_auc[code] = round(cls_auc, 6)
            valid_aucs.append(cls_auc)
            valid_weights.append(positives)
        else:
            per_class_auc[code] = None

    macro_auc_ovr: Optional[float] = (
        round(float(np.mean(valid_aucs)), 6) if valid_aucs else None
    )
    weighted_auc_ovr: Optional[float] = (
        round(float(np.average(valid_aucs, weights=valid_weights)), 6)
        if valid_aucs and sum(valid_weights) > 0
        else None
    )

    cm_raw = confusion_matrix(y_true_int, y_pred, labels=labels_range)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_raw.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_raw, dtype=np.float64),
        where=row_sums > 0,
    )

    per_class_report: Dict[str, Dict[str, Any]] = {}
    for idx, code in enumerate(class_names):
        per_class_report[code] = {
            "class_index": idx,
            "code": code,
            "clinical_name": CLASS_FULL_NAMES.get(code, code),
            "support": int(per_support[idx]),
            "precision": round(float(per_p[idx]), 6),
            "recall": round(float(per_r[idx]), 6),
            "f1_score": round(float(per_f1[idx]), 6),
            "roc_auc_ovr": per_class_auc[code],
        }

    text_report = classification_report(
        y_true_int,
        y_pred,
        labels=labels_range,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )

    return {
        "num_samples": int(len(y_true_int)),
        "overall": {
            "accuracy": round(overall_acc, 6),
            "top2_accuracy": round(top2_acc, 6),
            "macro_precision": round(float(macro_p), 6),
            "macro_recall": round(float(macro_r), 6),
            "macro_f1": round(float(macro_f1), 6),
            "weighted_precision": round(float(weighted_p), 6),
            "weighted_recall": round(float(weighted_r), 6),
            "weighted_f1": round(float(weighted_f1), 6),
            "macro_roc_auc_ovr": macro_auc_ovr,
            "weighted_roc_auc_ovr": weighted_auc_ovr,
        },
        "per_class": per_class_report,
        "confusion_matrix": {
            "labels": list(class_names),
            "raw": cm_raw.tolist(),
            "normalized": np.round(cm_norm, 6).tolist(),
        },
        "text_report": text_report,
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Path:
    """Save a side-by-side raw and row-normalized confusion matrix heatmap."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    labels_range = list(range(len(class_names)))
    cm_raw = confusion_matrix(y_true, y_pred, labels=labels_range)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_raw.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_raw, dtype=np.float64),
        where=row_sums > 0,
    )

    sns.set_theme(style="white", font_scale=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=200)

    sns.heatmap(
        cm_raw,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        square=True,
        linewidths=0.5,
        ax=axes[0],
    )
    axes[0].set_title("Confusion Matrix (Raw Counts)", fontsize=13, fontweight="bold", pad=10)
    axes[0].set_xlabel("Predicted Lesion Class", fontsize=11)
    axes[0].set_ylabel("True Lesion Class", fontsize=11)

    sns.heatmap(
        cm_norm * 100.0,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=100.0,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        cbar_kws={"label": "Row Recall (%)"},
        square=True,
        linewidths=0.5,
        ax=axes[1],
    )
    axes[1].set_title(
        "Confusion Matrix (Row-Normalized %)", fontsize=13, fontweight="bold", pad=10
    )
    axes[1].set_xlabel("Predicted Lesion Class", fontsize=11)
    axes[1].set_ylabel("True Lesion Class", fontsize=11)

    fig.suptitle(
        "HAM10000 Multimodal EfficientNetB4 — Test Set Confusion Matrices",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix plot -> %s", save_path)
    return save_path


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Path:
    """Save multi-class One-vs-Rest ROC curves with per-class and macro AUC."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    num_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(9, 7), dpi=200)
    palette = sns.color_palette("tab10", n_colors=num_classes)

    fpr_dict: Dict[int, np.ndarray] = {}
    tpr_dict: Dict[int, np.ndarray] = {}
    valid_indices: List[int] = []

    for idx, code in enumerate(class_names):
        if np.sum(y_true_bin[:, idx] == 1) > 0 and np.sum(y_true_bin[:, idx] == 0) > 0:
            fpr, tpr, _ = roc_curve(y_true_bin[:, idx], y_prob[:, idx])
            roc_auc = auc(fpr, tpr)
            fpr_dict[idx] = fpr
            tpr_dict[idx] = tpr
            valid_indices.append(idx)
            ax.plot(
                fpr,
                tpr,
                color=palette[idx],
                lw=2.0,
                label=f"{code} (AUC = {roc_auc:.3f})",
            )

    if valid_indices:
        all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in valid_indices]))
        mean_tpr = np.zeros_like(all_fpr)
        for idx in valid_indices:
            mean_tpr += np.interp(all_fpr, fpr_dict[idx], tpr_dict[idx])
        mean_tpr /= len(valid_indices)
        macro_auc = auc(all_fpr, mean_tpr)
        ax.plot(
            all_fpr,
            mean_tpr,
            color="#111111",
            linestyle="--",
            lw=2.5,
            label=f"Macro-Average (AUC = {macro_auc:.3f})",
        )

    ax.plot([0.0, 1.0], [0.0, 1.0], color="gray", linestyle=":", lw=1.4, label="Chance (0.500)")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.03])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title(
        "HAM10000 Multi-Class One-vs-Rest ROC Curves",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ROC curves plot -> %s", save_path)
    return save_path


def plot_training_curves(
    history_payload: Dict[str, Any],
    save_path: Path,
) -> Path:
    """Save Stage 1 + Stage 2 training curves with a vertical transition marker."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    history = history_payload.get("history", history_payload)
    stage2_start = int(history_payload.get("stage2_start_epoch", 0))
    stage2_epochs = int(history_payload.get("stage2_epochs_run", 0))

    loss_vals = history.get("loss", [])
    if not loss_vals:
        raise ValueError("Training history contains no 'loss' values to plot.")

    epochs = np.arange(1, len(loss_vals) + 1)
    has_acc = "accuracy" in history and len(history["accuracy"]) == len(epochs)
    has_auc = "auc" in history and len(history["auc"]) == len(epochs)

    panels: List[Tuple[str, str, str, str]] = [("loss", "val_loss", "Loss", "Loss")]
    if has_acc:
        panels.append(("accuracy", "val_accuracy", "Accuracy", "Accuracy"))
    if has_auc:
        panels.append(("auc", "val_auc", "ROC-AUC", "ROC-AUC"))

    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 4.8), dpi=200)
    if len(panels) == 1:
        axes = [axes]

    show_transition = stage2_start > 0 and stage2_epochs > 0 and stage2_start < len(epochs)
    transition_x = stage2_start + 0.5

    for ax, (train_key, val_key, title, ylabel) in zip(axes, panels):
        ax.plot(epochs, history[train_key], marker="o", lw=2.0, label="Train", color="#1f77b4")
        if val_key in history and len(history[val_key]) == len(epochs):
            ax.plot(
                epochs,
                history[val_key],
                marker="s",
                lw=2.0,
                label="Validation",
                color="#d62728",
            )
        if show_transition:
            ax.axvline(
                x=transition_x,
                color="#2ca02c",
                linestyle="--",
                lw=1.8,
                label="Stage 2 Unfreeze",
            )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_xticks(epochs if len(epochs) <= 25 else np.linspace(1, len(epochs), 10, dtype=int))
        ax.legend(frameon=True, fontsize=9)

    fig.suptitle(
        "Two-Stage Training History (Stage 1 Warmup -> Stage 2 Fine-Tuning)",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved training history plot -> %s", save_path)
    return save_path


def _build_synthetic_history_payload(stage1_epochs: int = 3, stage2_epochs: int = 4) -> Dict[str, Any]:
    """Generate a realistic synthetic two-stage training history for ``--synthetic`` tests."""
    s1 = {
        "loss": [1.85, 1.42, 1.18][:stage1_epochs],
        "val_loss": [1.72, 1.38, 1.21][:stage1_epochs],
        "accuracy": [0.42, 0.58, 0.66][:stage1_epochs],
        "val_accuracy": [0.48, 0.60, 0.65][:stage1_epochs],
        "auc": [0.74, 0.82, 0.86][:stage1_epochs],
        "val_auc": [0.76, 0.83, 0.85][:stage1_epochs],
    }
    s2 = {
        "loss": [1.05, 0.88, 0.74, 0.65][:stage2_epochs],
        "val_loss": [1.09, 0.94, 0.87, 0.84][:stage2_epochs],
        "accuracy": [0.70, 0.75, 0.79, 0.82][:stage2_epochs],
        "val_accuracy": [0.69, 0.73, 0.76, 0.77][:stage2_epochs],
        "auc": [0.89, 0.92, 0.94, 0.95][:stage2_epochs],
        "val_auc": [0.88, 0.90, 0.91, 0.92][:stage2_epochs],
    }
    merged = {k: [*s1[k], *s2[k]] for k in s1}
    return {
        "stage1_epochs_run": stage1_epochs,
        "stage2_epochs_run": stage2_epochs,
        "stage2_start_epoch": stage1_epochs,
        "total_epochs_run": stage1_epochs + stage2_epochs,
        "stage1_history": s1,
        "stage2_history": s2,
        "history": merged,
    }


def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    *,
    models_dir: Path = MODELS_DIR,
    history_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run full evaluation, persist JSON report, and generate all diagnostic plots."""
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = models_dir / PLOTS_SUBDIR_NAME
    plots_dir.mkdir(parents=True, exist_ok=True)

    y_true, y_prob = collect_predictions(model, test_ds)
    y_pred = np.argmax(y_prob, axis=1)

    report = compute_evaluation_metrics(y_true, y_prob)
    report_path = models_dir / EVALUATION_REPORT_FILENAME
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved evaluation report -> %s", report_path)

    cm_path = plot_confusion_matrix(y_true, y_pred, plots_dir / CONFUSION_MATRIX_PLOT)
    roc_path = plot_roc_curves(y_true, y_prob, plots_dir / ROC_CURVES_PLOT)

    training_plot_path: Optional[Path] = None
    if history_payload is not None and history_payload.get("history", {}).get("loss"):
        training_plot_path = plot_training_curves(
            history_payload, plots_dir / TRAINING_CURVES_PLOT
        )
    else:
        logger.warning(
            "No training history provided/found; skipping %s.", TRAINING_CURVES_PLOT
        )

    overall = report["overall"]
    logger.info(
        "Test Evaluation Summary (N=%d) | Acc=%.4f | Top2=%.4f | "
        "Macro F1=%.4f | Weighted F1=%.4f | Macro AUC(OvR)=%s\n%s",
        report["num_samples"],
        overall["accuracy"],
        overall["top2_accuracy"],
        overall["macro_f1"],
        overall["weighted_f1"],
        f"{overall['macro_roc_auc_ovr']:.4f}"
        if overall["macro_roc_auc_ovr"] is not None
        else "N/A",
        report["text_report"],
    )

    return {
        "report": report,
        "report_path": report_path,
        "plots": {
            "confusion_matrix": cm_path,
            "roc_curves": roc_path,
            "training_curves": training_plot_path,
        },
    }


def run_evaluation(
    *,
    model_path: Optional[Path] = None,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    history_path: Optional[Path] = None,
    batch_size: int = BATCH_SIZE,
    img_size: Tuple[int, int] = IMG_SIZE,
    one_hot: bool = False,
    synthetic: bool = False,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Load artifacts (or synthetic data/model) and run the full evaluation suite."""
    resolved_model_path = model_path or (models_dir / BEST_MODEL_FILENAME)
    resolved_history_path = history_path or (models_dir / TRAINING_HISTORY_FILENAME)

    history_payload: Optional[Dict[str, Any]] = None
    if resolved_history_path.is_file():
        history_payload = json.loads(resolved_history_path.read_text(encoding="utf-8"))

    if synthetic:
        logger.info(
            "Running evaluation in --synthetic mode (N=28 across all %d classes).",
            NUM_CLASSES,
        )
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)

        if history_payload is None:
            history_payload = _build_synthetic_history_payload()

        with tempfile.TemporaryDirectory(prefix="ham10000_eval_synth_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            num_features = 19
            paths, X_test, y_test = _create_synthetic_samples(
                tmp_path,
                num_samples=28,
                num_tabular_features=num_features,
                seed=seed,
            )
            # Ensure every one of the 7 classes appears at least 3 times for clean ROC curves
            y_test = np.tile(np.arange(NUM_CLASSES, dtype=np.int64), 4)[: len(paths)]

            test_ds = create_multimodal_dataset(
                paths,
                X_test,
                y_test,
                is_training=False,
                batch_size=min(batch_size, 8),
                img_size=img_size,
                one_hot=one_hot,
                seed=seed,
            )
            if model_path is not None and model_path.is_file():
                model = load_trained_model(model_path)
            else:
                model = build_multimodal_model(
                    num_tabular_features=num_features,
                    img_size=img_size,
                    num_classes=NUM_CLASSES,
                    weights=None,
                    freeze_backbone=True,
                )
            return evaluate_model(
                model=model,
                test_ds=test_ds,
                models_dir=models_dir,
                history_payload=history_payload,
            )

    model = load_trained_model(resolved_model_path)
    test_paths, X_test, y_test = load_split_arrays(
        "test", processed_dir=processed_dir, verify_image_files=True
    )
    test_ds = create_multimodal_dataset(
        test_paths,
        X_test,
        y_test,
        is_training=False,
        batch_size=batch_size,
        img_size=img_size,
        one_hot=one_hot,
        seed=seed,
    )
    return evaluate_model(
        model=model,
        test_ds=test_ds,
        models_dir=models_dir,
        history_payload=history_payload,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model evaluation and plotting."""
    parser = argparse.ArgumentParser(
        description="Evaluate the multimodal EfficientNetB4 model and generate diagnostic plots."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help=f"Path to saved .keras model (default: {MODELS_DIR / BEST_MODEL_FILENAME}).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help=f"Processed dataset directory (default: {PROCESSED_DATA_DIR}).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help=f"Output directory for report JSON and plots/ (default: {MODELS_DIR}).",
    )
    parser.add_argument(
        "--history-path",
        type=Path,
        default=None,
        help=f"Path to training_history.json (default: {MODELS_DIR / TRAINING_HISTORY_FILENAME}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Inference batch size (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--one-hot",
        action="store_true",
        help="Format test dataset labels as one-hot vectors.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run the full evaluation and plotting pipeline on synthetic data/model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for synthetic evaluation (default: {RANDOM_SEED}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for evaluating the multimodal model."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    args = parse_args(argv)
    try:
        results = run_evaluation(
            model_path=args.model_path,
            processed_dir=args.processed_dir,
            models_dir=args.models_dir,
            history_path=args.history_path,
            batch_size=args.batch_size,
            one_hot=args.one_hot,
            synthetic=args.synthetic,
            seed=args.seed,
        )
    except Exception as exc:
        logger.error("Evaluation pipeline failed: %s", exc)
        return 1

    logger.info(
        "Evaluation finished cleanly | report=%s | plots=%s",
        results["report_path"],
        {k: str(v) for k, v in results["plots"].items()},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
