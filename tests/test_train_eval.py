"""Integration and unit tests for the two-stage training and evaluation pipelines.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.config import (
    BEST_MODEL_FILENAME,
    CLASS_NAMES,
    EVALUATION_REPORT_FILENAME,
    NUM_CLASSES,
    PLOTS_SUBDIR_NAME,
    TRAINING_HISTORY_FILENAME,
)

try:
    import numpy as np
    import tensorflow as tf  # noqa: F401

    HAS_TF = True
except ImportError:  # pragma: no cover
    HAS_TF = False

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@unittest.skipUnless(HAS_TF, "Requires numpy, sklearn, matplotlib, seaborn, and tensorflow.")
class TestTrainAndEvaluatePipeline(unittest.TestCase):
    """End-to-end tests for src.train (--dry-run) and src.evaluate (--synthetic)."""

    def test_compute_evaluation_metrics_perfect_predictions(self) -> None:
        from src.evaluate import compute_evaluation_metrics

        y_true = np.tile(np.arange(NUM_CLASSES, dtype=np.int64), 3)
        y_prob = np.eye(NUM_CLASSES, dtype=np.float32)[y_true]
        report = compute_evaluation_metrics(y_true, y_prob)

        overall = report["overall"]
        self.assertAlmostEqual(overall["accuracy"], 1.0, places=6)
        self.assertAlmostEqual(overall["top2_accuracy"], 1.0, places=6)
        self.assertAlmostEqual(overall["macro_f1"], 1.0, places=6)
        self.assertAlmostEqual(overall["weighted_f1"], 1.0, places=6)
        self.assertAlmostEqual(overall["macro_roc_auc_ovr"], 1.0, places=6)
        self.assertEqual(set(report["per_class"].keys()), set(CLASS_NAMES))
        self.assertEqual(len(report["confusion_matrix"]["raw"]), NUM_CLASSES)

    def test_dry_run_training_and_end_to_end_evaluation(self) -> None:
        from src.evaluate import (
            CONFUSION_MATRIX_PLOT,
            ROC_CURVES_PLOT,
            TRAINING_CURVES_PLOT,
            load_trained_model,
            main as eval_main,
        )
        from src.train import main as train_main

        with tempfile.TemporaryDirectory(prefix="ham10000_train_eval_test_") as tmp_dir:
            models_dir = Path(tmp_dir)

            # 1. Run 1-epoch Stage 1 + 1-epoch Stage 2 dry-run training
            train_exit = train_main(
                [
                    "--dry-run",
                    "--models-dir",
                    str(models_dir),
                    "--stage1-epochs",
                    "1",
                    "--stage2-epochs",
                    "1",
                    "--batch-size",
                    "4",
                    "--weight-strategy",
                    "smoothed",
                    "--quiet",
                ]
            )
            self.assertEqual(train_exit, 0)

            checkpoint_path = models_dir / BEST_MODEL_FILENAME
            history_path = models_dir / TRAINING_HISTORY_FILENAME
            self.assertTrue(checkpoint_path.is_file(), "Checkpoint .keras file was not created.")
            self.assertGreater(checkpoint_path.stat().st_size, 0)
            self.assertTrue(history_path.is_file(), "training_history.json was not created.")

            history_data = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(history_data["stage1_epochs_run"], 1)
            self.assertEqual(history_data["stage2_epochs_run"], 1)
            self.assertEqual(history_data["stage2_start_epoch"], 1)
            self.assertEqual(history_data["total_epochs_run"], 2)

            merged = history_data["history"]
            for key in ("loss", "val_loss", "accuracy", "val_accuracy", "auc", "val_auc"):
                self.assertIn(key, merged)
                self.assertEqual(len(merged[key]), 2)
                self.assertTrue(all(np.isfinite(merged[key])))

            # Verify saved .keras checkpoint reloads cleanly with custom metrics
            reloaded = load_trained_model(checkpoint_path)
            self.assertIsNotNone(reloaded)

            # 2. Run evaluation & plotting using the saved checkpoint + training history
            eval_exit = eval_main(
                [
                    "--synthetic",
                    "--models-dir",
                    str(models_dir),
                    "--model-path",
                    str(checkpoint_path),
                    "--history-path",
                    str(history_path),
                    "--batch-size",
                    "4",
                ]
            )
            self.assertEqual(eval_exit, 0)

            report_path = models_dir / EVALUATION_REPORT_FILENAME
            self.assertTrue(report_path.is_file(), "evaluation_report.json was not created.")
            report = json.loads(report_path.read_text(encoding="utf-8"))

            for key in (
                "accuracy",
                "top2_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_precision",
                "weighted_recall",
                "weighted_f1",
                "macro_roc_auc_ovr",
                "weighted_roc_auc_ovr",
            ):
                self.assertIn(key, report["overall"])
                self.assertIsNotNone(report["overall"][key])

            self.assertEqual(set(report["per_class"].keys()), set(CLASS_NAMES))
            for code in CLASS_NAMES:
                cls_info = report["per_class"][code]
                self.assertGreater(cls_info["support"], 0)
                self.assertIsNotNone(cls_info["roc_auc_ovr"])

            plots_dir = models_dir / PLOTS_SUBDIR_NAME
            for plot_name in (CONFUSION_MATRIX_PLOT, ROC_CURVES_PLOT, TRAINING_CURVES_PLOT):
                plot_path = plots_dir / plot_name
                self.assertTrue(plot_path.is_file(), f"Missing plot: {plot_path}")
                header = plot_path.read_bytes()[:8]
                self.assertEqual(header, PNG_MAGIC, f"Invalid PNG header in {plot_path}")


if __name__ == "__main__":
    unittest.main()
