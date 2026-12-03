"""Unit and smoke tests for class weights and the multimodal tf.data pipeline.

Run with either:
    python -m unittest discover -s tests -v
    pytest tests/test_pipeline.py -v

Tests automatically generate temporary synthetic dermoscopic JPEGs and tabular
arrays when the real HAM10000 dataset is not present locally.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import (
    CLASS_NAMES,
    IMAGE_INPUT_KEY,
    IMAGE_PATH_COL,
    IMG_CHANNELS,
    IMG_SIZE,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    TABULAR_INPUT_KEY,
    TARGET_IDX_COL,
    TEST_CSV_FILENAME,
    TEST_LABELS_NPY_FILENAME,
    TEST_META_NPY_FILENAME,
    TRAIN_CSV_FILENAME,
    TRAIN_LABELS_NPY_FILENAME,
    TRAIN_META_NPY_FILENAME,
    VAL_CSV_FILENAME,
    VAL_LABELS_NPY_FILENAME,
    VAL_META_NPY_FILENAME,
)

try:
    import numpy as np
    import pandas as pd

    HAS_NUMPY_PANDAS = True
except ImportError:  # pragma: no cover
    HAS_NUMPY_PANDAS = False

try:
    import sklearn  # noqa: F401

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    HAS_SKLEARN = False

try:
    import tensorflow as tf

    HAS_TF = True
except ImportError:  # pragma: no cover
    HAS_TF = False


@unittest.skipUnless(
    HAS_NUMPY_PANDAS and HAS_SKLEARN,
    "Requires numpy, pandas, and scikit-learn.",
)
class TestClassWeights(unittest.TestCase):
    """Tests for balanced and smoothed training-only class weight computation."""

    def setUp(self) -> None:
        # Imbalanced distribution mimicking HAM10000 (nv dominant, df rare)
        counts = [10, 15, 30, 3, 32, 200, 4]
        self.y_train = np.concatenate(
            [np.full(c, idx, dtype=np.int64) for idx, c in enumerate(counts)]
        )

    def test_balanced_weights_inverse_frequency(self) -> None:
        from src.class_weights import compute_class_weights

        weights = compute_class_weights(
            self.y_train, strategy="balanced", log_table=False
        )
        self.assertEqual(set(weights.keys()), set(range(NUM_CLASSES)))
        for key, value in weights.items():
            self.assertIsInstance(key, int)
            self.assertIsInstance(value, float)
            self.assertGreater(value, 0.0)

        # Rare class df (idx=3, count=3) must have a much larger weight than nv (idx=5, count=200)
        self.assertGreater(weights[3], weights[5] * 20.0)
        expected_nv = len(self.y_train) / (NUM_CLASSES * 200)
        self.assertAlmostEqual(weights[5], expected_nv, places=6)

    def test_smoothed_weights_temper_extremes(self) -> None:
        from src.class_weights import compute_class_weights

        balanced = compute_class_weights(
            self.y_train, strategy="balanced", log_table=False
        )
        smoothed = compute_class_weights(
            self.y_train,
            strategy="smoothed",
            smoothing_power=0.5,
            normalize_mean=True,
            log_table=False,
        )

        # Smoothed ratio between rarest and most common class must be strictly smaller
        balanced_ratio = balanced[3] / balanced[5]
        smoothed_ratio = smoothed[3] / smoothed[5]
        self.assertLess(smoothed_ratio, balanced_ratio)
        self.assertAlmostEqual(float(np.mean(list(smoothed.values()))), 1.0, places=6)

    def test_one_hot_labels_supported(self) -> None:
        from src.class_weights import compute_class_weights

        one_hot = np.eye(NUM_CLASSES, dtype=np.float32)[self.y_train]
        w_int = compute_class_weights(self.y_train, log_table=False)
        w_oh = compute_class_weights(one_hot, log_table=False)
        for idx in range(NUM_CLASSES):
            self.assertAlmostEqual(w_int[idx], w_oh[idx], places=6)

    def test_missing_class_handling(self) -> None:
        from src.class_weights import compute_class_weights

        y_missing = self.y_train[self.y_train != 3]
        with self.assertRaises(ValueError):
            compute_class_weights(y_missing, strict_all_classes=True, log_table=False)

        weights = compute_class_weights(
            y_missing, strict_all_classes=False, log_table=False
        )
        self.assertEqual(weights[3], 1.0)

    def test_format_table_contains_all_classes(self) -> None:
        from src.class_weights import compute_class_weights, format_class_weights_table

        weights = compute_class_weights(self.y_train, log_table=False)
        table = format_class_weights_table(self.y_train, weights)
        for code in CLASS_NAMES:
            self.assertIn(code, table)


@unittest.skipUnless(
    HAS_NUMPY_PANDAS and HAS_TF,
    "Requires numpy, pandas, and tensorflow.",
)
class TestMultimodalDataset(unittest.TestCase):
    """Tests for dual-input tf.data pipeline, shapes, dtypes, augmentation, and determinism."""

    def setUp(self) -> None:
        from src.dataset import _create_synthetic_samples

        self._tmp_dir = tempfile.TemporaryDirectory(prefix="ham10000_unit_")
        self.tmp_path = Path(self._tmp_dir.name)
        self.num_features = 19
        self.batch_size = 4
        self.paths, self.meta, self.labels = _create_synthetic_samples(
            self.tmp_path,
            num_samples=14,
            num_tabular_features=self.num_features,
        )

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    def test_shapes_dtypes_and_finite_values_sparse_and_onehot(self) -> None:
        from src.dataset import create_multimodal_dataset

        for one_hot in (False, True):
            ds = create_multimodal_dataset(
                self.paths,
                self.meta,
                self.labels,
                is_training=True,
                batch_size=self.batch_size,
                one_hot=one_hot,
            )
            inputs, y_batch = next(iter(ds))

            self.assertEqual(set(inputs.keys()), {IMAGE_INPUT_KEY, TABULAR_INPUT_KEY})
            images = inputs[IMAGE_INPUT_KEY]
            tabular = inputs[TABULAR_INPUT_KEY]

            self.assertEqual(
                tuple(images.shape),
                (self.batch_size, IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS),
            )
            self.assertEqual(tuple(tabular.shape), (self.batch_size, self.num_features))
            self.assertEqual(images.dtype, tf.float32)
            self.assertEqual(tabular.dtype, tf.float32)

            if one_hot:
                self.assertEqual(tuple(y_batch.shape), (self.batch_size, NUM_CLASSES))
                self.assertEqual(y_batch.dtype, tf.float32)
            else:
                self.assertEqual(tuple(y_batch.shape), (self.batch_size,))
                self.assertEqual(y_batch.dtype, tf.int32)

            self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(images))))
            self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(tabular))))
            self.assertGreaterEqual(float(tf.reduce_min(images)), 0.0)
            self.assertLessEqual(float(tf.reduce_max(images)), 255.0 + 1e-4)

    def test_augmentation_applies_only_to_train_and_eval_is_deterministic(self) -> None:
        from src.dataset import create_multimodal_dataset

        # Guardrail: eval split must reject augment=True
        with self.assertRaises(ValueError):
            create_multimodal_dataset(
                self.paths,
                self.meta,
                self.labels,
                is_training=False,
                augment=True,
                batch_size=self.batch_size,
            )

        train_aug = create_multimodal_dataset(
            self.paths,
            self.meta,
            self.labels,
            is_training=True,
            augment=True,
            shuffle=False,
            batch_size=self.batch_size,
        )
        val_ds = create_multimodal_dataset(
            self.paths,
            self.meta,
            self.labels,
            is_training=False,
            batch_size=self.batch_size,
        )

        train_inputs, train_y = next(iter(train_aug))
        val_pass_1_inputs, val_pass_1_y = next(iter(val_ds))
        val_pass_2_inputs, val_pass_2_y = next(iter(val_ds))

        # Validation passes must be bit-for-bit deterministic
        self.assertTrue(
            np.array_equal(
                val_pass_1_inputs[IMAGE_INPUT_KEY].numpy(),
                val_pass_2_inputs[IMAGE_INPUT_KEY].numpy(),
            )
        )
        self.assertTrue(
            np.array_equal(
                val_pass_1_inputs[TABULAR_INPUT_KEY].numpy(),
                val_pass_2_inputs[TABULAR_INPUT_KEY].numpy(),
            )
        )
        self.assertTrue(np.array_equal(val_pass_1_y.numpy(), val_pass_2_y.numpy()))

        # Augmented training images must differ from deterministic validation images
        mean_diff = float(
            tf.reduce_mean(
                tf.abs(
                    train_inputs[IMAGE_INPUT_KEY] - val_pass_1_inputs[IMAGE_INPUT_KEY]
                )
            )
        )
        self.assertGreater(mean_diff, 0.0)
        # Tabular vectors & labels remain identical when unshuffled
        self.assertTrue(
            np.allclose(
                train_inputs[TABULAR_INPUT_KEY].numpy(),
                val_pass_1_inputs[TABULAR_INPUT_KEY].numpy(),
            )
        )
        self.assertTrue(np.array_equal(train_y.numpy(), val_pass_1_y.numpy()))

    def test_build_datasets_from_processed_dir_layout(self) -> None:
        from src.dataset import build_datasets

        proc_dir = self.tmp_path / "processed"
        proc_dir.mkdir(parents=True, exist_ok=True)

        split_slices = {
            (TRAIN_CSV_FILENAME, TRAIN_META_NPY_FILENAME, TRAIN_LABELS_NPY_FILENAME): slice(0, 8),
            (VAL_CSV_FILENAME, VAL_META_NPY_FILENAME, VAL_LABELS_NPY_FILENAME): slice(8, 11),
            (TEST_CSV_FILENAME, TEST_META_NPY_FILENAME, TEST_LABELS_NPY_FILENAME): slice(11, 14),
        }
        for (csv_name, meta_name, label_name), slc in split_slices.items():
            pd.DataFrame(
                {
                    IMAGE_PATH_COL: self.paths[slc],
                    TARGET_IDX_COL: self.labels[slc],
                }
            ).to_csv(proc_dir / csv_name, index=False)
            np.save(proc_dir / meta_name, self.meta[slc])
            np.save(proc_dir / label_name, self.labels[slc])

        bundle = build_datasets(
            processed_dir=proc_dir,
            batch_size=self.batch_size,
            cache_train=True,
            cache_eval=True,
            verify_image_files=True,
        )
        self.assertEqual(bundle.num_tabular_features, self.num_features)
        self.assertEqual(bundle.split_sizes, {"train": 8, "val": 3, "test": 3})

        for split_ds in (bundle.train, bundle.val, bundle.test):
            inputs, labels = next(iter(split_ds))
            self.assertIn(IMAGE_INPUT_KEY, inputs)
            self.assertIn(TABULAR_INPUT_KEY, inputs)
            self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(inputs[IMAGE_INPUT_KEY]))))
            self.assertGreater(len(labels), 0)

    def test_run_smoke_test_entrypoint(self) -> None:
        from src.dataset import run_smoke_test

        # Uses real data if available in PROCESSED_DATA_DIR, else synthetic fallback
        run_smoke_test(processed_dir=PROCESSED_DATA_DIR, batch_size=4)


if __name__ == "__main__":
    unittest.main()
