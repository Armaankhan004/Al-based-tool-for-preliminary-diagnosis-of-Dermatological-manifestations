"""Unit tests for the multimodal EfficientNetB4 + clinical metadata architecture.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import (
    IMAGE_INPUT_KEY,
    IMG_CHANNELS,
    IMG_SIZE,
    NUM_CLASSES,
    TABULAR_INPUT_KEY,
)

try:
    import numpy as np
    import tensorflow as tf

    HAS_TF = True
except ImportError:  # pragma: no cover
    HAS_TF = False


@unittest.skipUnless(HAS_TF, "Requires numpy and tensorflow.")
class TestMultimodalModel(unittest.TestCase):
    """Tests for model architecture, dataset integration, and two-stage fine-tuning."""

    @classmethod
    def setUpClass(cls) -> None:
        from src.dataset import _create_synthetic_samples
        from src.model import build_multimodal_model

        cls.num_tabular_features = 19
        cls.batch_size = 2
        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="ham10000_model_test_")
        cls.tmp_path = Path(cls._tmp_dir.name)
        cls.paths, cls.meta, cls.labels = _create_synthetic_samples(
            cls.tmp_path,
            num_samples=7,
            num_tabular_features=cls.num_tabular_features,
        )
        # Build once offline (weights=None) and reuse where state is reset cleanly
        cls.model = build_multimodal_model(
            num_tabular_features=cls.num_tabular_features,
            weights=None,
            freeze_backbone=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def test_architecture_inputs_layers_and_output_spec(self) -> None:
        input_names = {inp.name for inp in self.model.inputs}
        self.assertEqual(input_names, {IMAGE_INPUT_KEY, TABULAR_INPUT_KEY})

        img_layer = self.model.get_layer(IMAGE_INPUT_KEY)
        tab_layer = self.model.get_layer(TABULAR_INPUT_KEY)
        self.assertEqual(
            tuple(img_layer.output.shape),
            (None, IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS),
        )
        self.assertEqual(
            tuple(tab_layer.output.shape),
            (None, self.num_tabular_features),
        )

        # Verify named fusion components and output dimensions
        self.assertEqual(tuple(self.model.get_layer("visual_embedding").output.shape), (None, 256))
        self.assertEqual(tuple(self.model.get_layer("tabular_embedding").output.shape), (None, 32))
        self.assertEqual(tuple(self.model.get_layer("multimodal_fusion").output.shape), (None, 288))
        pred_layer = self.model.get_layer("predictions")
        self.assertEqual(tuple(pred_layer.output.shape), (None, NUM_CLASSES))
        self.assertEqual(pred_layer.compute_dtype, "float32")

    def test_forward_pass_with_dataset_batch(self) -> None:
        from src.dataset import create_multimodal_dataset

        ds = create_multimodal_dataset(
            self.paths,
            self.meta,
            self.labels,
            is_training=False,
            batch_size=self.batch_size,
            one_hot=False,
        )
        batch_inputs, _ = next(iter(ds))
        preds = self.model(batch_inputs, training=False)

        self.assertEqual(tuple(preds.shape), (self.batch_size, NUM_CLASSES))
        self.assertEqual(preds.dtype, tf.float32)
        self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(preds))))

        preds_np = preds.numpy()
        self.assertTrue(np.all(preds_np >= 0.0))
        self.assertTrue(np.all(preds_np <= 1.0))
        self.assertTrue(np.allclose(np.sum(preds_np, axis=-1), 1.0, atol=1e-5))

    def test_two_stage_backbone_trainability_and_bn_freeze(self) -> None:
        from src.model import (
            NON_BACKBONE_LAYER_NAMES,
            get_backbone_layers,
            set_backbone_trainable,
        )

        # Stage 1: Frozen backbone
        stage1 = set_backbone_trainable(self.model, trainable=False)
        backbone_layers = get_backbone_layers(self.model)
        self.assertGreater(len(backbone_layers), 100)
        self.assertEqual(stage1["unfrozen_layers"], 0)
        self.assertTrue(all(not layer.trainable for layer in backbone_layers))

        # Custom head & tabular layers must remain trainable in Stage 1
        for head_name in ("visual_embedding", "tabular_embedding", "fusion_dense", "predictions"):
            self.assertIn(head_name, NON_BACKBONE_LAYER_NAMES)
            self.assertTrue(self.model.get_layer(head_name).trainable)

        # Stage 2: Unfreeze top 30 backbone layers while keeping BatchNorm frozen
        stage2 = set_backbone_trainable(self.model, trainable=True, unfreeze_top_n=30)
        self.assertGreater(stage2["trainable"], stage1["trainable"])
        self.assertEqual(stage2["total"], stage1["total"])
        self.assertGreater(stage2["unfrozen_layers"], 0)
        self.assertGreater(stage2["frozen_bn_layers"], 0)

        for layer in backbone_layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                self.assertFalse(
                    layer.trainable,
                    f"Backbone BatchNormalization layer '{layer.name}' must remain frozen.",
                )

        # Verify fallback layer discovery works without cached private attribute
        cached_names = getattr(self.model, "_backbone_layer_names")
        try:
            delattr(self.model, "_backbone_layer_names")
            fallback_layers = get_backbone_layers(self.model)
            self.assertEqual(len(fallback_layers), len(backbone_layers))
        finally:
            self.model._backbone_layer_names = cached_names  # type: ignore[attr-defined]

        # Re-freezing returns exact Stage 1 trainable count
        refrozen = set_backbone_trainable(self.model, trainable=False)
        self.assertEqual(refrozen["trainable"], stage1["trainable"])

    def test_compile_and_evaluate_sparse_and_one_hot(self) -> None:
        from src.dataset import create_multimodal_dataset
        from src.model import compile_multimodal_model

        for one_hot in (False, True):
            compile_multimodal_model(
                self.model,
                learning_rate=1e-3,
                one_hot=one_hot,
            )
            ds = create_multimodal_dataset(
                self.paths,
                self.meta,
                self.labels,
                is_training=False,
                batch_size=self.batch_size,
                one_hot=one_hot,
            )
            results = self.model.evaluate(ds, verbose=0, return_dict=True)
            for metric_name in ("loss", "accuracy", "top2_accuracy", "auc"):
                self.assertIn(metric_name, results)
                self.assertTrue(
                    np.isfinite(results[metric_name]),
                    f"Metric '{metric_name}' was not finite for one_hot={one_hot}: {results}",
                )


if __name__ == "__main__":
    unittest.main()
