"""Unit tests for the multimodal DermatologyPredictor inference engine.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import CLASS_NAMES, NUM_CLASSES

try:
    import numpy as np
    from PIL import Image
    import tensorflow as tf  # noqa: F401

    HAS_DEPS = True
except ImportError:  # pragma: no cover
    HAS_DEPS = False


@unittest.skipUnless(HAS_DEPS, "Requires numpy, Pillow, scikit-learn, and tensorflow.")
class TestDermatologyPredictor(unittest.TestCase):
    """Tests for DermatologyPredictor in offline Demo Mode and edge-case inputs."""

    @classmethod
    def setUpClass(cls) -> None:
        from src.predict import DermatologyPredictor, generate_synthetic_lesion_image

        cls.predictor = DermatologyPredictor(demo_mode=True)
        cls.sample_pil = generate_synthetic_lesion_image(size=(256, 256))
        cls.sample_rgb_np = np.asarray(cls.sample_pil, dtype=np.uint8)

    def _assert_valid_prediction(self, result: dict) -> None:
        expected_keys = {
            "predicted_code",
            "predicted_name",
            "predicted_index",
            "confidence",
            "risk_level",
            "triage_guidance",
            "description",
            "probabilities",
            "is_demo_mode",
            "metadata_used",
        }
        self.assertTrue(expected_keys.issubset(result.keys()))
        self.assertTrue(result["is_demo_mode"])
        self.assertIn(result["predicted_code"], CLASS_NAMES)
        self.assertIn(result["risk_level"], {"High", "Moderate", "Low"})
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)

        probs = result["probabilities"]
        self.assertEqual(len(probs), NUM_CLASSES)
        self.assertEqual({item["code"] for item in probs}, set(CLASS_NAMES))

        prob_values = [item["probability"] for item in probs]
        # Verify strictly non-increasing order, finiteness, and sum to 1.0
        self.assertEqual(prob_values, sorted(prob_values, reverse=True))
        self.assertTrue(all(np.isfinite(p) and 0.0 <= p <= 1.0 for p in prob_values))
        self.assertAlmostEqual(sum(prob_values), 1.0, places=5)
        self.assertEqual(probs[0]["code"], result["predicted_code"])
        self.assertAlmostEqual(probs[0]["probability"], result["confidence"], places=6)

    def test_predict_numpy_rgb_image_and_metadata(self) -> None:
        result = self.predictor.predict(
            image_input=self.sample_rgb_np,
            age=52,
            sex="male",
            localization="back",
        )
        self._assert_valid_prediction(result)
        self.assertEqual(result["metadata_used"]["age"], 52.0)
        self.assertEqual(result["metadata_used"]["sex"], "male")
        self.assertEqual(result["metadata_used"]["localization"], "back")

    def test_predict_pil_image_and_file_path_consistency(self) -> None:
        res_pil = self.predictor.predict(
            image_input=self.sample_pil,
            age=45.0,
            sex="female",
            localization="face",
        )
        self._assert_valid_prediction(res_pil)

        with tempfile.TemporaryDirectory(prefix="ham10000_pred_test_") as tmp_dir:
            img_path = Path(tmp_dir) / "sample.png"
            self.sample_pil.save(img_path)
            res_path = self.predictor.predict(
                image_input=img_path,
                age=45.0,
                sex="female",
                localization="face",
            )
            self._assert_valid_prediction(res_path)
            self.assertEqual(res_pil["predicted_code"], res_path["predicted_code"])
            self.assertAlmostEqual(res_pil["confidence"], res_path["confidence"], places=5)

    def test_edge_cases_unseen_localization_missing_age_and_image_formats(self) -> None:
        # Unseen localization + missing age (None) + missing sex
        res_missing = self.predictor.predict(
            image_input=self.sample_rgb_np,
            age=None,
            sex=None,
            localization="custom_unseen_anatomical_site",
        )
        self._assert_valid_prediction(res_missing)
        self.assertIsNone(res_missing["metadata_used"]["age"])
        self.assertEqual(res_missing["metadata_used"]["sex"], "unknown")

        # NaN age & negative age + normalized [0, 1] float32 RGBA image
        rgba_unit = np.concatenate(
            [
                self.sample_rgb_np.astype(np.float32) / 255.0,
                np.ones((*self.sample_rgb_np.shape[:2], 1), dtype=np.float32),
            ],
            axis=-1,
        )
        res_nan_age = self.predictor.predict(
            image_input=rgba_unit,
            age=float("nan"),
            sex="FEMALE ",
            localization="lower extremity",
        )
        self._assert_valid_prediction(res_nan_age)
        self.assertIsNone(res_nan_age["metadata_used"]["age"])
        self.assertEqual(res_nan_age["metadata_used"]["sex"], "female")

        res_neg_age = self.predictor.predict(
            image_input=self.sample_rgb_np[..., 0],  # 2D grayscale array
            age=-10.0,
            sex="",
            localization="",
        )
        self._assert_valid_prediction(res_neg_age)
        self.assertIsNone(res_neg_age["metadata_used"]["age"])
        self.assertEqual(res_neg_age["metadata_used"]["sex"], "unknown")
        self.assertEqual(res_neg_age["metadata_used"]["localization"], "unknown")

    def test_strict_mode_raises_when_artifacts_missing(self) -> None:
        from src.predict import DermatologyPredictor

        with tempfile.TemporaryDirectory(prefix="ham10000_missing_") as tmp_dir:
            missing_dir = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                DermatologyPredictor(
                    model_path=missing_dir / "nonexistent.keras",
                    preprocessor_path=missing_dir / "nonexistent.joblib",
                    demo_mode=False,
                    allow_demo_fallback=False,
                )

    def test_cli_demo_entrypoint(self) -> None:
        from src.predict import main as predict_main

        exit_code = predict_main(
            [
                "--demo",
                "--age",
                "52",
                "--sex",
                "male",
                "--localization",
                "back",
                "--json",
            ]
        )
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
