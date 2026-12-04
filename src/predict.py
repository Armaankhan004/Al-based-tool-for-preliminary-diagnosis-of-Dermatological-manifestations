"""Reusable multimodal inference engine and CLI for HAM10000 dermatological diagnosis.

Provides ``DermatologyPredictor`` which combines:
  1. Image preprocessing (RGB normalization, ``380x380`` bilinear resize, and
     ``tf.keras.applications.efficientnet.preprocess_input``).
  2. Patient clinical metadata transformation (``age``, ``sex``, ``localization``)
     via the training-fitted scikit-learn ``ColumnTransformer`` (``preprocessor.joblib``).
  3. Two-branch EfficientNetB4 + MLP forward pass returning ranked probabilities
     and clinical triage metadata across all 7 HAM10000 categories.

Supports an explicit ``demo_mode=True`` (or optional automatic fallback) using an
offline ``weights=None`` model and canonical HAM10000 fallback preprocessor when
trained weights have not been generated locally yet—always clearly flagged via
``is_demo_mode=True``.

Usage:
    python -m src.predict --demo
    python -m src.predict --image path/to/lesion.jpg --age 52 --sex male --localization back
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.compose import ColumnTransformer

# Support both `python -m src.predict` and `python src/predict.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (  # noqa: E402
    BEST_MODEL_FILENAME,
    CATEGORICAL_FEATURES,
    CLASS_FULL_NAMES,
    CLASS_NAMES,
    IMAGE_INPUT_KEY,
    IMG_CHANNELS,
    IMG_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    NUMERIC_FEATURES,
    PREPROCESSOR_FILENAME,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TABULAR_INPUT_KEY,
)
from src.data_preprocessing import build_metadata_preprocessor  # noqa: E402
from src.model import SparseMulticlassAUC, build_multimodal_model  # noqa: E402

logger = logging.getLogger(__name__)

ImageInput = Union[str, Path, Image.Image, np.ndarray]

_NULL_LIKE_STRINGS = frozenset({"", "nan", "none", "null", "na", "n/a"})

# Canonical HAM10000 clinical metadata categories
SEX_OPTIONS: Tuple[str, ...] = ("male", "female", "unknown")
LOCALIZATION_OPTIONS: Tuple[str, ...] = (
    "back",
    "lower extremity",
    "trunk",
    "upper extremity",
    "abdomen",
    "face",
    "chest",
    "foot",
    "neck",
    "scalp",
    "hand",
    "ear",
    "genital",
    "acral",
    "unknown",
)

# Clinical triage metadata and educational summaries for all 7 HAM10000 categories
LESION_CLINICAL_INFO: Dict[str, Dict[str, str]] = {
    "mel": {
        "name": CLASS_FULL_NAMES["mel"],
        "risk_level": "High",
        "triage_guidance": (
            "Urgent evaluation by a board-certified dermatologist is strongly recommended "
            "for dermoscopic examination and potential excisional biopsy."
        ),
        "description": (
            "Melanoma is a malignant neoplasm arising from melanocytes. Early detection "
            "and surgical excision are critical because invasive melanoma carries a high "
            "risk of metastasis if left untreated."
        ),
    },
    "bcc": {
        "name": CLASS_FULL_NAMES["bcc"],
        "risk_level": "High",
        "triage_guidance": (
            "Prompt dermatology referral is recommended for clinical confirmation and "
            "curative local management."
        ),
        "description": (
            "Basal cell carcinoma is the most common malignant skin cancer, typically "
            "occurring on sun-exposed areas. While it rarely metastasizes, it can cause "
            "significant local tissue destruction if untreated."
        ),
    },
    "akiec": {
        "name": CLASS_FULL_NAMES["akiec"],
        "risk_level": "Moderate",
        "triage_guidance": (
            "Schedule a timely dermatological evaluation to assess for pre-malignant "
            "changes or squamous cell carcinoma in situ."
        ),
        "description": (
            "Actinic keratoses and intraepithelial carcinoma (Bowen's disease) represent "
            "sun-induced dysplastic epidermal lesions on the spectrum toward invasive "
            "squamous cell carcinoma."
        ),
    },
    "bkl": {
        "name": CLASS_FULL_NAMES["bkl"],
        "risk_level": "Low",
        "triage_guidance": (
            "Typically benign; monitor for changes in size, shape, or color and consult "
            "a clinician if any atypical features emerge."
        ),
        "description": (
            "Benign keratosis-like lesions encompass seborrheic keratoses, solar "
            "lentigines, and lichen-planus-like keratoses. Although benign, they can "
            "occasionally mimic melanoma visually."
        ),
    },
    "df": {
        "name": CLASS_FULL_NAMES["df"],
        "risk_level": "Low",
        "triage_guidance": (
            "Typically benign fibrous nodule; routine observation is usually sufficient "
            "unless symptomatic, rapidly changing, or clinically uncertain."
        ),
        "description": (
            "Dermatofibroma is a common benign dermal fibrous proliferation, often "
            "presenting as a firm papule on the lower extremities with a characteristic "
            "central white scar-like patch under dermoscopy."
        ),
    },
    "nv": {
        "name": CLASS_FULL_NAMES["nv"],
        "risk_level": "Low",
        "triage_guidance": (
            "Typically benign melanocytic mole; continue routine skin self-checks using "
            "ABCDE criteria and seek clinical review for evolving lesions."
        ),
        "description": (
            "Melanocytic nevi are benign proliferations of pigment-producing melanocytes. "
            "They represent the majority of pigmented skin lesions seen in dermatology."
        ),
    },
    "vasc": {
        "name": CLASS_FULL_NAMES["vasc"],
        "risk_level": "Low",
        "triage_guidance": (
            "Typically benign vascular lesion; consult a dermatologist if the lesion "
            "bleeds recurrently, grows rapidly, or shows atypical pigment."
        ),
        "description": (
            "Vascular lesions include cherry angiomas, angiokeratomas, pyogenic "
            "granulomas, and subcorneal hemorrhage, commonly characterized by red-to-purple "
            "lacunae on dermoscopic imaging."
        ),
    },
}


def generate_synthetic_lesion_image(
    size: Tuple[int, int] = (380, 380),
    seed: int = RANDOM_SEED,
) -> Image.Image:
    """Create a synthetic dermoscopy-like RGB ``PIL.Image`` for offline demo & tests."""
    rng = np.random.default_rng(seed)
    height, width = size
    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = height / 2.0, width / 2.0

    # Warm skin-tone background with soft dermoscope vignette
    norm_r = np.sqrt(((xx - cx) / (width * 0.5)) ** 2 + ((yy - cy) / (height * 0.5)) ** 2)
    vignette = np.clip(1.0 - 0.35 * (norm_r ** 2), 0.55, 1.0)

    r_ch = (218.0 + 8.0 * np.sin(xx / 40.0)) * vignette
    g_ch = (176.0 + 6.0 * np.cos(yy / 45.0)) * vignette
    b_ch = (154.0 + 5.0 * np.sin((xx + yy) / 60.0)) * vignette

    # Asymmetric pigmented lesion core + softer outer halo
    dx = (xx - (cx + 10.0)) / (width * 0.22)
    dy = (yy - (cy - 6.0)) / (height * 0.18)
    base_radius = np.hypot(dx, dy)
    lesion_dist = np.maximum(base_radius + 0.08 * np.sin(3.0 * np.arctan2(dy, dx)), 0.0)
    halo_weight = np.clip(1.0 - lesion_dist / 1.25, 0.0, 1.0) ** 1.4
    core_weight = np.clip(1.0 - lesion_dist / 0.75, 0.0, 1.0) ** 1.8

    r_ch = r_ch * (1.0 - 0.45 * halo_weight) - 45.0 * core_weight
    g_ch = g_ch * (1.0 - 0.58 * halo_weight) - 48.0 * core_weight
    b_ch = b_ch * (1.0 - 0.62 * halo_weight) - 42.0 * core_weight

    noise = rng.normal(0.0, 2.5, size=(height, width, 3))
    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1) + noise
    rgb_uint8 = np.clip(rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb_uint8)


def _build_demo_preprocessor() -> ColumnTransformer:
    """Build and fit a canonical 19-feature HAM10000 preprocessor for Demo Mode."""
    rows: List[Dict[str, Any]] = []
    ages = np.linspace(20.0, 85.0, len(LOCALIZATION_OPTIONS))
    for idx, loc in enumerate(LOCALIZATION_OPTIONS):
        rows.append(
            {
                "age": float(ages[idx]),
                "sex": SEX_OPTIONS[idx % len(SEX_OPTIONS)],
                "localization": loc,
            }
        )
    reference_df = pd.DataFrame(rows)
    for cat_col in CATEGORICAL_FEATURES:
        reference_df[cat_col] = reference_df[cat_col].astype("object")

    preprocessor = build_metadata_preprocessor()
    preprocessor.fit(reference_df[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]])
    return preprocessor


def _clean_single_age(age: Optional[float]) -> float:
    """Normalize single patient age input to float or ``np.nan`` for imputation."""
    if age is None:
        return float("nan")
    try:
        val = float(age)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(val) or val < 0.0:
        return float("nan")
    return val


def _clean_single_category(value: Optional[str]) -> Any:
    """Normalize a categorical clinical metadata token to lowercase or ``np.nan``."""
    if value is None:
        return np.nan
    try:
        if pd.isna(value):
            return np.nan
    except TypeError:
        pass
    cleaned = str(value).strip().lower()
    return np.nan if cleaned in _NULL_LIKE_STRINGS else cleaned


def _coerce_image_to_rgb_array(image_input: ImageInput) -> np.ndarray:
    """Convert a file path, ``PIL.Image``, or NumPy array into a float32 RGB array ``[0, 255]``."""
    if isinstance(image_input, (str, Path)):
        img_path = Path(image_input)
        if not img_path.is_file():
            raise FileNotFoundError(f"Image file not found: '{img_path}'")
        with Image.open(img_path) as pil_img:
            arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
        return arr

    if isinstance(image_input, Image.Image):
        return np.asarray(image_input.convert("RGB"), dtype=np.float32)

    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3:
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            elif arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
            elif arr.shape[-1] != 3:
                raise ValueError(
                    f"Expected image array with 1, 3, or 4 channels, got shape {arr.shape}."
                )
        else:
            raise ValueError(
                f"Expected 2D or 3D image array, got shape {arr.shape}."
            )

        if np.issubdtype(arr.dtype, np.floating):
            arr_f32 = arr.astype(np.float32)
            if not np.all(np.isfinite(arr_f32)):
                raise ValueError("Input image array contains NaN or infinite values.")
            max_val = float(np.max(arr_f32)) if arr_f32.size > 0 else 0.0
            min_val = float(np.min(arr_f32)) if arr_f32.size > 0 else 0.0
            if 0.0 <= min_val and 0.0 < max_val <= 1.0:
                arr_f32 = arr_f32 * 255.0
            return np.clip(arr_f32, 0.0, 255.0)

        return np.clip(arr.astype(np.float32), 0.0, 255.0)

    raise TypeError(
        f"Unsupported image_input type '{type(image_input).__name__}'. "
        "Pass a file path, PIL.Image.Image, or NumPy RGB ndarray."
    )



def _assess_dermoscopic_validity(rgb_array: np.ndarray) -> Tuple[bool, str]:
    """Lightweight pre-check for pure gray/white documents & monochrome graphics; primary OOD check uses deep features."""
    arr = rgb_array.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

    # Pale skin still has warm red > blue tint; pure gray/white scanned documents have R ≈ G ≈ B
    channel_spread = np.max(arr, axis=-1) - np.min(arr, axis=-1)
    pure_gray_white_ratio = float(np.mean((channel_spread < 0.045) & (np.mean(arr, axis=-1) > 0.55)))
    if pure_gray_white_ratio > 0.65:
        return (
            False,
            f"Image appears to be a grayscale/white document or screenshot "
            f"({pure_gray_white_ratio:.0%} neutral gray/white pixels). Please upload a close-up skin lesion photo.",
        )

    # Reject completely blue/green non-skin frames where warm skin tones are absent
    warm_ratio = float(np.mean(r >= (b - 0.02)))
    if warm_ratio < 0.25:
        return (
            False,
            f"Insufficient skin/lesion chromaticity detected ({warm_ratio:.0%}). "
            f"Please upload a clear, close-up dermoscopic or clinical skin lesion image.",
        )

    return True, "Valid skin/lesion visual domain."


class DermatologyPredictor:
    """End-to-end multimodal inference wrapper for HAM10000 skin lesion screening.

    Loads the trained EfficientNetB4 + tabular fusion Keras model and the saved
    scikit-learn ``ColumnTransformer`` preprocessor. When ``demo_mode=True`` (or
    when ``allow_demo_fallback=True`` and trained artifacts are missing), builds
    an offline ``weights=None`` fallback model and flags ``is_demo_mode=True`` in
    every prediction response.
    """

    def __init__(
        self,
        model_path: Path = MODELS_DIR / BEST_MODEL_FILENAME,
        preprocessor_path: Path = PROCESSED_DATA_DIR / PREPROCESSOR_FILENAME,
        *,
        img_size: Tuple[int, int] = IMG_SIZE,
        demo_mode: bool = False,
        allow_demo_fallback: bool = False,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.img_size = img_size
        self.is_demo_mode = False
        self.demo_reason: Optional[str] = None

        if demo_mode:
            self._init_demo(reason="Explicitly initialized with demo_mode=True.", seed=seed)
            return

        missing_artifacts: List[str] = []
        if not self.model_path.is_file():
            missing_artifacts.append(f"model ({self.model_path})")
        if not self.preprocessor_path.is_file():
            missing_artifacts.append(f"preprocessor ({self.preprocessor_path})")

        if missing_artifacts:
            reason = (
                f"Missing required trained artifacts: {', '.join(missing_artifacts)}."
            )
            if allow_demo_fallback:
                logger.warning("%s Falling back to Demo Mode (weights=None).", reason)
                self._init_demo(reason=reason, seed=seed)
                return
            raise FileNotFoundError(
                f"{reason} Run `python -m src.data_preprocessing` and "
                "`python -m src.train`, or initialize DermatologyPredictor(demo_mode=True)."
            )

        logger.info("Loading fitted metadata preprocessor from %s", self.preprocessor_path)
        self.preprocessor: ColumnTransformer = joblib.load(self.preprocessor_path)

        logger.info("Loading trained multimodal model from %s", self.model_path)
        self.model: tf.keras.Model = tf.keras.models.load_model(
            self.model_path,
            custom_objects={"SparseMulticlassAUC": SparseMulticlassAUC},
        )

        # Verify tabular feature alignment between preprocessor and loaded model
        expected_dim = self._infer_model_tabular_dim()
        sample_vec = self.preprocess_metadata(age=50.0, sex="unknown", localization="unknown")
        if expected_dim is not None and sample_vec.shape[1] != expected_dim:
            raise ValueError(
                f"Feature dimension mismatch between preprocessor ({sample_vec.shape[1]}) "
                f"and loaded model tabular_input ({expected_dim})."
            )
        self.num_tabular_features = int(sample_vec.shape[1])

    def _init_demo(self, *, reason: str, seed: int) -> None:
        """Initialize an offline uninitialized model + canonical fallback preprocessor."""
        tf.keras.utils.set_random_seed(seed)
        self.preprocessor = _build_demo_preprocessor()
        sample_vec = self.preprocess_metadata(age=50.0, sex="unknown", localization="unknown")
        self.num_tabular_features = int(sample_vec.shape[1])
        self.model = build_multimodal_model(
            num_tabular_features=self.num_tabular_features,
            img_size=self.img_size,
            num_classes=NUM_CLASSES,
            weights=None,
            freeze_backbone=True,
        )
        self.is_demo_mode = True
        self.demo_reason = reason
        logger.info(
            "Initialized DermatologyPredictor in DEMO MODE (tabular_dim=%d): %s",
            self.num_tabular_features,
            reason,
        )

    def _infer_model_tabular_dim(self) -> Optional[int]:
        """Inspect the loaded Keras model's ``tabular_input`` feature dimension."""
        try:
            tab_layer = self.model.get_layer(TABULAR_INPUT_KEY)
            shape = tab_layer.output.shape
            return int(shape[-1]) if shape[-1] is not None else None
        except ValueError:
            return None

    def preprocess_image(self, image_input: ImageInput) -> tf.Tensor:
        """Preprocess a single dermoscopic image to ``(1, 380, 380, 3)`` for EfficientNetB4."""
        rgb_arr = _coerce_image_to_rgb_array(image_input)
        img_tensor = tf.convert_to_tensor(rgb_arr, dtype=tf.float32)
        img_tensor = tf.image.resize(
            img_tensor,
            size=[self.img_size[0], self.img_size[1]],
            method=tf.image.ResizeMethod.BILINEAR,
        )
        img_tensor = tf.clip_by_value(img_tensor, 0.0, 255.0)
        img_tensor = tf.expand_dims(img_tensor, axis=0)
        img_tensor = tf.keras.applications.efficientnet.preprocess_input(img_tensor)
        img_tensor = tf.cast(img_tensor, tf.float32)
        img_tensor.set_shape([1, self.img_size[0], self.img_size[1], IMG_CHANNELS])
        return img_tensor

    def preprocess_metadata(
        self,
        age: Optional[float],
        sex: Optional[str],
        localization: Optional[str],
    ) -> np.ndarray:
        """Transform single-patient clinical metadata via the fitted ``ColumnTransformer``."""
        clean_age = _clean_single_age(age)
        clean_sex = _clean_single_category(sex)
        clean_loc = _clean_single_category(localization)

        row_df = pd.DataFrame(
            {
                "age": pd.Series([clean_age], dtype="float64"),
                "sex": pd.Series([clean_sex], dtype="object"),
                "localization": pd.Series([clean_loc], dtype="object"),
            }
        )
        transformed = np.asarray(
            self.preprocessor.transform(row_df[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]]),
            dtype=np.float32,
        )
        if not np.all(np.isfinite(transformed)):
            raise ValueError("Preprocessed tabular vector contains NaN or infinite values.")
        return transformed

    def predict(
        self,
        image_input: ImageInput,
        age: Optional[float],
        sex: Optional[str],
        localization: Optional[str],
    ) -> Dict[str, Any]:
        """Run multimodal inference and return structured diagnosis & triage results.

        Args:
            image_input: Path to lesion image, ``PIL.Image.Image``, or NumPy RGB array.
            age: Patient age in years (``None`` / ``NaN`` triggers training-median imputation).
            sex: Patient biological sex (e.g., ``'male'``, ``'female'``, ``'unknown'``).
            localization: Anatomical site (e.g., ``'back'``, ``'face'``, ``'unknown'``).

        Returns:
            Dictionary containing ``predicted_code``, ``predicted_name``, ``confidence``,
            ``risk_level``, ``triage_guidance``, ``description``, ``probabilities``
            (all 7 classes sorted descending), and ``is_demo_mode``.
        """
        rgb_array = _coerce_image_to_rgb_array(image_input)
        domain_valid, domain_reason = _assess_dermoscopic_validity(rgb_array)
        img_batch = self.preprocess_image(rgb_array)
        meta_batch = tf.convert_to_tensor(
            self.preprocess_metadata(age=age, sex=sex, localization=localization),
            dtype=tf.float32,
        )

        raw_probs = self.model(
            {
                IMAGE_INPUT_KEY: img_batch,
                TABULAR_INPUT_KEY: meta_batch,
            },
            training=False,
        ).numpy()[0]

        ood_cos_sim = None
        ood_cos_thresh = None
        ood_file = Path(__file__).resolve().parents[1] / "models" / "ood_detector.npz"
        if not self.is_demo_mode and ood_file.exists():
            if not hasattr(self, "_vis_model"):
                backbone = next(l for l in self.model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
                self._vis_model = tf.keras.Model(
                    inputs=self.model.input[IMAGE_INPUT_KEY],
                    outputs=backbone.output,
                )
                ood_data = np.load(ood_file)
                self._ood_centroids = ood_data["centroids"].astype(np.float64)
                self._ood_cos_thresh = float(ood_data["cos_threshold"])
            v = self._vis_model(img_batch, training=False).numpy()[0].astype(np.float64)
            v_norm = v / (np.linalg.norm(v) + 1e-12)
            ood_cos_sim = float(np.max(v_norm @ self._ood_centroids.T))
            ood_cos_thresh = self._ood_cos_thresh

        if not np.all(np.isfinite(raw_probs)):
            raise RuntimeError("Model inference produced NaN or infinite probabilities.")

        # Re-normalize defensively to guard against floating-point rounding drift
        prob_sum = float(np.sum(raw_probs))
        probs = raw_probs / prob_sum if prob_sum > 0.0 else np.full(NUM_CLASSES, 1.0 / NUM_CLASSES)

        ranked_probs: List[Dict[str, Any]] = []
        for class_idx, code in enumerate(CLASS_NAMES):
            info = LESION_CLINICAL_INFO[code]
            ranked_probs.append(
                {
                    "class_index": class_idx,
                    "code": code,
                    "name": info["name"],
                    "risk_level": info["risk_level"],
                    "probability": float(probs[class_idx]),
                }
            )
        ranked_probs.sort(key=lambda item: item["probability"], reverse=True)

        top = ranked_probs[0]
        top_code = str(top["code"])
        top_info = LESION_CLINICAL_INFO[top_code]

        top = ranked_probs[0]
        top_code = str(top["code"])
        top_info = LESION_CLINICAL_INFO[top_code]
        top_prob = float(top["probability"])

        # Compute normalized Shannon entropy across the 7 classes (0 = certain, 1 = uniform)
        eps = 1e-12
        norm_entropy = float(-np.sum(probs * np.log(np.clip(probs, eps, 1.0))) / np.log(NUM_CLASSES))

        if self.is_demo_mode:
            is_valid_lesion = True
            rejection_reason = None
        elif not domain_valid:
            is_valid_lesion = False
            rejection_reason = domain_reason
        elif ood_cos_sim is not None and ood_cos_sim < ood_cos_thresh:
            is_valid_lesion = False
            rejection_reason = (
                f"Out-of-distribution visual features detected (dermoscopic similarity={ood_cos_sim:.3f} < {ood_cos_thresh:.3f}). "
                f"This photo does not match close-up skin lesion morphology (e.g., portrait, scenery, or non-skin object)."
            )
        elif top_prob < 0.55 or norm_entropy > 0.75:
            is_valid_lesion = False
            rejection_reason = (
                f"Low diagnostic confidence ({top_prob:.1%}) and high prediction uncertainty "
                f"(entropy={norm_entropy:.2f}). The image may not be a clear dermoscopic skin lesion."
            )
        else:
            is_valid_lesion = True
            rejection_reason = None

        return {
            "is_valid_lesion": is_valid_lesion,
            "rejection_reason": rejection_reason,
            "normalized_entropy": norm_entropy,
            "predicted_code": top_code if is_valid_lesion else "invalid",
            "predicted_name": top_info["name"] if is_valid_lesion else "Unrecognized / Non-Lesion Input",
            "predicted_index": int(top["class_index"]) if is_valid_lesion else -1,
            "confidence": top_prob,
            "risk_level": top_info["risk_level"] if is_valid_lesion else "Invalid",
            "triage_guidance": (
                top_info["triage_guidance"]
                if is_valid_lesion
                else "No clinical triage issued. Upload a focused, well-lit close-up image of a skin lesion."
            ),
            "description": (
                top_info["description"]
                if is_valid_lesion
                else (rejection_reason or "Input failed out-of-distribution skin lesion validation.")
            ),
            "probabilities": ranked_probs,
            "is_demo_mode": self.is_demo_mode,
            "metadata_used": {
                "age": None if np.isnan(_clean_single_age(age)) else float(_clean_single_age(age)),
                "sex": (
                    "unknown"
                    if pd.isna(_clean_single_category(sex))
                    else str(_clean_single_category(sex))
                ),
                "localization": (
                    "unknown"
                    if pd.isna(_clean_single_category(localization))
                    else str(_clean_single_category(localization))
                ),
            },
        }


def _format_cli_result(result: Dict[str, Any]) -> str:
    """Format a prediction dictionary into a clean console report."""
    mode_banner = (
        " [DEMO MODE — UNTRAINED WEIGHTS, ILLUSTRATIVE ONLY]"
        if result["is_demo_mode"]
        else " [TRAINED MODEL]"
    )
    lines = [
        f"\n=== Multimodal Dermatology Preliminary Screening{mode_banner} ===",
        f"Top Prediction : {result['predicted_name']} ({result['predicted_code']})",
        f"Confidence     : {result['confidence'] * 100:.2f}%",
        f"Clinical Risk  : {result['risk_level']}",
        f"Patient Context: age={result['metadata_used']['age']}, "
        f"sex={result['metadata_used']['sex']}, "
        f"localization={result['metadata_used']['localization']}",
        f"Triage Note    : {result['triage_guidance']}",
        "",
        "Ranked Class Probabilities:",
        f"  {'Code':<6} | {'Prob':>7} | {'Risk':<8} | Clinical Category",
        f"  {'-' * 6}-+-{'-' * 7}-+-{'-' * 8}-+-{'-' * 44}",
    ]
    for item in result["probabilities"]:
        lines.append(
            f"  {item['code']:<6} | {item['probability'] * 100:>6.2f}% | "
            f"{item['risk_level']:<8} | {item['name']}"
        )
    lines.append(
        "\nDisclaimer: Research prototype only — not a substitute for clinical evaluation."
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single-lesion multimodal prediction."""
    parser = argparse.ArgumentParser(
        description="Run multimodal preliminary skin lesion inference (EfficientNetB4 + metadata)."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to a dermoscopic skin lesion image (.jpg/.jpeg/.png). Optional in --demo mode.",
    )
    parser.add_argument(
        "--age",
        type=float,
        default=52.0,
        help="Patient age in years (default: 52.0).",
    )
    parser.add_argument(
        "--sex",
        type=str,
        default="male",
        help="Patient sex: male, female, or unknown (default: male).",
    )
    parser.add_argument(
        "--localization",
        type=str,
        default="back",
        help="Anatomical site of the lesion (default: back).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODELS_DIR / BEST_MODEL_FILENAME,
        help=f"Path to trained .keras model (default: {MODELS_DIR / BEST_MODEL_FILENAME}).",
    )
    parser.add_argument(
        "--preprocessor-path",
        type=Path,
        default=PROCESSED_DATA_DIR / PREPROCESSOR_FILENAME,
        help=f"Path to preprocessor.joblib (default: {PROCESSED_DATA_DIR / PREPROCESSOR_FILENAME}).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run in offline Demo Mode with an uninitialized model and synthetic lesion if --image is omitted.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON instead of formatted console text.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for multimodal dermatological prediction."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    args = parse_args(argv)

    if args.image is None and not args.demo:
        logger.error("Provide --image <path> or pass --demo to test with a synthetic lesion.")
        return 1

    try:
        predictor = DermatologyPredictor(
            model_path=args.model_path,
            preprocessor_path=args.preprocessor_path,
            demo_mode=args.demo,
        )
        image_input: ImageInput = (
            args.image if args.image is not None else generate_synthetic_lesion_image()
        )
        result = predictor.predict(
            image_input=image_input,
            age=args.age,
            sex=args.sex,
            localization=args.localization,
        )
    except Exception as exc:
        logger.error("Inference failed: %s", exc)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(_format_cli_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
