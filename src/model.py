"""Multimodal EfficientNetB4 + Clinical Metadata Fusion Architecture for HAM10000.

Constructs a two-branch Keras Functional API model aligned 100% with the dual-input
dictionary produced by ``src.dataset``:
    - ``image_input``: ``(IMG_HEIGHT, IMG_WIDTH, 3)`` (default ``380x380x3``)
      -> EfficientNetB4 backbone -> GAP -> BN -> Dropout(0.3) -> Dense(256, relu)
    - ``tabular_input``: ``(num_tabular_features,)``
      -> Dense(64, relu) -> BN -> Dropout(0.2) -> Dense(32, relu)
    - Fusion head:
      Concatenate([visual_embedding, tabular_embedding])
      -> Dense(128, relu) -> BN -> Dropout(0.3)
      -> Dense(NUM_CLASSES, activation="softmax", dtype="float32")

Includes helpers for two-stage transfer learning (``set_backbone_trainable``) and
model compilation (``compile_multimodal_model``) supporting both sparse integer
and one-hot label formats from ``src.dataset``.

Usage:
    python -m src.model
    python -m src.model --num-tabular-features 19 --unfreeze-top-n 30
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

# Support both `python -m src.model` and `python src/model.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (  # noqa: E402
    IMAGE_INPUT_KEY,
    IMG_CHANNELS,
    IMG_SIZE,
    NUM_CLASSES,
    TABULAR_INPUT_KEY,
)

logger = logging.getLogger(__name__)

# Explicit layer names for all non-backbone layers so backbone isolation remains
# deterministic even after saving and reloading a `.keras` model from disk.
NON_BACKBONE_LAYER_NAMES = frozenset(
    {
        IMAGE_INPUT_KEY,
        TABULAR_INPUT_KEY,
        "visual_gap",
        "visual_bn",
        "visual_dropout",
        "visual_embedding",
        "tabular_dense_1",
        "tabular_bn_1",
        "tabular_dropout_1",
        "tabular_embedding",
        "multimodal_fusion",
        "fusion_dense",
        "fusion_bn",
        "fusion_dropout",
        "predictions",
    }
)


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameter configuration for the multimodal EfficientNetB4 model."""

    num_tabular_features: int
    img_size: Tuple[int, int] = IMG_SIZE
    num_classes: int = NUM_CLASSES
    weights: Optional[str] = "imagenet"
    visual_embedding_dim: int = 256
    visual_dropout: float = 0.3
    tabular_hidden_dim: int = 64
    tabular_embedding_dim: int = 32
    tabular_dropout: float = 0.2
    fusion_hidden_dim: int = 128
    fusion_dropout: float = 0.3
    freeze_backbone: bool = True
    model_name: str = "ham10000_multimodal_efficientnetb4"

    def validate(self) -> None:
        """Validate model hyperparameters."""
        if self.num_tabular_features <= 0:
            raise ValueError(
                f"num_tabular_features must be positive, got {self.num_tabular_features}."
            )
        if self.img_size[0] <= 0 or self.img_size[1] <= 0:
            raise ValueError(f"img_size dimensions must be positive, got {self.img_size}.")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}.")
        for name, rate in (
            ("visual_dropout", self.visual_dropout),
            ("tabular_dropout", self.tabular_dropout),
            ("fusion_dropout", self.fusion_dropout),
        ):
            if not 0.0 <= rate < 1.0:
                raise ValueError(f"{name} must be in [0.0, 1.0), got {rate}.")


@tf.keras.utils.register_keras_serializable(package="dermatology")
class SparseMulticlassAUC(tf.keras.metrics.AUC):
    """ROC-AUC metric wrapper accepting sparse integer class targets ``(B,)``.

    Standard ``tf.keras.metrics.AUC`` requires ``y_true`` and ``y_pred`` to share
    shape ``(B, num_classes)``. This subclass one-hot encodes sparse integer labels
    on the fly so ``compile_multimodal_model(..., one_hot=False)`` reports AUC
    seamlessly alongside ``SparseCategoricalCrossentropy``.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        name: str = "auc",
        curve: str = "ROC",
        multi_label: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(name=name, curve=curve, multi_label=multi_label, **kwargs)
        self.num_classes = int(num_classes)

    def update_state(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        sample_weight: Optional[tf.Tensor] = None,
    ) -> None:
        y_true_flat = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_true_one_hot = tf.one_hot(y_true_flat, depth=self.num_classes, dtype=tf.float32)
        super().update_state(y_true_one_hot, y_pred, sample_weight=sample_weight)

    def get_config(self) -> Dict[str, object]:
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


def build_multimodal_model(
    num_tabular_features: int,
    *,
    img_size: Tuple[int, int] = IMG_SIZE,
    num_classes: int = NUM_CLASSES,
    weights: Optional[str] = "imagenet",
    freeze_backbone: bool = True,
    visual_embedding_dim: int = 256,
    visual_dropout: float = 0.3,
    tabular_hidden_dim: int = 64,
    tabular_embedding_dim: int = 32,
    tabular_dropout: float = 0.2,
    fusion_hidden_dim: int = 128,
    fusion_dropout: float = 0.3,
    model_name: str = "ham10000_multimodal_efficientnetb4",
) -> tf.keras.Model:
    """Build the two-branch EfficientNetB4 + clinical metadata fusion model.

    Args:
        num_tabular_features: Dimensionality of the preprocessed metadata vector
            (e.g., 19 from ``src.data_preprocessing``).
        img_size: Input image ``(height, width)`` (default ``(380, 380)``).
        num_classes: Number of HAM10000 diagnostic classes (default 7).
        weights: Pretrained backbone weights (``'imagenet'``, local path, or ``None``
            for fast offline unit testing).
        freeze_backbone: If True (default), freeze all EfficientNetB4 backbone
            layers for Stage 1 feature extraction warmup.
        visual_embedding_dim: Output dimension of ``visual_embedding`` (default 256).
        visual_dropout: Dropout rate before ``visual_embedding`` (default 0.3).
        tabular_hidden_dim: Hidden width of tabular MLP first layer (default 64).
        tabular_embedding_dim: Output dimension of ``tabular_embedding`` (default 32).
        tabular_dropout: Dropout rate in tabular MLP branch (default 0.2).
        fusion_hidden_dim: Hidden width of fusion dense layer (default 128).
        fusion_dropout: Dropout rate before final softmax layer (default 0.3).
        model_name: Keras model name.

    Returns:
        Uncompiled ``tf.keras.Model`` expecting dictionary inputs
        ``{"image_input": ..., "tabular_input": ...}`` and outputting softmax
        probabilities of shape ``(batch_size, num_classes)`` in ``float32``.
    """
    cfg = ModelConfig(
        num_tabular_features=num_tabular_features,
        img_size=img_size,
        num_classes=num_classes,
        weights=weights,
        visual_embedding_dim=visual_embedding_dim,
        visual_dropout=visual_dropout,
        tabular_hidden_dim=tabular_hidden_dim,
        tabular_embedding_dim=tabular_embedding_dim,
        tabular_dropout=tabular_dropout,
        fusion_hidden_dim=fusion_hidden_dim,
        fusion_dropout=fusion_dropout,
        freeze_backbone=freeze_backbone,
        model_name=model_name,
    )
    cfg.validate()

    # ------------------------------------------------------------------
    # 1. Visual Branch: EfficientNetB4 + Projection Head
    # ------------------------------------------------------------------
    image_input = tf.keras.Input(
        shape=(cfg.img_size[0], cfg.img_size[1], IMG_CHANNELS),
        dtype="float32",
        name=IMAGE_INPUT_KEY,
    )
    backbone = tf.keras.applications.EfficientNetB4(
        include_top=False,
        weights=cfg.weights,
        input_tensor=image_input,
    )

    x_vis = tf.keras.layers.GlobalAveragePooling2D(name="visual_gap")(backbone.output)
    x_vis = tf.keras.layers.BatchNormalization(name="visual_bn")(x_vis)
    x_vis = tf.keras.layers.Dropout(cfg.visual_dropout, name="visual_dropout")(x_vis)
    visual_embedding = tf.keras.layers.Dense(
        cfg.visual_embedding_dim,
        activation="relu",
        name="visual_embedding",
    )(x_vis)

    # ------------------------------------------------------------------
    # 2. Tabular Metadata Branch: Clinical Context MLP
    # ------------------------------------------------------------------
    tabular_input = tf.keras.Input(
        shape=(cfg.num_tabular_features,),
        dtype="float32",
        name=TABULAR_INPUT_KEY,
    )
    x_tab = tf.keras.layers.Dense(
        cfg.tabular_hidden_dim,
        activation="relu",
        name="tabular_dense_1",
    )(tabular_input)
    x_tab = tf.keras.layers.BatchNormalization(name="tabular_bn_1")(x_tab)
    x_tab = tf.keras.layers.Dropout(cfg.tabular_dropout, name="tabular_dropout_1")(x_tab)
    tabular_embedding = tf.keras.layers.Dense(
        cfg.tabular_embedding_dim,
        activation="relu",
        name="tabular_embedding",
    )(x_tab)

    # ------------------------------------------------------------------
    # 3. Multimodal Feature Fusion & Classification Head
    # ------------------------------------------------------------------
    fused = tf.keras.layers.Concatenate(name="multimodal_fusion")(
        [visual_embedding, tabular_embedding]
    )
    x_fused = tf.keras.layers.Dense(
        cfg.fusion_hidden_dim,
        activation="relu",
        name="fusion_dense",
    )(fused)
    x_fused = tf.keras.layers.BatchNormalization(name="fusion_bn")(x_fused)
    x_fused = tf.keras.layers.Dropout(cfg.fusion_dropout, name="fusion_dropout")(x_fused)
    predictions = tf.keras.layers.Dense(
        cfg.num_classes,
        activation="softmax",
        dtype="float32",
        name="predictions",
    )(x_fused)

    model = tf.keras.Model(
        inputs={
            IMAGE_INPUT_KEY: image_input,
            TABULAR_INPUT_KEY: tabular_input,
        },
        outputs=predictions,
        name=cfg.model_name,
    )

    # Record exact backbone layer names (excluding InputLayer) in topological order
    backbone_layer_names = [
        layer.name
        for layer in backbone.layers
        if not isinstance(layer, tf.keras.layers.InputLayer)
    ]
    model._backbone_layer_names = tuple(backbone_layer_names)  # type: ignore[attr-defined]

    if cfg.freeze_backbone:
        set_backbone_trainable(model, trainable=False)

    return model


def get_backbone_layers(model: tf.keras.Model) -> List[tf.keras.layers.Layer]:
    """Return the ordered list of EfficientNetB4 backbone layers inside ``model``.

    Works both immediately after ``build_multimodal_model`` and after reloading a
    serialized ``.keras`` model from disk.
    """
    recorded_names: Optional[Tuple[str, ...]] = getattr(
        model, "_backbone_layer_names", None
    )
    if recorded_names:
        layer_by_name = {layer.name: layer for layer in model.layers}
        resolved = [
            layer_by_name[name] for name in recorded_names if name in layer_by_name
        ]
        if resolved:
            return resolved

    # Fallback for models reloaded via tf.keras.models.load_model()
    return [
        layer
        for layer in model.layers
        if not isinstance(layer, tf.keras.layers.InputLayer)
        and layer.name not in NON_BACKBONE_LAYER_NAMES
    ]


def count_parameters(model: tf.keras.Model) -> Dict[str, int]:
    """Return exact total, trainable, and non-trainable scalar parameter counts."""
    trainable = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    non_trainable = int(sum(int(np.prod(w.shape)) for w in model.non_trainable_weights))
    return {
        "total": trainable + non_trainable,
        "trainable": trainable,
        "non_trainable": non_trainable,
    }


def set_backbone_trainable(
    model: tf.keras.Model,
    trainable: bool = False,
    unfreeze_top_n: Optional[int] = 30,
) -> Dict[str, int]:
    """Toggle EfficientNetB4 backbone trainability for two-stage fine-tuning.

    - **Stage 1 (``trainable=False``):** Freezes all EfficientNetB4 backbone layers
      while keeping the visual projection head, tabular MLP, and fusion head trainable.
    - **Stage 2 (``trainable=True``):** Freezes the lower backbone layers and unfreezes
      the top ``unfreeze_top_n`` backbone layers (or all backbone layers when
      ``unfreeze_top_n=None``), **always keeping ``BatchNormalization`` layers frozen**
      to prevent moving-statistic drift during small-batch fine-tuning.

    Important:
        Re-compile the model via ``compile_multimodal_model(...)`` (typically with a
        lower learning rate for Stage 2) after calling this helper so Keras updates
        optimizer state for the newly trainable weights.

    Args:
        model: Multimodal model returned by ``build_multimodal_model``.
        trainable: False for Stage 1 (frozen backbone), True for Stage 2 fine-tuning.
        unfreeze_top_n: Number of top backbone layers to unfreeze when ``trainable=True``.
            Pass ``None`` to unfreeze all non-BatchNorm backbone layers.

    Returns:
        Dictionary summarizing ``backbone_layers``, ``unfrozen_layers``,
        ``frozen_bn_layers``, and updated model parameter counts.
    """
    backbone_layers = get_backbone_layers(model)
    if not backbone_layers:
        raise ValueError("Could not locate EfficientNetB4 backbone layers in model.")

    if trainable and unfreeze_top_n is not None and unfreeze_top_n < 0:
        raise ValueError(
            f"unfreeze_top_n must be non-negative or None, got {unfreeze_top_n}."
        )

    # First freeze every backbone layer cleanly
    for layer in backbone_layers:
        layer.trainable = False

    unfrozen_count = 0
    frozen_bn_count = 0

    if trainable:
        if unfreeze_top_n is None:
            target_layers = backbone_layers
        elif unfreeze_top_n == 0:
            target_layers = []
        else:
            target_layers = backbone_layers[-unfreeze_top_n:]

        for layer in target_layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
                frozen_bn_count += 1
            else:
                layer.trainable = True
                unfrozen_count += 1

    params = count_parameters(model)
    summary = {
        "backbone_layers": len(backbone_layers),
        "unfrozen_layers": unfrozen_count,
        "frozen_bn_layers": frozen_bn_count,
        **params,
    }
    logger.info(
        "Backbone trainability updated (trainable=%s, unfreeze_top_n=%s) | "
        "unfrozen=%d/%d (BN kept frozen=%d) | trainable_params=%s / total_params=%s",
        trainable,
        unfreeze_top_n,
        unfrozen_count,
        len(backbone_layers),
        frozen_bn_count,
        f"{params['trainable']:,}",
        f"{params['total']:,}",
    )
    return summary


def compile_multimodal_model(
    model: tf.keras.Model,
    *,
    learning_rate: float = 1e-3,
    one_hot: bool = False,
    num_classes: int = NUM_CLASSES,
    label_smoothing: float = 0.0,
    weight_decay: Optional[float] = None,
    clipnorm: Optional[float] = 1.0,
) -> tf.keras.Model:
    """Compile the multimodal model with Adam, matching loss, and clinical metrics.

    Args:
        model: Model created by ``build_multimodal_model``.
        learning_rate: Adam learning rate (e.g., ``1e-3`` Stage 1, ``1e-5`` Stage 2).
        one_hot: Must match the ``one_hot`` flag passed to ``src.dataset``:
            - ``False`` (default): uses ``SparseCategoricalCrossentropy``,
              ``SparseCategoricalAccuracy``, ``SparseTopKCategoricalAccuracy(k=2)``,
              and ``SparseMulticlassAUC``.
            - ``True``: uses ``CategoricalCrossentropy``, ``CategoricalAccuracy``,
              ``TopKCategoricalAccuracy(k=2)``, and ``AUC(curve="ROC")``.
        num_classes: Number of classes (default 7).
        label_smoothing: Optional label smoothing (requires ``one_hot=True``).
        weight_decay: Optional decoupled weight decay passed to ``Adam``.
        clipnorm: Gradient L2 norm clipping threshold for training stability.

    Returns:
        The compiled ``tf.keras.Model``.
    """
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing must be in [0.0, 1.0), got {label_smoothing}.")
    if label_smoothing > 0.0 and not one_hot:
        raise ValueError(
            "label_smoothing > 0 requires one_hot=True (CategoricalCrossentropy)."
        )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        clipnorm=clipnorm,
    )

    if one_hot:
        loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
        metrics: List[tf.keras.metrics.Metric] = [
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_accuracy"),
            tf.keras.metrics.AUC(name="auc", curve="ROC", multi_label=False),
        ]
    else:
        loss = tf.keras.losses.SparseCategoricalCrossentropy()
        metrics = [
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_accuracy"),
            SparseMulticlassAUC(num_classes=num_classes, name="auc", curve="ROC"),
        ]

    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    logger.info(
        "Compiled model '%s' | optimizer=Adam(lr=%g) | loss=%s | one_hot=%s",
        model.name,
        learning_rate,
        loss.__class__.__name__,
        one_hot,
    )
    return model


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a CLI smoke check for the multimodal EfficientNetB4 architecture "
            "(Stage 1 vs. Stage 2 parameter counts and a forward pass)."
        )
    )
    parser.add_argument(
        "--num-tabular-features",
        type=int,
        default=19,
        help="Tabular metadata input dimension (default: 19).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Dummy batch size for forward-pass verification (default: 2).",
    )
    parser.add_argument(
        "--unfreeze-top-n",
        type=int,
        default=30,
        help="Number of top backbone layers to unfreeze in Stage 2 (default: 30).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="none",
        help="Backbone weights: 'none' (offline smoke check) or 'imagenet'.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI smoke check verifying Stage 1/2 trainability and a forward pass."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    args = _parse_args(argv)
    weights = None if args.weights.lower() == "none" else args.weights

    # Stage 1: Frozen backbone warmup
    model = build_multimodal_model(
        num_tabular_features=args.num_tabular_features,
        weights=weights,
        freeze_backbone=True,
    )
    compile_multimodal_model(model, learning_rate=1e-3, one_hot=False)
    stage1_params = count_parameters(model)

    # Single forward pass with dummy multimodal inputs matching src.dataset keys
    dummy_inputs = {
        IMAGE_INPUT_KEY: tf.random.uniform(
            shape=(args.batch_size, IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS),
            minval=0.0,
            maxval=255.0,
            dtype=tf.float32,
        ),
        TABULAR_INPUT_KEY: tf.random.normal(
            shape=(args.batch_size, args.num_tabular_features),
            dtype=tf.float32,
        ),
    }
    preds = model(dummy_inputs, training=False)
    prob_sums = tf.reduce_sum(preds, axis=-1).numpy()

    assert preds.shape == (args.batch_size, NUM_CLASSES), f"Bad output shape: {preds.shape}"
    assert preds.dtype == tf.float32, f"Expected float32 predictions, got {preds.dtype}"
    assert bool(tf.reduce_all(tf.math.is_finite(preds))), "NaN/Inf in model predictions!"
    assert np.allclose(prob_sums, 1.0, atol=1e-5), f"Probabilities do not sum to 1: {prob_sums}"

    # Stage 2: Unfreeze top N backbone layers (keeping BatchNorm frozen)
    stage2_info = set_backbone_trainable(
        model,
        trainable=True,
        unfreeze_top_n=args.unfreeze_top_n,
    )
    compile_multimodal_model(model, learning_rate=1e-5, one_hot=False)

    assert stage2_info["trainable"] > stage1_params["trainable"], (
        "Stage 2 should have strictly more trainable parameters than Stage 1."
    )

    print(
        "\n=== Multimodal EfficientNetB4 Smoke Check ===\n"
        f"Model Name       : {model.name}\n"
        f"Inputs           : {IMAGE_INPUT_KEY}={(IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS)}, "
        f"{TABULAR_INPUT_KEY}={(args.num_tabular_features,)}\n"
        f"Output           : {tuple(preds.shape)} ({preds.dtype.name}), "
        f"row sums={np.round(prob_sums, 6).tolist()}\n"
        f"Total Params     : {stage1_params['total']:,}\n"
        f"Stage 1 (Frozen) : {stage1_params['trainable']:,} trainable / "
        f"{stage1_params['non_trainable']:,} non-trainable\n"
        f"Stage 2 (Top {args.unfreeze_top_n:>2}) : {stage2_info['trainable']:,} trainable / "
        f"{stage2_info['non_trainable']:,} non-trainable "
        f"(unfrozen={stage2_info['unfrozen_layers']} layers, "
        f"BN kept frozen={stage2_info['frozen_bn_layers']})\n"
        "Status           : PASSED"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
