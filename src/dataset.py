"""Multimodal ``tf.data`` input pipeline and dermoscopy augmentation for HAM10000.

Builds high-performance TensorFlow datasets yielding dual inputs paired with labels
matching a two-branch Keras Functional model:
    ``({"image_input": image_tensor, "tabular_input": metadata_vector}, label)``

Design highlights:
  - Image preprocessing decodes JPEG/PNG files, resizes to ``(IMG_HEIGHT, IMG_WIDTH)``
    (``380x380`` for EfficientNetB4), and applies
    ``tf.keras.applications.efficientnet.preprocess_input`` on ``[0, 255]`` float32 pixels.
  - Dermatology-specific augmentations (flips, 90-degree & continuous affine rotations,
    random resized crop/zoom, and subtle photometric jitter) run **strictly on the
    training split**; validation and test datasets are 100% deterministic.
  - Optional ``.cache()`` executes *before* random shuffling and augmentation so disk
    decoding is cached while every training epoch receives freshly augmented images.

Usage:
    python -m src.dataset
    python -m src.dataset --synthetic --batch-size 4
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import tensorflow as tf

# Support both `python -m src.dataset` and `python src/dataset.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (  # noqa: E402
    BATCH_SIZE,
    IMAGE_INPUT_KEY,
    IMAGE_PATH_COL,
    IMG_CHANNELS,
    IMG_SIZE,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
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

logger = logging.getLogger(__name__)

SplitName = Literal["train", "val", "test"]
CacheOption = Union[bool, str, Path]

SPLIT_FILENAMES: Dict[SplitName, Tuple[str, str, str]] = {
    "train": (TRAIN_CSV_FILENAME, TRAIN_META_NPY_FILENAME, TRAIN_LABELS_NPY_FILENAME),
    "val": (VAL_CSV_FILENAME, VAL_META_NPY_FILENAME, VAL_LABELS_NPY_FILENAME),
    "test": (TEST_CSV_FILENAME, TEST_META_NPY_FILENAME, TEST_LABELS_NPY_FILENAME),
}


@dataclass(frozen=True)
class AugmentationConfig:
    """Configuration for dermatoscopic image augmentations (training split only).

    Photometric jitter is intentionally conservative (especially ``hue_delta``)
    because lesion pigmentation and erythema carry diagnostic signal.
    """

    horizontal_flip: bool = True
    vertical_flip: bool = True
    random_rot90: bool = True
    rotation_factor: float = 0.08  # +/- 28.8 deg continuous rotation (fraction of 2*pi)
    zoom_factor: Tuple[float, float] = (-0.12, 0.05)
    crop_scale_range: Tuple[float, float] = (0.88, 1.0)
    brightness_delta: float = 0.08
    contrast_range: Tuple[float, float] = (0.90, 1.10)
    saturation_range: Tuple[float, float] = (0.90, 1.10)
    hue_delta: float = 0.02

    def validate(self) -> None:
        """Validate augmentation parameter bounds."""
        if not 0.0 <= self.rotation_factor <= 0.5:
            raise ValueError(
                f"rotation_factor must be in [0.0, 0.5], got {self.rotation_factor}."
            )
        if self.zoom_factor[0] > self.zoom_factor[1]:
            raise ValueError(f"Invalid zoom_factor range: {self.zoom_factor}.")
        if not (0.0 < self.crop_scale_range[0] <= self.crop_scale_range[1] <= 1.0):
            raise ValueError(
                f"crop_scale_range must satisfy 0 < min <= max <= 1, got {self.crop_scale_range}."
            )
        if not 0.0 <= self.brightness_delta <= 1.0:
            raise ValueError(
                f"brightness_delta must be in [0, 1], got {self.brightness_delta}."
            )
        if not (0.0 < self.contrast_range[0] <= self.contrast_range[1]):
            raise ValueError(f"Invalid contrast_range: {self.contrast_range}.")
        if not (0.0 < self.saturation_range[0] <= self.saturation_range[1]):
            raise ValueError(f"Invalid saturation_range: {self.saturation_range}.")
        if not 0.0 <= self.hue_delta <= 0.5:
            raise ValueError(f"hue_delta must be in [0, 0.5], got {self.hue_delta}.")


@dataclass(frozen=True)
class DatasetBundle:
    """Container holding train, validation, and test multimodal ``tf.data.Dataset``s."""

    train: tf.data.Dataset
    val: tf.data.Dataset
    test: tf.data.Dataset
    num_tabular_features: int
    split_sizes: Dict[SplitName, int]
    one_hot: bool


def load_split_arrays(
    split: SplitName,
    processed_dir: Path = PROCESSED_DATA_DIR,
    *,
    verify_image_files: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load image paths, tabular metadata matrix, and labels for a processed split.

    Args:
        split: One of ``'train'``, ``'val'``, or ``'test'``.
        processed_dir: Directory populated by ``src.data_preprocessing``.
        verify_image_files: If True, verify every image path exists on disk.

    Returns:
        Tuple ``(image_paths, metadata_matrix, labels)`` where:
          - ``image_paths`` has dtype ``str`` and shape ``(N,)``
          - ``metadata_matrix`` has dtype ``float32`` and shape ``(N, F)``
          - ``labels`` has dtype ``int64`` and shape ``(N,)``
    """
    if split not in SPLIT_FILENAMES:
        raise ValueError(f"Invalid split '{split}'. Expected one of {list(SPLIT_FILENAMES)}.")

    processed_path = Path(processed_dir)
    csv_name, meta_name, labels_name = SPLIT_FILENAMES[split]
    csv_path = processed_path / csv_name
    meta_path = processed_path / meta_name
    labels_path = processed_path / labels_name

    for artifact_path in (csv_path, meta_path, labels_path):
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Required {split} split artifact not found: '{artifact_path}'. "
                "Run `python -m src.data_preprocessing` first."
            )

    df = pd.read_csv(csv_path)
    if IMAGE_PATH_COL not in df.columns:
        raise ValueError(f"CSV '{csv_path}' is missing required column '{IMAGE_PATH_COL}'.")

    image_paths = df[IMAGE_PATH_COL].astype(str).to_numpy()
    metadata = np.load(meta_path).astype(np.float32)
    labels = np.load(labels_path).astype(np.int64)

    if metadata.ndim != 2:
        raise ValueError(
            f"Expected 2D metadata matrix in '{meta_path}', got shape {metadata.shape}."
        )
    if labels.ndim != 1:
        raise ValueError(
            f"Expected 1D label array in '{labels_path}', got shape {labels.shape}."
        )
    if not (len(image_paths) == metadata.shape[0] == labels.shape[0]):
        raise ValueError(
            f"Row count mismatch in '{split}' split: csv={len(image_paths)}, "
            f"metadata={metadata.shape[0]}, labels={labels.shape[0]}."
        )
    if TARGET_IDX_COL in df.columns:
        csv_labels = df[TARGET_IDX_COL].to_numpy(dtype=np.int64)
        if not np.array_equal(csv_labels, labels):
            raise ValueError(
                f"Label mismatch between '{csv_path}' and '{labels_path}'. "
                "Re-run `python -m src.data_preprocessing` to regenerate aligned artifacts."
            )
    if not np.all(np.isfinite(metadata)):
        raise ValueError(
            f"Metadata matrix '{meta_path}' contains NaN or infinite values."
        )

    if verify_image_files:
        missing = [p for p in image_paths if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} image files from '{csv_path}' do not exist on disk. "
                f"Examples: {missing[:5]}"
            )

    logger.info(
        "Loaded %-5s split | samples=%d | tabular_dim=%d",
        split.upper(),
        len(image_paths),
        metadata.shape[1],
    )
    return image_paths, metadata, labels


def decode_and_resize_image(
    image_path: tf.Tensor,
    img_size: Tuple[int, int] = IMG_SIZE,
) -> tf.Tensor:
    """Read an image file, decode RGB channels, and resize to ``img_size``.

    Returns a ``tf.float32`` tensor in ``[0.0, 255.0]`` with static shape
    ``(img_height, img_width, 3)``—ready for augmentation and EfficientNetB4
    preprocessing.
    """
    img_height, img_width = img_size
    raw_bytes = tf.io.read_file(image_path)
    image = tf.io.decode_image(
        raw_bytes,
        channels=IMG_CHANNELS,
        expand_animations=False,
    )
    image.set_shape([None, None, IMG_CHANNELS])
    image = tf.image.resize(
        image,
        size=[img_height, img_width],
        method=tf.image.ResizeMethod.BILINEAR,
    )
    image = tf.cast(image, tf.float32)
    image = tf.clip_by_value(image, 0.0, 255.0)
    image.set_shape([img_height, img_width, IMG_CHANNELS])
    return image


def _build_batch_affine_augmenter(
    aug_config: AugmentationConfig,
    seed: Optional[int] = None,
) -> Optional[tf.keras.Sequential]:
    """Create vectorized Keras spatial augmentation layers for batched training images."""
    layers = []
    if aug_config.rotation_factor > 0.0:
        layers.append(
            tf.keras.layers.RandomRotation(
                factor=aug_config.rotation_factor,
                fill_mode="reflect",
                interpolation="bilinear",
                seed=seed,
            )
        )
    if aug_config.zoom_factor != (0.0, 0.0):
        layers.append(
            tf.keras.layers.RandomZoom(
                height_factor=aug_config.zoom_factor,
                width_factor=aug_config.zoom_factor,
                fill_mode="reflect",
                interpolation="bilinear",
                seed=None if seed is None else seed + 1,
            )
        )

    if not layers:
        return None
    return tf.keras.Sequential(layers, name="dermoscopy_affine_augmenter")


def _augment_single_image(
    image: tf.Tensor,
    img_size: Tuple[int, int],
    aug_config: AugmentationConfig,
) -> tf.Tensor:
    """Apply per-image dermoscopic augmentations in TensorFlow graph mode.

    Expects and returns ``tf.float32`` pixels in ``[0.0, 255.0]``.
    Photometric operations run on ``[0.0, 1.0]`` normalized pixels so brightness,
    contrast, saturation, and hue deltas behave consistently without color wraparound.
    """
    img_height, img_width = img_size

    # 1. Rotation- and reflection-invariant spatial transforms
    if aug_config.horizontal_flip:
        image = tf.image.random_flip_left_right(image)
    if aug_config.vertical_flip:
        image = tf.image.random_flip_up_down(image)
    if aug_config.random_rot90:
        if img_height == img_width:
            k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
        else:
            # Preserve non-square dimensions by rotating 0 or 180 degrees
            k = tf.random.uniform([], minval=0, maxval=2, dtype=tf.int32) * 2
        image = tf.image.rot90(image, k=k)

    # 2. Random resized crop (zoom-in framing jitter)
    min_scale, max_scale = aug_config.crop_scale_range
    if min_scale < 1.0:
        scale = tf.random.uniform([], minval=min_scale, maxval=max_scale, dtype=tf.float32)
        crop_h = tf.clip_by_value(
            tf.cast(tf.math.round(scale * float(img_height)), tf.int32),
            1,
            img_height,
        )
        crop_w = tf.clip_by_value(
            tf.cast(tf.math.round(scale * float(img_width)), tf.int32),
            1,
            img_width,
        )
        image = tf.image.random_crop(image, size=tf.stack([crop_h, crop_w, IMG_CHANNELS]))
        image = tf.image.resize(
            image,
            size=[img_height, img_width],
            method=tf.image.ResizeMethod.BILINEAR,
        )

    # 3. Subtle photometric jitter on [0, 1] scale
    has_photometric = (
        aug_config.brightness_delta > 0.0
        or aug_config.contrast_range != (1.0, 1.0)
        or aug_config.saturation_range != (1.0, 1.0)
        or aug_config.hue_delta > 0.0
    )
    if has_photometric:
        image_unit = tf.clip_by_value(image / 255.0, 0.0, 1.0)
        if aug_config.brightness_delta > 0.0:
            image_unit = tf.image.random_brightness(
                image_unit, max_delta=aug_config.brightness_delta
            )
        if aug_config.contrast_range != (1.0, 1.0):
            image_unit = tf.image.random_contrast(
                image_unit,
                lower=aug_config.contrast_range[0],
                upper=aug_config.contrast_range[1],
            )
        if aug_config.saturation_range != (1.0, 1.0):
            image_unit = tf.image.random_saturation(
                image_unit,
                lower=aug_config.saturation_range[0],
                upper=aug_config.saturation_range[1],
            )
        if aug_config.hue_delta > 0.0:
            image_unit = tf.image.random_hue(image_unit, max_delta=aug_config.hue_delta)
        image = tf.clip_by_value(image_unit, 0.0, 1.0) * 255.0
    else:
        image = tf.clip_by_value(image, 0.0, 255.0)

    image.set_shape([img_height, img_width, IMG_CHANNELS])
    return image


def create_multimodal_dataset(
    image_paths: Sequence[str] | np.ndarray,
    metadata: np.ndarray,
    labels: np.ndarray,
    *,
    is_training: bool = False,
    batch_size: int = BATCH_SIZE,
    img_size: Tuple[int, int] = IMG_SIZE,
    num_classes: int = NUM_CLASSES,
    one_hot: bool = False,
    augment: Optional[bool] = None,
    augmentation_config: Optional[AugmentationConfig] = None,
    shuffle: Optional[bool] = None,
    shuffle_buffer_size: Optional[int] = None,
    cache: CacheOption = False,
    drop_remainder: bool = False,
    seed: Optional[int] = RANDOM_SEED,
) -> tf.data.Dataset:
    """Build an optimized multimodal ``tf.data.Dataset`` for EfficientNetB4 + metadata.

    Each yielded batch has the exact structure expected by a two-branch Keras
    Functional model:
        ``({"image_input": images, "tabular_input": tabular_features}, labels)``

    Args:
        image_paths: Sequence/array of file paths to dermoscopic images.
        metadata: 2D float32 array of preprocessed clinical metadata ``(N, F)``.
        labels: 1D integer array of class indices ``(N,)`` in ``[0, num_classes - 1]``.
        is_training: Enables training-mode defaults (shuffling and augmentation).
        batch_size: Mini-batch size (default from ``src.config.BATCH_SIZE``).
        img_size: Target ``(height, width)`` (default ``(380, 380)`` for EfficientNetB4).
        num_classes: Number of diagnostic categories (default 7).
        one_hot: If True, yield float32 one-hot label vectors ``(B, num_classes)``;
            if False, yield int32 sparse class indices ``(B,)``.
        augment: Whether to apply image augmentation. Defaults to ``is_training``.
            Passing ``augment=True`` when ``is_training=False`` raises ``ValueError``
            to prevent accidental evaluation-set augmentation.
        augmentation_config: Optional custom ``AugmentationConfig`` instance.
        shuffle: Whether to shuffle samples each epoch. Defaults to ``is_training``.
        shuffle_buffer_size: Shuffle buffer size (defaults to ``min(len(labels), 2048)``).
        cache: Controls ``.cache()`` placed *before* shuffling and augmentation:
            - ``False`` (default): no caching (recommended on limited RAM because
              7,000 ``380x380x3`` float32 images require ~12 GB in memory).
            - ``True``: in-memory cache.
            - ``str`` or ``Path``: disk-backed TensorFlow cache file prefix.
        drop_remainder: Drop the final partial batch if ``N % batch_size != 0``.
        seed: Random seed used for shuffling and affine augmentation layers.

    Returns:
        Configured ``tf.data.Dataset`` prefetched with ``tf.data.AUTOTUNE``.
    """
    paths_arr = np.asarray(image_paths, dtype=str)
    meta_arr = np.asarray(metadata, dtype=np.float32)
    labels_arr = np.asarray(labels, dtype=np.int32)

    if len(paths_arr) == 0:
        raise ValueError("Cannot create dataset from empty inputs.")
    if meta_arr.ndim != 2:
        raise ValueError(f"metadata must be 2D (N, F), got shape {meta_arr.shape}.")
    if labels_arr.ndim != 1:
        raise ValueError(f"labels must be 1D (N,), got shape {labels_arr.shape}.")
    if not (len(paths_arr) == meta_arr.shape[0] == labels_arr.shape[0]):
        raise ValueError(
            f"Input length mismatch: image_paths={len(paths_arr)}, "
            f"metadata={meta_arr.shape[0]}, labels={labels_arr.shape[0]}."
        )
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if not np.all(np.isfinite(meta_arr)):
        raise ValueError("metadata contains NaN or infinite values.")

    apply_augment = is_training if augment is None else augment
    apply_shuffle = is_training if shuffle is None else shuffle

    if not is_training and apply_augment:
        raise ValueError(
            "Augmentation is strictly forbidden when is_training=False to keep "
            "validation/test evaluation deterministic."
        )

    aug_cfg = augmentation_config or AugmentationConfig()
    if apply_augment:
        aug_cfg.validate()

    num_samples = len(paths_arr)
    num_tabular_features = int(meta_arr.shape[1])
    img_height, img_width = img_size

    autotune = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_tensor_slices((paths_arr, meta_arr, labels_arr))

    # 1. Load, decode, and resize images + format labels
    def _load_sample(
        path: tf.Tensor,
        meta_vec: tf.Tensor,
        label: tf.Tensor,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        image = decode_and_resize_image(path, img_size=img_size)
        meta_vec = tf.cast(meta_vec, tf.float32)
        meta_vec.set_shape([num_tabular_features])
        if one_hot:
            formatted_label = tf.one_hot(label, depth=num_classes, dtype=tf.float32)
            formatted_label.set_shape([num_classes])
        else:
            formatted_label = tf.cast(label, tf.int32)
            formatted_label.set_shape([])
        return image, meta_vec, formatted_label

    ds = ds.map(_load_sample, num_parallel_calls=autotune)

    # 2. Optional caching BEFORE shuffle/augmentation so epochs receive fresh augmentations
    if isinstance(cache, (str, Path)):
        cache_path = Path(cache)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        ds = ds.cache(str(cache_path))
    elif cache is True:
        ds = ds.cache()

    # 3. Deterministic order for eval; reshuffled every epoch for training
    if apply_shuffle:
        buffer_size = (
            min(num_samples, 2048)
            if shuffle_buffer_size is None
            else min(num_samples, int(shuffle_buffer_size))
        )
        ds = ds.shuffle(
            buffer_size=max(buffer_size, 1),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    # 4. Per-image dermoscopic augmentations (training only)
    if apply_augment:
        def _augment_sample(
            image: tf.Tensor,
            meta_vec: tf.Tensor,
            label: tf.Tensor,
        ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
            aug_image = _augment_single_image(
                image=image,
                img_size=img_size,
                aug_config=aug_cfg,
            )
            return aug_image, meta_vec, label

        ds = ds.map(_augment_sample, num_parallel_calls=autotune)

    # 5. Batching
    ds = ds.batch(batch_size, drop_remainder=drop_remainder)

    # 6. Batched continuous affine rotation/zoom (training only)
    batch_affine = (
        _build_batch_affine_augmenter(aug_cfg, seed=seed) if apply_augment else None
    )

    # 7. EfficientNetB4 preprocessing + canonical Keras dual-input dictionary packaging
    def _finalize_batch(
        images: tf.Tensor,
        meta_batch: tf.Tensor,
        label_batch: tf.Tensor,
    ) -> Tuple[Dict[str, tf.Tensor], tf.Tensor]:
        if batch_affine is not None:
            images = batch_affine(images, training=True)
            images = tf.clip_by_value(images, 0.0, 255.0)

        images = tf.keras.applications.efficientnet.preprocess_input(images)
        images = tf.cast(images, tf.float32)
        images.set_shape([None, img_height, img_width, IMG_CHANNELS])
        meta_batch.set_shape([None, num_tabular_features])

        inputs = {
            IMAGE_INPUT_KEY: images,
            TABULAR_INPUT_KEY: meta_batch,
        }
        return inputs, label_batch

    ds = ds.map(_finalize_batch, num_parallel_calls=autotune)

    # 8. Asynchronous prefetching to overlap CPU preprocessing with accelerator compute
    return ds.prefetch(autotune)


def build_datasets(
    processed_dir: Path = PROCESSED_DATA_DIR,
    *,
    batch_size: int = BATCH_SIZE,
    img_size: Tuple[int, int] = IMG_SIZE,
    one_hot: bool = False,
    augmentation_config: Optional[AugmentationConfig] = None,
    cache_train: CacheOption = False,
    cache_eval: CacheOption = False,
    drop_remainder_train: bool = False,
    verify_image_files: bool = False,
    seed: Optional[int] = RANDOM_SEED,
) -> DatasetBundle:
    """Build train, validation, and test multimodal datasets from processed artifacts.

    Training split uses shuffling and dermoscopy augmentations; validation and
    test splits remain strictly deterministic.
    """
    train_paths, X_train, y_train = load_split_arrays(
        "train", processed_dir=processed_dir, verify_image_files=verify_image_files
    )
    val_paths, X_val, y_val = load_split_arrays(
        "val", processed_dir=processed_dir, verify_image_files=verify_image_files
    )
    test_paths, X_test, y_test = load_split_arrays(
        "test", processed_dir=processed_dir, verify_image_files=verify_image_files
    )

    if not (X_train.shape[1] == X_val.shape[1] == X_test.shape[1]):
        raise ValueError(
            f"Tabular feature dimension mismatch across splits: "
            f"train={X_train.shape[1]}, val={X_val.shape[1]}, test={X_test.shape[1]}."
        )

    train_ds = create_multimodal_dataset(
        image_paths=train_paths,
        metadata=X_train,
        labels=y_train,
        is_training=True,
        batch_size=batch_size,
        img_size=img_size,
        one_hot=one_hot,
        augmentation_config=augmentation_config,
        cache=cache_train,
        drop_remainder=drop_remainder_train,
        seed=seed,
    )
    val_ds = create_multimodal_dataset(
        image_paths=val_paths,
        metadata=X_val,
        labels=y_val,
        is_training=False,
        batch_size=batch_size,
        img_size=img_size,
        one_hot=one_hot,
        cache=cache_eval,
        drop_remainder=False,
        seed=seed,
    )
    test_ds = create_multimodal_dataset(
        image_paths=test_paths,
        metadata=X_test,
        labels=y_test,
        is_training=False,
        batch_size=batch_size,
        img_size=img_size,
        one_hot=one_hot,
        cache=cache_eval,
        drop_remainder=False,
        seed=seed,
    )

    return DatasetBundle(
        train=train_ds,
        val=val_ds,
        test=test_ds,
        num_tabular_features=int(X_train.shape[1]),
        split_sizes={
            "train": len(y_train),
            "val": len(y_val),
            "test": len(y_test),
        },
        one_hot=one_hot,
    )


def _has_real_processed_data(processed_dir: Path) -> bool:
    """Return True if processed split artifacts and sample images exist on disk."""
    for csv_name, meta_name, labels_name in SPLIT_FILENAMES.values():
        if not (
            (processed_dir / csv_name).is_file()
            and (processed_dir / meta_name).is_file()
            and (processed_dir / labels_name).is_file()
        ):
            return False

    sample_df = pd.read_csv(processed_dir / TRAIN_CSV_FILENAME, nrows=1)
    if sample_df.empty or IMAGE_PATH_COL not in sample_df.columns:
        return False
    return Path(str(sample_df[IMAGE_PATH_COL].iloc[0])).is_file()


def _create_synthetic_samples(
    tmp_dir: Path,
    num_samples: int = 14,
    num_tabular_features: int = 19,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic synthetic dermoscopic JPEGs, tabular features, and labels."""
    rng = np.random.default_rng(seed)
    image_paths = []
    for idx in range(num_samples):
        # Asymmetric color gradient + circular lesion patch so rotations/flips change pixels
        yy, xx = np.mgrid[0:128, 0:128]
        r = np.clip((xx * 1.8 + idx * 7) % 255, 0, 255)
        g = np.clip((yy * 1.6 + 40) % 255, 0, 255)
        b = np.clip(((xx + yy) * 0.7 + 20) % 255, 0, 255)
        mask = ((xx - 45) ** 2 + (yy - 52) ** 2) < 28 ** 2
        r[mask] = 110
        g[mask] = 65
        b[mask] = 55
        img_uint8 = np.stack([r, g, b], axis=-1).astype(np.uint8)

        img_path = tmp_dir / f"ISIC_SYNTH_{idx:05d}.jpg"
        jpeg_bytes = tf.io.encode_jpeg(tf.constant(img_uint8), quality=95)
        tf.io.write_file(str(img_path), jpeg_bytes)
        image_paths.append(img_path.as_posix())

    metadata = rng.normal(loc=0.0, scale=1.0, size=(num_samples, num_tabular_features)).astype(
        np.float32
    )
    # Include all 7 classes with imbalanced frequencies mirroring HAM10000
    base_labels = np.arange(NUM_CLASSES, dtype=np.int64)
    extra_count = max(0, num_samples - NUM_CLASSES)
    extra_labels = rng.choice(
        NUM_CLASSES,
        size=extra_count,
        p=[0.04, 0.06, 0.11, 0.02, 0.12, 0.63, 0.02],
    )
    labels = np.concatenate([base_labels, extra_labels])[:num_samples].astype(np.int64)
    return np.asarray(image_paths, dtype=str), metadata, labels


def run_smoke_test(
    processed_dir: Path = PROCESSED_DATA_DIR,
    *,
    batch_size: int = 4,
    one_hot: bool = False,
    force_synthetic: bool = False,
) -> None:
    """Verify tensor shapes, dtypes, NaN-freeness, and train-only augmentation."""
    from src.class_weights import compute_class_weights

    use_real = (not force_synthetic) and _has_real_processed_data(processed_dir)
    if use_real:
        logger.info("Running smoke test against real processed dataset in %s", processed_dir)
        train_paths, X_train, y_train = load_split_arrays("train", processed_dir)
        val_paths, X_val, y_val = load_split_arrays("val", processed_dir)
        _run_pipeline_assertions(
            train_paths[: max(batch_size * 2, 8)],
            X_train[: max(batch_size * 2, 8)],
            y_train[: max(batch_size * 2, 8)],
            val_paths[: max(batch_size * 2, 8)],
            X_val[: max(batch_size * 2, 8)],
            y_val[: max(batch_size * 2, 8)],
            batch_size=batch_size,
            one_hot=one_hot,
        )
        compute_class_weights(y_train, strategy="balanced")
        compute_class_weights(y_train, strategy="smoothed", smoothing_power=0.5)
    else:
        logger.info(
            "Real processed dataset not found in %s (or --synthetic passed); "
            "running smoke test on temporary synthetic dermoscopy data.",
            processed_dir,
        )
        with tempfile.TemporaryDirectory(prefix="ham10000_smoke_") as tmp:
            tmp_path = Path(tmp)
            paths, meta, labels = _create_synthetic_samples(
                tmp_path, num_samples=max(batch_size * 2, 14)
            )
            _run_pipeline_assertions(
                paths, meta, labels, paths, meta, labels,
                batch_size=batch_size,
                one_hot=one_hot,
            )
            compute_class_weights(labels, strategy="balanced")
            compute_class_weights(labels, strategy="smoothed", smoothing_power=0.5)

    logger.info("ALL DATASET & CLASS WEIGHT SMOKE CHECKS PASSED.")


def _run_pipeline_assertions(
    train_paths: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    val_paths: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    batch_size: int,
    one_hot: bool,
) -> None:
    """Execute assertions on shapes, dtypes, NaN checks, augmentation, and determinism."""
    num_features = X_train.shape[1]

    # Unshuffled train (with augmentation) vs unshuffled val (no augmentation) on same inputs
    train_aug_ds = create_multimodal_dataset(
        train_paths,
        X_train,
        y_train,
        is_training=True,
        augment=True,
        shuffle=False,
        batch_size=batch_size,
        one_hot=one_hot,
    )
    train_noaug_ds = create_multimodal_dataset(
        train_paths,
        X_train,
        y_train,
        is_training=False,
        augment=False,
        shuffle=False,
        batch_size=batch_size,
        one_hot=one_hot,
    )
    val_ds = create_multimodal_dataset(
        val_paths,
        X_val,
        y_val,
        is_training=False,
        batch_size=batch_size,
        one_hot=one_hot,
    )

    # 1. Inspect a training batch
    train_inputs, train_labels = next(iter(train_aug_ds))
    clean_inputs, clean_labels = next(iter(train_noaug_ds))

    assert set(train_inputs.keys()) == {IMAGE_INPUT_KEY, TABULAR_INPUT_KEY}, (
        f"Unexpected input keys: {list(train_inputs.keys())}"
    )

    img_batch = train_inputs[IMAGE_INPUT_KEY]
    tab_batch = train_inputs[TABULAR_INPUT_KEY]
    expected_batch = min(batch_size, len(train_paths))

    assert img_batch.shape == (expected_batch, IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS), (
        f"Unexpected image shape: {img_batch.shape}"
    )
    assert tab_batch.shape == (expected_batch, num_features), (
        f"Unexpected tabular shape: {tab_batch.shape}"
    )
    assert img_batch.dtype == tf.float32, f"Unexpected image dtype: {img_batch.dtype}"
    assert tab_batch.dtype == tf.float32, f"Unexpected tabular dtype: {tab_batch.dtype}"

    if one_hot:
        assert train_labels.shape == (expected_batch, NUM_CLASSES)
        assert train_labels.dtype == tf.float32
    else:
        assert train_labels.shape == (expected_batch,)
        assert train_labels.dtype == tf.int32

    # 2. Verify zero NaN/Inf values and valid EfficientNet pixel bounds
    assert bool(tf.reduce_all(tf.math.is_finite(img_batch))), "NaN/Inf detected in images!"
    assert bool(tf.reduce_all(tf.math.is_finite(tab_batch))), "NaN/Inf detected in metadata!"
    assert bool(tf.reduce_all(tf.math.is_finite(tf.cast(train_labels, tf.float32)))), (
        "NaN/Inf detected in labels!"
    )
    img_min = float(tf.reduce_min(img_batch))
    img_max = float(tf.reduce_max(img_batch))
    assert 0.0 <= img_min and img_max <= 255.0 + 1e-4, (
        f"Image pixel values out of [0, 255] EfficientNet range: [{img_min}, {img_max}]"
    )

    # 3. Verify augmentation actually transforms training images without altering metadata/labels
    mean_abs_diff = float(
        tf.reduce_mean(tf.abs(img_batch - clean_inputs[IMAGE_INPUT_KEY]))
    )
    assert mean_abs_diff > 0.0, "Expected training augmentation to alter image tensors!"
    assert np.allclose(
        tab_batch.numpy(), clean_inputs[TABULAR_INPUT_KEY].numpy()
    ), "Training image augmentation must not alter tabular metadata!"
    assert np.array_equal(
        train_labels.numpy(), clean_labels.numpy()
    ), "Training image augmentation must not alter labels!"

    # 4. Verify validation dataset is strictly deterministic across repeated passes
    val_pass_1 = next(iter(val_ds))
    val_pass_2 = next(iter(val_ds))
    assert np.array_equal(
        val_pass_1[0][IMAGE_INPUT_KEY].numpy(),
        val_pass_2[0][IMAGE_INPUT_KEY].numpy(),
    ), "Validation images were not deterministic across passes!"
    assert np.array_equal(
        val_pass_1[0][TABULAR_INPUT_KEY].numpy(),
        val_pass_2[0][TABULAR_INPUT_KEY].numpy(),
    ), "Validation tabular vectors were not deterministic across passes!"
    assert np.array_equal(
        val_pass_1[1].numpy(),
        val_pass_2[1].numpy(),
    ), "Validation labels were not deterministic across passes!"

    logger.info(
        "Batch check PASSED | image=%s (%s, range=[%.1f, %.1f]) | "
        "tabular=%s (%s) | label=%s (%s) | aug_MAD=%.2f | val_deterministic=True",
        tuple(img_batch.shape),
        img_batch.dtype.name,
        img_min,
        img_max,
        tuple(tab_batch.shape),
        tab_batch.dtype.name,
        tuple(train_labels.shape),
        train_labels.dtype.name,
        mean_abs_diff,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run verification smoke test for the HAM10000 multimodal tf.data pipeline."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help=f"Processed dataset directory (default: {PROCESSED_DATA_DIR}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for smoke verification (default: 4).",
    )
    parser.add_argument(
        "--one-hot",
        action="store_true",
        help="Verify one-hot encoded labels instead of sparse integer labels.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force synthetic dummy data even if real processed data exists.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for testing the multimodal ``tf.data`` pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    args = _parse_args(argv)
    try:
        run_smoke_test(
            processed_dir=args.processed_dir,
            batch_size=args.batch_size,
            one_hot=args.one_hot,
            force_synthetic=args.synthetic,
        )
    except Exception as exc:
        logger.error("Dataset smoke test failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
