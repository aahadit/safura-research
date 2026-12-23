"""Model inputs (protocol, Preprocessing and Augmentation).

Preprocessing, identical for every variant: grey -> crop to the head (Otsu, largest component, 5-px margin)
-> pad to a square -> resize to 224 x 224 (bilinear) -> per-image intensity standardisation -> uint8 cache.
Three channels are made in the input pipeline; each backbone normalises internally.
Augmentation, training only: rotation +-10 deg, horizontal flip, zoom +-10%, shift +-5%, brightness and contrast +-10%.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .preprocess import brain_square, normalize_intensity

IMG = 224
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")


def prepare_one(path: Path, size: int = IMG, normalize: bool = True) -> np.ndarray:
    with Image.open(path) as im:
        sq = brain_square(np.asarray(im.convert("L")), size=size, resample=Image.BILINEAR)
    return normalize_intensity(sq) if normalize else sq


def prepare(root: Path, relpaths: list[str], size: int = IMG, normalize: bool = True, workers: int = 4,
            progress=None) -> np.ndarray:
    out = np.zeros((len(relpaths), size, size), np.uint8)
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(prepare_one, Path(root) / r, size, normalize) for r in relpaths]
        for k, f in enumerate(futs):
            out[k] = f.result()
            if progress and k % 500 == 0:
                progress(k, len(relpaths))
    return out


def prepare_v2(root: Path, relpaths: list[str], size: int = IMG, workers: int = 4, progress=None):
    """Version-2 head crop and standardisation (btf.headcrop, from notebook 03d on).
    Returns (standardised images, crop-only images, crop info), each image uint8 (size, size)."""
    import pandas as pd
    from . import headcrop

    def one(r):
        with Image.open(Path(root) / r) as im:
            return headcrop.preprocess(np.asarray(im.convert("L")), size)

    X = np.zeros((len(relpaths), size, size), np.uint8)
    C = np.zeros_like(X)
    info = []
    with ThreadPoolExecutor(workers) as ex:
        for k, (std, crop, inf) in enumerate(ex.map(one, relpaths)):
            X[k], C[k] = std, crop
            info.append(inf)
            if progress and k % 500 == 0:
                progress(k, len(relpaths))
    return X, C, pd.DataFrame(info)


def augmenter(seed: int):
    import keras
    from keras import layers
    return keras.Sequential([
        layers.RandomRotation(10 / 360, fill_mode="constant", seed=seed),
        layers.RandomFlip("horizontal", seed=seed + 1),
        layers.RandomZoom(0.1, fill_mode="constant", seed=seed + 2),
        layers.RandomTranslation(0.05, 0.05, fill_mode="constant", seed=seed + 3),
        layers.RandomBrightness(0.1, value_range=(0, 255), seed=seed + 4),
        layers.RandomContrast(0.1, seed=seed + 5),
    ], name="augment")


def dataset(X: np.ndarray, y: np.ndarray | None, batch: int = 32, training: bool = False, seed: int = 0):
    """tf.data pipeline: uint8 (n, 224, 224) -> float32 (n, 224, 224, 3) in [0, 255]."""
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((X, y) if y is not None else X)
    if training:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
    to3 = lambda x: tf.repeat(tf.cast(x, tf.float32)[..., None], 3, axis=-1)
    ds = ds.map((lambda x, t: (to3(x), t)) if y is not None else to3, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch, drop_remainder=False)
    if training:
        aug = augmenter(seed)
        ds = ds.map(lambda x, t: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), t), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
