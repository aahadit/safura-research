"""Head crop and intensity standardisation, version 2 (ported 23 Dec 2026 from aahadit/ahad-research,
src/btgate/data/headcrop.py, so both studies prepare images the same way; replaces brain_square and
normalize_intensity from notebook 03d on).

Version 1 kept the largest region above Otsu's threshold. On tightly framed images with a very
bright tumor, Otsu separates tumor from brain instead of head from background, so the crop kept
only the tumor, or the standardisation blackened the brain. That happens almost only in tumor
classes and would hand the networks an artificial cue.

Version 2 looks for "anything clearly brighter than the background": a low threshold, 10% of the
way from background to bright, never above Otsu's. Every region of at least 10% of the largest is
kept. When unsure it crops too little, never too much.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from .preprocess import otsu_threshold, pad_square

FRACTION = 0.10      # threshold position between background and bright level
MIN_REGION = 0.10    # smaller regions (text, frame lines) are ignored
MARGIN = 5


def _background(blur: np.ndarray, hi: float) -> float:
    """Black (0), unless the border is a uniform dark grey: then that grey level."""
    w = max(2, round(0.02 * min(blur.shape)))
    border = np.concatenate([blur[:w].ravel(), blur[-w:].ravel(), blur[:, :w].ravel(), blur[:, -w:].ravel()])
    p10, p50, p90 = np.percentile(border, [10, 50, 90])
    return float(p50) if p90 - p10 < 0.05 * hi and p50 < 0.2 * hi else 0.0


def head_mask(gray: np.ndarray) -> np.ndarray:
    """Boolean mask of the head, holes filled; all False only for a blank image."""
    sigma = max(0.7, 2.0 * max(gray.shape) / 512)
    blur = ndimage.gaussian_filter(gray.astype(np.float32), sigma)
    hi = float(np.percentile(blur, 99))
    lo = _background(blur, hi)
    if hi - lo < 1:
        return np.zeros(gray.shape, dtype=bool)
    low, otsu = lo + FRACTION * (hi - lo), otsu_threshold(blur)
    mask = blur > (min(low, otsu) if otsu > lo else low)
    lab, n = ndimage.label(ndimage.binary_fill_holes(mask))
    if n == 0:
        return np.zeros(gray.shape, dtype=bool)
    sizes = np.bincount(lab.ravel())[1:]
    return np.isin(lab, 1 + np.flatnonzero(sizes >= MIN_REGION * sizes.max()))


def crop_and_mask(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Square head crop, its mask, and how much of the frame was kept."""
    m = head_mask(gray)
    if not m.any():
        m = np.ones(gray.shape, dtype=bool)
    ys, xs = np.nonzero(m)
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    g, m = np.pad(gray, MARGIN), np.pad(m, MARGIN)
    box = np.s_[ys.min():ys.max() + 1 + 2 * MARGIN, xs.min():xs.max() + 1 + 2 * MARGIN]
    return pad_square(g[box]), pad_square(m[box].astype(np.uint8)) > 0, {
        "crop_area_share": h * w / gray.size, "crop_aspect": w / h}


def standardize(sq: np.ndarray, mask: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    """Map the [lo, hi] intensity percentiles inside the head to 0-255."""
    a, b = np.percentile(sq[mask], [lo, hi])
    if b <= a:
        return sq.copy()
    return np.clip((sq.astype(np.float32) - a) * (255.0 / (b - a)), 0, 255).round().astype(np.uint8)


def preprocess(gray: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """2-D uint8 image -> (standardised size x size image, crop only, crop info)."""
    sq, mask, info = crop_and_mask(gray)
    fit = lambda a: np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR))
    return fit(standardize(sq, mask)), fit(sq), info
