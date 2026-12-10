"""Brain crop (protocol, Data: Preprocessing): crop to the head, pad to square, resize.

Step 2 found that image size and background alone predict the class (macro-F1 0.71-0.81
against 0.25 by chance), because the four classes come from different sources with
different framing. Cropping every image to the head and padding it to a square removes
the framing; the same function is used for duplicate checks, training and external data.

Method: Gaussian blur (sigma 2 px), Otsu threshold, largest connected component with
holes filled, its bounding box plus a 5-pixel margin, zero-padded to a centred square.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage


def otsu_threshold(a: np.ndarray) -> float:
    """Otsu's threshold on a uint8-range array (between-class variance maximised)."""
    hist = np.bincount(np.clip(a, 0, 255).astype(np.uint8).ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b[~np.isfinite(sigma_b)] = 0
    # a flat maximum (e.g. two-level images) -> take the middle of the plateau
    return float(np.flatnonzero(sigma_b >= sigma_b.max() - 1e-12).mean())


def head_mask(gray: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Largest bright connected component (holes filled): the head. Empty if none."""
    blur = ndimage.gaussian_filter(gray.astype(np.float32), sigma)
    mask = blur > otsu_threshold(blur)
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros(gray.shape, dtype=bool)
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    return ndimage.binary_fill_holes(lab == (1 + int(np.argmax(sizes))))


def brain_bbox(gray: np.ndarray, margin: int = 5, sigma: float = 2.0) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1) of the head mask, with margin; whole image if no head is found."""
    h, w = gray.shape
    comp = head_mask(gray, sigma)
    if not comp.any():
        return 0, h, 0, w
    ys, xs = np.nonzero(comp)
    return (max(0, ys.min() - margin), min(h, ys.max() + 1 + margin),
            max(0, xs.min() - margin), min(w, xs.max() + 1 + margin))


def pad_square(a: np.ndarray, value: int = 0) -> np.ndarray:
    h, w = a.shape[:2]
    s = max(h, w)
    out = np.full((s, s) + a.shape[2:], value, dtype=a.dtype)
    y, x = (s - h) // 2, (s - w) // 2
    out[y:y + h, x:x + w] = a
    return out


def brain_square(gray: np.ndarray, size: int | None = None, margin: int = 5, resample=Image.LANCZOS) -> np.ndarray:
    """Crop a 2-D uint8 image to the head, pad to a centred square, optionally resize."""
    # pad first, so a head touching the border still gets its full margin and the crop's
    # geometry depends on the head alone, not on how the image was framed
    g = np.pad(gray, margin, mode="constant", constant_values=0)
    y0, y1, x0, x1 = brain_bbox(g, margin=margin)
    sq = pad_square(g[y0:y1, x0:x1])
    if size is not None and sq.shape[0] != size:
        sq = np.asarray(Image.fromarray(sq).resize((size, size), resample))
    return sq


def normalize_intensity(sq: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    """Per-image intensity standardisation: map the [lo, hi] percentiles of the head's pixels to [0, 255].
    MRI intensities have no absolute scale, and here the image sources differ by class, so raw brightness
    could act as a source shortcut (notebook 01's probe)."""
    m = head_mask(sq, sigma=1.0)
    if m.mean() < 0.05:
        m = np.ones_like(m)
    a, b = np.percentile(sq[m], [lo, hi])
    if b <= a:
        return sq.copy()
    return np.clip((sq.astype(np.float32) - a) * (255.0 / (b - a)), 0, 255).round().astype(np.uint8)
