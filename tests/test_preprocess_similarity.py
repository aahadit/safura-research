"""Brain crop and crop-aligned similarity on synthetic head-like images."""
import numpy as np
from PIL import Image, ImageEnhance

from btf.dedup import best_transform_corr, corr_at, crop_features, unit_maps
from btf.preprocess import brain_bbox, brain_square, otsu_threshold, pad_square


def field(seed, n=200):
    rng = np.random.default_rng(seed)
    f = np.asarray(Image.fromarray((rng.random((10, 10)) * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC), float)
    return (f - f.min()) / (np.ptp(f) + 1e-9)


def head(tex, canvas=(300, 260), top_left=(40, 30), axes=(100, 90)):
    """Textured ellipse (the 'head') on a dark, slightly noisy background."""
    H, W = canvas
    img = np.random.default_rng(0).integers(0, 6, (H, W)).astype(float)
    cy, cx = top_left[0] + axes[0], top_left[1] + axes[1]
    yy, xx = np.mgrid[:H, :W]
    inside = ((yy - cy) / axes[0]) ** 2 + ((xx - cx) / axes[1]) ** 2 <= 1
    t = np.asarray(Image.fromarray((tex * 255).astype(np.uint8)).resize((2 * axes[1], 2 * axes[0])), float) / 255
    img[top_left[0]:top_left[0] + 2 * axes[0], top_left[1]:top_left[1] + 2 * axes[1]][
        inside[top_left[0]:top_left[0] + 2 * axes[0], top_left[1]:top_left[1] + 2 * axes[1]]] = (
        60 + 160 * t[inside[top_left[0]:top_left[0] + 2 * axes[0], top_left[1]:top_left[1] + 2 * axes[1]]])
    return np.clip(img, 0, 255).astype(np.uint8)


def test_otsu_and_bbox():
    a = np.zeros((100, 100), np.uint8); a[30:70, 20:60] = 200
    assert 0 < otsu_threshold(a) < 200   # middle of the flat maximum
    y0, y1, x0, x1 = brain_bbox(a, margin=5)
    assert (abs(y0 - 25) <= 2, abs(y1 - 75) <= 2, abs(x0 - 15) <= 2, abs(x1 - 65) <= 2) == (True,) * 4
    assert pad_square(np.ones((3, 5), np.uint8)).shape == (5, 5)
    assert brain_square(a, size=64).shape == (64, 64)


def test_reframed_copy_scores_high_and_different_scan_low(tmp_path):
    base = head(field(1))
    # copy: other canvas and margins, brighter and more contrasty, mirrored
    other_frame = head(field(1), canvas=(420, 380), top_left=(110, 95))
    copy = ImageEnhance.Contrast(ImageEnhance.Brightness(Image.fromarray(other_frame)).enhance(1.15)).enhance(1.2)
    copy = copy.transpose(Image.FLIP_LEFT_RIGHT)
    neighbour = head(0.75 * field(1) + 0.25 * field(7))         # same 'patient', slightly different slice
    different = head(field(2))
    for name, im in [("base", base), ("copy", copy), ("neighbour", neighbour), ("different", different)]:
        (Image.fromarray(im) if isinstance(im, np.ndarray) else im).save(tmp_path / f"{name}.png")
    rel = ["base.png", "copy.png", "neighbour.png", "different.png"]
    sq, hashes = crop_features(tmp_path, rel, size=128, workers=2)
    assert sq.shape == (4, 128, 128) and hashes.shape == (4, 8)
    R, G = unit_maps(sq, "rank"), unit_maps(sq, "grad")
    i, j = np.array([0, 0, 0]), np.array([1, 2, 3])
    rc, t = best_transform_corr(i, j, R)
    gc = corr_at(i, j, G, t)
    assert t[0] == "fliplr"
    assert rc[0] > 0.95 and gc[0] > 0.9                         # reframed, re-contrasted, mirrored copy
    assert rc[0] > rc[1] > rc[2]                                # copy > neighbouring slice > different scan
    assert rc[2] < 0.6


def test_head_touching_border_crops_like_framed_head():
    tex = field(3)
    tight = head(tex, canvas=(182, 172), top_left=(1, 0), axes=(90, 85))     # head touches the left edge
    framed = head(tex, canvas=(320, 300), top_left=(60, 70), axes=(90, 85))
    a, b = brain_square(tight, 128), brain_square(framed, 128)
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 4


def test_min_hamming_matches_candidate_pairs_and_cap():
    from btf import dedup
    rng = np.random.default_rng(0)
    H = rng.integers(0, 2**63, size=(40, 8), dtype=np.uint64)
    H[1] = H[0]; H[2, 3] = H[0, 0]          # an exact copy and a flipped copy of image 0
    p = dedup.candidate_pairs(H[:, 0], H, max_dist=64, same=True)
    assert (dedup.min_hamming(p.i.to_numpy(), p.j.to_numpy(), H) == p.hamming.to_numpy()).all()
    q, used = dedup.capped_pairs(H, 64, cap=5)
    assert len(q) <= 5 and q.hamming.max() <= used and {(0, 1), (0, 2)} <= set(zip(q.i, q.j))


def _tight_bright_tumor(scale=0.35):
    tex = scale * field(11)
    img = head(tex, canvas=(200, 186), top_left=(2, 2), axes=(98, 91)).astype(float)
    yy, xx = np.mgrid[:200, :186]
    img[((yy - 120) / 30) ** 2 + ((xx - 120) / 26) ** 2 <= 1] = 250
    return img.astype(np.uint8)


def test_headcrop_v2_keeps_head_where_v1_kept_tumor():
    from btf import headcrop, preprocess
    img = _tight_bright_tumor()
    y0, y1, x0, x1 = preprocess.brain_bbox(img)
    assert (y1 - y0) * (x1 - x0) / img.size < 0.3            # the old crop keeps the tumor only
    std, crop, info = headcrop.preprocess(img, 128)
    assert info["crop_area_share"] > 0.9                      # the new crop keeps the head
    inside = headcrop.head_mask(crop) & (crop < 200)          # brain, not tumor
    assert np.median(std[inside]) > 30                        # and the brain is not blackened


def test_crop_features_v2_reports_old_and_new(tmp_path):
    from btf import dedup
    Image.fromarray(_tight_bright_tumor()).save(tmp_path / "a.png")
    sq, m, h, info = dedup.crop_features_v2(tmp_path, ["a.png"], size=64)
    assert sq.shape == (1, 64, 64) and m[0].mean() > 0.5 and h.shape == (1, 8)
    assert info.old_area_share[0] < 0.3 and info.crop_area_share[0] > 0.9
    U = dedup.unit_maps(sq, "rank", masks=m)
    assert abs(np.linalg.norm(U[0]) - 1) < 1e-5
