"""Second copy detector: SSCD descriptors (Pizzi et al., CVPR 2022; github.com/facebookresearch/sscd-copy-detection,
code MIT). A ResNet-50 trained so that an image and its edited copies (crops, rotations, blur, noise, colour
changes) map to nearby 512-d vectors. Used on head crops, under the 8 flips/rotations of the reference image.

Only `descriptors` needs PyTorch; the similarity helpers are NumPy.
"""
from __future__ import annotations

import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .dedup import TRANSFORMS, _apply_batch
from .preprocess import brain_square

MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def fetch_model(dest: Path) -> tuple[Path, str]:
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(dest)
    return dest, hashlib.sha256(dest.read_bytes()).hexdigest()


def load_model(path: Path, device: str):
    import torch
    return torch.jit.load(str(path), map_location=device).eval()


def _crop(path: Path, size: int, crop: str = "v1") -> np.ndarray:
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"))
    if crop == "v2":
        from .headcrop import crop_and_mask
        return np.asarray(Image.fromarray(crop_and_mask(gray)[0]).resize((size, size), Image.LANCZOS))
    return brain_square(gray, size=size)


def descriptors(model, root: Path, relpaths: list[str], size: int = 288, transforms=("id",), batch: int = 64,
                device: str = "cuda", workers: int = 4, progress=None, crop: str = "v1") -> np.ndarray:
    """(n, len(transforms), D) float16, L2-normalised; transforms are applied to the head crop."""
    import torch
    root = Path(root)
    out = None
    with ThreadPoolExecutor(workers) as ex:
        for s in range(0, len(relpaths), batch):
            sq = np.stack(list(ex.map(lambda r: _crop(root / r, size, crop), relpaths[s:s + batch])))
            for t_i, t in enumerate(transforms):
                x = _apply_batch(sq, t).astype(np.float32) / 255.0
                x = (np.repeat(x[:, None], 3, axis=1) - MEAN[None, :, None, None]) / STD[None, :, None, None]
                with torch.no_grad(), torch.autocast(device_type=device, enabled=device == "cuda"):
                    d = model(torch.from_numpy(np.ascontiguousarray(x)).to(device)).float()
                d = torch.nn.functional.normalize(d, dim=1).cpu().numpy()
                if out is None:
                    out = np.zeros((len(relpaths), len(transforms), d.shape[1]), np.float16)
                out[s:s + len(d), t_i] = d
            if progress:
                progress(min(s + batch, len(relpaths)), len(relpaths))
    return out


def max_sim(A: np.ndarray, B: np.ndarray, block: int = 256, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A: (na, D) descriptors; B: (nb, T, D) descriptors of B under T transforms.
    Returns (na, nb) best cosine similarity over the transforms, and the index of that transform.
    With device='cuda' the products run on the GPU (PyTorch); otherwise NumPy."""
    na, nb, T = len(A), B.shape[0], B.shape[1]
    sim = np.empty((na, nb), np.float32)
    arg = np.empty((na, nb), np.int8)
    if device == "cuda":
        import torch
        B2 = torch.from_numpy(B.reshape(nb * T, -1).astype(np.float32)).cuda()
        for s in range(0, na, block):
            S = (torch.from_numpy(A[s:s + block].astype(np.float32)).cuda() @ B2.T).reshape(-1, nb, T)
            v, a = S.max(2)
            sim[s:s + block], arg[s:s + block] = v.cpu().numpy(), a.to(torch.int8).cpu().numpy()
        return sim, arg
    B2 = B.reshape(nb * T, -1).astype(np.float32)
    for s in range(0, na, block):
        S = (A[s:s + block].astype(np.float32) @ B2.T).reshape(-1, nb, T)
        sim[s:s + block] = S.max(2)
        arg[s:s + block] = S.argmax(2)
    return sim, arg


def pairs_above(sim: np.ndarray, arg: np.ndarray, thr: float, same: bool) -> pd.DataFrame:
    """Pairs with similarity >= thr; for one set (same=True) the matrix is symmetrised and i < j."""
    if same:
        sym = np.maximum(sim, sim.T)
        ii, jj = np.nonzero(np.triu(sym >= thr, k=1))
        vals = sym[ii, jj]
        t = np.where(sim[ii, jj] >= sim.T[ii, jj], arg[ii, jj], arg.T[ii, jj])
    else:
        ii, jj = np.nonzero(sim >= thr)
        vals, t = sim[ii, jj], arg[ii, jj]
    return pd.DataFrame({"i": ii, "j": jj, "sscd": vals, "sscd_transform": np.array(TRANSFORMS)[t]})
