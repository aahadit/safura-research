"""Image sheets for checking duplicate pairs by eye (head crops side by side)."""
from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dedup import _apply


def jpeg_bytes(fig, dpi: int = 110, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="jpeg", dpi=dpi, bbox_inches="tight", pad_inches=0.08, pil_kwargs={"quality": quality})
    plt.close(fig)
    return buf.getvalue()


def pair_sheet(rows: pd.DataFrame, sq: np.ndarray, title: str, start: int = 0, per_row: int = 4):
    """One panel per pair: the two head crops, the second turned by the pair's best flip/rotation.
    `rows` needs i, j, rank, transform, split_a/b, label_a/b, name_a/b; d_whole and d_crop if present."""
    nrows = max(1, int(np.ceil(len(rows) / per_row)))
    H = 2.0 * nrows + 0.6
    fig = plt.figure(figsize=(13, H))
    gs = fig.add_gridspec(nrows, 3 * per_row - 1, width_ratios=([1, 1, 0.22] * per_row)[:-1], hspace=0.5,
                          wspace=0.04, left=0.005, right=0.995, top=1 - 0.6 / H, bottom=0.4 / H)
    for n, (_, r) in enumerate(rows.iterrows()):
        rr, cc = divmod(n, per_row)
        a, b = fig.add_subplot(gs[rr, 3 * cc]), fig.add_subplot(gs[rr, 3 * cc + 1])
        a.imshow(sq[int(r["i"])], cmap="gray", vmin=0, vmax=255)
        b.imshow(_apply(sq[int(r["j"])], r["transform"]), cmap="gray", vmin=0, vmax=255)
        for ax, side in ((a, "a"), (b, "b")):
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(f"{r[f'split_{side}']}  {r[f'label_{side}']}\n{r[f'name_{side}']}", fontsize=7, linespacing=1.1)
        d = f"  d={r['d_whole']}/{r['d_crop']}" if "d_whole" in r and "d_crop" in r else ""
        a.set_title(f"#{start + n}  r={r['rank']:.3f}{d} {r['transform']}", loc="left", fontsize=8)
    fig.suptitle(title, x=0.005, y=1 - 0.1 / H, ha="left", va="top", fontsize=10)
    return fig
