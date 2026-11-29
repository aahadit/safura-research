"""File digests used to pin downloads and to record every image in the manifests."""
from __future__ import annotations

import hashlib
from pathlib import Path


def file_digest(path: str | Path, algo: str = "sha256", chunk: int = 1 << 20) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
