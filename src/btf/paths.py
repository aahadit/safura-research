"""Folder layout. Drive holds everything that must survive a Colab session;
the local disk holds fast working copies that can always be rebuilt."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    work: Path   # Google Drive root, e.g. /content/drive/MyDrive/btf_work
    local: Path  # Colab local disk, e.g. /content/btf_local

    @property
    def raw(self) -> Path:          # downloads, never modified
        return self.work / "data" / "raw"

    @property
    def manifests(self) -> Path:    # CSV/JSON describing every file
        return self.work / "data" / "manifests"

    @property
    def cache(self) -> Path:        # preprocessed arrays (Step 2 onward)
        return self.work / "data" / "cache"

    @property
    def runs(self) -> Path:
        return self.work / "runs"

    @property
    def preds(self) -> Path:
        return self.work / "preds"

    @property
    def results(self) -> Path:
        return self.work / "results"

    @property
    def logs(self) -> Path:
        return self.work / "logs"

    @property
    def protocol(self) -> Path:     # env lock and data versions live beside the protocol
        return self.work / "protocol"

    @property
    def local_data(self) -> Path:   # extracted datasets for this session
        return self.local / "data"

    def create(self) -> None:
        for p in (self.raw, self.manifests, self.cache, self.runs, self.preds,
                  self.results, self.logs, self.protocol, self.local_data):
            p.mkdir(parents=True, exist_ok=True)
