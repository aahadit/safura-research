"""Train one run in its own process, so memory is fully released between runs (TensorFlow keeps a few
hundred MB per run in a long-lived process). Called by train.run_subprocess.

python -m btf.run_one --variant L1 --seed 0 --cache .../kaggle_224_v3.npz --run-dir .../runs/x \
                      --recipe '{"lr": 1e-4}' [--fold k] [--meta '{...}'] [--weights imagenet|none]
Without --fold: train on split == train, validate on split == val.
With --fold k: train on the development pool (train + val) outside fold k, validate on fold k.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def select(split: np.ndarray, fold: np.ndarray, k: int | None) -> tuple[np.ndarray, np.ndarray]:
    if k is None:
        return split == "train", split == "val"
    dev = np.isin(split, ["train", "val"])
    return dev & (fold != k), dev & (fold == k)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--recipe", default="{}")
    ap.add_argument("--meta", default="{}")
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--weights", default="imagenet")
    a = ap.parse_args(argv)

    from . import data, train
    z = np.load(a.cache, allow_pickle=True)
    split, fold = z["split"], z["fold"].astype(int)
    lab = {c: k for k, c in enumerate(data.CLASSES)}
    y = np.array([lab[s] for s in z["label"]])
    tr, va = select(split, fold, a.fold)
    assert not np.any(split[tr | va] == "test"), "test images must never be used in training or validation"
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "val_index.npy", np.flatnonzero(va))
    X = z["X"]
    recipe = train.Recipe(**json.loads(a.recipe))
    meta = {**json.loads(a.meta), "fold": a.fold, "n_train": int(tr.sum()), "n_val": int(va.sum())}
    rec = train.fit(a.variant, X[tr], y[tr], X[va], y[va], recipe, a.seed, run_dir,
                    weights=None if a.weights == "none" else a.weights, meta=meta)
    rec.pop("model", None)
    print("RESULT " + json.dumps(rec), flush=True)
    return rec


if __name__ == "__main__":
    main()
