"""Two-stage training recipe (protocol, Training recipe). One recipe for every variant.

Stage 1: backbones frozen, Adam, `stage1_lr`, `stage1_epochs`.
Stage 2: all backbone layers unfrozen (batch norm in inference mode), Adam with cosine decay from `lr`,
up to `stage2_epochs`; best weights by validation loss; early stop after `patience` epochs without improvement.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import data, models


@dataclass
class Recipe:
    lr: float = 1e-4
    dropout: float = 0.3
    stage1_lr: float = 1e-3
    stage1_epochs: int = 5
    stage2_epochs: int = 40
    patience: int = 8
    batch: int = 32
    mixed_precision: bool = True
    class_weights: bool = False
    deterministic: bool = True      # keras.utils.set_random_seed + TensorFlow op determinism (protocol)


class EpochTimer:
    def __init__(self):
        import keras

        class _T(keras.callbacks.Callback):
            def on_train_begin(s, logs=None):
                s.times = []

            def on_epoch_begin(s, epoch, logs=None):
                s.t0 = time.time()

            def on_epoch_end(s, epoch, logs=None):
                s.times.append(time.time() - s.t0)
        self.cb = _T()


def fit(variant: str, Xtr, ytr, Xva, yva, recipe: Recipe, seed: int, run_dir: Path, weights: str | None = "imagenet",
        verbose: int = 2, meta: dict | None = None) -> dict:
    """Train one model; writes history.csv, best.weights.h5, val_probs.npy, run.json and a DONE marker into
    run_dir. Returns the run record (with the trained model under "model")."""
    import keras
    import tensorflow as tf
    keras.utils.set_random_seed(seed)
    if recipe.deterministic:
        tf.config.experimental.enable_op_determinism()
    keras.mixed_precision.set_global_policy("mixed_float16" if recipe.mixed_precision else "float32")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model = models.build(variant, dropout=recipe.dropout, weights=weights)
    tr = data.dataset(Xtr, ytr, recipe.batch, training=True, seed=seed)
    va = data.dataset(Xva, yva, recipe.batch)
    cw = None
    if recipe.class_weights:
        counts = np.bincount(ytr, minlength=models.N_CLASSES)
        cw = {k: len(ytr) / (models.N_CLASSES * c) for k, c in enumerate(counts)}
    ckpt = run_dir / "best.weights.h5"
    hist, timers = [], []

    # stage 1
    models.set_backbones_trainable(model, False)
    model.compile(keras.optimizers.Adam(recipe.stage1_lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    t1 = EpochTimer()
    h1 = model.fit(tr, validation_data=va, epochs=recipe.stage1_epochs, class_weight=cw, verbose=verbose,
                   callbacks=[t1.cb])
    hist += [{"stage": 1, "epoch": e + 1, **{k: float(v[e]) for k, v in h1.history.items()}, "seconds": t1.cb.times[e]}
             for e in range(len(t1.cb.times))]

    # stage 2
    models.set_backbones_trainable(model, True)
    steps = int(np.ceil(len(Xtr) / recipe.batch)) * recipe.stage2_epochs
    sched = keras.optimizers.schedules.CosineDecay(recipe.lr, decay_steps=max(steps, 1))
    model.compile(keras.optimizers.Adam(sched), "sparse_categorical_crossentropy", metrics=["accuracy"])
    t2 = EpochTimer()
    cbs = [t2.cb, keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, save_weights_only=True),
           keras.callbacks.EarlyStopping(monitor="val_loss", patience=recipe.patience, restore_best_weights=True)]
    h2 = model.fit(tr, validation_data=va, epochs=recipe.stage2_epochs, class_weight=cw, verbose=verbose, callbacks=cbs)
    hist += [{"stage": 2, "epoch": e + 1, **{k: float(v[e]) for k, v in h2.history.items()}, "seconds": t2.cb.times[e]}
             for e in range(len(t2.cb.times))]

    import pandas as pd
    from sklearn.metrics import f1_score
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    if ckpt.exists():
        model.load_weights(str(ckpt))           # the checkpoint with the lowest validation loss
    probs = model.predict(va, verbose=0).astype(np.float32)
    np.save(run_dir / "val_probs.npy", probs)
    pred = probs.argmax(1)
    s2 = [h for h in hist if h["stage"] == 2]
    best = min(s2, key=lambda h: h["val_loss"]) if s2 else None
    rec = {"variant": variant, "seed": seed, "recipe": asdict(recipe), "weights": weights,
           "trainable_stage2": models.trainable_count(model), "epochs_run": len(hist),
           "best_stage2_epoch": best["epoch"] if best else None, "best_val_loss": best["val_loss"] if best else None,
           "best_val_accuracy": best["val_accuracy"] if best else None,
           "seconds_per_epoch_stage1": float(np.median(t1.cb.times)) if t1.cb.times else None,
           "seconds_per_epoch_stage2": float(np.median(t2.cb.times)) if t2.cb.times else None,
           "seconds_total": float(sum(h["seconds"] for h in hist)),
           "val_macro_f1": float(f1_score(yva, pred, average="macro")), "val_accuracy": float((pred == yva).mean()),
           "val_loss_best_weights": float(-np.mean(np.log(np.clip(probs[np.arange(len(yva)), yva], 1e-7, 1)))),
           **(meta or {})}
    (run_dir / "run.json").write_text(json.dumps(rec, indent=2))
    (run_dir / "DONE").write_text("ok")
    return {**rec, "model": model}


def run_or_load(variant: str, Xtr, ytr, Xva, yva, recipe: Recipe, seed: int, run_dir: Path, **kw) -> dict:
    """Resumable runner: a run whose folder holds DONE is read back instead of trained again; an unfinished
    run (no DONE) is started from scratch."""
    run_dir = Path(run_dir)
    if (run_dir / "DONE").exists():
        rec = json.loads((run_dir / "run.json").read_text())
        rec["resumed"] = True
        return rec
    import keras
    keras.backend.clear_session()
    rec = fit(variant, Xtr, ytr, Xva, yva, recipe, seed, run_dir, **kw)
    rec.pop("model", None)
    keras.backend.clear_session()
    import gc
    gc.collect()
    return rec


def run_subprocess(variant: str, seed: int, recipe: Recipe, run_dir: Path, cache: Path, src_dir: Path,
                   fold: int | None = None, meta: dict | None = None, weights: str = "imagenet") -> dict:
    """Resumable runner that trains each run in a fresh Python process (memory is released between runs).
    A run whose folder holds DONE is read back; an unfinished run is started again from scratch."""
    import os
    import subprocess
    import sys
    run_dir = Path(run_dir)
    if (run_dir / "DONE").exists():
        rec = json.loads((run_dir / "run.json").read_text())
        rec["resumed"] = True
        return rec
    cmd = [sys.executable, "-u", "-m", "btf.run_one", "--variant", variant, "--seed", str(seed), "--cache", str(cache),
           "--run-dir", str(run_dir), "--recipe", json.dumps(asdict(recipe)), "--meta", json.dumps(meta or {}),
           "--weights", weights or "none"] + (["--fold", str(fold)] if fold is not None else [])
    env = {**os.environ, "PYTHONPATH": str(src_dir) + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "TF_CPP_MIN_LOG_LEVEL": "2"}
    tail = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1) as p:
        for line in p.stdout:
            tail = (tail + [line])[-40:]
            if line.startswith("RESULT "):
                continue
            if "Epoch" in line or "val_loss" in line or "Error" in line or "error" in line:
                print(line, end="", flush=True)
    if p.returncode != 0 or not (run_dir / "DONE").exists():
        raise RuntimeError(f"run {run_dir.name} failed (exit {p.returncode}):\n" + "".join(tail))
    return json.loads((run_dir / "run.json").read_text())
