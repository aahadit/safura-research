"""Record the software and GPU of every session, and hold the study to one environment.

Colab ships TensorFlow, Keras and NumPy preinstalled and upgrades them from time to
time. Reinstalling TensorFlow is slow and can break CUDA, so instead the first run of
notebook 00 writes protocol/env_lock.json, and every later notebook compares against
it. All 47 training runs must use the same TensorFlow and Keras major.minor version.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = ("tensorflow", "keras", "numpy", "pandas", "scipy", "scikit-learn", "pillow",
            "opencv-python", "opencv-python-headless", "h5py", "imagehash", "shap",
            "kagglehub", "pyyaml", "matplotlib")
LOCKED = ("tensorflow", "keras", "numpy")


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _gpu() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "none"
    except Exception:
        return "none"


def capture() -> dict:
    packages = {p: v for p in PACKAGES if (v := _version(p))}
    if "tensorflow" not in packages and (v := _version("tensorflow-cpu")):
        packages["tensorflow"] = v   # CPU-only build, same version line
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": _gpu(),
        "packages": packages,
    }


def major_minor(v: str | None) -> str | None:
    return ".".join(v.split(".")[:2]) if v else None


_major_minor = major_minor


def compare(lock: dict, now: dict) -> list[str]:
    diffs = []
    for p in LOCKED:
        a, b = lock["packages"].get(p), now["packages"].get(p)
        if _major_minor(a) != _major_minor(b):
            diffs.append(f"{p}: locked {a}, now {b}")
    return diffs


def pin_command(lock: dict) -> str:
    """pip line that restores the locked versions if Colab has moved on."""
    pkgs = [f"{p}=={lock['packages'][p]}" for p in LOCKED if p in lock["packages"]]
    return "pip install " + " ".join(pkgs)


def lock_or_check(protocol_dir: Path, logs_dir: Path) -> tuple[dict, list[str]]:
    """Log this session's environment; create the lock on first use, else compare."""
    now = capture()
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = now["utc"].replace(":", "").replace("-", "")
    (logs_dir / f"env_{stamp}.json").write_text(json.dumps(now, indent=2))
    lock_path = protocol_dir / "env_lock.json"
    if not lock_path.exists():
        protocol_dir.mkdir(parents=True, exist_ok=True)
        lock_path.write_text(json.dumps(now, indent=2))
        return now, []
    lock = json.loads(lock_path.read_text())
    return lock, compare(lock, now)


def relock(protocol_dir: Path, reason: str) -> dict:
    """Replace the lock with this session's environment. The old lock is kept as env_lock_until_<date>.json and
    the change is appended to env_relock_log.txt. Only for a decision logged in PROTOCOL.md, before any training
    run has finished (the caller checks that)."""
    lock_path = protocol_dir / "env_lock.json"
    old = json.loads(lock_path.read_text())
    now = capture()
    keep = protocol_dir / f"env_lock_until_{now['utc'][:10]}.json"
    keep.write_text(json.dumps(old, indent=2))
    lock_path.write_text(json.dumps(now, indent=2))
    line = (f"{now['utc']}  " + ", ".join(f"{p} {old['packages'].get(p)} -> {now['packages'].get(p)}" for p in LOCKED)
            + f"  | {reason}\n")
    with open(protocol_dir / "env_relock_log.txt", "a") as f:
        f.write(line)
    return now


# Decision of 25 Dec 2026 (PROTOCOL.md): TensorFlow 2.21 installed over Colab's 2.22 could not see the GPU, so the
# lock moves ONCE from TF 2.21 / Keras 3.13 to Colab's TF 2.22 / Keras 3.15, only while no study training run has
# finished. Notebook 04's 2+2-epoch pilot (runs/pilot_*) trained no model used in the study and does not count.
RELOCK_FROM = {"tensorflow": "2.21", "keras": "3.13"}
RELOCK_TO = {"tensorflow": "2.22", "keras": "3.15"}


def set_aside_stale_runs(runs_dir: Path, cache_sha256: str, protocol_dir: Path) -> list[str]:
    """Move finished runs that were trained on another image cache (an older crop or split) out of runs/, into
    runs_superseded/, so that the resumable runner never reads them back as results. Nothing is deleted; each move
    is logged in protocol/superseded_runs.txt. Pilot runs (runs/pilot_*) stay where they are."""
    import shutil
    moved = []
    if not runs_dir.exists():
        return moved
    dest_root = runs_dir.parent / "runs_superseded"
    for done in sorted(runs_dir.rglob("DONE")):
        run = done.parent
        if run.name.startswith("pilot_"):
            continue
        try:
            sha = json.loads((run / "run.json").read_text()).get("cache_sha256")
        except Exception:
            sha = None
        if sha == cache_sha256:
            continue
        dest_root.mkdir(parents=True, exist_ok=True)
        dest = dest_root / run.name
        k = 1
        while dest.exists():
            dest = dest_root / f"{run.name}_{k}"
            k += 1
        shutil.move(str(run), str(dest))
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with open(protocol_dir / "superseded_runs.txt", "a") as f:
            f.write(f"{stamp}  {run.name} -> runs_superseded/{dest.name}  (trained on cache {str(sha)[:12]}, "
                    f"current {cache_sha256[:12]})\n")
        moved.append(f"{run.name} (cache {str(sha)[:12]})")
    return moved


def training_check(protocol_dir: Path, logs_dir: Path, runs_dir: Path, cache_sha256: str | None = None) -> dict:
    """Environment check for notebooks that train. Returns the lock; raises SystemExit with the reason otherwise.
    Lives in the package (pulled fresh by every notebook run), so an old copy of a notebook still gets this logic.
    First moves aside finished runs trained on an older image cache (they are not study results)."""
    print("environment check (btf.env.training_check, 25 Dec 2026 version b)")
    if cache_sha256 is None:     # older copies of the notebooks do not pass it: the current training cache (03e)
        summary = protocol_dir.parent / "data" / "manifests" / "step5e_summary.json"
        cache_sha256 = json.loads(summary.read_text())["cache"]["sha256"]
    moved = set_aside_stale_runs(runs_dir, cache_sha256, protocol_dir)
    if moved:
        print("  finished runs trained on an older image cache, moved to runs_superseded/ (not study results):",
              *moved, sep="\n    ")
    lock, diffs = lock_or_check(protocol_dir, logs_dir)
    now = capture()["packages"]
    print("  lock:", {p: lock["packages"].get(p) for p in LOCKED}, "| this session:", {p: now.get(p) for p in LOCKED})
    if not diffs:
        print("Environment matches the lock.")
        return lock
    done = sorted(runs_dir.rglob("DONE")) if runs_dir.exists() else []
    pilots = [p.parent.name for p in done if p.parent.name.startswith("pilot_")]
    study = [p.parent.name for p in done if not p.parent.name.startswith("pilot_")]
    names = {d.split(":")[0] for d in diffs}
    reasons = []
    if not names <= set(RELOCK_TO):
        reasons.append(f"other packages differ: {sorted(names - set(RELOCK_TO))}")
    if any(major_minor(lock["packages"].get(p)) != v for p, v in RELOCK_FROM.items()):
        reasons.append("the lock is not the 25 Nov one (TF 2.21 / Keras 3.13)")
    if any(major_minor(now.get(p)) != v for p, v in RELOCK_TO.items()):
        reasons.append("this session does not have Colab's TF 2.22 / Keras 3.15")
    if study:
        reasons.append(f"{len(study)} study training runs have finished: {study[:5]}")
    print("  differences:", *diffs, sep="\n    ")
    if pilots:
        print("  pilot runs (ignored):", pilots)
    if reasons:
        print("  the lock cannot move:", *reasons, sep="\n    ")
        raise SystemExit("This notebook trains models, so the versions must match the lock. "
                         "Send Claude the lines above.")
    new = relock(protocol_dir, "decision 25 Dec 2026: TF 2.21 could not use Colab's GPU; moved before any training")
    print("Environment lock moved (planned, before any training). Environment matches the lock.")
    return new
