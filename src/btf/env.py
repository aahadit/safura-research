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
