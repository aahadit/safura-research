"""Step 1: fetch every pinned dataset, verify it, extract it locally and inventory it.

Each fetch_* function is safe to re-run: archives already on Drive that verify are
reused, and nothing under data/raw is ever modified after it is written.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from .download import deterministic_zip, http_download, kaggle_download, safe_extract
from .hashing import file_digest
from .inventory import check_counts, check_split_totals, count_table, inventory, list_files
from .paths import Layout


def load_sources(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _record(name: str, cfg: dict, archives: list[dict], df: pd.DataFrame | None,
            problems: list[str], blocking: bool) -> dict:
    rec = {
        "dataset": name,
        "role": cfg.get("role"),
        "host": cfg.get("host"),
        "version": cfg.get("version") or cfg.get("article_version") or cfg.get("dataset_version"),
        "archives": archives,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "problems": problems,
        "blocking": blocking,
        "status": "PASS" if not problems else ("FAIL" if blocking else "WARN"),
    }
    if df is not None:
        rec["images"] = int(len(df))
        if "label" in df:
            rec["counts"] = {s: {k: int(v) for k, v in row.items()}
                             for s, row in count_table(df).to_dict(orient="index").items()}
            rec["unreadable"] = int((df["error"] != "").sum())
        rec["skipped_non_images"] = df.attrs.get("skipped", {})
        rec["ignored_files"] = df.attrs.get("ignored", [])
    return rec


def fetch_kaggle(name: str, cfg: dict, layout: Layout) -> tuple[pd.DataFrame, dict]:
    zip_path = layout.raw / cfg["archive"]
    if not zip_path.exists():
        print(f"  downloading {cfg['handle']} version {cfg['version']} with kagglehub")
        src = kaggle_download(cfg["handle"], cfg["version"])
        deterministic_zip(src, zip_path)
        print(f"  stored {zip_path.name} on Drive ({zip_path.stat().st_size:,} bytes)")
    else:
        print(f"  {zip_path.name}: already on Drive")
    local = safe_extract(zip_path, layout.local_data / name)
    df = inventory(local, name)
    problems = check_counts(df, cfg["expected_counts"])
    archives = [{"name": zip_path.name, "bytes": zip_path.stat().st_size,
                 "sha256": file_digest(zip_path), "note": "deterministic re-zip of the kagglehub download"}]
    return df, _record(name, cfg, archives, df, problems, blocking=True)


def _download_files(name: str, cfg: dict, layout: Layout) -> list[Path]:
    paths = []
    for f in cfg["files"]:
        paths.append(http_download(f["url"], layout.raw / name / f["name"], bytes=f.get("bytes"),
                                   sha256=f.get("sha256"), md5=f.get("md5")))
    return paths


def _archive_records(cfg: dict) -> list[dict]:
    return [{k: f[k] for k in ("name", "bytes", "sha256", "md5", "url") if k in f} for f in cfg["files"]]


def fetch_figshare(name: str, cfg: dict, layout: Layout) -> tuple[pd.DataFrame, dict]:
    paths = _download_files(name, cfg, layout)
    local = layout.local_data / name
    for p in paths:
        if p.suffix == ".zip":
            safe_extract(p, local)
    df = list_files(local, ".mat")
    df.insert(0, "dataset", name)
    n = len(df)
    problems = [] if n == cfg["expected_mat_files"] else [f"found {n} .mat files, expected {cfg['expected_mat_files']}"]
    return df, _record(name, cfg, _archive_records(cfg), df, problems, blocking=True)


def fetch_mendeley(name: str, cfg: dict, layout: Layout) -> tuple[pd.DataFrame, dict]:
    paths = _download_files(name, cfg, layout)
    local = layout.local_data / name
    for p in paths:
        if p.suffix == ".zip":
            safe_extract(p, local)
    df = inventory(local, name, ignore=cfg.get("ignore_files", []))
    problems = []
    if df.attrs.get("skipped"):
        problems.append(f"non-image files skipped: {df.attrs['skipped']}")
    if "expected_counts" in cfg:
        problems += check_counts(df, cfg["expected_counts"])
    if "expected_split_totals" in cfg:
        problems += check_split_totals(df, cfg["expected_split_totals"])
    if "expected_total" in cfg and len(df) != cfg["expected_total"]:
        problems.append(f"total: found {len(df)}, expected {cfg['expected_total']}")
    # External candidates do not block Step 1: the choice between them is made in Step 5.
    return df, _record(name, cfg, _archive_records(cfg), df, problems, blocking=False)


FETCHERS = {"kaggle": fetch_kaggle, "figshare": fetch_figshare, "mendeley": fetch_mendeley}


def fetch(name: str, cfg: dict, layout: Layout) -> tuple[pd.DataFrame, dict]:
    print(f"\n== {name} ({cfg['role']})")
    try:
        df, rec = FETCHERS[cfg["host"]](name, cfg, layout)
    except Exception as e:
        if cfg["host"] != "mendeley":   # development and helper data must not fail silently
            raise
        # An external candidate with an unexpected layout is reported, not fatal.
        df = pd.DataFrame()
        rec = _record(name, cfg, _archive_records(cfg), None, [f"inventory failed: {e}"], blocking=False)
    df.to_csv(layout.manifests / f"raw_{name}.csv", index=False)
    print(f"  {rec.get('images', len(df)):,} files inventoried -> manifests/raw_{name}.csv; status {rec['status']}")
    if rec.get("ignored_files"):
        print(f"  ignored (listed in config): {', '.join(rec['ignored_files'])}")
    for p in rec["problems"]:
        print(f"    ! {p}")
    return df, rec


def write_versions(records: list[dict], layout: Layout, sources_path: Path,
                   extra: dict | None = None) -> Path:
    out = layout.manifests / "data_versions.json"
    payload = {
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **(extra or {}),
        "sources_config_sha256": file_digest(sources_path),
        "datasets": records,
        "manifest_sha256": {p.name: file_digest(p) for p in sorted(layout.manifests.glob("raw_*.csv"))},
    }
    out.write_text(json.dumps(payload, indent=2))
    return out
