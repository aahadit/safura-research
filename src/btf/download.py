"""Checksum-verified downloads, safe zip extraction and deterministic re-zipping.

Every download is written to `<name>.part`, verified against the size and digest its
host publishes, and only then renamed. A file already on Drive that verifies is not
downloaded again, so the notebook can be re-run after a disconnect.
"""
from __future__ import annotations

import os
import shutil
import time
import zipfile
from pathlib import Path

from .hashing import file_digest


class ChecksumError(RuntimeError):
    pass


def verify(path: Path, bytes: int | None = None, sha256: str | None = None,
           md5: str | None = None) -> None:
    """Raise ChecksumError unless `path` matches every expectation given."""
    path = Path(path)
    if not path.is_file():
        raise ChecksumError(f"{path.name}: missing")
    size = path.stat().st_size
    if bytes is not None and size != bytes:
        raise ChecksumError(f"{path.name}: size {size:,} != expected {bytes:,}")
    if sha256 and (got := file_digest(path, "sha256")) != sha256.lower():
        raise ChecksumError(f"{path.name}: sha256 {got} != expected {sha256}")
    if md5 and (got := file_digest(path, "md5")) != md5.lower():
        raise ChecksumError(f"{path.name}: md5 {got} != expected {md5}")


def http_download(url: str, dest: Path, bytes: int | None = None, sha256: str | None = None,
                  md5: str | None = None, retries: int = 3, timeout: int = 120) -> Path:
    """Download `url` to `dest` unless a verified copy already exists."""
    import requests  # imported here so the rest of the module works without it

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        try:
            verify(dest, bytes, sha256, md5)
            print(f"  {dest.name}: already present and verified")
            return dest
        except ChecksumError as e:
            print(f"  {e}; downloading again")
            dest.unlink()

    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for block in r.iter_content(chunk_size=1 << 20):
                        f.write(block)
            verify(part, bytes, sha256, md5)
            part.rename(dest)
            print(f"  {dest.name}: downloaded and verified ({dest.stat().st_size:,} bytes)")
            return dest
        except Exception as e:  # network error or checksum mismatch
            last_error = e
            part.unlink(missing_ok=True)
            print(f"  {dest.name}: attempt {attempt}/{retries} failed: {e}")
            time.sleep(5 * attempt)
    raise RuntimeError(f"Could not download {dest.name}: {last_error}")


def safe_extract(zip_path: Path, out_dir: Path) -> Path:
    """Extract a zip, refusing absolute paths, '..' and symlinks. Skips if already done."""
    zip_path, out_dir = Path(zip_path), Path(out_dir)
    marker = out_dir / f".extracted_{zip_path.name}"
    if marker.exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            target = (out_dir / info.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe path in {zip_path.name}: {info.filename}")
            is_symlink = (info.external_attr >> 16) & 0o170000 == 0o120000
            if is_symlink:
                raise ValueError(f"Symlink in {zip_path.name}: {info.filename}")
        zf.extractall(out_dir)
    marker.write_text("ok\n")
    return out_dir


def deterministic_zip(src_dir: Path, out_zip: Path) -> Path:
    """Zip a folder with sorted entries and fixed timestamps, so the same files
    always give the same archive digest. Images are stored, not recompressed."""
    src_dir, out_zip = Path(src_dir), Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_name(out_zip.name + ".part")
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in files:
            info = zipfile.ZipInfo(p.relative_to(src_dir).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            zf.writestr(info, p.read_bytes())
    tmp.replace(out_zip)
    return out_zip


def kaggle_download(handle: str, version: int) -> Path:
    """Download one pinned version of a Kaggle dataset with kagglehub; return its folder.
    Public datasets need no login. If Kaggle asks for one, add KAGGLE_USERNAME and
    KAGGLE_KEY as Colab secrets; they are read here if present."""
    try:
        from google.colab import userdata  # type: ignore
        for key in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
            try:
                value = userdata.get(key)
                if value:
                    os.environ[key] = value
            except Exception:
                pass
    except ImportError:
        pass
    import kagglehub

    path = kagglehub.dataset_download(f"{handle}/versions/{version}")
    return Path(path)


def copy_tree(src: Path, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


def adopt_upload(data: bytes, dest: Path, bytes: int | None = None, sha256: str | None = None,
                 inner_suffix: str | None = None) -> Path:
    """Save a file the user downloaded by hand (e.g. when a host refuses scripted downloads) as `dest`,
    after checking it against the pinned size and SHA-256. If the upload is a wrapper zip (such as
    Mendeley's "Download All"), the member whose name ends with `inner_suffix` is taken instead."""
    import hashlib
    import io
    import zipfile

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    candidates = [data]
    if inner_suffix and zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            candidates += [z.read(m) for m in z.namelist() if m.endswith(inner_suffix)]
    for c in candidates:
        if (bytes is None or len(c) == bytes) and (sha256 is None or hashlib.sha256(c).hexdigest() == sha256):
            dest.write_bytes(c)
            verify(dest, bytes, sha256)
            return dest
    raise ChecksumError(f"the uploaded file does not match the pinned {dest.name} (size {bytes}, SHA-256 {sha256})")
