"""Raw store: every download saved untouched as data/raw/<source>/<dataset>/<dataset>__<tag>__<UTC stamp>.<ext>.
Files are never overwritten, API keys are redacted, and each file is logged in data/raw/manifest.jsonl."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

SECRET_PARAMS = {"api_key", "token", "apikey"}
_STAMP_RE = re.compile(r"__(\d{8}T\d{6}Z)(?:__p\d+)?\.[^.]+$")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def redact(params: dict | None) -> dict:
    """Copy of ``params`` with secret values replaced, safe to write to disk."""
    return {k: ("***" if k.lower() in SECRET_PARAMS else v) for k, v in (params or {}).items()}


def save_raw(
    raw_dir: Path,
    source: str,
    dataset: str,
    payload: bytes,
    *,
    ext: str,
    url: str,
    params: dict | None = None,
    tag: str = "all",
    stamp: str | None = None,
    part: int | None = None,
) -> Path:
    """Write ``payload`` byte-for-byte and log it in the manifest. Returns the file path."""
    if "__" in tag:
        raise ValueError("tag must not contain '__' (it is the filename separator)")
    stamp = stamp or utc_stamp()
    folder = Path(raw_dir) / source / dataset
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"__p{part:02d}" if part is not None else ""
    path = folder / f"{dataset}__{tag}__{stamp}{suffix}.{ext}"
    if path.exists():  # same second, same request: never clobber
        raise FileExistsError(path)
    path.write_bytes(payload)

    record = {
        "fetched_at": stamp,
        "source": source,
        "dataset": dataset,
        "tag": tag,
        "file": str(path.relative_to(Path(raw_dir))),
        "url": url,
        "params": redact(params),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    with open(Path(raw_dir) / "manifest.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    return path


def fetched_at(path: Path) -> datetime:
    """Parse the UTC download time back out of a raw filename."""
    m = _STAMP_RE.search(Path(path).name)
    if not m:
        raise ValueError(f"not a raw-store filename: {path}")
    return datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def latest_group(raw_dir: Path, source: str, dataset: str, tag: str) -> list[Path]:
    """All pages of the most recent download for (dataset, tag), in page order. [] if none."""
    folder = Path(raw_dir) / source / dataset
    files = [p for p in folder.glob(f"{dataset}__{tag}__*") if _STAMP_RE.search(p.name)]
    if not files:
        return []
    newest = max(fetched_at(p) for p in files)
    return sorted(p for p in files if fetched_at(p) == newest)


def is_fresh(path: Path, max_age_hours: float) -> bool:
    age = datetime.now(timezone.utc) - fetched_at(path)
    return age.total_seconds() < max_age_hours * 3600
