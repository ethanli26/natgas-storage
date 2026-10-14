"""Daily collection of pipeline storage postings. COLLECTION ONLY: no retraining, no forecast changes.

    python -m natgas.collect                 # what the launchd job runs (scripts/collector/)
    python -m natgas.collect --lookback 30   # wider catch-up after a long absence

Each run looks back ``--lookback`` days (default 14) and saves every posting not yet in the raw store, so runs
missed while the Mac slept are caught up on the next run. Sources:

  northern  Northern Natural Gas OAC, Final A.M. cycle, one file per gas day (ingest.northern)
  egts      EGTS OAC, Intraday 3 cycle, one file per gas day (ingest.egts)

Snapshots are immutable: every response is saved byte-for-byte under data/raw/ with its UTC retrieval time, URL
and parameters in manifest.jsonl, and files are never overwritten (raw_store). Responses are validated (gas day,
cycle, storage row present and unique, not an HTML/login page) before being saved; a failure is logged, never
saved as data.

Logs (gitignored):
  data/raw/collector/runs.jsonl     one JSON line per source per run: saved / already / gaps / errors
  data/raw/collector/problems.log   human-readable: errors, and gaps (a gas day older than GAP_AFTER_DAYS with no
                                    valid posting after the run; may be unrecoverable)
Exit code 1 if any source raised errors, so launchd's own log also shows a failed run.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import sys
import time

import pandas as pd
import requests

from natgas.config import Settings, load_settings
from natgas.ingest import egts, northern

GAP_AFTER_DAYS = 3  # a gas day still missing this many days later is recorded as a gap
log = logging.getLogger("natgas.collect")


def collect_northern(settings: Settings, begin: pd.Timestamp, end: pd.Timestamp) -> dict:
    summary = {"saved": [], "already": 0, "missing": [], "errors": []}
    for day in pd.date_range(max(begin, pd.Timestamp(settings.northern_start_date)), end):
        tag = day.strftime("%Y-%m-%d")
        before = northern.raw_store.latest_group(settings.raw_dir, "pipelines", northern.DATASET, tag)
        if before and northern._has_storage_rows(before[0]):
            summary["already"] += 1
            continue
        for k in range(4):
            try:
                path = northern.fetch_day(settings, day)
                rec = northern.parse_day(path, day)  # raises on wrong day / cycle / duplicate rows
                (summary["saved"] if rec else summary["missing"]).append(tag)
                break
            except requests.RequestException as e:
                if k == 3:
                    summary["errors"].append(f"{tag}: {e}")
                time.sleep(5 * 2 ** k)
            except northern.NorthernError as e:
                summary["errors"].append(f"{tag}: {e}")
                break
        time.sleep(0.5)
    return summary


def _write_logs(settings: Settings, source: str, summary: dict, now: pd.Timestamp, end: pd.Timestamp) -> None:
    folder = settings.raw_dir / "collector"
    folder.mkdir(parents=True, exist_ok=True)
    gaps = [d for d in summary["missing"] if (end - pd.Timestamp(d)).days >= GAP_AFTER_DAYS]
    line = {"run_at": now.isoformat(), "source": source, "saved": summary["saved"], "already": summary["already"],
            "pending": [d for d in summary["missing"] if d not in gaps], "gaps": gaps, "errors": summary["errors"]}
    with open(folder / "runs.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")
    if gaps or summary["errors"]:
        with open(folder / "problems.log", "a") as f:
            for g in gaps:
                f.write(f"{now:%Y-%m-%d %H:%M %Z} {source} GAP {g}: no valid posting found\n")
            for e in summary["errors"]:
                f.write(f"{now:%Y-%m-%d %H:%M %Z} {source} ERROR {e}\n")


def run(settings: Settings, lookback_days: int = 14, now: pd.Timestamp | None = None) -> int:
    now = now or pd.Timestamp.now(tz="America/Chicago")
    end = now.tz_localize(None).normalize() - pd.Timedelta(days=1)  # yesterday's gas day is the newest complete one
    begin = end - pd.Timedelta(days=lookback_days - 1)
    lock_path = settings.raw_dir / "collector" / ".lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # never two runs at once
        except BlockingIOError:
            log.warning("another collection run holds the lock; exiting")
            return 0
        failed = False
        for source, fn in (("northern", collect_northern), ("egts", egts.collect)):
            try:
                summary = fn(settings, begin, end)
            except Exception as e:  # a source-level failure (e.g. listing API down after retries) is logged, not fatal
                summary = {"saved": [], "already": 0, "missing": [], "errors": [f"run failed: {type(e).__name__}: {e}"]}
            failed |= bool(summary["errors"])
            _write_logs(settings, source, summary, now, end)
            log.info("%s: saved %d, already %d, missing %d, errors %d", source, len(summary["saved"]),
                     summary["already"], len(summary["missing"]), len(summary["errors"]))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m natgas.collect", description=__doc__.split("\n")[0])
    parser.add_argument("--lookback", type=int, default=14, help="days back to check for missing postings")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return run(load_settings(args.config), args.lookback)


if __name__ == "__main__":
    sys.exit(main())
