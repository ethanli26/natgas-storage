"""Hand-maintained inputs that have no free API: analyst consensus and futures settles.

Both live as CSVs in ``data/raw/manual/`` (this folder is committed; the rest
of data/raw/ is not), with templates alongside.

consensus.csv  (one row per report; the pre-release survey median)
    week_ending   YYYY-MM-DD   Friday that closes the storage week
    consensus_bcf float        survey median / average expected change (injection > 0)
    source        str          e.g. "Reuters poll", "WSJ survey", "Bloomberg"
    collected_at  YYYY-MM-DD HH:MM (ET)  when you recorded / the survey was published

futures_settles.csv  (optional: fills the post-2024-04 gap left by EIA)
    date          YYYY-MM-DD
    contract      str          e.g. "NGX26"
    settle        float        $/MMBtu
    is_front      bool         front month on that date

LOOKAHEAD RISK: consensus copied from a *post-release* article can already
be adjusted toward the actual number. ``collected_at`` must be before
``release_at``, and the loader should raise if not.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from natgas.config import Settings


def manual_dir(settings: Settings) -> Path:
    return settings.raw_dir / "manual"


def load_consensus(settings: Settings) -> pd.DataFrame:
    """Read consensus.csv, attach release_at, and assert collected_at < release_at. Returns [] if absent."""
    raise NotImplementedError("ingest.manual.load_consensus: next phase (schema in module docstring)")


def load_futures_settles(settings: Settings) -> pd.DataFrame:
    """Read futures_settles.csv for price-reaction weeks after EIA's 2024-04-05 cutoff."""
    raise NotImplementedError("ingest.manual.load_futures_settles: next phase (schema in module docstring)")
