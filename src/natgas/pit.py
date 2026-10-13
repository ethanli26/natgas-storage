"""Point-in-time (PIT) guards: the tools that keep lookahead out of the pipeline.

The rule: every feature for a report week may use only data that was
available before that week's release (``release_at``, 10:30 ET on a normal
Thursday).

How it's enforced:
  1. Every processed table from ingest carries an ``available_at`` column:
     the earliest moment each row could really have been known (release
     time for storage, day + lag for weather, month + publication lag for
     monthly EIA data).
  2. Features are attached to report weeks only through ``asof_before``,
     which takes the latest row available strictly before the release.
  3. ``assert_no_lookahead`` re-checks the finished table. If any row
     slipped through, the pipeline stops instead of quietly training on
     the future.
  4. ``assert_no_target_leak`` rejects feature columns that are the target
     or the consensus benchmark (the main model is blind to consensus).

Walk-forward validation (``model.walk_forward_splits``) is a separate,
second safeguard: even with clean features, a model trained on weeks
released after the test week would be scored on a future it has seen.

Both are tiny on purpose. The subtle part is getting ``available_at``
right at ingest, and the tests in tests/test_pit.py check that too.
"""
from __future__ import annotations

import pandas as pd


class LookaheadError(AssertionError):
    """Raised when a feature row uses data that wasn't available yet."""


def assert_no_lookahead(
    df: pd.DataFrame,
    available_cols: str | list[str] = "available_at",
    cutoff_col: str = "release_at",
    context: str = "",
) -> None:
    """Fail loudly if any value became available at or after its cutoff.

    Rows where an ``available_at`` is missing (NaT) are skipped, since a
    missing feature cannot leak. Every column listed in ``available_cols``
    is checked against ``cutoff_col``.
    """
    cols = [available_cols] if isinstance(available_cols, str) else list(available_cols)
    for col in cols:
        avail, cutoff = df[col], df[cutoff_col]
        leaked = avail.notna() & (avail >= cutoff)
        if leaked.any():
            sample = df.loc[leaked, [cutoff_col, col]].head(5)
            raise LookaheadError(
                f"{context}: {int(leaked.sum())} row(s) use data from {col!r} that was not "
                f"available before {cutoff_col!r}. First offenders:\n{sample}"
            )


def asof_before(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_time: str = "release_at",
    right_time: str = "available_at",
    by: str | None = None,
    prefix: str = "",
) -> pd.DataFrame:
    """For each left row, attach the most recent right row available *strictly* before it.

    This is ``pd.merge_asof`` with ``allow_exact_matches=False``: data stamped
    at exactly the release instant is excluded, because "published at 10:30"
    is not "known before 10:30".

    The right table's ``available_at`` is kept as ``f"{prefix}available_at"``
    so ``assert_no_lookahead`` can audit the joined result. The output is
    sorted by ``left_time``.
    """
    r = right.rename(columns={c: f"{prefix}{c}" for c in right.columns if c != by})
    rt = f"{prefix}{right_time}"
    if r[rt].dtype != left[left_time].dtype:  # e.g. datetime64[s] vs [ns]: merge_asof refuses mixed units
        r[rt] = r[rt].astype(left[left_time].dtype)
    out = pd.merge_asof(
        left.sort_values(left_time),
        r.sort_values(rt),
        left_on=left_time,
        right_on=rt,
        by=by,
        direction="backward",
        allow_exact_matches=False,
    )
    return out


# The answer itself (known only AT release) may never be an input. Earlier weeks' prints may,
# since assert_no_lookahead checks when they were published.
TARGET_COLUMNS = ("target_bcf", "actual")
# The benchmark the model is scored against: nothing built from it may be an input.
BENCHMARK_MARKERS = ("consensus", "surprise", "survey")


def assert_no_target_leak(feature_cols: list[str]) -> None:
    """Fail if a feature column is the target, or is the consensus or derived from it (by name).

    Complements ``assert_no_lookahead``: that one checks *when* each input was
    known; this one checks *what* the model is allowed to see at all. The main
    model is blind to consensus by design, so it can be scored against it.
    """
    bad = [c for c in feature_cols
           if c.lower() in TARGET_COLUMNS or any(m in c.lower() for m in BENCHMARK_MARKERS)]
    if bad:
        raise LookaheadError(f"feature columns include the target or the benchmark: {bad}")
