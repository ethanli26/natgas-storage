"""Point-in-time guards: a feature may use only data available strictly before the report's release.
Every row carries ``available_at``; joins go through ``asof_before``; the finished table is re-checked."""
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
    """Raise if any value became available at or after its cutoff. Missing timestamps are skipped."""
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
    """Attach the latest right row available strictly before each left row (merge_asof, exact matches excluded)."""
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
    """Raise if a feature column is the target or is built from the consensus or survey (by name)."""
    bad = [c for c in feature_cols
           if c.lower() in TARGET_COLUMNS or any(m in c.lower() for m in BENCHMARK_MARKERS)]
    if bad:
        raise LookaheadError(f"feature columns include the target or the benchmark: {bad}")
