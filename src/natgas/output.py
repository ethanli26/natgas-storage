"""Stage 5: output. The weekly brief (reports/brief_<week_ending>.md).

Contents:
  * predicted storage change for the upcoming report, next to the naive baselines
  * consensus and the gap (ours - consensus), with what a gap that size has
    historically meant for price (the backtest B slope)
  * drivers this week in plain English: rule-based by default, optionally an LLM
  * a data-freshness table: each input's latest ``available_at`` vs the release time

Optional LLM step (off by default; ``[llm] enabled`` in config):
    build_llm_prompt -> call_local_llm
It targets a local Ollama server, so nothing leaves this machine, in line
with the project's no-cloud rule. The LLM only rewrites facts it is given
(feature values, forecast, gap); it never produces numbers.

LOOKAHEAD RISK: EIA's commentary for week t is published *with* the week-t
number. A pre-release brief may only quote commentary from week t-1 or
earlier, so the prompt builder takes ``prior_commentary_at`` and must assert
it is before ``release_at``.
"""
from __future__ import annotations

import pandas as pd

from natgas.config import Settings


def explain_drivers(features_row: pd.Series, reference_row: pd.Series) -> list[str]:
    """Rule-based bullets, e.g. "Heating degree days 18% above the same week last year -> bigger withdrawal".

    Compares this week's features to the same week last year (the naive
    baseline) so each bullet explains why the forecast differs from that baseline.
    """
    raise NotImplementedError("output.explain_drivers: next phase")


def build_llm_prompt(
    forecast_row: pd.Series, features_row: pd.Series, prior_commentary: str, prior_commentary_at: pd.Timestamp
) -> str:
    """Assemble the facts-only prompt. Must assert prior_commentary_at < forecast_row.release_at."""
    raise NotImplementedError("output.build_llm_prompt: next phase")


def call_local_llm(prompt: str, settings: Settings) -> str:
    """POST to Ollama (``settings.ollama_url``, model ``settings.llm_model``) with requests; return the text.

    Request body: {"model": settings.llm_model, "prompt": prompt, "stream": false}
    Response JSON: {"response": "...text..."}
    """
    raise NotImplementedError("output.call_local_llm: optional step, not wired yet")


def render_brief(forecast_row: pd.Series, drivers: list[str], freshness: pd.DataFrame) -> str:
    """Markdown for the brief."""
    raise NotImplementedError("output.render_brief: next phase")


def run(settings: Settings) -> None:
    """Stage entry point: writes reports/brief_<week_ending>.md."""
    raise NotImplementedError("output stage: next phase")
