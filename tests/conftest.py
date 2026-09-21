"""Shared fixtures. Tests never touch the network or the real data/ folder."""
from __future__ import annotations

import dataclasses
import warnings

import pytest

from natgas.config import REPO_ROOT, load_settings


@pytest.fixture
def settings(tmp_path):
    """Real config (stations, calendar) but raw/processed/reports redirected to a temp dir."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # DEMO_KEY warning
        s = load_settings(REPO_ROOT / "config" / "config.example.toml")
    return dataclasses.replace(
        s,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
    )
