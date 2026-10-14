"""Load settings from ``config/config.toml``.

Why a TOML file plus a small dataclass?
  * TOML is read by the standard library (``tomllib``), so no extra dependency.
  * One frozen ``Settings`` object gets passed into every stage. Stages never
    read config files or environment variables themselves, which keeps them
    easy to test: build a Settings pointing at a temp folder and go.
  * ``config/config.toml`` is gitignored (it holds your API key);
    ``config/config.example.toml`` is the committed template and is used as a
    fallback so the repo works out of the box.
"""
from __future__ import annotations

import os
import tomllib
import warnings
from dataclasses import dataclass
from pathlib import Path

# src/natgas/config.py -> parents[2] is the repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_KEY = "DEMO_KEY"


@dataclass(frozen=True)
class Settings:
    # EIA
    eia_api_key: str
    eia_base_url: str
    wngsr_history_url: str
    wngsr_revisions_url: str
    # NOAA
    noaa_base_url: str
    stations_file: Path
    base_temp_f: float
    weather_lag_days: int
    # pipelines
    storage_points_file: Path
    pipelines_start_date: str
    northern_start_date: str
    ng_1m_path: Path | None
    # data locations and caching
    start_date: str
    raw_dir: Path
    processed_dir: Path
    reports_dir: Path
    recent_window_days: int
    cache_max_age_hours: float
    # point-in-time
    release_overrides_file: Path
    monthly_publication_lag_months: int
    # model
    model_sample_start: str
    min_train_weeks: int
    # optional LLM step
    llm_enabled: bool
    ollama_url: str
    llm_model: str

    @property
    def using_demo_key(self) -> bool:
        return self.eia_api_key == DEMO_KEY


def load_settings(config_path: str | Path | None = None, root: Path = REPO_ROOT) -> Settings:
    """Read the TOML config and resolve every path against the repo root."""
    if config_path is None:
        config_path = root / "config" / "config.toml"
        if not config_path.exists():
            config_path = root / "config" / "config.example.toml"
    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)

    # Key precedence: environment variable > config file > shared demo key.
    api_key = os.environ.get("EIA_API_KEY") or cfg["eia"].get("api_key") or DEMO_KEY
    if api_key == DEMO_KEY:
        warnings.warn(
            "No EIA API key configured; using EIA's rate-limited DEMO_KEY. "
            "Get a free key at https://www.eia.gov/opendata/register.php",
            stacklevel=2,
        )

    def p(rel: str) -> Path:
        return (root / rel).resolve()

    return Settings(
        eia_api_key=api_key,
        eia_base_url=cfg["eia"]["base_url"].rstrip("/"),
        wngsr_history_url=cfg["eia"]["wngsr_history_url"],
        wngsr_revisions_url=cfg["eia"]["wngsr_revisions_url"],
        noaa_base_url=cfg["noaa"]["base_url"],
        stations_file=p(cfg["noaa"]["stations_file"]),
        base_temp_f=float(cfg["noaa"]["base_temp_f"]),
        weather_lag_days=int(cfg["noaa"]["availability_lag_days"]),
        storage_points_file=p(cfg["pipelines"]["storage_points_file"]),
        pipelines_start_date=cfg["pipelines"]["start_date"],
        northern_start_date=cfg["pipelines"].get("northern_start_date", "2016-04-01"),
        ng_1m_path=Path(cfg["databento"]["ng_1m_path"]) if cfg.get("databento", {}).get("ng_1m_path") else None,
        start_date=cfg["data"]["start_date"],
        raw_dir=p(cfg["data"]["raw_dir"]),
        processed_dir=p(cfg["data"]["processed_dir"]),
        reports_dir=p(cfg["data"]["reports_dir"]),
        recent_window_days=int(cfg["data"]["recent_window_days"]),
        cache_max_age_hours=float(cfg["data"]["cache_max_age_hours"]),
        release_overrides_file=p(cfg["calendar"]["release_overrides_file"]),
        monthly_publication_lag_months=int(cfg["publication_lags"]["monthly_months"]),
        model_sample_start=cfg["model"]["sample_start"],
        min_train_weeks=int(cfg["model"]["min_train_weeks"]),
        llm_enabled=bool(cfg["llm"]["enabled"]),
        ollama_url=cfg["llm"]["ollama_url"],
        llm_model=cfg["llm"]["model"],
    )
