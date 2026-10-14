"""Command-line entry point. Data flows one way: ingest -> features -> model -> backtest -> brief.

    python -m natgas.pipeline ingest [--source eia|noaa|cpc|manual|pipelines|northern|steo|all] [--refresh]
    python -m natgas.pipeline features
    python -m natgas.pipeline model
    python -m natgas.pipeline backtest
    python -m natgas.pipeline brief
    python -m natgas.pipeline all          # every stage in order
    python -m natgas.pipeline ablation     # on demand: what each data source adds (reports/ablation.md)
    python -m natgas.pipeline drivers      # every data source, its point-in-time rule and measured value

Each stage reads only files written by earlier stages (data/processed/) and
writes its own outputs. No stage calls back into an earlier one. So any
stage can be re-run alone, and "what did the model see?" is answered by
opening the parquet file it read.
"""
from __future__ import annotations

import argparse
import logging
import sys

from natgas import ablation, backtest, drivers, features, model, output
from natgas.config import load_settings
from natgas.ingest import cpc, eia, manual, noaa, northern, pipelines, steo

STAGES = ["ingest", "features", "model", "backtest", "brief"]
log = logging.getLogger("natgas.pipeline")


def run_ingest(settings, source: str = "all", refresh: bool = False) -> None:
    if source in ("noaa", "all"):
        noaa.ingest_weather(settings, refresh=refresh)
    if source in ("cpc", "all"):
        cpc.ingest_cpc(settings, refresh=refresh)
    if source in ("eia", "all"):
        eia.ingest_all(settings, refresh=refresh)
    if source in ("steo", "all"):
        steo.ingest_steo(settings, refresh=refresh)
    if source in ("pipelines", "all"):
        pipelines.ingest_pipelines(settings, refresh=refresh)
    if source in ("northern", "all"):
        northern.ingest_northern(settings, refresh=refresh)
    if source in ("manual", "all"):
        df = manual.ingest_consensus(settings)
        log.info("wrote consensus_weekly.parquet (%d rows)", len(df))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m natgas.pipeline", description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=[*STAGES, "all", "ablation", "drivers"])
    parser.add_argument("--source", choices=["eia", "noaa", "cpc", "manual", "pipelines", "northern", "steo", "all"], default="all", help="ingest only")
    parser.add_argument("--refresh", action="store_true", help="ignore cached raw downloads")
    parser.add_argument("--config", default=None, help="path to a config .toml (default config/config.toml)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = load_settings(args.config)

    runners = {
        "ingest": lambda: run_ingest(settings, args.source, args.refresh),
        "features": lambda: features.run(settings),
        "model": lambda: model.run(settings),
        "backtest": lambda: backtest.run(settings),
        "brief": lambda: output.run(settings),
        "ablation": lambda: ablation.run(settings),  # on demand only (~10-15 min), not part of "all"
        "drivers": lambda: drivers.run(settings),    # print the driver registry
    }
    for stage in STAGES if args.stage == "all" else [args.stage]:
        log.info("=== stage: %s", stage)
        try:
            runners[stage]()
        except NotImplementedError as e:
            log.warning("stage %r is still a stub: %s", stage, e)
            return 2
        except (eia.EIAError, northern.NorthernError) as e:
            log.error("%s", e)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
