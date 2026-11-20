"""Pull NG front-month (or --symbol NG.c.1 second-month) tick trades around each EIA storage release from Databento.

Licensed data: output stays in data/raw/databento/ (gitignored), never committed or shared.

    python3 scripts/databento_event_ticks.py            # validate + estimate cost only (free metadata calls)
    python3 scripts/databento_event_ticks.py --download # same, then download if under --budget
    python3 scripts/databento_event_ticks.py --symbol NG.c.1 --download  # second month instead

Windows are relative to each actual release time (release - 5 min to release + 5 min, i.e.
10:25-10:35 ET on a standard week, 11:55-12:05 ET on a noon holiday release). Optional drift
bars: ohlcv-1m from release + 5 min to release + 30 min (10:35-11:00 ET on a standard week).
All ET -> UTC conversion goes through America/New_York, so DST is handled per date.

API key: env DATABENTO_API_KEY, else `api_key` under [databento] in config/config.toml.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import databento as db
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from natgas.release_calendar import ET, build_release_calendar, load_overrides  # noqa: E402

DATASET, STYPE = "GLBX.MDP3", "continuous"
SYMBOL = "NG.c.0"  # set by --symbol


def tag() -> str:
    """File-name tag: NG.c.0 -> c0, NG.c.1 -> c1."""
    return SYMBOL.split(".", 1)[1].replace(".", "")

PRE, POST, DRIFT_END = pd.Timedelta(minutes=5), pd.Timedelta(minutes=5), pd.Timedelta(minutes=30)
OUT = ROOT / "data" / "raw" / "databento"
RECORD_BYTES = {"trades": 48, "ohlcv-1m": 56}  # fixed-size DBN records

# Scheduled slots with no report: 2023-11-09 was delayed; both weeks came out 2023-11-16
# (see src/natgas/features.py). The week ending 2023-11-03 is moved to that release.
DELAYED = {"2023-11-03": ("2023-11-16", "10:30", "Delayed release (two weeks at once)")}


def api_key() -> str:
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        cfg = tomllib.loads((ROOT / "config" / "config.toml").read_text())
        key = cfg.get("databento", {}).get("api_key")
    if not key:
        sys.exit("No Databento key: set DATABENTO_API_KEY or [databento] api_key in config/config.toml")
    return key


def release_events(start: str, now: pd.Timestamp) -> pd.DataFrame:
    """One row per actual release moment since `start`, with the pull windows in ET and UTC."""
    ov = load_overrides(ROOT / "config" / "release_calendar.csv")
    delayed = pd.DataFrame([{"week_ending": pd.Timestamp(wk), "release_at": pd.Timestamp(f"{d} {t}", tz=ET),
                             "holiday": h, "source": "databento_event_ticks.py"} for wk, (d, t, h) in DELAYED.items()])
    ov = pd.concat([ov, delayed], ignore_index=True).drop_duplicates("week_ending", keep="last")

    fridays = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=14), now.tz_convert(ET).tz_localize(None), freq="W-FRI")
    cal = build_release_calendar(fridays, ov)
    ev = (cal.groupby("release_at", as_index=False)
             .agg(week_ending=("week_ending", lambda s: ",".join(s.dt.strftime("%Y-%m-%d"))),
                  is_holiday_shift=("is_holiday_shift", "max"), holiday=("holiday", "first")))
    ev = ev[(ev["release_at"] >= pd.Timestamp(start, tz=ET)) & (ev["release_at"] + DRIFT_END <= now)].reset_index(drop=True)
    ev.insert(0, "event_id", ev["release_at"].dt.strftime("%Y-%m-%d"))
    ev["release_at_utc"] = ev["release_at"].dt.tz_convert("UTC")
    ev["win_start_utc"] = ev["release_at_utc"] - PRE
    ev["win_end_utc"] = ev["release_at_utc"] + POST
    ev["drift_end_utc"] = ev["release_at_utc"] + DRIFT_END
    ev["utc_offset_h"] = ev["release_at"].map(lambda t: t.utcoffset().total_seconds() / 3600)
    return ev.rename(columns={"release_at": "release_at_et"})


def validate(client: db.Historical, ev: pd.DataFrame) -> dict:
    rng = client.metadata.get_dataset_range(dataset=DATASET)
    schemas = client.metadata.list_schemas(dataset=DATASET)
    print(f"dataset range: {rng['start']} -> {rng['end']}")
    print(f"schemas: trades={'trades' in schemas}, ohlcv-1m={'ohlcv-1m' in schemas}")
    d0 = ev["event_id"].min()
    d1 = (pd.Timestamp(ev["event_id"].max()) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    res = client.symbology.resolve(dataset=DATASET, symbols=[SYMBOL], stype_in=STYPE,
                                   stype_out="instrument_id", start_date=d0, end_date=d1)
    cont = pd.DataFrame(res["result"].get(SYMBOL, []))
    print(f"{SYMBOL} resolved: {len(cont)} instrument_id intervals; not found: {res.get('not_found')}")
    par = client.symbology.resolve(dataset=DATASET, symbols=["NG.FUT"], stype_in="parent",
                                   stype_out="instrument_id", start_date=d0, end_date=d1)
    raw = pd.DataFrame([{"raw_symbol": k, "s": m["s"], "d0": m["d0"], "d1": m["d1"]}
                        for k, ms in par["result"].items() for m in ms])
    names = raw.drop_duplicates("s").set_index("s")["raw_symbol"]
    cont["raw_symbol"] = cont["s"].map(names)
    return {"range": rng, "map": cont}


def front_at(cont: pd.DataFrame, day: str) -> tuple[str, str]:
    hit = cont[(cont["d0"] <= day) & (cont["d1"] > day)]
    return (str(hit["s"].iloc[0]), str(hit["raw_symbol"].iloc[0])) if len(hit) else ("", "")


def retry(fn, **kw):
    """Databento returns occasional 504s and dropped streams under parallel calls; back off and retry."""
    for attempt in range(6):
        try:
            return fn(**kw)
        except db.BentoClientError:
            raise                      # 4xx: the request itself is wrong; retrying won't help
        except Exception:              # 5xx, dropped streams, read timeouts
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def estimate(client: db.Historical, ev: pd.DataFrame, drift: bool) -> pd.DataFrame:
    def one(r):
        q = dict(dataset=DATASET, symbols=[SYMBOL], stype_in=STYPE)
        out = {}
        for tag, schema, s, e in [("trades", "trades", r.win_start_utc, r.win_end_utc),
                                  ("drift", "ohlcv-1m", r.win_end_utc, r.drift_end_utc)][: 2 if drift else 1]:
            kw = dict(q, schema=schema, start=s.isoformat(), end=e.isoformat())
            out[f"{tag}_cost"] = retry(client.metadata.get_cost, **kw)
            out[f"{tag}_records"] = retry(client.metadata.get_record_count, **kw)
            # = get_billable_size (checked: 3,346 trades -> 160,608 bytes), without its ~5 s per call
            out[f"{tag}_bytes"] = out[f"{tag}_records"] * RECORD_BYTES[schema]
        return out
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for i, row in enumerate(pool.map(one, ev.itertuples()), 1):
            rows.append(row)
            if i % 50 == 0 or i == len(ev):
                print(f"  estimated {i}/{len(ev)}", flush=True)
    return pd.concat([ev, pd.DataFrame(rows)], axis=1)


def summarize(est: pd.DataFrame, label: str) -> None:
    for tag in ("trades", "drift"):
        if f"{tag}_cost" in est:
            print(f"  {label} {tag:6s}: ${est[f'{tag}_cost'].sum():8.4f}  "
                  f"{est[f'{tag}_bytes'].sum() / 1e6:8.2f} MB  {int(est[f'{tag}_records'].sum()):>10,d} records")


def download(client: db.Historical, ev: pd.DataFrame, cont: pd.DataFrame, drift: bool) -> None:
    parts = {"trades": OUT / f"parts_{tag()}_trades", "ohlcv-1m": OUT / f"parts_{tag()}_drift"}
    for d in parts.values():
        d.mkdir(parents=True, exist_ok=True)

    def fetch(r) -> None:
        """One event's windows, cached per event so an interrupted run resumes where it stopped."""
        jobs = [("trades", r.win_start_utc, r.win_end_utc)] + ([("ohlcv-1m", r.win_end_utc, r.drift_end_utc)] if drift else [])
        for schema, s, e in jobs:
            f = parts[schema] / f"{r.event_id}.parquet"
            if f.exists():
                continue
            df = retry(client.timeseries.get_range, dataset=DATASET, symbols=[SYMBOL], stype_in=STYPE,
                       schema=schema, start=s.isoformat(), end=e.isoformat()).to_df(map_symbols=False)
            df.reset_index().assign(event_id=r.event_id).to_parquet(f, index=False)

    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(fetch, ev.itertuples()), 1):
            if i % 50 == 0 or i == len(ev):
                print(f"  downloaded {i}/{len(ev)}", flush=True)
    trades = [pd.read_parquet(parts["trades"] / f"{e}.parquet") for e in ev["event_id"]]
    trades = [t for t in trades if len(t)]
    bars = [pd.read_parquet(parts["ohlcv-1m"] / f"{e}.parquet") for e in ev["event_id"]] if drift else []
    bars = [b for b in bars if len(b)]
    names = cont.drop_duplicates("s").set_index("s")["raw_symbol"]
    meta = ev.set_index("event_id")[["release_at_et", "release_at_utc", "week_ending", "holiday"]]

    t = pd.concat(trades, ignore_index=True)
    t = t.join(meta, on="event_id")
    t = pd.DataFrame({
        "event_id": t["event_id"], "week_ending": t["week_ending"],
        "release_at_utc": t["release_at_utc"], "release_at_et": t["release_at_et"],
        "ts_event_utc": t["ts_event"], "ts_event_et": t["ts_event"].dt.tz_convert(ET),
        "ts_recv_utc": t["ts_recv"],
        "t_rel_s": (t["ts_event"] - t["release_at_utc"]).dt.total_seconds(),
        "price": t["price"], "size": t["size"], "side": t["side"],
        "instrument_id": t["instrument_id"], "raw_symbol": t["instrument_id"].astype(str).map(names),
        "sequence": t["sequence"],
    }).sort_values(["event_id", "ts_event_utc", "sequence"], ignore_index=True)
    f = OUT / f"ng_{tag()}_trades_eia_windows.parquet"
    t.to_parquet(f, index=False)
    print(f"wrote {len(t):,} trades -> {f}")

    if bars:
        b = pd.concat(bars, ignore_index=True).join(meta, on="event_id")
        b = pd.DataFrame({
            "event_id": b["event_id"], "release_at_utc": b["release_at_utc"],
            "bar_start_utc": b["ts_event"], "bar_start_et": b["ts_event"].dt.tz_convert(ET),
            "open": b["open"], "high": b["high"], "low": b["low"], "close": b["close"], "volume": b["volume"],
            "instrument_id": b["instrument_id"], "raw_symbol": b["instrument_id"].astype(str).map(names),
        }).sort_values(["event_id", "bar_start_utc"], ignore_index=True)
        f = OUT / f"ng_{tag()}_ohlcv1m_drift.parquet"
        b.to_parquet(f, index=False)
        print(f"wrote {len(b):,} bars -> {f}")


def main() -> None:
    global SYMBOL
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default=SYMBOL, help="continuous symbol, e.g. NG.c.0 (front) or NG.c.1 (second)")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=None, help="only releases before this date (UTC), e.g. to match an earlier pull")
    ap.add_argument("--budget", type=float, default=53.0)
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--reuse-estimate", action="store_true", help="skip the per-event metadata calls")
    a = ap.parse_args()
    SYMBOL = a.symbol

    client = db.Historical(api_key())
    # last moment we may request: the licensed dataset end (it lags real time), or --end if earlier
    cutoff = min(pd.Timestamp.now(tz="UTC"), pd.Timestamp(client.metadata.get_dataset_range(dataset=DATASET)["end"]))
    if a.end:
        cutoff = min(cutoff, pd.Timestamp(a.end, tz="UTC"))
    ev = release_events(a.start, cutoff)
    info = validate(client, ev)
    cont = info["map"]
    ev[["front_instrument_id", "front_raw_symbol"]] = [front_at(cont, d) for d in ev["event_id"]]
    print(f"events: {len(ev)} ({ev.event_id.iloc[0]} -> {ev.event_id.iloc[-1]}), "
          f"holiday-shifted: {int(ev.is_holiday_shift.sum())}, EST: {int((ev.utc_offset_h == -5).sum())}, "
          f"EDT: {int((ev.utc_offset_h == -4).sum())}")
    print(f"front-month roots seen: {sorted(set(ev.front_raw_symbol.str[:2]))}; "
          f"unresolved events: {int((ev.front_raw_symbol == '').sum())}")

    saved = OUT / f"eia_events_cost_estimate_{tag()}.csv"
    if a.reuse_estimate and saved.exists():
        est = ev.join(pd.read_csv(saved).set_index("event_id").filter(regex="^(trades|drift)_(cost|records|bytes)$"), on="event_id")
        if est["trades_cost"].isna().any():
            sys.exit("Saved estimate does not cover every event; rerun without --reuse-estimate")
    else:
        est = estimate(client, ev, drift=True)
        OUT.mkdir(parents=True, exist_ok=True)
        est.to_csv(saved, index=False)
    summarize(est, "all")
    for yr in (2021, 2023, 2025):
        summarize(est[est.event_id >= f"{yr}-01-01"], f"{yr}+")
    total = est["trades_cost"].sum() + (0 if a.no_drift else est["drift_cost"].sum())
    print(f"TOTAL (trades{'' if a.no_drift else ' + drift'}): ${total:.4f} vs budget ${a.budget:.2f}")

    if a.download:
        if total >= a.budget:
            sys.exit("Over budget: not downloading.")
        download(client, ev, cont, drift=not a.no_drift)
        est.to_csv(OUT / f"eia_events_{tag()}.csv", index=False)


if __name__ == "__main__":
    main()
