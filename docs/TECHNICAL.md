# natgas-storage: technical write-up

Nowcast the weekly **EIA natural gas storage report**, compare it with the analyst consensus, and
measure how **Henry Hub futures** react to the *surprise*. Everything is point-in-time: every input
is used only as it was known before each Thursday 10:30 ET release.

**The question.** Prices move on the *surprise* (actual − consensus), not on the number itself.
So the bar isn't "predict storage"; it's "know the number better than the street, before 10:30".

**The short answer.** Free public data gets a walk-forward model to **11.7 Bcf** RMSE on 2019-2026 (**11.9** on
all weeks since 2012-12). The analyst consensus is still more accurate. Settings were chosen on 2013-2018, which
is inside the all-weeks window. The last step down combined a public
pipeline storage feed (Northern Natural Gas) with one ridge penalty per feature group; on 2019-2026 the feed was
about two-thirds of that gain (12.24 → 11.88 → 11.70). About fifteen other model and weather variations moved
nothing. The market prices most of the report **within about a second**
of when trading reacts, with no detectable pre-release leak. A smaller follow-through over the next minute partly
fades and did not hold up as a trade. Public patterns in the survey (skew, week-to-week flips) predict the surprise a
little but are already priced. No trading edge is demonstrated. Closing the rest of the gap needs storage
data for the regions still uncovered (the East has none). 2019-2026 has informed many experiments, so it is
a historical evaluation outside the selection period, not an untouched test.

**Status (2026-11-22):** project wrapped. The model specification has been frozen since 2026-10-13. The live record
is one forecast in `records/` (week ending 2026-10-09: +84 Bcf vs EIA +67); none were recorded after it.

## Results

**Forecast accuracy** (walk-forward, retrained weekly, 719 weeks 2012-12 to 2026-10, Bcf):

| forecast | RMSE | MAE | bias |
|---|---|---|---|
| model (official: ridge with one penalty per feature group + XGBoost on its residuals, Northern storage schedules, recent-error correction; blind to consensus) | 11.9 | 9.4 | +0.2 |
| frozen baseline (the pre-Northern model, kept as benchmark and fallback) | 12.4 | 9.9 | +0.3 |
| 5-year average (same storage week in each of the 5 prior years, matched by calendar date) | 44.9 | 31.3 | −0.5 |
| same week last year | 58.7 | 40.6 | −0.3 |
| same week last year + trend | 64.6 | 42.7 | −0.1 |

The model beats the naive baselines easily. The analyst consensus (Bloomberg survey median) is still more
accurate. When the model disagrees with consensus it is no better than a coin flip at calling the surprise
direction, so its lean mostly measures what it doesn't know. Consensus figures stay local (licensed data).

**What each data source adds** (`python -m natgas.pipeline ablation`; each step adds one source, same
model, same weeks; p = Diebold-Mariano vs the step before):

| step | RMSE | summer | winter | p vs previous |
|---|---|---|---|---|
| weather + storage history + calendar | 14.9 | 13.4 | 16.8 | |
| + Transco storage flows | 14.3 | 12.9 | 16.1 | 0.004 |
| + power burn (EIA-930) | 14.2 | 12.7 | 16.1 | 0.50 |
| + EIA monthly outlook (STEO) | 12.7 | 12.0 | 13.6 | 0.001 |
| + Northern storage schedules | **12.5** | 11.8 | 13.4 | 0.09 |

Every step uses the official model's group penalties and is scored before the recent-error correction (which
takes the last step to 11.9). Since 2019, when every source exists (405 weeks): 14.3 → 13.7 → 13.6 → 12.9 →
12.5. Every source helps; over all weeks Transco and the monthly outlook are statistically clear step by step,
Northern is borderline here (p = 0.09) but significant against the frozen baseline once the correction is
applied (see the Northern section). None gives the model an edge on the surprise direction.

**How the error came down, 18.0 → 11.9 Bcf** (all weeks 2012-12 to 2026-10, same walk-forward each time;
numbers as measured when each step was made):

| step | kind | RMSE |
|---|---|---|
| first model: XGBoost on weather + Natural Gas Monthly supply | | 18.0 |
| weather aligned to EIA's week (gas days Fri-Thu) | data alignment | 16.6 |
| + Transco pipeline storage flows | new data | 16.3 |
| + power burn (EIA-930) | new data | 15.9 |
| EIA monthly outlook (STEO vintages) instead of 3-month-old monthly supply | better data | 15.6 |
| ridge regression + XGBoost on its residuals | model | 13.0 |
| recent-error correction | model | 12.4 |
| + Northern storage schedules, one ridge penalty per feature group | data + tuning | 11.9 |

Data fixes took 18.0 to 15.6; the hybrid model was the largest single step (−2.6). After that, about fifteen
further model and feature variations changed nothing. The last step combined Northern data with group penalties:
Northern was about two-thirds of the 2019-26 gain (12.24 → 11.88 → 11.70).

**Choosing the model.** Same features, same walk-forward, one bake-off. To avoid picking a winner by luck,
the choice was made on 2013-2018 only and then scored on 2019-2026, which the choice never saw:

| model | 2013-18 (choose) | 2019-26 (unseen) | all weeks |
|---|---|---|---|
| **ridge, then XGBoost on its residuals (basis of the official model)** | **13.0** | **13.0** | **13.0** |
| XGBoost alone (the original model) | 17.0 | 14.4 | 15.6 |
| ridge alone | 14.5 | 14.2 | 14.4 |
| average of ridge and XGBoost | 14.4 | 12.9 | 13.6 |
| random forest | 25.3 | 22.1 | 23.5 |

Why the hybrid wins: ridge carries the big, roughly linear weather effect and extrapolates to record cold;
trees can't go past the coldest week they've seen (in the coldest 5% of weeks plain XGBoost under-forecast
withdrawals by about 15 Bcf, RMSE 31.6 vs ridge 19.6). The trees then learn only what ridge missed. The
same model built from scikit-learn parts lands at 13.2 (forecasts correlate 0.9998), and a test pins the
hand-written ridge to scikit-learn's.

**Recent-error correction.** The model's own misses persist (lag-1 autocorrelation 0.21): slow supply and
demand shifts it can't see. Each week it adds half the recent average miss (2-week half-life), using only
reports already released. Chosen on 2013-2018; it improved both periods (12.97 → 12.67 and 12.96 → 12.24,
p = 0.006). The ablation above measures features before this step.

**Northern storage schedules + group penalties (promoted 2026-10-13).** Northern Natural Gas posts each gas
day's scheduled storage injections and withdrawals the next morning (public CSV, 2016-04 on, no missing days).
Its weekly net tracks EIA's Midwest change closely (correlation 0.90). Ridge also got one penalty per feature
group (weather 3, monthly-outlook/storage-history 30, flows 10), chosen on 2013-18 only from a small grid
before Northern was added, from a broad plateau of good settings. Same weeks, + recent-error correction:

| | 2013-18 | 2019-26 | 2019-26 winter | 2019-26 other |
|---|---|---|---|---|
| frozen baseline | 12.68 | 12.24 | 13.12 | 11.60 |
| + Northern | 12.60 | 11.88 | 12.55 | 11.41 |
| + Northern + group penalties (**official**) | **12.15** | **11.70** | **12.11** | **11.41** |

Both periods improve by more than the 0.5 Bcf bar (DM p = 0.01 each). Inside 2013-18, the 170 weeks before Northern existed (to 2016-04) improve only through the penalties, 12.99 → 12.74, and those are the years the penalties were chosen on; the 143 Northern-era weeks go 12.30 → 11.40. Two distinct behaviors when Northern is blank: (1) **before Northern existed** (to 2016-04) the official model runs with Northern blank and its group penalties, exactly as trained and scored; (2) **during the Northern era**, a week whose Northern data is missing or posted after the release gets the frozen baseline forecast instead (`model_source = fallback`), never Northern = 0. Historically (2) never triggers (no missing days). Dropping any one winter, the 2019-26 gain
stays 0.43-0.58; 7 of 8 winters and 7 of 8 years improve (early 2019 is the exception). Caveats: these are
*scheduled* quantities (nominations), not metered inventory; the penalties were chosen on 2013-18, so part of
that period's gain is selection; 2019-26 has been examined many times. Northern alone (0.36) was below the bar
and was recorded as an exception before the combination was tested. If a week's Northern data is missing or
posted after the release, behavior (2) above applies. The
specification is now frozen for live tracking: every pending week's forecast and its exact inputs are
appended to `records/` (tracked in git) by the brief stage, before the number is released.

**Where it still misses** (the 20 worst weeks of the baseline audit): most are weeks where consensus also missed
the same way, just by less (the January 2018 bomb cyclone, Winter Storm Uri's freeze-offs, June 2021's +16). A few
are weeks consensus got right (e.g. April 2020's COVID demand drop): information we don't have. 75% are winter weeks
and 25% holiday weeks. The official model misses by more than 20 Bcf in 9.0% of weeks (baseline 9.5%).

Moving weather onto EIA's real week (gas days Fri-Thu; EIA measures inventories "as of 9:00 a.m.
Central ... Friday") cut RMSE from 18.0 to 16.6 before this ladder was built.

**Price reaction** (847 releases 2010-06 to 2026-09, 1-minute NYMEX front-month bars). The surprise is actual minus
the Bloomberg survey median, so the measured tables stay local in `reports/`. Futures move against the surprise in
the first minute, and big surprises almost always move price the right way. From minute 5 to minute 60 there is no
drift and no reversal. With daily settles (2009 to 2024-03) the surprise explains only a small part of the
report-day move, because the day's other news blurs it. The price impact per Bcf of surprise has fallen since 2010.

**Tick-level reaction** (404 releases 2019-01 to 2026-10, every NYMEX NG trade from 5 minutes before to 5 minutes
after the release; `scripts/tick_followups.py` writes the full tables to `reports/tick_followups.md`):

- **No detectable leakage.** Pre-release windows from 5 minutes to 0.1 s show no reliable move toward the surprise
  once the test is corrected for checking five windows.
- **Measure from the actual start.** The median start of the trading burst was 0.11-0.12 s after the scheduled time
  in 2019-24 but 0.85 s in 2025-26 (cause unknown). A 5-tick price-break definition agrees.
- **Speed.** From that start, most of the 60-second move is in within about a second.
- **Follow-through.** A smaller move in the surprise's direction follows over the next minute, mostly since 2022,
  and it partly fades over the next few minutes.
- **Not a demonstrated trade.** Trading that follow-through (enter at +1 s, exit at +60 s, crossing the spread,
  before fees) looked profitable on paper, but a few trades made most of the profit, results swung by year, and a rule
  chosen on 2019-22 did not hold up clearly on 2023-26. No quote data was tested, so real fills could be worse.

## What didn't work (all measured, all kept)

| idea | result |
|---|---|
| Survey skew (average − median) as a surprise predictor | Leans slightly *against* the surprise (outlier guesses are usually wrong) but does not predict the price move |
| Surprise autocorrelation | Surprises tend to flip week to week, plausibly EIA sampling noise; no price effect |
| Next-day over/under-reaction | Day-after move vs report-day move: −0.07 (p = 0.07); big surprises do not reliably reverse. Weak; about a dozen tests were run, so one p ≈ 0.03 elsewhere is consistent with chance |
| Regional models (one per EIA region, summed) | One-off experiment: RMSE 16.3 → 15.6 at the time, no direction gain; not worth the complexity |
| Futures-price features (momentum, calendar spread) | RMSE 15.6 → 15.6 (XGBoost model): nothing the fundamentals don't already carry |
| Tuning XGBoost (grid re-chosen yearly on past data) | 15.6 → 15.7: the fixed settings were fine |
| Predicting the change vs last week instead of the level | 15.6 → 23.4 |
| Trees on ridge's *out-of-fold* residuals (KFold or TimeSeriesSplit, hand-written or scikit-learn) | 24.6 to thousands: the fold models lack sources that switch on later (Transco 2015, power 2019), so the trees learn era-specific errors the full ridge doesn't make. scikit-learn's `cross_val_predict` also refuses `TimeSeriesSplit` |
| scikit-learn's HistGradientBoosting as the residual learner | 13.5 vs 13.0 (p = 0.02) |
| Splines (curved weather response), recency-weighted training, regional power burn, gas-weighted degree days (NOAA CPC utility-gas weights), winter-specific coefficients for every weather/power/flow input | None improved both 2013-18 and 2019-26 by a meaningful margin (best: −0.04 Bcf); dropped under a pre-set 0.5 Bcf bar |
| Winter weather features: cold-day count, HDD², cold-spell length; producing-basin freeze (5 stations) | 2013-18 / 2019-26 at best 12.46 / 12.18 vs 12.68 / 12.24; the freeze measure was nonzero in 99% of winter weeks and its gain came mostly from the 2018 bomb cyclone |
| Correction only for the week after a cold snap (shrunk, walk-forward) | 12.24 → 12.23 (p = 0.84) |
| STEO values split across the two months a storage week touches | month-crossing weeks 10.82 → 10.49 (p = 0.57), overall unchanged, 2013-18 winter worse (p = 0.02) |
| EIA Natural Gas Weekly Update supply/demand balance (S&P Global data, 2016-2026) | the published balance misses EIA's number by sd ~17 Bcf in summer and ~30 in winter; as a feature 12.24 → 12.12-12.29, not significant; discontinued 2026-01 and junk from 2025-10 |
| Small ridge correction trained only on 2019+ (Transco, regional power, the forecast) | every setting worse on 2021-22; 2023-26 11.06 → 11.10 |
| SoCalGas daily inventory (Pacific) and Clay Basin inventory (Mountain) | track their EIA regions well (corr 0.86 / 0.93) but those regions are small: 12.24 → 12.12 / 12.09 alone, and 11.88 → 11.82 on top of Northern (p = 0.60). Kept as challengers |
| Northern's deliveries to local utilities (fixed panel of 1,695 meters) | Nearly flat across seasons (winter gas is mostly no-notice, not nominated); 11.70 → 11.68 (p = 0.90) |
| Separate Midwest model + rest-of-country model, summed | 11.70 → 11.97 (winter worse, p = 0.02); Midwest piece error ~4 Bcf, the rest ~11: most remaining error is outside the Midwest |
| EGTS net storage (East), 2024-07 on | Tracks EIA East at 0.975 but 10.72 → 10.80 on 116 weeks (p = 0.52); kept collecting |
| More pipelines (Enbridge, Kinder Morgan, TC Energy, Boardwalk) | No public download endpoint like Transco's, ~3 years online; not pursued |
| WRDS (Datastream economics and commodities) | Prices only; no storage, flow, or poll series |

## How it works

```
   EIA API · EIA .xls/.xlsx · NOAA GHCN + CPC · EIA-930 · Transco + Northern postings · Bloomberg export (local)
                                      │
                                      ▼
            ┌───────────────┐
            │  1  ingest    │ ──►  data/processed/*.parquet   tidy tables; every row
            └───────┬───────┘                                 stamped available_at
                    ▼
            ┌───────────────┐
            │  2  features  │ ──►  features_weekly.parquet    one row per report week
            └───────┬───────┘
                    ▼
            ┌───────────────┐
            │  3  model     │ ──►  forecasts.parquet          walk-forward only
            └───────┬───────┘
                    ▼
            ┌───────────────┐
            │  4  backtest  │ ──►  reports/                   accuracy, price reaction, charts
            └───────┬───────┘
                    ▼
            ┌───────────────┐
            │  5  output    │ ──►  reports/brief_<week>.md    the weekly read
            └───────────────┘
```

- **One direction, files between stages.** Each stage reads only files earlier stages wrote, so any
  stage re-runs alone and "what did the model see?" is answered by opening a parquet file.
- **Raw first, parse second.** Every download is saved byte-for-byte under `data/raw/` with a UTC
  timestamp and logged in `manifest.jsonl` (API keys redacted). Re-downloads never overwrite, so old
  vintages are the record of what was known when. A multi-page pull is saved only once every page
  has arrived.
- **Main model: ridge regression (one penalty per feature group), then shallow XGBoost trees on its residuals**
  (`model.walk_forward_forecast`), retrained every week, plus the frozen pre-Northern baseline scored alongside.
  See "Choosing the model" and the Northern section.
- **One `Settings` object** from `config/config.toml`, passed to every stage; tests swap in temp folders.
- **Time-zone-aware Eastern time everywhere.** The release is 10:30 ET; mixing naive and aware
  timestamps is a classic source of silent off-by-hours bugs.

**The weekly brief.** `python -m natgas.pipeline all` ends with `reports/brief_<week_ending>.md` for the
next unreported week: forecast, consensus (once the survey is out), the track record, drivers in
plain English, and a data-status table. The model **refuses to forecast** a week with incomplete weather
(it once returned −308 Bcf from missing inputs); CPC degree days fill days NOAA's GHCN hasn't posted yet.

## The point-in-time rule

> A feature for a report week may use only data that was available **before that week's release**.

1. **Stamp at ingest.** Every processed row carries `available_at` (see the driver table below).
2. **Join as-of.** Features attach to report weeks only through `pit.asof_before`: the latest row with
   `available_at` *strictly before* `release_at`.
3. **Assert.** `pit.assert_no_lookahead` re-checks the finished feature table; `pit.assert_no_target_leak`
   rejects any feature that is the target or built from consensus or the survey.
4. **Walk-forward, a separate safeguard.** Each week's model trains only on reports released before it,
   retrained every week, expanding window, fixed hyperparameters, no random folds. A test rewrites every
   report after a cutoff with absurd values and asserts no earlier forecast changes; a deliberately leaky
   split makes it fail.

Traps handled: revised storage (target is the number *as printed*; lagged levels use EIA's first prints),
monthly data joined by publication date not by the month it describes, two weeks released on one day
(2023-11-16), pipeline days re-posted months later (those weeks get no flow value), holiday releases
(times come from Bloomberg's calendar), and consensus kept out of the feature table.

Why using the report week's observed weather is fine: EIA's week ends Friday 9 a.m. CT, analysts submit
Monday to Wednesday, and the report comes out Thursday. Everyone is estimating a week that's already over.

## Drivers at a glance

From the registry in `src/natgas/drivers.py` (`python -m natgas.pipeline drivers`). A test fails if any
model feature isn't claimed by exactly one driver, and the ablation ladder is built from it.

| driver | source | access | frequency | history | point-in-time rule | status | measured |
|---|---|---|---|---|---|---|---|
| Weather (degree days) | NOAA GHCN-Daily, 50 metro airports, population-weighted, gas days Fri-Thu; weekly totals, extreme day, last week's weather | free API | daily | 2009 on | day + 3 days | model | base step: RMSE 14.9 with storage history and calendar; gas-day week alone cut 18.0 → 16.6 (XGBoost era) |
| Storage history | Bloomberg as-printed actual (+ EIA weekly for weeks the export lacks); EIA first-reported levels | licensed (local) + free | weekly | 2003 on (levels 2010 on) | previous release time | model |  |
| Calendar | week of year (sin/cos), holiday-week flag | derived | weekly | all | known in advance | model |  |
| Pipeline storage flows | Williams Transco public OAC CSV, POST cycle, 6 storage connections (South Central) | free API | daily | 2015 on | row's own posting time; weeks with late re-posts blank | model | 14.3 (from 14.9), DM p = 0.004 |
| Power burn | EIA-930 daily gas-fired generation (EIA API), × 7.5 MMBtu/MWh | free API | daily | 2019 on | day + 2 days (latest vintage; grid operators revise) | model | 14.2 (from 14.3), DM p = 0.50; since 2019 13.7 → 13.6 (p = 0.62) |
| EIA monthly outlook | EIA STEO archive workbooks: production, net imports, LNG, sector demand, storage balance | free file | monthly (each release) | 2010 on (202 releases) | EIA completion date + 7 days | model | 12.7 (from 14.2), DM p = 0.001 |
| Northern storage schedules | Northern Natural Gas public OAC CSV, Final A.M. cycle, system-area storage (loc 467) net scheduled injection; Iowa/Kansas fields (Midwest, corr 0.90 with EIA Midwest change) | free API | daily | 2016-04 on | report's own posting time (next morning); weeks with a missing or late day blank, forecast falls back to the frozen baseline | model | official model with group penalties: 2019-26 11.70 vs baseline 12.24 (DM p = 0.01); Northern alone 11.88 |
| Live weather fill | NOAA CPC population-weighted degree days | free file | daily | current year | used only for days after GHCN's last day | live-only | lets the brief forecast when GHCN runs 4+ days late |
| Consensus and actual | Bloomberg ECO survey median, high/low/avg/n, as-printed actual | licensed (local) | weekly | 2003 on | survey before release; actual at release | benchmark | consensus is more accurate than the model |
| Futures settles (daily) | EIA NYMEX front/second month | free API | daily | 2009 to 2024-04-05 | next day | backtest | report-day move follows the surprise, but other news blurs it |
| Futures 1-minute bars | Databento NYMEX NG continuous front/second month, 14:00-18:00 UTC | licensed (local) | 1 minute | 2010-06 on | bar close | backtest | most of the move comes in the first minute; no drift after 5 minutes |
| Futures ticks (trades) | Databento NYMEX NG front/second month, every trade from release −5 to +5 min | licensed (local) | tick | 2019 on | pre-release VWAP baseline | backtest | most of the first minute's move lands within about a second; no detectable pre-release leak |
| Natural Gas Monthly supply | EIA API dry production, LNG exports | free API | monthly | 2009 on | month + 3 months | dropped | superseded by STEO (fresher, point-in-time); no loss |
| Futures-price features | Databento daily NG: front level, 2nd-front spread, 5/20-day returns | licensed (local) | daily | 2010-06 on | close before release | dropped | no gain (RMSE 15.6 → 15.6 with the XGBoost model; 2019+ 14.6 → 14.5) |

Endpoints: EIA API v2 routes `natural-gas/stor/wkly`, `electricity/rto/daily-fuel-type-data`,
`natural-gas/pri/fut`; EIA files `ir.eia.gov/ngs/ngshistory.xls`, `ir.eia.gov/ngs/revisions.xls`,
`www.eia.gov/outlooks/steo/archives/<mon><yy>_base.xls(x)`; NOAA NCEI Access Data Service (GHCN-Daily) and
CPC `ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/`; Transco
`1line.williams.com/portal-service/api/portal-service/v1/public/oac/report/download/csv`; Northern
`www.northernnaturalgas.com/wp-json/api/capacity/oac/report?gasDay=YYYY-MM-DD&cycle=16&download=true&post=true`.

## Limitations and next steps

- **Storage coverage is thin.** Transco (6 South Central connections) and Northern (Iowa/Kansas fields,
  Midwest) only. The East (27% of the weekly national swing since 2019) has no free source yet; most Midwest
  and South Central operators are uncovered. Both are scheduled quantities, not metered inventory, and whether
  old postings were ever overwritten is unverified (Northern's posting times are always the next morning).
  East leads checked 2026-10-13: EGTS posts a signed "net storage activity" row with a public archive from
  2023-07 (collected daily from 2026-10-13 to 2026-11-22). Its weekly net tracks EIA's East change almost perfectly (correlation 0.975,
  166 weeks), yet adding it changed nothing on the 116 weeks it could be tested (2024-07 on: 10.72 → 10.80,
  p = 0.52; two winters only). National Fuel and Equitrans keep only a few months online; Columbia has no verified
  download route. If continued: re-test EGTS as its history grows, then licensed flows (Bloomberg BNEF, S&P Capital IQ
  Pro, LSEG Workspace), each measured with the same ablation.
- **One live week.** 11.70 is a historical evaluation after many experiments on 2019-2026. The only prospective
  forecast in `records/` is the week ending 2026-10-09, which says little on its own.
- **Daily LNG feedgas** has no clean free source (Transco's "LNG" points are interconnects, not terminals).
- **Some history is the latest vintage:** EIA-930 (grid operators revise), pre-2015 storage levels, and
  final-QC weather. Pulls saved during the project cover only about two months of true vintages.
- **Degree-day levels** run warm vs NOAA CPC (HDD about −25%, CDD about +40%; weekly correlation 0.997 / 0.994):
  fine for a tree model, not for comparing levels.
- **Licensed inputs stay local:** the Bloomberg export, Databento data, the internal write-up, and charts that plot
  consensus are gitignored. This file and the README give no consensus figures, but earlier commits do (this file,
  the README and an internal write-up), so the history needs scrubbing before the repo is shared.

## Daily collection job (stopped 2026-11-22)

Some pipelines keep postings online only for a while (EGTS: a rolling ~39 months, all cycles for ~3 months;
National Fuel and Equitrans: a few months). A launchd job saved them daily from 2026-10-13 to 2026-11-22. It is no
longer installed, and the saved postings remain in `data/raw/`. It never retrained or changed a forecast. To restart
it, run `scripts/collector/install.sh`. The details below describe the job when it is installed.

- **What:** `python -m natgas.collect`: Northern (Final A.M.) and EGTS (Intraday 3), one posting per gas day,
  looking back 14 days each run so postings missed while the Mac slept are caught up. National Fuel and
  Equitrans were never added.
- **When:** 11:05 and 23:05 local time (`scripts/collector/com.natgas.collect.plist.template`); a run missed
  during sleep fires once on wake.
- **Where:** postings in `data/raw/pipelines/<dataset>/` (byte-for-byte, never overwritten; URL, parameters and
  UTC retrieval time in `data/raw/manifest.jsonl`). Run summaries in `data/raw/collector/runs.jsonl`; errors and
  gaps (a gas day still missing 3 days later) in `data/raw/collector/problems.log`; launchd output in
  `data/raw/collector/launchd.*.log`.
- **Checks:** each response must be a CSV for the requested gas day and cycle with exactly one storage row;
  HTML/login pages, wrong days, empty or duplicate rows are logged as errors, not saved as data. Bounded retries
  with exponential backoff; a lock prevents overlapping runs.
- **Controls:** `scripts/collector/install.sh` (install or reinstall), `scripts/collector/uninstall.sh` (stop
  and remove; data is kept), `launchctl print gui/$(id -u)/com.natgas.collect` (status),
  `launchctl kickstart gui/$(id -u)/com.natgas.collect` (run now).

## Running it

```bash
git clone https://github.com/ethanli26/natgas-storage.git && cd natgas-storage
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .     # macOS: xgboost also needs `brew install libomp`
cp config/config.example.toml config/config.toml       # paste a free EIA key: https://www.eia.gov/opendata/register.php
# place the Bloomberg ECO export at data/raw/manual/eia_consensus.xlsx (see below)

python -m natgas.pipeline all             # ingest -> features -> model -> backtest -> brief
python -m natgas.pipeline ablation        # on demand (~15 min): what each data source adds
python -m natgas.pipeline drivers         # the driver registry as a table
python scripts/tick_followups.py          # tick follow-ups (needs local Databento trades)
pytest                                    # 94 tests, offline
```

Single stages: `ingest [--source eia|noaa|cpc|manual|pipelines|northern|steo] [--refresh]`, `features`, `model`
(~2-3 min), `backtest`, `brief`.

**Inputs you supply.** The consensus and the as-printed target come from a Bloomberg ECO calendar export
for the EIA storage report (`Date, Time, Period, Srv Med, Srv Avg, Srv High, Srv Low, Srv Num, Actual, Prior,
Revised`), placed at `data/raw/manual/eia_consensus.xlsx`. The loader keys on `Date` + `Time` (never `Period`,
whose year is misparsed) and keeps 1,228 weeks from 2003-03-06. Optional: 1-minute NYMEX NG bars for the
intraday test, path in `[databento] ng_1m_path`.

## Repo layout

```
config/            config.example.toml (committed) · config.toml (yours, gitignored)
                   stations.csv · storage_points.csv · release_calendar.csv
data/raw/          untouched downloads + manifest.jsonl (manual/ holds the Bloomberg export, gitignored)
data/processed/    tidy parquet tables, one per dataset/stage
reports/           backtest reports, ablation, charts, weekly briefs (local)
scripts/           collector/ (launchd job) · databento_event_ticks.py (tick pull) · tick_followups.py
src/natgas/        ingest/ (eia, noaa, cpc, pipelines, northern, egts, steo, manual) · features · model · backtest · figures · collect
                   ablation · drivers · output · pit · release_calendar · config · pipeline · ticks
tests/             point-in-time, walk-forward canary, model (hybrid extrapolation, scikit-learn cross-check),
                   parsing, calendar, degree days, pipelines, brief, registry
```

## License

MIT. See [LICENSE](../LICENSE).
