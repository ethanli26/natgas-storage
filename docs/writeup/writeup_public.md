# Nowcasting the EIA Weekly Storage Report from Public Fundamentals

*Ethan Li · November 2026 · Northwestern University*

**Summary.** A walk-forward model that estimates each Thursday's EIA storage change from public supply/demand data
misses by 11.9 Bcf in a typical week (2012–2026), down from 18.0 for my first version. It still trails the
analyst consensus, so the finding is how far public fundamentals get, and where they stop.

## Result

Typical weekly miss (RMSE, Bcf) over 719 releases, December 2012 to October 2026. Every forecast is out-of-sample:
the model is retrained each week on reports released before that week only.

| | All weeks | Injection (Apr–Oct) | Withdrawal (Nov–Mar) | 2019–2026 |
|---|---|---|---|---|
| **Model** | **11.9** | 10.9 | 13.1 | 11.7 |
| Same week last year | 58.7 | 29.6 | 84.5 | 58.1 |

![How the forecast got better, step by step](progress.png)

- **Close, not ahead.** The analyst consensus is still more accurate than the model.
- **Winter is harder.** Withdrawal-season misses run about 20% larger than injection-season misses.
- **No directional edge.** When the model disagrees with the street, it is no better than a coin flip at calling the direction of the surprise.
- **The market is fast.** In futures tick data, most of the first minute's move lands within about a second of when trading reacts, with no sign of the number leaking beforehand.

**Live test.** For the week ending October 9 the model forecast +84 Bcf, committed to the record about a day and a half
before release. EIA printed +67, a 17 Bcf miss, larger than typical. This is the only live forecast, and one week says little either way.

## What moved the number

Data fixes came first: lining weather up with EIA's exact storage week (gas days Friday to Thursday), adding
Transco pipeline storage flows and power burn, and using EIA's monthly outlook as published. Together they took the
miss from 18.0 to 15.6 Bcf. A hybrid model was the largest single step, to 13.0. A correction for persistent recent
misses took it to 12.4. After that, about fifteen further model and weather variations changed nothing. The last
step, to 11.9, combined Northern Natural Gas storage schedules (about two-thirds of the 2019–2026 gain) with separate ridge penalties by feature group.

## How it works

The weekly change is a balance: supply (production, net imports) minus demand (residential and commercial
heating, power burn, industrial, LNG and Mexico exports). The model estimates that balance from:

- **Weather.** Heating and cooling degree days, population-weighted across 50 U.S. metros, by EIA region, plus the week's most extreme day and last week's weather.
- **Power burn.** Daily gas-fired generation from EIA-930, converted to Bcf.
- **Supply and other demand.** EIA's Short-Term Energy Outlook, using each month's vintage as published: dry production, net imports, LNG exports, sector demand, and EIA's own storage balance.
- **Physical storage signals.** Daily scheduled storage flows posted by Transco (South Central) and Northern Natural Gas (Midwest; tracks EIA's Midwest change at 0.90 correlation).
- **Storage state.** Last week's print, the same week last year, and inventory against the five-year average.

**Model.** Ridge regression carries the roughly linear weather response and extrapolates to record cold, which tree
models cannot. Shallow XGBoost trees then fit what ridge missed.

**Point-in-time discipline.** Every input carries the timestamp at which it became public. Features join to a
report only if published strictly before its 10:30 ET release, and code checks this on every build. Lagged storage
uses EIA's first prints, not later revisions.

## Limitations

- **Monthly gaps.** Production, LNG and imports enter only monthly, via EIA's outlook. With no free daily production or feedgas series, freeze-offs and terminal outages are invisible.
- **Test window.** Every forecast since 2012 is walk-forward, but settings were chosen on 2013–2018 and 2019–2026 informed many experiments, so 11.7 Bcf is a historical evaluation, not an untouched test. The only clean test so far is the one live week.
- **Realized weather.** This is a nowcast of a week that is already over, so it uses observed weather. Live, the last few days come from NOAA CPC estimates. It does not forecast future weeks.
- **Thin physical coverage.** Free storage postings cover only parts of the Midwest and South Central. An East feed (EGTS, 2023 onward) tracks EIA's East region at 0.975 correlation but has not yet improved accuracy over its short history.

**If continued:** build a longer live record, extend the forecast to future weeks using forecast weather, add daily
production and LNG feedgas data, and re-test the East feed as its history grows.
