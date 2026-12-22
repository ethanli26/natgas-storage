# Natural Gas Storage Nowcast

Every Thursday at 10:30 a.m. ET, the U.S. Energy Information Administration (EIA) reports how much natural gas
went into or out of storage the week before. Gas prices move on that number.

This project predicts it before it comes out, using public data: weather, power plant gas use, EIA's monthly outlook,
and pipeline storage postings. I built it to learn how the weekly gas balance works and to see how close free data
can get to the professional forecast.

*Status: finished in November 2026. The model is frozen and no longer runs each week.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/progress-dark.png">
  <img alt="Bar chart: the typical weekly forecast miss at each step of the project" src="docs/img/progress-light.png" width="720">
</picture>

*Each bar is the miss over all weeks, as measured when that step was made. Earlier versions aren't kept in the code.*

## Results

Typical miss on the weekly number, 2019 to 2026 (lower is better):

| Forecast | Typical miss |
|---|---|
| This model | 11.7 Bcf |
| Earlier version (before Northern storage data and a ridge penalty change) | 12.2 Bcf |
| "5-year average" (same week, prior 5 years) | 44 Bcf |
| "Same as this week last year" | 58 Bcf |

The analyst consensus is still more accurate than this model.

Model settings were picked on 2013 to 2018. I didn't use 2019 to 2026 to pick them, but I did test many ideas on
it, so 11.7 is a historical score, not a clean test. Over all weeks since December 2012 the miss is 11.9 Bcf.

*Bcf = billion cubic feet. A typical week moves storage by about 80 Bcf; since 2019 the range is −360 to +129.*

## What I found

1. **Data fixes and a hybrid model did most of the work.** Fixing how the data lined up helped first, then a hybrid
   model (ridge regression + XGBoost) gave the biggest single drop. After that, about 15 model tweaks changed nothing.
   The last drop came from new pipeline storage data plus a ridge penalty change.
2. **Analysts are still more accurate.** More model tweaks didn't close the gap, so my best guess is that they see
   daily flow and production data that isn't public.
3. **No trading edge.** When the model and the analysts disagree, the model is no better than a coin flip at calling
   the surprise.
4. **The market is fast.** Most of the first minute's price move lands within about a second of when trading
   reacts, and I found no sign of the number leaking beforehand. The rest of the move looked tradable at
   first, but most of the paper profit came from a few releases and it did not hold up out of sample.

**Live forecast:** for the week ending October 9, the model said +84 Bcf and EIA printed +67, a 17 Bcf miss (worse
than usual). It was saved in [`records/`](records/) about a day and a half before the release. I wrapped up the
project after this, so the live record is one week.

## How it works

```
 Collect public data  →  Line it up by what was    →  Train on past weeks  →  Score vs. baselines,
 (weather, EIA,          known before each            only, retrain           save each live
  pipeline postings)     Thursday release             every week              forecast in advance
```

## How it's tested

- Every input is time-stamped, and code checks on every build that the model only uses data published before each
  report.
- Every score comes from weeks the model had not trained on; it is retrained each week on past weeks only.
- The live forecast was saved before the EIA number came out.
- Ideas that didn't work are written up in [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

## Limits

- Free storage data covers only a few pipelines; most regions aren't covered.
- Settings were picked on 2013 to 2018, which is inside the all-weeks score, and I tested many ideas on 2019 to 2026.
  The only clean test is one live week.
- Some historical inputs are today's revised versions, not what was known at the time.

## Data

- EIA: weekly storage, power burn, monthly outlook.
- NOAA: weather.
- Public pipeline postings: Transco and Northern Natural Gas.
- Bloomberg export of the EIA storage report: the number as printed (the target, and the inputs for last week's and
  last year's change) and the analyst survey (used only for scoring).
- Databento futures trades: price reaction study only.

The licensed data is not included in this repo.

## Learn more

- **Full technical write-up:** [`docs/TECHNICAL.md`](docs/TECHNICAL.md) (methods, every test, what didn't work)
- **Run it:** you need your own Bloomberg export of the EIA storage report at
  `data/raw/manual/eia_consensus.xlsx` (format under "Inputs you supply" in the technical write-up). Without it there
  is no target and the model can't train.
  ```bash
  pip install -r requirements.txt && pip install -e .
  python -m natgas.pipeline all      # collect data, build the model, write this week's brief
  ```

MIT license.
