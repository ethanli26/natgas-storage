"""natgas: forecast the weekly EIA storage change and measure how Henry Hub reacts to the surprise.

Pipeline stages (each is its own module; data only flows forward):

    ingest  ->  features  ->  model  ->  backtest  ->  output
    (raw/ + processed/)   (features_weekly)  (forecasts)  (reports/)  (weekly brief)

Run any stage with ``python -m natgas.pipeline <stage>``.
"""
