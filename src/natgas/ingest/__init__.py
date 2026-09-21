"""Stage 1: ingest.

Each source module follows the same three steps:
  1. fetch:  download, and save the untouched response under data/raw/ first
  2. parse:  read the saved raw file(s) back into a DataFrame
  3. tidy:   rename, convert units, and stamp every row with ``available_at``,
             then write one parquet file per dataset to data/processed/

Parsing always reads from the saved raw file, never from the live response.
So "what we downloaded" and "what we analyzed" are the same bytes, and any
stage can be rebuilt offline from data/raw/.
"""
