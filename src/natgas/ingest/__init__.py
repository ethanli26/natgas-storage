"""Stage 1: ingest. Each source saves the raw download to data/raw/ first, parses the saved file,
then writes a tidy parquet to data/processed/ with ``available_at`` on every row."""
