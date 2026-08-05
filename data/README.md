# Data

All inputs needed to reproduce the paper are included. The Micro E-mini
NASDAQ-100 price and volume data, the event panel, and the macroeconomic
calendar were provided by the data provider and are released publicly here with the provider's
permission. The 2013 benchmark uses a third-party equity ETF feed, noted below.

## Core surprise test

| File | Description |
|---|---|
| `concatenated_price_data.csv.gz` | Micro E-mini NASDAQ-100 (MNQ) one-minute bars, 2020 to 2025, as concatenated by the project pipeline (Datetime, Open, Close, High, Low, Average). Timestamps in Asia/Shanghai; the scripts convert to America/New_York. |
| `subcategory_zscore_panel.csv.gz` | Fifteen-minute event-study panel; the audit uses it as the source of release timestamps. |
| `macro_event_from_2000.csv` | Macroeconomic calendar with timestamp, event name, actual value, and consensus forecast, extending to June 2026. The core panel-based test is bounded by the panel (2020 to 2025); the extension stages build events from this calendar directly, so it supplies the full 2020 to 2026 extension sample and the post-June-2025 hold-out year. |

## Order-flow and liquidity channels

| File | Description |
|---|---|
| `mnq_orderflow_2020_2026.parquet` | MNQ one-minute bars with volume, 2020 to 2026 (Datetime, Close, Volume, logret, signed_vol), where signed_vol is the bulk-volume-classification signed volume. Same instrument and prices as the core series, reconciled bar-for-bar; the volume column is what the core series lacked. Provided by the data provider, released with permission. Brotli-compressed (Parquet); feeds the order-flow and liquidity stages. |

## 2013 Michigan benchmark

| File | Description |
|---|---|
| `kibot_ive/IVE_1min_2011_2014.parquet` | One-minute bars for IVE (an S&P 500 value ETF), 2011 to 2014, from the Kibot free guest feed. A liquid-enough equity proxy for the 09:55-versus-10:00 early-access window; used only for the 2013 positive-control benchmark. |
| `michigan/metatrader_michigan_history.csv` | University of Michigan consumer-sentiment release history (release timestamp, actual, previous), used to date releases and form the random-walk surprise. |
| `michigan/fred_umcsent.csv`, `michigan/michigan_ics_tbmics.csv`, `michigan/alfred_umcsent_latest_vintage_only.csv` | Public University of Michigan sentiment index series (FRED and ALFRED), for cross-checking the release values. |

The gzip-compressed files decompress transparently under `pandas.read_csv`;
Parquet files load with `pandas.read_parquet` (needs `pyarrow`). The event-name
taxonomy that maps raw calendar names to the paper's canonical subcategories is
at `assets/reference/event_name_mapping.yaml`.

## Sources and redistribution

Every file here is a transformed input needed to rerun the analysis, not raw
vendor data. The Micro E-mini NASDAQ-100 series, the event panel, and the macro
calendar are released with the data provider's permission. The 2013 benchmark
uses the IVE one-minute bars from the Kibot free guest feed and public University
of Michigan sentiment series from FRED and ALFRED. These third-party series are
redistributed on the understanding that their terms permit it; if any term
disallows redistribution, the file will be withdrawn and made available on
request instead, with its schema documented above so a third party can
reconstruct the input.
