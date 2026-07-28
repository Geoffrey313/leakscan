# Data

All inputs needed to reproduce the paper are included. The price data, event
panel, and macroeconomic calendar were provided by Dimtech and are released
publicly here with Dimtech's permission.

| File | Description |
|---|---|
| `concatenated_price_data.csv.gz` | Micro E-mini NASDAQ-100 (MNQ) one-minute bars, 2020 to 2025, as concatenated by the project pipeline (Datetime, Open, Close, High, Low, Average). Timestamps in Asia/Shanghai; the scripts convert to America/New_York. |
| `subcategory_zscore_panel.csv.gz` | Fifteen-minute event-study panel; the audit uses it as the source of release timestamps. |
| `macro_event_from_2000.csv` | Macroeconomic calendar with timestamp, event name, actual value, and consensus forecast. |

The files are gzip-compressed where large; `pandas.read_csv` decompresses them
transparently, so they can be passed directly to the scripts' `--price-data`,
`--panel`, and `--macro` arguments.

The event-name taxonomy that maps raw calendar names to the paper's canonical
subcategories is at `assets/reference/event_name_mapping.yaml`.
