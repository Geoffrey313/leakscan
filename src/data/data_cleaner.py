"""
Data acquisition and cleaning for the reproduction pipeline.

Loads the event-name mapping (YAML) that maps raw calendar names to the paper's
canonical subcategories, cleans the macroeconomic news feed into typed actual
and forecast columns, and concatenates the raw one-minute price files into the
single price frame the analysis consumes.

Inputs: the event-name mapping YAML, the raw macro calendar, and the raw price
files under data/.
Outputs: cleaned news DataFrames and the concatenated price DataFrame that feed
every downstream stage (the surprise test, the subperiod battery, the figures).
"""

import re, sys, yaml
import pandas as pd

from typing import Optional
from pathlib import Path

from src.common.helpers import save_dataframe


### load the yaml file and extract the mapping
def load_mapping(yaml_path: str):
    """
    read yaml file and return 4 objectives:
      - name_map:       raw event name -> canonical event name
      - primary_map:    raw event name -> primary key (Category)
      - secondary_map:  raw event name -> secondary key (Subcategory)
      - delete_list:    list of keywords to delete
    """
    with open(yaml_path, "r", encoding = 'utf-8') as f:
        cfg = yaml.safe_load(f)
    
    delete_list = cfg.get("delete", [])
    name_map = {}
    primary_map = {}
    secondary_map = {}

    for cat, sub in cfg.items():
        if cat == "delete":
            continue
        for subcat, info in sub.items():
            for raw, canon in (info.get("events") or {}).items():
                key = raw.strip()
                name_map[key] = canon.strip()
                primary_map[key] = cat
                secondary_map[key] = subcat 
    
    return name_map, primary_map, secondary_map, delete_list


### load the raw data and clean it
def clean_news_data(
    csv_path: str,
    yaml_path: str,
    out_csv: Optional[str] = None
    ):
    """
    clean the events in the raw data, and output the cleaned version
    """
    name_map, primary_map, secondary_map, delete_list = load_mapping(yaml_path)
    delete_terms = [re.escape(str(tok).strip()) for tok in delete_list if str(tok).strip()]
    delete_pat = '|'.join(delete_terms)
    
    df = pd.read_csv(csv_path, encoding = "utf-8-sig")

    df = df.rename(columns = {
        "Time": "time_raw",
        "Cur.": "currency",
        "Imp.": "importance",
        "Event": "event_name",
        "Actual": "actual",
        "Forecast": "forecast",
        "Previous": "previous"
    })

    df["event_name"] = df["event_name"].replace('', pd.NA)

    if delete_pat:
        df = df[~ df['event_name'].str.contains(delete_pat, case = False, na = False)].copy()

    mask_data_line = df['time_raw'].str.contains(',', na = False)
    df.loc[mask_data_line, 'date_only'] = pd.to_datetime(
        df.loc[mask_data_line, 'time_raw'],
        errors = 'coerce'
    )

    df['date_only'] = df['date_only'].ffill()

    df = df[df['event_name'].notna()].copy()

    df['time_only'] = df['time_raw'].where(
        df['time_raw'].str.match(r'^\d{1,2}:\d{2}$', na = False), '00:00'
    )

    df['time_std'] = pd.to_datetime(
        df['time_only'], format = '%H:%M', errors = 'coerce'
    ).dt.strftime('%H:%M:%S')

    df['dt'] = pd.to_datetime(
        df['date_only'].dt.strftime('%Y-%m-%d') + ' ' + df['time_std'], errors = 'coerce'
    )
    df['datetime'] = df['dt'].dt.strftime("%Y-%m-%d %H:%M:%S")

    df['event_name'] = df['event_name'].astype(str).str.normalize('NFC').str.strip().str.replace(r'[^\x00-\x7F]+', '', regex = True)

    df['event'] = df['event_name'].map(name_map)
    df['category'] = df['event_name'].map(primary_map)
    df['subcategory'] = df['event_name'].map(secondary_map)

    missing = df.loc[df['event'].isna(), 'event_name'].unique()
    if len(missing):
        sys.stderr.write("WARNING: The following events are not mapped in the yaml file: \n")
        for m in missing:
            sys.stderr.write(f"  - {m}\n")
    
    out_cols = [
        'event_name', 'datetime', 'event', 'subcategory', 'category',
    ]
    
    ### sort the data by datetime, subcategory, category
    df_sorted = df.sort_values(
        by = ['dt', 'subcategory', 'category'],
        ascending = [True, True, True],
        ignore_index = True
    )

    if out_csv is not None:
        df_sorted[out_cols].to_csv(out_csv, columns = out_cols, index = False, encoding = 'utf-8-sig')
        print(f"Data cleaning completed and saved to '{out_csv}'")

    return df_sorted[out_cols]


def concatenate_price_files(
    price_folder_path: str,
    price_retrieve_time_zone: str = "Asia/Shanghai",
    news_retrieve_time_zone: str = "America/New_York",
    output: Optional[str] = None,
    ) -> pd.DataFrame:
    """
    Concatenate all price files in the same folder,
    and convert the price file's time zone to the news file's.
    """
    price_folder = Path(price_folder_path)
    all_files = sorted(price_folder.glob("*.csv"))

    if not all_files:
        raise ValueError(f"No price csv files found under {price_folder_path!r}")

    price_parts = []
    for fp in all_files:
        df = pd.read_csv(fp)
        required_cols = {"Date", "Open", "Close", "High", "Low"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {fp}")
        # Older price files (2020-2022) lack the VWAP-style ``Average`` column.
        # It is not used for the panel (price feature is Close); fall back to
        # Close so the older schema can still be ingested.
        if "Average" not in df.columns:
            df["Average"] = df["Close"]

        df = df[["Date", "Open", "Close", "High", "Low", "Average"]].copy()
        df["Date"] = pd.to_datetime(
            df["Date"],
            format="%Y%m%d  %H:%M:%S",
            errors="coerce",
        )
        df = df.dropna(subset=["Date"])
        df["Date"] = df["Date"].dt.tz_localize(
            price_retrieve_time_zone,
            ambiguous="infer",
        )
        df["Datetime"] = (
            df["Date"]
            .dt.tz_convert(news_retrieve_time_zone)
            .dt.tz_localize(None)
        )
        price_parts.append(df[["Datetime", "Open", "Close", "High", "Low", "Average"]])

    all_prices = (
        pd.concat(price_parts, ignore_index=True)
        .sort_values("Datetime")
        .drop_duplicates(subset=["Datetime"], keep="last")
        .reset_index(drop=True)
    )

    if output:
        save_dataframe(all_prices, output, index=False)

    return all_prices



__all__ = [
    "clean_news_data",
    "concatenate_price_files",
]
