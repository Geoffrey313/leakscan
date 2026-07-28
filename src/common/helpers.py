"""
Shared filesystem and dataframe helpers used across the reproduction pipeline.

Provides the small utilities that several modules would otherwise duplicate:
resolving optional paths relative to the repository root, preparing output
directories, saving dataframes, and normalising the z-score column and
event-window frames to the names the analysis code expects. Pure helpers with
no side effects beyond the filesystem writes they are asked to perform.

Inputs: paths and pandas DataFrames passed by callers.
Outputs: resolved Path objects and normalised DataFrames; writes CSVs on disk.
Serves every stage indirectly; imported by the data and trend modules.
"""

import pandas as pd
from pathlib import Path


def resolve_optional_path(
    path_value: str | Path | None,
    project_root: Path,
) -> Path | None:
    if path_value is None:
        return None

    path = Path(path_value)
    if not path.is_absolute():
        path = project_root / path
    return path


def prepare_output_path(
    output_path: str | Path | None,
    save_output: bool = True,
) -> Path | None:
    if not save_output or output_path is None:
        return None

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_dataframe(
    dataframe: pd.DataFrame,
    output_path: str | Path | None,
    save_output: bool = True,
    **to_csv_kwargs,
) -> Path | None:
    output = prepare_output_path(output_path, save_output=save_output)
    if output is not None:
        dataframe.to_csv(output, **to_csv_kwargs)
    return output


def normalize_zscore_column_name(dataframe: pd.DataFrame) -> pd.DataFrame:
    if "zscore" in dataframe.columns or "Z-score" not in dataframe.columns:
        return dataframe.copy()
    return dataframe.rename(columns={"Z-score": "zscore"}).copy()


def normalize_event_windows(event_windows: pd.DataFrame) -> pd.DataFrame:
    required = {"subcategory", "start", "end"}
    missing = required - set(event_windows.columns)
    if missing:
        raise ValueError(
            "event_windows is missing required columns: "
            f"{sorted(missing)}"
        )

    windows = event_windows.copy()
    windows["subcategory"] = windows["subcategory"].astype(str)
    windows["start"] = pd.to_numeric(windows["start"], errors="coerce")
    windows["end"] = pd.to_numeric(windows["end"], errors="coerce")
    windows = windows.dropna(subset=["subcategory", "start", "end"]).copy()
    windows["start"] = windows["start"].astype(int)
    windows["end"] = windows["end"].astype(int)
    if windows.empty:
        raise ValueError("event_windows does not contain valid rows.")
    return windows.drop_duplicates(subset=["subcategory"], keep="first").reset_index(
        drop=True
    )


__all__ = [
    "normalize_event_windows",
    "normalize_zscore_column_name",
    "prepare_output_path",
    "resolve_optional_path",
    "save_dataframe",
]
