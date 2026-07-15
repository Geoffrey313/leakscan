# src/configs/shared_base_settings.py
"""
Minimal settings module for the reproduction repository.

The research pipeline this code was extracted from carries a much larger
pydantic settings class covering data-pipeline and model-training options that
are irrelevant here. This module exposes only what the reproduction scripts
use, with byte-identical semantics for those fields:

  - PROJECT_ROOT: the repository root.
  - get_base_settings(): an object with `processed_data_output_dir`,
    `metadata_output_dir`, and `trend_threshold`, read from the same
    environment variables and with the same defaults as the original class.

Every analysis script also accepts explicit --price-data / --panel / --macro
arguments, so these defaults only matter when the arguments are omitted.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class BaseSettings:
    processed_data_output_dir: str = field(
        default_factory=lambda: os.environ.get(
            "PROCESSED_DATA_OUTPUT_DIR", "results/processed_data/"
        )
    )
    metadata_output_dir: str = field(
        default_factory=lambda: os.environ.get(
            "METADATA_OUTPUT_DIR", "results/metadata/"
        )
    )
    trend_threshold: float = field(
        default_factory=lambda: float(os.environ.get("TREND_THRESHOLD", "0.3"))
    )


def get_base_settings() -> BaseSettings:
    """Return the settings object used by the analysis scripts."""
    return BaseSettings()


__all__ = ["PROJECT_ROOT", "BaseSettings", "get_base_settings"]
