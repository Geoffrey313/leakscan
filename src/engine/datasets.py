"""
Feature construction and train/test splitting for the trend-prediction case.

Builds the leak-free feature matrices behind the paper's motivating case: it
labels each occurrence's trend from the standardised start and end returns,
extracts the pre-release z-score sequence features, and forms chronological and
random train/test splits per subcategory so estimation never looks ahead in
time. This is the machinery that reconstructs the Sharpe artefact under
leak-free features.

Inputs: the subcategory z-score panel and the trend threshold.
Outputs: labelled feature matrices and index splits consumed by the trend
figures and the leak-free rebuild reported in the motivating section.
"""

import math
import numpy as np
import pandas as pd

from typing import Any, Dict, List, Tuple, Literal, Mapping, Sequence
from dataclasses import dataclass

from src.common.helpers import normalize_zscore_column_name


TREND_LABELS = ("downtrend", "notrend", "uptrend")
TREND_TO_INDEX = {label: index for index, label in enumerate(TREND_LABELS)}

TREND_NUMERIC_FEATURE_NAMES = (
    "mean_z",
    "last_z",
    "median_z",
    "std_z",
    "min_z",
    "max_z",
    "range_z",
    "slope_z",
    "abs_mean_z",
    "abs_last_z",
    "positive_ratio",
    "negative_ratio",
    "sign_consistency",
    "last_minus_mean_z",
)
TREND_CHANNEL_NAMES = ("raw", "up", "down")


@dataclass(slots=True)
class TrendFeatureSchema:
    numeric_feature_names: tuple[str, ...]
    subcategory_to_idx: dict[str, int]
    trend_labels: tuple[str, ...] = TREND_LABELS

    @property
    def subcategory_feature_names(self) -> tuple[str, ...]:
        return tuple(
            f"subcategory__{subcategory_index}"
            for _, subcategory_index in sorted(
                self.subcategory_to_idx.items(),
                key=lambda item: item[1],
            )
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.numeric_feature_names + self.subcategory_feature_names


@dataclass(slots=True)
class TrendFeatureMatrix:
    features: np.ndarray
    labels: np.ndarray | None
    schema: TrendFeatureSchema


def label_trend(z_start: float, z_end: float, threshold: float) -> str:
    """
    Compare the difference of Z-score between the end and the start of event window,
    with a certain threshold which can be optimized in training.
    """
    if threshold < 0:
        raise ValueError("The threshold to label data cannot be negative.")
    if threshold < 1e-3:
        raise ValueError("The threshold to label data cannot be too close to 0.")
    if (z_end - z_start) > threshold:
        return TREND_LABELS[2]
    elif (z_end - z_start) < -threshold:
        return TREND_LABELS[0]
    else:
        return TREND_LABELS[1]


def build_all_samples(
    zscore_panel: pd.DataFrame,
    event_windows: pd.DataFrame,
    sequence_length: int,
    threshold: float,
    model: Literal["xgboost", "attention"] = "attention"
) -> List[Dict[str, Any]]:
    """
    Prerequisite: `subcategory_zscore_panel.csv` & `event_windows.csv`

    Args:
      - zscore_panel: ["subcategory", "datetime_occurrence", "time_to_event", "price", "zscore"]
      - event_windows: ["subcategory", "start", "end"]
      - threshold: of Z-score for classifying trends, float
      - sequence_length: fixed length of pre-event Z-score suite to feed the model, int
      - model: "xgboost"/"attention", numpy.ndarray/torch.tensor

    Return:
      A list of dictionaries in form of:

      {
        "subcategory": subcategory (str),
        "datetime_occurrence": datetime_occurrence (str),
        "tte_sequence": time_to_event suite (List[int]),
        "zscore_sequence": Z-score suite, numpy.ndarray / torch.tensor,
        "trend": 'uptrend'/'notrend'/'downtrend'
      }
    """
    panel = normalize_zscore_column_name(zscore_panel)
    valid_subcat = set(event_windows["subcategory"].tolist())
    samples = []
    for (subcat, dt), df in panel.groupby(["subcategory", "datetime_occurrence"], sort=False):
        if sequence_length >= len(df) / 2:
            raise ValueError("sequence_length should not be larger than window length.")
        if subcat not in valid_subcat:
            continue
        ew = event_windows[event_windows["subcategory"] == subcat]
        if ew.empty:
            continue
        t_end = ew["end"].iloc[0]
        t_start = ew["start"].iloc[0]
        row_end = df[df["time_to_event"] == t_end]
        row_start = df[df["time_to_event"] == t_start]
        if row_end.empty or row_start.empty:
            continue
        dff = df[
            (df["time_to_event"] >= t_start - sequence_length)
            & (df["time_to_event"] < t_start)
        ]
        if len(dff) != sequence_length:
            continue
        Z_end = row_end["zscore"].iloc[0]
        Z_start = row_start["zscore"].iloc[0]
        trend = label_trend(Z_start, Z_end, threshold)
        t_sequence = dff["time_to_event"].tolist()
        Z_sequence = dff["zscore"].to_numpy(dtype=np.float32)
        if model == "attention":
            import torch

            Z_sequence = torch.from_numpy(Z_sequence)
        sample = {
            "subcategory": subcat,
            "datetime_occurrence": dt,
            "tte_sequence": t_sequence,
            "zscore_sequence": Z_sequence,
            "trend": trend
        }
        samples.append(sample)
    return samples


def split_subcategory_train_test_samples(
    subcat_samples: List[Dict],
    train_ratio: float = 0.8,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly split full data samples according to train_ratio"""
    rng = np.random.default_rng(seed=seed)
    N = len(subcat_samples)
    n_train = int(N * train_ratio)

    indices = np.arange(N)
    train_idx = rng.choice(indices, size=n_train, replace=False)
    mask = np.ones(N, dtype=bool)
    mask[train_idx] = False
    test_idx = indices[mask]

    samples_arr = np.array(subcat_samples, dtype=object)
    train = samples_arr[train_idx]
    test = samples_arr[test_idx]
    return train, test


def split_subcategory_chronological_samples(
    subcat_samples: Sequence[Mapping[str, Any]],
    train_ratio: float = 0.9,
    min_test_occurrences: int = 5,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Split one subcategory by occurrence time, keeping the last rows for testing."""
    if train_ratio <= 0 or train_ratio >= 1:
        raise ValueError(f"Expected train_ratio to be in (0, 1), got {train_ratio!r}.")
    if min_test_occurrences < 1:
        raise ValueError(
            "min_test_occurrences must be at least 1 to build a backtest split."
        )

    samples = sorted(
        list(subcat_samples),
        key=lambda sample: pd.Timestamp(sample["datetime_occurrence"]),
    )
    sample_count = len(samples)
    if sample_count <= min_test_occurrences:
        return [], []

    ratio_test_count = int(math.ceil(sample_count * (1.0 - train_ratio)))
    test_count = max(ratio_test_count, min_test_occurrences)
    test_count = min(test_count, sample_count - 1)
    if test_count < min_test_occurrences:
        return [], []

    split_index = sample_count - test_count
    return samples[:split_index], samples[split_index:]


def prepare_chronological_train_test_dataset(
    subcat_zscore_panel: pd.DataFrame,
    event_windows: pd.DataFrame,
    sequence_length: int,
    threshold: float = 0.3,
    train_ratio: float = 0.9,
    min_test_occurrences: int = 5,
    model: Literal["xgboost", "attention"] = "xgboost",
) -> tuple[dict[str, list[Mapping[str, Any]]], dict[str, list[Mapping[str, Any]]]]:
    """Build train/test datasets using the first occurrences for training."""
    all_samples = build_all_samples(
        subcat_zscore_panel,
        event_windows,
        sequence_length,
        threshold,
        model,
    )
    train_dataset: dict[str, list[Mapping[str, Any]]] = {}
    test_dataset: dict[str, list[Mapping[str, Any]]] = {}
    for subcat in event_windows["subcategory"].unique():
        subcat_samples = [
            sample for sample in all_samples if sample["subcategory"] == subcat
        ]
        train_samples, test_samples = split_subcategory_chronological_samples(
            subcat_samples,
            train_ratio=train_ratio,
            min_test_occurrences=min_test_occurrences,
        )
        if train_samples and len(test_samples) >= min_test_occurrences:
            train_dataset[str(subcat)] = train_samples
            test_dataset[str(subcat)] = test_samples
    return train_dataset, test_dataset


def prepare_train_test_dataset(
    subcat_zscore_panel: pd.DataFrame,
    event_windows: pd.DataFrame,
    sequence_length: int,
    threshold: float = 0.3,
    train_ratio: float = 0.8,
    seed: int = 42,
    model: Literal["xgboost", "attention"] = "attention"
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Return {subcategory: [dict1, dict2, ... ]}, where each dict includes
    {"zscore_sequence"=[z1, z2, ... ], "trend"="uptrend"}.
    """
    all_samples = build_all_samples(
        subcat_zscore_panel,
        event_windows,
        sequence_length,
        threshold,
        model,
    )
    train_dataset = {}
    test_dataset = {}
    for subcat in event_windows["subcategory"].unique():
        subcat_samples = [sample for sample in all_samples if sample["subcategory"] == subcat]
        subcat_train, subcat_test = split_subcategory_train_test_samples(
            subcat_samples,
            train_ratio,
            seed,
        )
        train_dataset[subcat] = subcat_train
        test_dataset[subcat] = subcat_test
    return train_dataset, test_dataset


def flatten_subcategory_samples(
    samples_or_dataset: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    if (
        isinstance(samples_or_dataset, Mapping)
        and "zscore_sequence" in samples_or_dataset
    ):
        return [samples_or_dataset]

    if isinstance(samples_or_dataset, Mapping):
        samples: list[Mapping[str, Any]] = []
        for grouped_samples in samples_or_dataset.values():
            samples.extend(list(grouped_samples))
        return samples

    return list(samples_or_dataset)


def build_trend_feature_schema(
    train_dataset: Mapping[str, Any],
    test_dataset: Mapping[str, Any],
    trend_labels: Sequence[str] = TREND_LABELS,
    numeric_feature_names: Sequence[str] | None = None,
) -> TrendFeatureSchema:
    if numeric_feature_names is None:
        numeric_feature_names = infer_trend_numeric_feature_names(
            train_dataset,
            test_dataset,
        )
    return TrendFeatureSchema(
        numeric_feature_names=tuple(numeric_feature_names),
        subcategory_to_idx=build_subcategory_index(train_dataset, test_dataset),
        trend_labels=tuple(trend_labels),
    )


def infer_trend_numeric_feature_names(
    *sample_groups: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    for sample_group in sample_groups:
        for sample in flatten_subcategory_samples(sample_group):
            sequence = np.asarray(sample["zscore_sequence"], dtype=np.float64)
            if sequence.ndim == 1:
                return TREND_NUMERIC_FEATURE_NAMES
            if sequence.ndim == 2:
                return build_multichannel_numeric_feature_names(sequence.shape[1])
            raise ValueError(
                "zscore_sequence must be one-dimensional or two-dimensional."
            )
    return TREND_NUMERIC_FEATURE_NAMES


def build_multichannel_numeric_feature_names(channel_count: int) -> tuple[str, ...]:
    if channel_count < 1:
        raise ValueError("channel_count must be positive.")

    names: list[str] = []
    for channel_index in range(channel_count):
        channel_name = (
            TREND_CHANNEL_NAMES[channel_index]
            if channel_index < len(TREND_CHANNEL_NAMES)
            else f"channel_{channel_index}"
        )
        names.extend(
            f"{channel_name}_{feature_name}"
            for feature_name in TREND_NUMERIC_FEATURE_NAMES
        )
    return tuple(names)


def extract_zscore_sequence_features(
    zscore_sequence: Sequence[float] | np.ndarray,
    tte_sequence: Sequence[float] | np.ndarray | None = None,
    zero_epsilon: float = 1e-8,
) -> np.ndarray:
    zscore_values = np.asarray(zscore_sequence, dtype=np.float64)
    if zscore_values.ndim != 1:
        raise ValueError("zscore_sequence must be one-dimensional.")
    if len(zscore_values) == 0:
        raise ValueError("zscore_sequence cannot be empty.")

    finite_mask = np.isfinite(zscore_values)
    if not finite_mask.any():
        raise ValueError("zscore_sequence must contain at least one finite value.")

    finite_values = zscore_values[finite_mask]
    mean_z = float(np.mean(finite_values))
    last_z = float(zscore_values[-1])
    median_z = float(np.median(finite_values))
    std_z = float(np.std(finite_values))
    min_z = float(np.min(finite_values))
    max_z = float(np.max(finite_values))
    range_z = max_z - min_z

    if tte_sequence is None:
        time_values = np.arange(len(zscore_values), dtype=np.float64)
    else:
        time_values = np.asarray(tte_sequence, dtype=np.float64)
        if time_values.ndim != 1:
            raise ValueError("tte_sequence must be one-dimensional.")
        if len(time_values) != len(zscore_values):
            raise ValueError(
                "tte_sequence must have the same length as zscore_sequence."
            )

    slope_mask = finite_mask & np.isfinite(time_values)
    if slope_mask.sum() >= 2:
        x = time_values[slope_mask]
        y = zscore_values[slope_mask]
        x_centered = x - np.mean(x)
        denominator = float(np.dot(x_centered, x_centered))
        if denominator > zero_epsilon:
            slope_z = float(np.dot(x_centered, y - np.mean(y)) / denominator)
        else:
            slope_z = 0.0
    else:
        slope_z = 0.0

    positive_ratio = float(np.mean(finite_values > zero_epsilon))
    negative_ratio = float(np.mean(finite_values < -zero_epsilon))
    sign_consistency = max(positive_ratio, negative_ratio)

    return np.array(
        [
            mean_z,
            last_z,
            median_z,
            std_z,
            min_z,
            max_z,
            range_z,
            slope_z,
            abs(mean_z),
            abs(last_z),
            positive_ratio,
            negative_ratio,
            sign_consistency,
            last_z - mean_z,
        ],
        dtype=np.float32,
    )


def extract_zscore_sequence_feature_vector(
    zscore_sequence: Sequence[float] | np.ndarray,
    tte_sequence: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    values = np.asarray(zscore_sequence, dtype=np.float64)
    if values.ndim == 1:
        return extract_zscore_sequence_features(values, tte_sequence)
    if values.ndim != 2:
        raise ValueError(
            "zscore_sequence must be one-dimensional or two-dimensional."
        )

    channel_features = [
        extract_zscore_sequence_features(values[:, channel_index], tte_sequence)
        for channel_index in range(values.shape[1])
    ]
    return np.concatenate(channel_features).astype(np.float32)


def build_trend_feature_matrix(
    samples_or_dataset: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    schema: TrendFeatureSchema | None = None,
    subcategory_to_idx: Mapping[str, int] | None = None,
    trend_to_index: Mapping[str, int] = TREND_TO_INDEX,
    include_labels: bool = True,
) -> TrendFeatureMatrix:
    samples = flatten_subcategory_samples(samples_or_dataset)
    if schema is None:
        if subcategory_to_idx is None:
            subcategories = sorted({str(sample["subcategory"]) for sample in samples})
            subcategory_to_idx = {
                subcategory: index
                for index, subcategory in enumerate(subcategories)
            }
        schema = TrendFeatureSchema(
            numeric_feature_names=infer_trend_numeric_feature_names(samples),
            subcategory_to_idx=dict(subcategory_to_idx),
            trend_labels=TREND_LABELS,
        )

    numeric_count = len(schema.numeric_feature_names)
    expected_numeric_count = len(TREND_NUMERIC_FEATURE_NAMES)
    if numeric_count != expected_numeric_count and (
        numeric_count % expected_numeric_count != 0
    ):
        raise ValueError(
            "Expected numeric feature count to be the base feature count or a "
            f"multiple of it; got {numeric_count}."
        )

    feature_count = numeric_count + len(schema.subcategory_to_idx)
    features = np.zeros((len(samples), feature_count), dtype=np.float32)
    labels = (
        np.zeros(len(samples), dtype=np.int64)
        if include_labels
        else None
    )

    for row_index, sample in enumerate(samples):
        subcategory = str(sample["subcategory"])
        if subcategory not in schema.subcategory_to_idx:
            raise KeyError(f"Unknown subcategory: {subcategory!r}")

        feature_vector = extract_zscore_sequence_feature_vector(
            sample["zscore_sequence"],
            sample.get("tte_sequence"),
        )
        if len(feature_vector) != numeric_count:
            raise ValueError(
                f"Expected {numeric_count} numeric features, got "
                f"{len(feature_vector)}."
            )
        features[row_index, :numeric_count] = feature_vector
        subcategory_index = schema.subcategory_to_idx[subcategory]
        features[row_index, numeric_count + subcategory_index] = 1.0

        if labels is not None:
            trend = str(sample["trend"]).strip().lower()
            if trend not in trend_to_index:
                raise ValueError(f"Unsupported trend label: {sample['trend']!r}")
            labels[row_index] = int(trend_to_index[trend])

    return TrendFeatureMatrix(
        features=features,
        labels=labels,
        schema=schema,
    )


def build_single_trend_feature_vector(
    zscore_sequence: Sequence[float] | np.ndarray,
    subcategory: str,
    schema: TrendFeatureSchema,
    tte_sequence: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    matrix = build_trend_feature_matrix(
        [
            {
                "subcategory": subcategory,
                "zscore_sequence": zscore_sequence,
                "tte_sequence": tte_sequence,
            }
        ],
        schema=schema,
        include_labels=False,
    )
    return matrix.features[0]


def build_subcategory_index(
    train_dataset: Mapping[str, Any],
    test_dataset: Mapping[str, Any],
) -> dict[str, int]:
    subcategories = sorted(set(train_dataset) | set(test_dataset))
    return {subcategory: index for index, subcategory in enumerate(subcategories)}


def select_validation_indices(
    indices: np.ndarray,
    labels: np.ndarray,
    validation_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(indices) <= 2:
        return np.array([], dtype=np.int64)

    validation_picks: list[np.ndarray] = []
    for label in np.unique(labels):
        label_indices = indices[labels == label]
        if len(label_indices) <= 1:
            continue

        n_pick = int(round(len(label_indices) * validation_ratio))
        if validation_ratio > 0 and n_pick == 0:
            n_pick = 1
        n_pick = min(n_pick, len(label_indices) - 1)
        if n_pick > 0:
            validation_picks.append(
                rng.choice(label_indices, size=n_pick, replace=False)
            )

    if validation_picks:
        validation_indices = np.unique(np.concatenate(validation_picks))
    else:
        n_validation = int(round(len(indices) * validation_ratio))
        if validation_ratio > 0 and n_validation == 0:
            n_validation = 1
        n_validation = min(n_validation, len(indices) - 1)
        if n_validation <= 0:
            return np.array([], dtype=np.int64)
        validation_indices = np.sort(
            rng.choice(indices, size=n_validation, replace=False)
        )

    return validation_indices.astype(np.int64)


def split_train_val_samples(
    train_samples: List,
    validation_ratio: float,
    seed: int = 42
):
    if validation_ratio <= 0 or validation_ratio >= 1 or len(train_samples) <= 2:
        return list(train_samples), []

    rng = np.random.default_rng(seed)
    labels = np.array(
        [int(sample.label_index) for sample in train_samples],
        dtype=np.int64,
    )
    if len(labels) == 0:
        raise TypeError("Train sample must have 'label_index' attribute.")

    indices = np.arange(len(train_samples))
    validation_indices = select_validation_indices(
        indices,
        labels,
        validation_ratio,
        rng,
    )
    if validation_indices.size == 0:
        return list(train_samples), []

    mask = np.ones(len(train_samples), dtype=bool)
    mask[validation_indices] = False
    train_indices = indices[mask]
    training_samples = [train_samples[index] for index in train_indices]
    validation_samples = [train_samples[index] for index in validation_indices]

    return training_samples, validation_samples
