"""Pandas analysis shared by uploads and the Data Agent tools."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

MISSING_TEXT_VALUES = {"", "nan", "null"}
PREVIEW_ROW_LIMIT = 10
MISSING_RECORD_PREVIEW_LIMIT = 25
CORRELATION_MIN_PERIODS = 3

IDENTIFIER_NAME_TOKENS = {
    "id",
    "identifier",
    "uuid",
    "guid",
    "phone",
    "mobile",
    "telephone",
    "tel",
    "contact",
    "roll",
    "registration",
    "reg",
    "account",
    "postal",
    "zip",
    "postcode",
    "ssn",
    "passport",
    "license",
    "licence",
    "serial",
    "sku",
    "code",
}
IDENTIFIER_NUMBER_TOKENS = {
    "phone",
    "mobile",
    "telephone",
    "contact",
    "roll",
    "student",
    "employee",
    "account",
    "serial",
    "registration",
    "order",
    "record",
}
BOOLEAN_NAME_TOKENS = {
    "is",
    "has",
    "can",
    "was",
    "were",
    "active",
    "enabled",
    "disabled",
    "valid",
    "verified",
    "flag",
    "boolean",
    "consent",
    "subscribed",
}
DATE_NAME_TOKENS = {
    "date",
    "datetime",
    "timestamp",
    "created",
    "updated",
    "birth",
    "dob",
}
CATEGORICAL_NAME_TOKENS = {
    "category",
    "class",
    "status",
    "type",
    "segment",
    "group",
}


def to_jsonable(value: Any) -> Any:
    """Convert Pandas and NumPy scalar values into strict JSON values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None

    return value


def normalize_missing_values(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Treat null-like text cells consistently without modifying the input."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Analysis input must be a Pandas DataFrame.")
    if dataframe.columns.duplicated().any():
        raise ValueError("Column names must be unique before analysis.")

    normalized = dataframe.copy()
    for column in normalized.columns:
        series = normalized[column]
        if (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            text = series.astype("string").str.strip()
            missing_mask = (
                text.str.casefold().isin(MISSING_TEXT_VALUES).fillna(False)
            )
            normalized[column] = series.mask(missing_mask, pd.NA)
    return normalized


def _column_name_tokens(column: Any) -> set[str]:
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(column))
    return set(re.findall(r"[a-z0-9]+", name.casefold()))


def _is_identifier_name(column: Any) -> bool:
    tokens = _column_name_tokens(column)
    if tokens & IDENTIFIER_NAME_TOKENS:
        return True
    return bool(tokens & IDENTIFIER_NUMBER_TOKENS) and bool(
        tokens & {"no", "number", "num"}
    )


def _is_date_name(column: Any) -> bool:
    return bool(_column_name_tokens(column) & DATE_NAME_TOKENS)


def _is_boolean_name(column: Any) -> bool:
    return bool(_column_name_tokens(column) & BOOLEAN_NAME_TOKENS)


def _is_categorical_name(column: Any) -> bool:
    return bool(_column_name_tokens(column) & CATEGORICAL_NAME_TOKENS)


def _parse_numeric_text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    grouped_numbers = text.str.match(
        r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", na=False
    )
    text = text.where(~grouped_numbers, text.str.replace(",", "", regex=False))
    return pd.to_numeric(text, errors="coerce")


def _parse_date_text(series: pd.Series, column: Any) -> pd.Series | None:
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return series

    non_missing = int(series.notna().sum())
    if non_missing == 0:
        return None

    text = series.astype("string").str.strip()
    compact_dates = text.str.fullmatch(r"\d{8}", na=False)
    if _is_date_name(column) and int(compact_dates.sum()) == non_missing:
        try:
            return pd.to_datetime(
                text, format="%Y%m%d", errors="coerce", utc=True
            )
        except (TypeError, ValueError):
            return None

    date_like = text.str.contains(
        r"(?:\b\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|[A-Za-z]{3,}\s+\d{1,2}(?:,\s*\d{4})?|[A-Za-z]{3,}\s+\d{4})",
        regex=True,
        na=False,
    )
    if int(date_like.sum()) / non_missing < 0.8:
        return None

    try:
        parsed = pd.to_datetime(text, format="mixed", errors="coerce", utc=True)
    except (TypeError, ValueError):
        return None

    if int(parsed.notna().sum()) != non_missing:
        return None
    return parsed


def _classify_column(series: pd.Series, column: Any) -> tuple[str, pd.Series]:
    if pd.api.types.is_bool_dtype(series.dtype):
        return "boolean", series

    if _is_identifier_name(column):
        return "identifier", series

    parsed_dates = _parse_date_text(series, column)
    if parsed_dates is not None:
        return "date", parsed_dates

    if pd.api.types.is_numeric_dtype(series.dtype):
        if _is_boolean_name(column):
            unique_values = set(series.dropna().unique().tolist())
            if unique_values and unique_values.issubset({0, 1, 0.0, 1.0}):
                return "boolean", series.map({0: False, 1: True}).astype("boolean")
        if _is_categorical_name(column):
            return "categorical", series
        return "numeric", pd.to_numeric(series, errors="coerce")

    text = series.astype("string").str.strip()
    values = set(text.dropna().str.casefold().unique().tolist())
    if _is_boolean_name(column) and values and values.issubset({"0", "1"}):
        boolean_series = text.map(
            lambda value: pd.NA if pd.isna(value) else value == "1"
        ).astype("boolean")
        return "boolean", boolean_series
    boolean_values = {"true", "false", "yes", "no", "y", "n", "t", "f"}
    if values and values.issubset(boolean_values):
        true_values = {"true", "yes", "y", "t"}
        boolean_series = text.str.casefold().map(
            lambda value: pd.NA
            if pd.isna(value)
            else value in true_values
        ).astype("boolean")
        return "boolean", boolean_series

    if _is_categorical_name(column):
        return "categorical", series

    parsed_numbers = _parse_numeric_text(series)
    non_missing = int(series.notna().sum())
    if non_missing and int(parsed_numbers.notna().sum()) == non_missing:
        return "numeric", parsed_numbers

    return "categorical", series


def _numeric_statistics(
    series: pd.Series,
) -> tuple[dict[str, Any], dict[str, Any]]:
    values = pd.to_numeric(series, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    count = int(values.count())

    def quantile(value: float) -> Any:
        if count == 0:
            return None
        return to_jsonable(values.quantile(value, interpolation="linear"))

    q1 = quantile(0.25)
    q3 = quantile(0.75)
    if q1 is None or q3 is None:
        iqr = lower_bound = upper_bound = None
        outlier_count = 0
    else:
        iqr_value = q3 - q1
        lower_bound_value = q1 - 1.5 * iqr_value
        upper_bound_value = q3 + 1.5 * iqr_value
        outlier_count = int(
            ((values < lower_bound_value) | (values > upper_bound_value)).sum()
        )
        iqr = to_jsonable(iqr_value)
        lower_bound = to_jsonable(lower_bound_value)
        upper_bound = to_jsonable(upper_bound_value)

    statistics = {
        "count": count,
        "mean": to_jsonable(values.mean()) if count else None,
        "std": to_jsonable(values.std()) if count else None,
        "min": to_jsonable(values.min()) if count else None,
        "25%": q1,
        "50%": quantile(0.50),
        "75%": q3,
        "max": to_jsonable(values.max()) if count else None,
    }
    outliers = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": outlier_count,
    }
    return statistics, outliers


def _categorical_statistics(series: pd.Series, column_type: str) -> dict[str, Any]:
    values = series.dropna()
    frequencies = values.value_counts(dropna=True)
    top_value = frequencies.index[0] if not frequencies.empty else None
    top_count = int(frequencies.iloc[0]) if not frequencies.empty else 0
    summary = {
        "count": int(values.count()),
        "unique": int(values.nunique(dropna=True)),
        "most_frequent": to_jsonable(top_value),
        "frequency": top_count,
    }
    if column_type == "date":
        summary["min"] = to_jsonable(values.min()) if not values.empty else None
        summary["max"] = to_jsonable(values.max()) if not values.empty else None
    return summary


def _records(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            str(column): to_jsonable(value)
            for column, value in row.items()
        }
        for row in dataframe.to_dict(orient="records")
    ]


def analyze_dataframe(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Run the full Tablyze analysis pipeline on a DataFrame."""
    normalized = normalize_missing_values(dataframe)
    prepared = normalized.copy()
    column_types: dict[str, str] = {}

    for column in normalized.columns:
        column_type, values = _classify_column(normalized[column], column)
        prepared[column] = values
        column_types[str(column)] = column_type

    total_rows = len(normalized)
    missing_series = normalized.isna().sum(axis=0)
    missing_values = {
        str(column): int(missing_series[column])
        for column in normalized.columns
    }
    missing_percentages = {
        str(column): (
            round(missing_values[str(column)] / total_rows * 100, 2)
            if total_rows
            else None
        )
        for column in normalized.columns
    }

    numeric_columns = [
        column
        for column in prepared.columns
        if column_types[str(column)] == "numeric"
    ]
    numeric_df = prepared[numeric_columns].copy()
    for column in numeric_df.columns:
        numeric_df[column] = pd.to_numeric(
            numeric_df[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    eligible_columns = [
        column
        for column in numeric_df.columns
        if numeric_df[column].count() >= CORRELATION_MIN_PERIODS
        and numeric_df[column].nunique(dropna=True) > 1
    ]
    correlation_matrix: dict[str, dict[str, Any]] = {}
    if len(eligible_columns) >= 2:
        correlations = numeric_df[eligible_columns].corr(
            method="pearson", min_periods=CORRELATION_MIN_PERIODS
        )
        off_diagonal = correlations.to_numpy(copy=True)
        np.fill_diagonal(off_diagonal, np.nan)
        if np.isfinite(off_diagonal).any():
            correlation_matrix = {
                str(column): {
                    str(other): to_jsonable(value)
                    for other, value in correlations.loc[column].items()
                }
                for column in correlations.columns
            }

    numeric_summary: dict[str, dict[str, Any]] = {}
    iqr_outliers: dict[str, dict[str, Any]] = {}
    categorical_summary: dict[str, dict[str, Any]] = {}
    categorical_top_frequencies: dict[str, list[dict[str, Any]]] = {}

    for column in prepared.columns:
        name = str(column)
        column_type = column_types[name]
        values = prepared[column]
        if column_type == "numeric":
            summary, outliers = _numeric_statistics(values)
            numeric_summary[name] = summary
            iqr_outliers[name] = outliers
        else:
            categorical_summary[name] = _categorical_statistics(
                values, column_type
            )
            frequencies = values.value_counts(dropna=True).head(5)
            categorical_top_frequencies[name] = [
                {"value": to_jsonable(value), "count": int(count)}
                for value, count in frequencies.items()
            ]

    missing_row_mask = normalized.isna().any(axis=1)
    missing_record_positions = np.flatnonzero(missing_row_mask.to_numpy())
    missing_records_preview = [
        {
            "row_number": int(position) + 1,
            "values": _records(prepared.iloc[[position]])[0],
        }
        for position in missing_record_positions[:MISSING_RECORD_PREVIEW_LIMIT]
    ]

    return {
        "rows": total_rows,
        "columns": normalized.shape[1],
        "column_names": [str(column) for column in normalized.columns],
        "dtypes": {
            str(column): str(normalized[column].dtype)
            for column in normalized.columns
        },
        "column_types": column_types,
        "duplicate_rows": int(prepared.duplicated().sum()),
        "missing_values": missing_values,
        "missing_percentages": missing_percentages,
        "missing_records_count": int(len(missing_record_positions)),
        "missing_records_preview": missing_records_preview,
        "missing_records_preview_truncated": (
            len(missing_record_positions) > MISSING_RECORD_PREVIEW_LIMIT
        ),
        "data_preview": _records(prepared.head(PREVIEW_ROW_LIMIT)),
        "data_preview_truncated": total_rows > PREVIEW_ROW_LIMIT,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "iqr_outliers": iqr_outliers,
        "correlation_matrix": correlation_matrix,
        "categorical_top_frequencies": categorical_top_frequencies,
    }
