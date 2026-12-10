"""Reversible cleaning previews and dataframe transformations."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from analysis import _classify_column, _records, to_jsonable

PREVIEW_LIMIT = 10
TRUE_VALUES = {"true", "yes", "y", "t", "1"}
FALSE_VALUES = {"false", "no", "n", "f", "0"}


def _column_map(dataframe: pd.DataFrame) -> dict[str, Any]:
    return {str(column): column for column in dataframe.columns}


def _classify_cleaning_column(
    series: pd.Series,
    column: Any,
    known_type: str | None = None,
) -> tuple[str, pd.Series]:
    if known_type == "text":
        return "text", series.astype("string")
    if known_type == "numeric":
        return "numeric", _numeric_conversion(series)
    if known_type == "date":
        return "date", pd.to_datetime(series, format="mixed", errors="coerce")
    if known_type in {"categorical", "identifier"}:
        return known_type, series
    if known_type == "boolean":
        normalized = series.astype("string").str.strip().str.casefold()
        values = {**{value: True for value in TRUE_VALUES}, **{value: False for value in FALSE_VALUES}}
        return "boolean", normalized.map(values).astype("boolean")

    kind, values = _classify_column(series, column)
    if (
        kind == "categorical"
        and series.isna().all()
        and pd.api.types.is_numeric_dtype(series.dtype)
    ):
        return "numeric", pd.to_numeric(series, errors="coerce")
    return kind, values


def _column_types(
    dataframe: pd.DataFrame,
    known_types: dict[str, str] | None = None,
) -> dict[str, str]:
    types: dict[str, str] = {}
    for column in dataframe.columns:
        name = str(column)
        kind, _ = _classify_cleaning_column(
            dataframe[column],
            column,
            (known_types or {}).get(name),
        )
        types[name] = kind
    return types


def _numeric_columns(
    dataframe: pd.DataFrame,
    known_types: dict[str, str] | None = None,
) -> dict[str, pd.Series]:
    numeric: dict[str, pd.Series] = {}
    for column in dataframe.columns:
        kind, values = _classify_cleaning_column(
            dataframe[column],
            column,
            (known_types or {}).get(str(column)),
        )
        if kind == "numeric":
            numeric[str(column)] = (
                pd.to_numeric(values, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
            )
    return numeric


def _outlier_masks(
    dataframe: pd.DataFrame,
    known_types: dict[str, str] | None = None,
) -> tuple[dict[str, pd.Series], dict[str, int]]:
    masks: dict[str, pd.Series] = {}
    counts: dict[str, int] = {}
    for name, values in _numeric_columns(dataframe, known_types).items():
        present = values.dropna()
        if present.empty:
            continue
        lower_quartile = present.quantile(0.25)
        upper_quartile = present.quantile(0.75)
        spread = upper_quartile - lower_quartile
        mask = (values < lower_quartile - 1.5 * spread) | (
            values > upper_quartile + 1.5 * spread
        )
        masks[name] = mask.fillna(False)
        counts[name] = int(masks[name].sum())
    return masks, counts


def cleaning_statistics(
    dataframe: pd.DataFrame,
    known_types: dict[str, str] | None = None,
) -> dict[str, Any]:
    types = _column_types(dataframe, known_types)
    outlier_masks, outliers_by_column = _outlier_masks(dataframe, types)
    duplicate_rows = dataframe.duplicated(keep=False)
    text_columns = []
    for column in dataframe.columns:
        values = dataframe[column].dropna()
        if (
            all(isinstance(value, str) for value in values.tolist())
            and (
                types[str(column)] == "text"
                or not values.empty
                or pd.api.types.is_string_dtype(dataframe[column].dtype)
            )
            and types[str(column)] not in {"date", "numeric", "boolean"}
        ):
            text_columns.append(str(column))
    return {
        "column_names": [str(column) for column in dataframe.columns],
        "column_types": types,
        "text_columns": text_columns,
        "total_records": len(dataframe),
        "missing_values": {
            str(column): int(count)
            for column, count in dataframe.isna().sum().items()
        },
        "duplicate_count": int(dataframe.duplicated().sum()),
        "duplicate_rows_count": int(duplicate_rows.sum()),
        "outliers_by_column": outliers_by_column,
        "outlier_rows_count": int(
            pd.concat(list(outlier_masks.values()), axis=1).any(axis=1).sum()
        )
        if outlier_masks
        else 0,
    }


def _preview_records(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
    records = _records(dataframe.head(PREVIEW_LIMIT))
    return [
        {
            "row_number": int(index) + 1 if isinstance(index, (int, np.integer)) else position + 1,
            "values": record,
        }
        for position, (index, record) in enumerate(
            zip(dataframe.head(PREVIEW_LIMIT).index, records)
        )
    ]


def _invalid_values(series: pd.Series, mask: pd.Series, column: str) -> list[dict[str, Any]]:
    invalid = series.loc[mask].head(PREVIEW_LIMIT)
    return [
        {
            "row_number": int(index) + 1 if isinstance(index, (int, np.integer)) else position + 1,
            "column": column,
            "value": to_jsonable(value),
        }
        for position, (index, value) in enumerate(invalid.items())
    ]


def _numeric_conversion(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    thousands = text.str.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", na=False)
    text = text.where(~thousands, text.str.replace(",", "", regex=False))
    return pd.to_numeric(text, errors="coerce")


def preview_cleaning(
    dataframe: pd.DataFrame,
    operation: dict[str, Any],
    known_types: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return a transformed copy and preview metadata without mutating input."""
    if not isinstance(operation, dict):
        raise ValueError("A cleaning operation must be an object.")
    kind = operation.get("kind")
    columns = _column_map(dataframe)
    result = dataframe.copy()
    affected_mask = pd.Series(False, index=dataframe.index)
    invalid: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    summary = ""

    if kind == "remove_missing":
        affected_mask = dataframe.isna().any(axis=1)
        result = dataframe.loc[~affected_mask].copy()
        summary = "Remove rows containing one or more missing values."

    elif kind == "fill_missing":
        column_name = operation.get("column")
        strategy = operation.get("strategy")
        if not isinstance(column_name, str) or column_name not in columns:
            raise ValueError("Select a valid column to fill.")
        if not isinstance(strategy, str) or strategy not in {"mean", "median", "mode", "custom"}:
            raise ValueError("Select a valid missing-value fill method.")
        column = columns[column_name]
        series = dataframe[column]
        missing_mask = series.isna()
        if strategy in {"mean", "median"}:
            column_type, parsed = _classify_cleaning_column(
                series, column, (known_types or {}).get(str(column))
            )
            if column_type != "numeric":
                raise ValueError("Mean and median can only fill numerical columns.")
            values = pd.to_numeric(parsed, errors="coerce")
            fill_value = values.mean() if strategy == "mean" else values.median()
            if pd.isna(fill_value):
                raise ValueError("This column has no numerical values to use for filling.")
            result[column] = values.fillna(fill_value)
        elif strategy == "mode":
            modes = series.mode(dropna=True)
            if modes.empty:
                raise ValueError("This column has no values to use as its mode.")
            result[column] = series.fillna(modes.iloc[0])
            fill_value = to_jsonable(modes.iloc[0])
        else:
            if "custom_value" not in operation:
                raise ValueError("Enter a custom value before previewing.")
            fill_value = operation["custom_value"]
            if fill_value is None or isinstance(fill_value, (dict, list)):
                raise ValueError("Custom values must be text, numeric, or boolean.")
            column_type, _ = _classify_cleaning_column(
                series, column, (known_types or {}).get(str(column))
            )
            if column_type == "numeric":
                try:
                    fill_value = float(fill_value)
                except (TypeError, ValueError):
                    raise ValueError("Enter a valid number for this column.") from None
                if not math.isfinite(fill_value):
                    raise ValueError("Enter a finite number for this column.")
            elif column_type == "boolean":
                normalized = str(fill_value).strip().casefold()
                if normalized in TRUE_VALUES:
                    fill_value = True
                elif normalized in FALSE_VALUES:
                    fill_value = False
                else:
                    raise ValueError("Enter true or false for this column.")
            result[column] = series.fillna(fill_value)
        affected_mask = missing_mask
        details = {"column": str(column_name), "strategy": strategy, "fill_value": to_jsonable(fill_value)}
        summary = f"Fill missing values in {column_name} using {strategy}."

    elif kind == "remove_duplicates":
        keep = operation.get("keep", "first")
        if not isinstance(keep, str) or keep not in {"first", "none"}:
            raise ValueError("Choose whether to keep the first duplicate or remove all copies.")
        affected_mask = dataframe.duplicated(keep=keep if keep == "first" else False)
        result = dataframe.loc[~affected_mask].copy()
        details = {"keep": keep}
        summary = (
            "Remove duplicate rows and keep the first occurrence."
            if keep == "first"
            else "Remove every row that belongs to a duplicate group."
        )

    elif kind == "remove_outliers":
        selected = operation.get("columns")
        if not isinstance(selected, list):
            raise ValueError("Select one or more numerical columns.")
        numeric = _numeric_columns(dataframe, known_types)
        selected_names = selected or list(numeric)
        if not selected_names:
            raise ValueError("No numerical columns are available for IQR outlier detection.")
        invalid_columns = [
            name for name in selected_names
            if not isinstance(name, str) or name not in numeric
        ]
        if invalid_columns:
            raise ValueError("Outlier removal is only available for numerical columns.")
        masks, counts = _outlier_masks(dataframe, known_types)
        selected_masks = [masks[name] for name in selected_names if name in masks]
        if not selected_masks:
            raise ValueError("Selected columns have no values to analyze for outliers.")
        affected_mask = pd.concat(selected_masks, axis=1).any(axis=1)
        result = dataframe.loc[~affected_mask].copy()
        details = {
            "columns": selected_names,
            "outliers_by_column": {name: counts.get(name, 0) for name in selected_names},
        }
        summary = f"Remove rows containing IQR outliers in {len(selected_names)} numerical column(s)."

    elif kind == "convert_type":
        column_name = operation.get("column")
        target_type = operation.get("target_type")
        if not isinstance(column_name, str) or column_name not in columns:
            raise ValueError("Select a valid column to convert.")
        if not isinstance(target_type, str) or target_type not in {"number", "text", "date", "boolean"}:
            raise ValueError("Select a supported target type.")
        column = columns[column_name]
        source = dataframe[column]
        present = source.notna()
        if target_type == "number":
            converted = _numeric_conversion(source)
            invalid_mask = present & converted.isna()
        elif target_type == "date":
            try:
                converted = pd.to_datetime(
                    source.astype("string").str.strip(),
                    format="mixed",
                    errors="coerce",
                )
            except (TypeError, ValueError):
                converted = pd.to_datetime(source, errors="coerce")
            invalid_mask = present & converted.isna()
        elif target_type == "boolean":
            normalized = source.astype("string").str.strip().str.casefold()
            values = {**{value: True for value in TRUE_VALUES}, **{value: False for value in FALSE_VALUES}}
            converted = normalized.map(values).astype("boolean")
            invalid_mask = present & converted.isna()
        else:
            converted = source.astype("string")
            invalid_mask = pd.Series(False, index=source.index)
        invalid_count = int(invalid_mask.sum())
        if invalid_count:
            invalid = _invalid_values(source, invalid_mask, str(column_name))
            affected_mask = invalid_mask
            details = {
                "column": str(column_name),
                "target_type": target_type,
                "invalid_count": invalid_count,
            }
            summary = (
                f"{invalid_count} value(s) cannot be converted to {target_type}; "
                "no changes were applied."
            )
            return {
                "dataframe": result,
                "valid": False,
                "changed": False,
                "affected_rows": invalid_count,
                "summary": summary,
                "details": details,
                "preview_before": _preview_records(dataframe.loc[invalid_mask]),
                "preview_after": [],
                "invalid_values": invalid,
            }
        result[column] = converted
        affected_mask = present
        details = {
            "column": str(column_name),
            "target_type": target_type,
            "converted_values": int(present.sum()),
        }
        summary = f"Convert {column_name} to {target_type}."

    elif kind == "clean_text":
        selected = operation.get("columns")
        text_operation = operation.get("text_operation")
        operations = {"trim", "collapse_spaces", "lowercase", "uppercase", "title_case"}
        if not isinstance(selected, list) or not selected:
            raise ValueError("Select one or more text columns.")
        if not isinstance(text_operation, str) or text_operation not in operations:
            raise ValueError("Select a supported text-cleaning operation.")
        invalid_columns = [
            name for name in selected
            if not isinstance(name, str) or name not in columns
        ]
        if invalid_columns:
            raise ValueError("One or more selected text columns do not exist.")
        changed_rows = pd.Series(False, index=dataframe.index)
        for name in selected:
            column = columns[name]
            source = dataframe[column]
            column_type, _ = _classify_cleaning_column(
                source, column, (known_types or {}).get(name)
            )
            if column_type not in {"text", "categorical", "identifier"}:
                raise ValueError(f"{name} is not a text column.")
            if not all(isinstance(value, str) for value in source.dropna().tolist()):
                raise ValueError(f"{name} contains non-text values and cannot be cleaned as text.")
            values = source.astype("string")
            if text_operation == "trim":
                cleaned = values.str.strip()
            elif text_operation == "collapse_spaces":
                cleaned = values.str.replace(r"\s+", " ", regex=True).str.strip()
            elif text_operation == "lowercase":
                cleaned = values.str.lower()
            elif text_operation == "uppercase":
                cleaned = values.str.upper()
            else:
                cleaned = values.str.title()
            changed_rows |= (values != cleaned).fillna(False)
            result[column] = cleaned
        affected_mask = changed_rows
        details = {"columns": selected, "text_operation": text_operation}
        summary = f"Apply {text_operation.replace('_', ' ')} to {len(selected)} text column(s)."

    else:
        raise ValueError("Select a supported cleaning operation.")

    removed = kind in {"remove_missing", "remove_duplicates", "remove_outliers"}
    preview_before = _preview_records(dataframe.loc[affected_mask])
    preview_after = [] if removed else _preview_records(result.loc[affected_mask])
    return {
        "dataframe": result,
        "valid": True,
        "changed": not dataframe.equals(result),
        "affected_rows": int(affected_mask.sum()),
        "summary": summary,
        "details": details,
        "preview_before": preview_before,
        "preview_after": preview_after,
        "invalid_values": invalid,
    }
