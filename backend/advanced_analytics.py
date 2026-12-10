"""Advanced statistical analysis for the currently loaded tabular dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis import _classify_column, normalize_missing_values, to_jsonable

AGGREGATIONS = {"sum", "average", "count", "minimum", "maximum"}
GRANULARITIES = {"daily", "monthly", "yearly"}
CATEGORY_PREVIEW_LIMIT = 50
HISTOGRAM_BINS = 10
OUTLIER_POINT_LIMIT = 250


def _numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )


def _aggregate(values: pd.Series, aggregation: str) -> Any:
    if aggregation == "count":
        return int(values.notna().sum())
    numeric = _numeric_series(values).dropna()
    if numeric.empty:
        return None
    if aggregation == "sum":
        return to_jsonable(numeric.sum())
    if aggregation == "average":
        return to_jsonable(numeric.mean())
    if aggregation == "minimum":
        return to_jsonable(numeric.min())
    return to_jsonable(numeric.max())


def _category_distribution(series: pd.Series) -> dict[str, Any]:
    values = series.dropna()
    frequencies = values.value_counts(dropna=True)
    count = int(values.count())
    entries = [
        {
            "value": to_jsonable(value),
            "count": int(frequency),
            "percent": round(int(frequency) / count * 100, 2) if count else 0,
        }
        for value, frequency in frequencies.items()
    ]
    dominant = entries[0] if entries else None
    rare_entries = [entry for entry in entries if entry["percent"] <= 5]
    return {
        "count": count,
        "unique": int(values.nunique(dropna=True)),
        "dominant": dominant,
        "rare": rare_entries[:CATEGORY_PREVIEW_LIMIT],
        "rare_category_count": len(rare_entries),
        "rare_truncated": len(rare_entries) > CATEGORY_PREVIEW_LIMIT,
        "frequencies": entries[:CATEGORY_PREVIEW_LIMIT],
        "frequencies_truncated": len(entries) > CATEGORY_PREVIEW_LIMIT,
        "omitted_categories": max(0, len(entries) - CATEGORY_PREVIEW_LIMIT),
    }


def _distribution(series: pd.Series) -> dict[str, Any]:
    values = _numeric_series(series).dropna()
    mode = values.mode()
    skewness = to_jsonable(values.skew()) if len(values) >= 3 else None
    skew_label = None
    if skewness is not None:
        if skewness > 0.5:
            skew_label = "right-skewed"
        elif skewness < -0.5:
            skew_label = "left-skewed"
        else:
            skew_label = "approximately symmetric"

    histogram: list[dict[str, Any]] = []
    if not values.empty:
        counts, edges = np.histogram(
            values.to_numpy(dtype=float), bins=HISTOGRAM_BINS
        )
        histogram = [
            {
                "start": to_jsonable(edges[index]),
                "end": to_jsonable(edges[index + 1]),
                "count": int(counts[index]),
            }
            for index in range(len(counts))
        ]

    return {
        "count": int(values.count()),
        "mean": to_jsonable(values.mean()) if not values.empty else None,
        "median": to_jsonable(values.median()) if not values.empty else None,
        "mode": to_jsonable(mode.iloc[0]) if not mode.empty else None,
        "mode_count": (
            int(values.eq(mode.iloc[0]).sum()) if not mode.empty else 0
        ),
        "skewness": skewness,
        "skew_label": skew_label,
        "histogram": histogram,
    }


def _outliers(series: pd.Series) -> dict[str, Any]:
    values = _numeric_series(series).dropna()
    if values.empty:
        return {
            "count": 0,
            "iqr_count": 0,
            "z_score_count": 0,
            "q1": None,
            "median": None,
            "q3": None,
            "whisker_min": None,
            "whisker_max": None,
            "iqr_points": [],
            "iqr_points_truncated": False,
        }

    q1 = values.quantile(0.25)
    median = values.quantile(0.5)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    iqr_mask = (values < lower) | (values > upper)
    std = values.std(ddof=0)
    z_score_count = (
        int((np.abs((values - values.mean()) / std) > 3).sum())
        if std > 0
        else 0
    )
    inliers = values[~iqr_mask]
    return {
        "count": int(values.count()),
        "iqr_count": int(iqr_mask.sum()),
        "z_score_count": z_score_count,
        "q1": to_jsonable(q1),
        "median": to_jsonable(median),
        "q3": to_jsonable(q3),
        "whisker_min": to_jsonable(inliers.min()) if not inliers.empty else None,
        "whisker_max": to_jsonable(inliers.max()) if not inliers.empty else None,
        "iqr_points": [
            to_jsonable(value)
            for value in values[iqr_mask].head(OUTLIER_POINT_LIMIT).tolist()
        ],
        "iqr_points_truncated": int(iqr_mask.sum()) > OUTLIER_POINT_LIMIT,
    }


def _group_results(
    dataframe: pd.DataFrame,
    group_by: list[str],
    metric: str | None,
    aggregation: str,
) -> list[dict[str, Any]]:
    if not group_by:
        return []

    grouped = dataframe.groupby(group_by, dropna=False, sort=False)
    results = []
    for key, frame in grouped:
        keys = key if isinstance(key, tuple) else (key,)
        if aggregation == "count":
            value = len(frame)
        else:
            value = _aggregate(frame[metric], aggregation) if metric else None
        results.append(
            {
                "groups": {
                    column: to_jsonable(group_value)
                    for column, group_value in zip(group_by, keys)
                },
                "value": to_jsonable(value),
                "records": int(len(frame)),
            }
        )
    return results


def _trend_results(
    dataframe: pd.DataFrame,
    date_column: str | None,
    metric: str | None,
    aggregation: str,
    granularity: str,
) -> list[dict[str, Any]]:
    if date_column is None:
        return []

    dated = dataframe.loc[dataframe[date_column].notna()].copy()
    if dated.empty:
        return []
    date_values = dated[date_column]
    if date_values.dt.tz is not None:
        date_values = date_values.dt.tz_localize(None)
    if granularity == "daily":
        dated["__period"] = date_values.dt.floor("D")
        frequency = "D"
    elif granularity == "monthly":
        dated["__period"] = date_values.dt.to_period("M").dt.to_timestamp()
        frequency = "MS"
    else:
        dated["__period"] = date_values.dt.to_period("Y").dt.to_timestamp()
        frequency = "YS"

    results: dict[pd.Timestamp, tuple[Any, int]] = {}
    for period, frame in dated.groupby("__period", sort=True):
        value = (
            len(frame)
            if aggregation == "count"
            else _aggregate(frame[metric], aggregation)
            if metric
            else None
        )
        results[pd.Timestamp(period)] = (to_jsonable(value), int(len(frame)))

    periods = pd.date_range(
        start=min(results), end=max(results), freq=frequency
    )
    return [
        {
            "date": period.isoformat(),
            "value": results[period][0] if period in results else None,
            "records": results[period][1] if period in results else 0,
        }
        for period in periods
    ]


def _insights(
    distributions: dict[str, dict[str, Any]],
    categories: dict[str, dict[str, Any]],
    outliers: dict[str, dict[str, Any]],
    trend: list[dict[str, Any]],
    metric: str | None,
    aggregation: str,
) -> list[str]:
    insights: list[str] = []
    for column, summary in distributions.items():
        if summary["skew_label"] not in (None, "approximately symmetric"):
            insights.append(
                f"{column} is {summary['skew_label']} "
                f"(skewness {summary['skewness']:.2f})."
            )
    for column, summary in outliers.items():
        if summary["iqr_count"]:
            percent = summary["iqr_count"] / summary["count"] * 100
            insights.append(
                f"{column} has {summary['iqr_count']} IQR outlier(s) "
                f"({percent:.1f}% of {summary['count']} valid values)."
            )
        if summary["z_score_count"]:
            insights.append(
                f"{column} has {summary['z_score_count']} value(s) "
                "more than 3 standard deviations from the mean."
            )
    for column, summary in categories.items():
        dominant = summary["dominant"]
        if dominant and dominant["percent"] > 50 and summary["unique"] > 1:
            insights.append(
                f"{dominant['value']} is the most common value in {column} "
                f"({dominant['count']} of {summary['count']} values, "
                f"{dominant['percent']:.1f}%)."
            )
        rare = summary["rare"]
        if rare:
            category = rare[0]
            insights.append(
                f"{category['value']} is a rare value in {column}: "
                f"{category['count']} of {summary['count']} values "
                f"({category['percent']:.1f}%, at most 5%)."
            )
    observed = [point for point in trend if point["value"] is not None]
    if len(observed) >= 2 and metric:
        first, last = observed[0], observed[-1]
        start_value, end_value = first["value"], last["value"]
        if start_value != 0:
            change = (end_value - start_value) / abs(start_value) * 100
            if abs(change) >= 20:
                direction = "increased" if change > 0 else "decreased"
                measure = (
                    "Record count"
                    if aggregation == "count"
                    else f"{metric} {aggregation}"
                )
                insights.append(
                    f"{measure} {direction} by {abs(change):.1f}% "
                    f"from {start_value} on {first['date'][:10]} to "
                    f"{end_value} on {last['date'][:10]}."
                )
    return insights


def analyze_advanced_dataframe(
    dataframe: pd.DataFrame,
    *,
    source: str = "cleaned",
    group_by: list[str] | None = None,
    group_metric: str | None = None,
    group_aggregation: str = "count",
    date_column: str | None = None,
    trend_metric: str | None = None,
    trend_aggregation: str = "sum",
    granularity: str = "monthly",
) -> dict[str, Any]:
    """Compute distributions, outliers, grouped summaries, trends, and insights."""
    if source not in {"original", "cleaned"}:
        raise ValueError("Source must be 'original' or 'cleaned'.")
    if group_aggregation not in AGGREGATIONS or trend_aggregation not in AGGREGATIONS:
        raise ValueError("Choose a supported aggregation.")
    if granularity not in GRANULARITIES:
        raise ValueError("Choose daily, monthly, or yearly granularity.")

    normalized = normalize_missing_values(dataframe)
    prepared = normalized.copy()
    column_types: dict[str, str] = {}
    for column in normalized.columns:
        kind, values = _classify_column(normalized[column], column)
        prepared[column] = values
        column_types[str(column)] = kind

    valid_columns = {str(column): column for column in prepared.columns}
    numeric_columns = [
        valid_columns[name]
        for name, kind in column_types.items()
        if kind == "numeric"
    ]
    category_columns = [
        valid_columns[name]
        for name, kind in column_types.items()
        if kind in {"categorical", "boolean"}
    ]
    category_names = {
        str(column) for column in category_columns
    }
    date_columns = [
        valid_columns[name]
        for name, kind in column_types.items()
        if kind == "date"
    ]

    distributions = {
        str(column): _distribution(prepared[column])
        for column in numeric_columns
    }
    categories = {
        str(column): _category_distribution(prepared[column])
        for column in category_columns
    }
    outlier_analysis = {
        str(column): _outliers(prepared[column])
        for column in numeric_columns
    }

    grouping = group_by or []
    if len(grouping) != len(set(grouping)):
        raise ValueError("Grouping columns must be unique.")
    if any(column not in valid_columns for column in grouping):
        raise ValueError("A grouping column does not exist.")
    if any(column not in category_names for column in grouping):
        raise ValueError("Grouping columns must be categorical or boolean.")
    if group_metric is not None and group_metric not in valid_columns:
        raise ValueError("The group metric does not exist.")
    if group_aggregation != "count" and (
        group_metric is None or valid_columns[group_metric] not in numeric_columns
    ):
        raise ValueError("Choose a numeric group metric for this aggregation.")

    if date_column is not None and (
        date_column not in valid_columns
        or valid_columns[date_column] not in date_columns
    ):
        raise ValueError("Choose a valid date column.")
    if trend_metric is not None and trend_metric not in valid_columns:
        raise ValueError("The trend metric does not exist.")
    if trend_aggregation != "count" and date_column is not None and (
        trend_metric is None
        or valid_columns[trend_metric] not in numeric_columns
    ):
        raise ValueError("Choose a numeric trend metric for this aggregation.")

    group_result = _group_results(
        prepared,
        [valid_columns[column] for column in grouping],
        valid_columns[group_metric] if group_metric else None,
        group_aggregation,
    )
    trend_result = _trend_results(
        prepared,
        valid_columns[date_column] if date_column else None,
        valid_columns[trend_metric] if trend_metric else None,
        trend_aggregation,
        granularity,
    )
    insight_metric = trend_metric or date_column
    insight_aggregation = trend_aggregation

    return {
        "source": source,
        "rows": len(prepared),
        "column_types": column_types,
        "numeric_distributions": distributions,
        "categorical_distributions": categories,
        "outlier_analysis": outlier_analysis,
        "group_by": {
            "columns": grouping,
            "metric": group_metric,
            "aggregation": group_aggregation,
            "rows": group_result,
        },
        "trend": {
            "date_column": date_column,
            "metric": trend_metric,
            "aggregation": trend_aggregation,
            "granularity": granularity,
            "rows": trend_result,
        },
        "insights": _insights(
            distributions,
            categories,
            outlier_analysis,
            trend_result,
            insight_metric,
            insight_aggregation,
        ),
    }
