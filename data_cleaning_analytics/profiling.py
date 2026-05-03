from __future__ import annotations

import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype


def _empty_dataframe(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def _build_categorical_summary(dataframe: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in columns:
        series = dataframe[column]
        non_null_series = series.dropna()
        top_value = None
        top_count = 0
        top_share = 0.0
        if not non_null_series.empty:
            value_counts = non_null_series.astype(str).value_counts()
            top_value = value_counts.index[0]
            top_count = int(value_counts.iloc[0])
            top_share = round((top_count / len(non_null_series)) * 100, 2)

        rows.append(
            {
                "column": column,
                "top_value": top_value,
                "top_count": top_count,
                "top_share_pct": top_share,
                "unique_values": int(series.nunique(dropna=True)),
                "non_null_values": int(series.notna().sum()),
                "missing_values": int(series.isna().sum()),
            }
        )

    if not rows:
        return _empty_dataframe(["column", "top_value", "top_count", "top_share_pct", "unique_values", "non_null_values", "missing_values"])

    return pd.DataFrame(rows).sort_values(["missing_values", "unique_values"], ascending=[False, False]).reset_index(drop=True)


def _build_datetime_summary(dataframe: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in columns:
        series = pd.to_datetime(dataframe[column], errors="coerce")
        rows.append(
            {
                "column": column,
                "first_date": series.min(),
                "last_date": series.max(),
                "coverage_pct": round(series.notna().mean() * 100, 2),
            }
        )

    if not rows:
        return _empty_dataframe(["column", "first_date", "last_date", "coverage_pct"])

    return pd.DataFrame(rows).sort_values("coverage_pct", ascending=False).reset_index(drop=True)


def build_profile(dataframe: pd.DataFrame) -> dict[str, object]:
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    datetime_columns: list[str] = []
    column_rows: list[dict[str, object]] = []

    for column in dataframe.columns:
        series = dataframe[column]
        if is_numeric_dtype(series):
            role = "numeric"
            numeric_columns.append(column)
        elif is_datetime64_any_dtype(series):
            role = "datetime"
            datetime_columns.append(column)
        elif is_bool_dtype(series):
            role = "boolean"
            categorical_columns.append(column)
        else:
            role = "categorical/text"
            categorical_columns.append(column)

        non_null_values = int(series.notna().sum())
        missing_values = int(series.isna().sum())
        unique_values = int(series.nunique(dropna=True))
        column_rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "role": role,
                "non_null_values": non_null_values,
                "missing_values": missing_values,
                "missing_pct": round((missing_values / len(dataframe)) * 100, 2) if len(dataframe) else 0.0,
                "unique_values": unique_values,
            }
        )

    column_summary = pd.DataFrame(column_rows).sort_values(["missing_values", "unique_values"], ascending=[False, False]).reset_index(drop=True)
    missing_summary = column_summary[column_summary["missing_values"] > 0].reset_index(drop=True)
    numeric_summary = dataframe[numeric_columns].describe().T.round(3) if numeric_columns else _empty_dataframe(["count", "mean", "std", "min", "25%", "50%", "75%", "max"])
    categorical_summary = _build_categorical_summary(dataframe, categorical_columns)
    datetime_summary = _build_datetime_summary(dataframe, datetime_columns)

    return {
        "shape": dataframe.shape,
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "missing_cells": int(dataframe.isna().sum().sum()),
        "column_summary": column_summary,
        "missing_summary": missing_summary,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "datetime_summary": datetime_summary,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "datetime_columns": datetime_columns,
        "sample": dataframe.head(8).copy(),
    }
