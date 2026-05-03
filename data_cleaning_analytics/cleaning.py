from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

import pandas as pd

DATE_KEYWORDS = ("date", "timestamp", "time")


@dataclass
class CleaningSettings:
    normalize_column_names: bool = True
    trim_text: bool = True
    parse_date_like_columns: bool = True
    drop_invalid_date_rows: bool = True
    drop_duplicates: bool = True
    numeric_missing_strategy: Literal["none", "median", "mean"] = "median"
    categorical_missing_strategy: Literal["none", "mode", "constant"] = "mode"
    categorical_fill_value: str = "Unknown"


def normalize_column_name(name: str) -> str:
    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "column"


def normalize_dataframe_columns(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    rename_map: dict[str, str] = {}
    used_names: set[str] = set()

    for original_name in dataframe.columns:
        base_name = normalize_column_name(original_name)
        candidate_name = base_name
        suffix = 2
        while candidate_name in used_names:
            candidate_name = f"{base_name}_{suffix}"
            suffix += 1
        rename_map[original_name] = candidate_name
        used_names.add(candidate_name)

    return dataframe.rename(columns=rename_map), rename_map


def _trim_text_columns(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    text_columns = dataframe.select_dtypes(include=["object", "string"]).columns.tolist()
    touched_columns: list[str] = []

    for column in text_columns:
        dataframe[column] = dataframe[column].apply(lambda value: value.strip() if isinstance(value, str) else value)
        dataframe[column] = dataframe[column].replace("", pd.NA)
        touched_columns.append(column)

    return dataframe, touched_columns


def _parse_date_like_columns(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, list[str], pd.Series]:
    parsed_columns: list[str] = []
    invalid_rows_mask = pd.Series(False, index=dataframe.index)

    for column in dataframe.columns:
        lowered_name = column.lower()
        if not any(keyword in lowered_name for keyword in DATE_KEYWORDS):
            continue
        if not dataframe[column].dtype.kind in {"O", "U", "S", "M"}:
            continue

        parsed_series = pd.to_datetime(dataframe[column], errors="coerce")
        non_null_original = int(dataframe[column].notna().sum())
        non_null_parsed = int(parsed_series.notna().sum())
        if non_null_parsed > 0 and non_null_parsed >= max(1, int(non_null_original * 0.5)):
            invalid_rows_mask |= dataframe[column].notna() & parsed_series.isna()
            dataframe[column] = parsed_series
            parsed_columns.append(column)

    return dataframe, parsed_columns, invalid_rows_mask


def _fill_numeric_missing_values(
    dataframe: pd.DataFrame,
    strategy: Literal["none", "median", "mean"],
) -> tuple[pd.DataFrame, list[str]]:
    if strategy == "none":
        return dataframe, []

    filled_columns: list[str] = []
    for column in dataframe.select_dtypes(include=["number"]).columns:
        missing_count = int(dataframe[column].isna().sum())
        if missing_count == 0:
            continue

        if strategy == "median":
            fill_value = dataframe[column].median()
        else:
            fill_value = dataframe[column].mean()

        if pd.notna(fill_value):
            dataframe[column] = dataframe[column].fillna(fill_value)
            filled_columns.append(column)

    return dataframe, filled_columns


def _fill_categorical_missing_values(
    dataframe: pd.DataFrame,
    strategy: Literal["none", "mode", "constant"],
    fill_value: str,
) -> tuple[pd.DataFrame, list[str]]:
    if strategy == "none":
        return dataframe, []

    filled_columns: list[str] = []
    categorical_columns = dataframe.select_dtypes(include=["object", "string", "category", "bool"]).columns
    for column in categorical_columns:
        missing_count = int(dataframe[column].isna().sum())
        if missing_count == 0:
            continue

        if strategy == "mode":
            mode_values = dataframe[column].mode(dropna=True)
            if mode_values.empty:
                chosen_fill = fill_value
            else:
                chosen_fill = mode_values.iloc[0]
        else:
            chosen_fill = fill_value

        dataframe[column] = dataframe[column].astype("object").fillna(chosen_fill)
        filled_columns.append(column)

    return dataframe, filled_columns


def clean_dataframe(dataframe: pd.DataFrame, settings: CleaningSettings) -> tuple[pd.DataFrame, dict[str, object]]:
    cleaned = dataframe.copy(deep=True)
    audit_messages: list[str] = []
    original_rows = int(cleaned.shape[0])
    original_missing_cells = int(cleaned.isna().sum().sum())
    rename_map: dict[str, str] = {}
    parsed_columns: list[str] = []
    invalid_date_rows_removed = 0
    numeric_filled_columns: list[str] = []
    categorical_filled_columns: list[str] = []

    if settings.normalize_column_names:
        cleaned, rename_map = normalize_dataframe_columns(cleaned)
        renamed_columns = {original: renamed for original, renamed in rename_map.items() if original != renamed}
        if renamed_columns:
            audit_messages.append(f"Renamed {len(renamed_columns)} column(s) to snake_case.")

    if settings.trim_text:
        cleaned, touched_columns = _trim_text_columns(cleaned)
        if touched_columns:
            audit_messages.append(f"Trimmed whitespace in {len(touched_columns)} text column(s).")

    if settings.parse_date_like_columns:
        cleaned, parsed_columns, invalid_rows_mask = _parse_date_like_columns(cleaned)
        if parsed_columns:
            audit_messages.append(f"Parsed {len(parsed_columns)} date-like column(s): {', '.join(parsed_columns)}.")

        if settings.drop_invalid_date_rows and invalid_rows_mask.any():
            invalid_date_rows_removed = int(invalid_rows_mask.sum())
            cleaned = cleaned.loc[~invalid_rows_mask].reset_index(drop=True)
            audit_messages.append(f"Removed {invalid_date_rows_removed} row(s) with invalid date value(s).")

    cleaned, numeric_filled_columns = _fill_numeric_missing_values(cleaned, settings.numeric_missing_strategy)
    if numeric_filled_columns:
        audit_messages.append(
            f"Filled numeric missing values with {settings.numeric_missing_strategy} in {len(numeric_filled_columns)} column(s)."
        )

    cleaned, categorical_filled_columns = _fill_categorical_missing_values(
        cleaned,
        settings.categorical_missing_strategy,
        settings.categorical_fill_value,
    )
    if categorical_filled_columns:
        fill_description = settings.categorical_missing_strategy
        if fill_description == "constant":
            fill_description = f'constant value "{settings.categorical_fill_value}"'
        audit_messages.append(f"Filled categorical missing values with {fill_description} in {len(categorical_filled_columns)} column(s).")

    rows_after_fill = int(cleaned.shape[0])
    duplicate_rows_removed = 0
    if settings.drop_duplicates:
        before_deduplication = int(cleaned.shape[0])
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        duplicate_rows_removed = before_deduplication - int(cleaned.shape[0])
        if duplicate_rows_removed > 0:
            audit_messages.append(f"Removed {duplicate_rows_removed} duplicate row(s).")

    cleaned_missing_cells = int(cleaned.isna().sum().sum())
    audit_report: dict[str, object] = {
        "messages": audit_messages,
        "rows_before": original_rows,
        "rows_after": int(cleaned.shape[0]),
        "missing_before": original_missing_cells,
        "missing_after": cleaned_missing_cells,
        "duplicate_rows_removed": duplicate_rows_removed,
        "invalid_date_rows_removed": invalid_date_rows_removed,
        "columns_renamed": {original: renamed for original, renamed in rename_map.items() if original != renamed},
        "parsed_columns": parsed_columns,
        "numeric_filled_columns": numeric_filled_columns,
        "categorical_filled_columns": categorical_filled_columns,
        "rows_after_fill": rows_after_fill,
    }
    return cleaned, audit_report
