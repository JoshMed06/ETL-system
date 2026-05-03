from __future__ import annotations

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype


def _empty_table(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def _numeric_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = dataframe.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_columns:
        return _empty_table(["count", "mean", "std", "min", "25%", "50%", "75%", "max"])
    return dataframe[numeric_columns].describe().T.round(3)


def _top_correlations(dataframe: pd.DataFrame, limit: int = 8) -> pd.DataFrame:
    numeric_columns = dataframe.select_dtypes(include=["number"]).columns.tolist()
    if len(numeric_columns) < 2:
        return _empty_table(["feature_a", "feature_b", "correlation"])

    correlation_matrix = dataframe[numeric_columns].corr()
    rows: list[dict[str, object]] = []
    for index, feature_a in enumerate(correlation_matrix.columns):
        for feature_b in correlation_matrix.columns[index + 1 :]:
            value = correlation_matrix.loc[feature_a, feature_b]
            if pd.notna(value):
                rows.append(
                    {
                        "feature_a": feature_a,
                        "feature_b": feature_b,
                        "correlation": round(float(value), 3),
                        "abs_correlation": abs(float(value)),
                    }
                )

    if not rows:
        return _empty_table(["feature_a", "feature_b", "correlation"])

    return (
        pd.DataFrame(rows)
        .sort_values("abs_correlation", ascending=False)
        .head(limit)
        .drop(columns=["abs_correlation"])
        .reset_index(drop=True)
    )


def _outlier_report(dataframe: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = dataframe.select_dtypes(include=["number"]).columns.tolist()
    rows: list[dict[str, object]] = []

    for column in numeric_columns:
        series = dataframe[column].dropna()
        if series.empty:
            continue

        lower_quartile = series.quantile(0.25)
        upper_quartile = series.quantile(0.75)
        interquartile_range = upper_quartile - lower_quartile
        if pd.isna(interquartile_range) or interquartile_range == 0:
            outlier_count = 0
        else:
            lower_bound = lower_quartile - 1.5 * interquartile_range
            upper_bound = upper_quartile + 1.5 * interquartile_range
            outlier_count = int(((series < lower_bound) | (series > upper_bound)).sum())

        rows.append(
            {
                "column": column,
                "outlier_count": outlier_count,
                "outlier_pct": round((outlier_count / len(series)) * 100, 2),
            }
        )

    if not rows:
        return _empty_table(["column", "outlier_count", "outlier_pct"])

    return pd.DataFrame(rows).sort_values("outlier_count", ascending=False).reset_index(drop=True)


def _domain_tables(dataframe: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    columns = set(dataframe.columns)

    if {"region", "revenue"}.issubset(columns):
        revenue_by_region = (
            dataframe.groupby("region", dropna=False, as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
        )
        tables["Revenue by region"] = revenue_by_region.reset_index(drop=True)

    if {"product_category", "revenue"}.issubset(columns):
        revenue_by_category = (
            dataframe.groupby("product_category", dropna=False, as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
        )
        tables["Revenue by product category"] = revenue_by_category.reset_index(drop=True)

    if {"customer_segment", "customer_rating"}.issubset(columns):
        segment_satisfaction = (
            dataframe.groupby("customer_segment", dropna=False, as_index=False)["customer_rating"].mean().sort_values("customer_rating", ascending=False)
        )
        tables["Average rating by customer segment"] = segment_satisfaction.reset_index(drop=True)

    if {"sales_channel", "revenue"}.issubset(columns):
        revenue_by_channel = (
            dataframe.groupby("sales_channel", dropna=False, as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
        )
        tables["Revenue by sales channel"] = revenue_by_channel.reset_index(drop=True)

    if "order_date" in columns and is_datetime64_any_dtype(dataframe["order_date"]) and "revenue" in columns:
        monthly_revenue = (
            dataframe.dropna(subset=["order_date"]).set_index("order_date")["revenue"].resample("M").sum().reset_index()
        )
        monthly_revenue.columns = ["order_date", "revenue"]
        tables["Monthly revenue"] = monthly_revenue

    return tables


def _headline_insights(dataframe: pd.DataFrame, correlations: pd.DataFrame, domain_tables: dict[str, pd.DataFrame]) -> list[str]:
    insights: list[str] = []

    missing_columns = dataframe.columns[dataframe.isna().any()].tolist()
    if missing_columns:
        insights.append(
            f"{len(missing_columns)} column(s) still contain missing values; the most incomplete field is {missing_columns[0]}."
        )
    else:
        insights.append("No missing values remain after cleaning.")

    numeric_columns = dataframe.select_dtypes(include=["number"]).columns.tolist()
    if numeric_columns:
        variability = dataframe[numeric_columns].std(numeric_only=True).sort_values(ascending=False)
        if not variability.empty:
            insights.append(f"{variability.index[0]} shows the widest spread among numeric fields.")

    if not correlations.empty:
        strongest = correlations.iloc[0]
        insights.append(
            f"Strongest numeric relationship: {strongest['feature_a']} vs {strongest['feature_b']} ({strongest['correlation']:.2f})."
        )

    for table_name, table in domain_tables.items():
        if table.empty:
            continue
        top_row = table.iloc[0]
        if table_name == "Revenue by region" and "region" in table.columns:
            insights.append(f"{top_row['region']} generates the highest total revenue at {top_row['revenue']:,.2f}.")
        elif table_name == "Revenue by product category" and "product_category" in table.columns:
            insights.append(f"{top_row['product_category']} leads product revenue at {top_row['revenue']:,.2f}.")
        elif table_name == "Average rating by customer segment" and "customer_segment" in table.columns:
            insights.append(f"{top_row['customer_segment']} has the strongest average customer rating at {top_row['customer_rating']:.2f}.")
        elif table_name == "Revenue by sales channel" and "sales_channel" in table.columns:
            insights.append(f"{top_row['sales_channel']} is the top sales channel with {top_row['revenue']:,.2f} in revenue.")
        elif table_name == "Monthly revenue" and "order_date" in table.columns:
            insights.append(f"Peak monthly revenue appears in {top_row['order_date'].date()} with {top_row['revenue']:,.2f}.")

    return insights[:8]


def build_analysis_report(dataframe: pd.DataFrame) -> dict[str, object]:
    numeric_summary = _numeric_summary(dataframe)
    correlations = _top_correlations(dataframe)
    outliers = _outlier_report(dataframe)
    domain_tables = _domain_tables(dataframe)
    insights = _headline_insights(dataframe, correlations, domain_tables)

    if "order_date" in dataframe.columns and is_datetime64_any_dtype(dataframe["order_date"]):
        non_null_dates = dataframe["order_date"].dropna()
        if not non_null_dates.empty:
            insights.append(
                f"The dataset spans from {non_null_dates.min().date()} to {non_null_dates.max().date()} across {non_null_dates.dt.to_period('M').nunique()} monthly buckets."
            )

    return {
        "numeric_summary": numeric_summary,
        "top_correlations": correlations,
        "outlier_report": outliers,
        "domain_tables": domain_tables,
        "headline_insights": insights,
    }
