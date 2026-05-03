from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pandas.api.types import is_datetime64_any_dtype


COLOR_PALETTE = ["#22d3ee", "#14b8a6", "#f59e0b", "#60a5fa", "#34d399", "#f97316"]


def _empty_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=16, color="#dbeafe"),
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return figure


def missing_values_figure(dataframe: pd.DataFrame) -> go.Figure:
    missing_counts = dataframe.isna().sum().sort_values(ascending=True)
    missing_counts = missing_counts[missing_counts > 0]
    if missing_counts.empty:
        return _empty_figure("No missing values detected in the selected dataset.")

    figure = px.bar(
        x=missing_counts.values,
        y=missing_counts.index,
        orientation="h",
        labels={"x": "Missing cells", "y": "Column"},
        title="Missing values by column",
    )
    figure.update_traces(marker_color=COLOR_PALETTE[0])
    figure.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20), height=420)
    return figure


def distribution_figure(dataframe: pd.DataFrame, column: str) -> go.Figure:
    if column not in dataframe.columns:
        return _empty_figure("Choose a numeric column to build a distribution chart.")

    series = pd.to_numeric(dataframe[column], errors="coerce").dropna()
    if series.empty:
        return _empty_figure("The selected column does not contain enough numeric data to visualize.")

    figure = px.histogram(
        series.to_frame(name=column),
        x=column,
        nbins=min(30, max(10, series.nunique())),
        title=f"Distribution of {column}",
        color_discrete_sequence=[COLOR_PALETTE[1]],
    )
    figure.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20), height=420)
    return figure


def category_counts_figure(dataframe: pd.DataFrame, column: str, max_categories: int = 12) -> go.Figure:
    if column not in dataframe.columns:
        return _empty_figure("Choose a categorical column to build a category chart.")

    series = dataframe[column].dropna().astype(str)
    counts = series.value_counts().head(max_categories)
    if counts.empty:
        return _empty_figure("The selected column does not contain enough categories to visualize.")

    figure = px.bar(
        x=counts.index.astype(str),
        y=counts.values,
        labels={"x": column, "y": "Count"},
        title=f"Top {len(counts)} categories in {column}",
        color_discrete_sequence=[COLOR_PALETTE[2]],
    )
    figure.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20), height=420)
    return figure


def pie_chart_figure(dataframe: pd.DataFrame, column: str, max_categories: int = 12) -> go.Figure:
    if column not in dataframe.columns:
        return _empty_figure("Choose a categorical column to build a pie chart.")

    series = dataframe[column].dropna().astype(str)
    counts = series.value_counts().head(max_categories)
    if counts.empty:
        return _empty_figure("The selected column does not contain enough categories to visualize.")

    figure = px.pie(
        names=counts.index.astype(str),
        values=counts.values,
        title=f"Category share in {column}",
        color_discrete_sequence=COLOR_PALETTE,
        hole=0.35,
    )
    figure.update_traces(textposition="inside", textinfo="percent+label")
    figure.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20), height=440)
    return figure


def scatter_figure(dataframe: pd.DataFrame, x_column: str, y_column: str, color_column: str | None = None) -> go.Figure:
    required_columns = [x_column, y_column]
    if color_column and color_column in dataframe.columns:
        required_columns.append(color_column)

    if not set(required_columns).issubset(dataframe.columns):
        return _empty_figure("Choose columns that exist in the current dataset.")

    subset = dataframe[required_columns].dropna()
    if subset.empty:
        return _empty_figure("The selected scatter plot columns do not contain enough complete data.")

    figure = px.scatter(
        subset,
        x=x_column,
        y=y_column,
        color=color_column if color_column in subset.columns else None,
        title=f"{y_column} vs {x_column}",
        opacity=0.75,
    )
    figure.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20), height=440)
    return figure


def correlation_heatmap_figure(dataframe: pd.DataFrame) -> go.Figure:
    numeric_dataframe = dataframe.select_dtypes(include=["number"])
    if numeric_dataframe.shape[1] < 2:
        return _empty_figure("At least two numeric columns are required for a correlation heatmap.")

    correlation_matrix = numeric_dataframe.corr()
    figure = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="Teal",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Numeric correlation heatmap",
    )
    figure.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20), height=520)
    return figure


def trend_figure(dataframe: pd.DataFrame, date_column: str, value_column: str) -> go.Figure:
    if date_column not in dataframe.columns or value_column not in dataframe.columns:
        return _empty_figure("Choose a date column and a numeric measure to build a trend chart.")

    if not is_datetime64_any_dtype(dataframe[date_column]):
        return _empty_figure("The selected date column must be parsed as a datetime value first.")

    subset = dataframe[[date_column, value_column]].dropna()
    if subset.empty:
        return _empty_figure("The selected trend chart does not have enough complete rows.")

    monthly_series = subset.set_index(date_column)[value_column].resample("M").sum().reset_index()
    if monthly_series.empty:
        return _empty_figure("The selected date column does not produce a trendable time series.")

    figure = px.line(
        monthly_series,
        x=date_column,
        y=value_column,
        markers=True,
        title=f"Monthly {value_column} trend",
        color_discrete_sequence=[COLOR_PALETTE[3]],
    )
    figure.update_traces(line=dict(width=3))
    figure.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=50, b=20), height=440)
    return figure
