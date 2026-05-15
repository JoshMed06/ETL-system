from __future__ import annotations

from numbers import Number

import pandas as pd
import streamlit as st

from data_cleaning_analytics.analysis import build_analysis_report
from data_cleaning_analytics.cleaning import CleaningSettings, clean_dataframe
from data_cleaning_analytics.io import dataframe_to_csv_bytes, load_tabular_file
from data_cleaning_analytics.profiling import build_profile
from data_cleaning_analytics.visualization import (
    category_counts_figure,
    correlation_heatmap_figure,
    distribution_figure,
    missing_values_figure,
    pie_chart_figure,
    scatter_figure,
    trend_figure,
)

st.set_page_config(
    page_title="Data Cleaning and Analytics System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(20, 184, 166, 0.15), transparent 28%),
                radial-gradient(circle at top right, rgba(96, 165, 250, 0.12), transparent 24%),
                linear-gradient(135deg, #07111f 0%, #0f172a 45%, #111827 100%);
            color: #e5eef9;
        }
        [data-testid="stSidebar"] {
            background: rgba(2, 6, 23, 0.94);
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        .hero-panel {
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(15, 23, 42, 0.78);
            border-radius: 24px;
            padding: 1.5rem 1.6rem;
            box-shadow: 0 18px 50px rgba(2, 8, 23, 0.38);
            margin-bottom: 1rem;
        }
        .workflow-pill {
            display: inline-block;
            padding: 0.35rem 0.8rem;
            border-radius: 999px;
            background: rgba(20, 184, 166, 0.14);
            color: #99f6e4;
            font-size: 0.82rem;
            margin-bottom: 0.75rem;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }
        .workflow-step {
            border: 1px solid rgba(148, 163, 184, 0.18);
            background: rgba(15, 23, 42, 0.72);
            border-radius: 16px;
            padding: 0.9rem 0.95rem;
            height: 100%;
        }
        .workflow-step h4 {
            margin: 0.25rem 0 0.35rem;
            color: #f8fafc;
        }
        .workflow-step p {
            margin: 0;
            color: #cbd5e1;
            font-size: 0.92rem;
            line-height: 1.45;
        }
        .workflow-step .step-index {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.7rem;
            height: 1.7rem;
            border-radius: 999px;
            background: rgba(20, 184, 166, 0.16);
            color: #99f6e4;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .panel-card {
            border: 1px solid rgba(148, 163, 184, 0.18);
            background: rgba(15, 23, 42, 0.68);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            margin-bottom: 1rem;
        }
        .panel-card h3 {
            margin-top: 0;
        }
        .stMetric {
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.18);
            padding: 0.75rem 1rem;
            border-radius: 18px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(source_name: str) -> None:
    st.markdown(
        f"""
        <div class="hero-panel">
            <div class="workflow-pill">Upload → Profile → Clean → Analyze → Visualize</div>
            <h1>Data Cleaning and Analytics System</h1>
            <p>
                Upload a CSV or Excel file, inspect the raw data, apply cleaning rules, analyze the cleaned dataset,
                and turn the result into an interactive dashboard. Current source: <strong>{source_name}</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workflow_summary() -> None:
    st.subheader("Workflow")
    step_columns = st.columns(5)
    steps = [
        ("Upload", "Select a CSV or Excel file in the sidebar to start."),
        ("Profile", "Review the raw dataset before any cleaning rules run."),
        ("Clean", "Apply the sidebar settings and inspect the audit trail."),
        ("Analyze", "Generate insights from the cleaned dataset."),
        ("Visualize", "Build charts from the cleaned data."),
    ]

    for index, (column, (title, description)) in enumerate(zip(step_columns, steps), start=1):
        column.markdown(
            f"""
            <div class="workflow-step">
                <span class="step-index">{index}</span>
                <h4>{title}</h4>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def load_dataset_from_sidebar() -> tuple[pd.DataFrame | None, str]:
    st.sidebar.header("Upload")
    uploaded_file = st.sidebar.file_uploader("Upload a CSV or Excel file", type=["csv", "xls", "xlsx"])
    if uploaded_file is None:
        return None, "No file uploaded yet"

    try:
        raw_dataframe = load_tabular_file(uploaded_file)
    except Exception as error:
        st.sidebar.error(f"Could not read the selected file: {error}")
        return None, "Upload failed"

    return raw_dataframe, uploaded_file.name


def build_cleaning_settings_from_sidebar() -> CleaningSettings:
    st.sidebar.header("Cleaning settings")
    normalize_column_names = st.sidebar.checkbox("Normalize column names", value=True)
    trim_text = st.sidebar.checkbox("Trim whitespace in text columns", value=True)
    parse_date_like_columns = st.sidebar.checkbox("Parse date-like columns", value=True)
    drop_duplicates = st.sidebar.checkbox("Drop duplicate rows", value=True)

    numeric_strategy_choice = st.sidebar.selectbox("Fill numeric missing values", ["Median", "Mean", "Leave missing"], index=0)
    categorical_strategy_choice = st.sidebar.selectbox(
        "Fill categorical missing values",
        ["Mode", "Constant value", "Leave missing"],
        index=0,
    )
    categorical_fill_value = st.sidebar.text_input("Constant categorical fill value", value="Unknown")

    numeric_strategy_map = {"Median": "median", "Mean": "mean", "Leave missing": "none"}
    categorical_strategy_map = {"Mode": "mode", "Constant value": "constant", "Leave missing": "none"}

    return CleaningSettings(
        normalize_column_names=normalize_column_names,
        trim_text=trim_text,
        parse_date_like_columns=parse_date_like_columns,
        drop_duplicates=drop_duplicates,
        numeric_missing_strategy=numeric_strategy_map[numeric_strategy_choice],
        categorical_missing_strategy=categorical_strategy_map[categorical_strategy_choice],
        categorical_fill_value=categorical_fill_value,
    )


def render_metric_row(labels_and_values: list[tuple[str, str]]) -> None:
    columns = st.columns(len(labels_and_values))
    for column, (label, value) in zip(columns, labels_and_values):
        column.metric(label, value)


def render_data_table(title: str, dataframe: pd.DataFrame, height: int = 300) -> None:
    st.markdown(f"<div class='panel-card'><h3>{title}</h3></div>", unsafe_allow_html=True)
    st.dataframe(dataframe, use_container_width=True, height=height)


def render_bullet_list(items: list[str]) -> None:
    if not items:
        st.info("No additional insights were generated for this dataset.")
        return
    for item in items:
        st.markdown(f"- {item}")


def _format_display_value(value: object) -> str:
    if pd.isna(value):
        return "Missing"
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ")
    return str(value)


def _values_match(original_value: object, cleaned_value: object) -> bool:
    if pd.isna(original_value) and pd.isna(cleaned_value):
        return True
    if isinstance(original_value, Number) and isinstance(cleaned_value, Number) and not isinstance(original_value, bool) and not isinstance(cleaned_value, bool):
        return float(original_value) == float(cleaned_value)
    return _format_display_value(original_value) == _format_display_value(cleaned_value)


def build_change_log(raw_dataframe: pd.DataFrame, cleaned_dataframe: pd.DataFrame, rename_map: dict[str, str], limit: int = 120) -> pd.DataFrame:
    aligned_raw = raw_dataframe.rename(columns=rename_map)
    common_columns = [column for column in cleaned_dataframe.columns if column in aligned_raw.columns]
    if not common_columns:
        return pd.DataFrame(columns=["row", "column", "original_value", "cleaned_value", "change_reason"])

    raw_slice = aligned_raw[common_columns].reset_index(drop=True)
    cleaned_slice = cleaned_dataframe[common_columns].reset_index(drop=True)
    shared_rows = min(len(raw_slice), len(cleaned_slice))

    rows: list[dict[str, object]] = []
    for row_index in range(shared_rows):
        raw_row = raw_slice.iloc[row_index]
        cleaned_row = cleaned_slice.iloc[row_index]
        for column in common_columns:
            original_value = raw_row[column]
            cleaned_value = cleaned_row[column]
            if _values_match(original_value, cleaned_value):
                continue

            if pd.isna(original_value) and not pd.isna(cleaned_value):
                change_reason = "filled missing value"
            elif not pd.isna(original_value) and pd.isna(cleaned_value):
                change_reason = "removed invalid value"
            else:
                change_reason = "standardized value"

            rows.append(
                {
                    "row": row_index + 1,
                    "column": column,
                    "original_value": _format_display_value(original_value),
                    "cleaned_value": _format_display_value(cleaned_value),
                    "change_reason": change_reason,
                }
            )
            if len(rows) >= limit:
                return pd.DataFrame(rows)

    return pd.DataFrame(rows)


def render_change_log(dataframe: pd.DataFrame, height: int = 340) -> None:
    if dataframe.empty:
        st.info("No cell-level changes were detected in the overlapping rows.")
        return

    def highlight_changes(row: pd.Series) -> list[str]:
        highlight = "background-color: rgba(34, 211, 238, 0.12)"
        return [highlight if column in {"original_value", "cleaned_value"} else "" for column in row.index]

    st.dataframe(dataframe.style.apply(highlight_changes, axis=1), use_container_width=True, height=height)


def main() -> None:
    apply_theme()
    raw_dataframe, source_name = load_dataset_from_sidebar()

    render_hero(source_name)
    render_workflow_summary()
    if raw_dataframe is None:
        st.info("Upload a CSV or Excel file in the sidebar to start the workflow.")
        st.stop()

    cleaning_settings = build_cleaning_settings_from_sidebar()
    cleaned_dataframe, audit_report = clean_dataframe(raw_dataframe, cleaning_settings)
    raw_profile = build_profile(raw_dataframe)
    cleaned_profile = build_profile(cleaned_dataframe)
    analysis_report = build_analysis_report(cleaned_dataframe)

    render_metric_row(
        [
            ("Rows", f"{raw_dataframe.shape[0]:,}"),
            ("Columns", f"{raw_dataframe.shape[1]:,}"),
            ("Missing cells", f"{int(raw_dataframe.isna().sum().sum()):,}"),
            ("Duplicate rows", f"{int(raw_dataframe.duplicated().sum()):,}"),
        ]
    )

    profile_tab, clean_tab, analyze_tab, visualize_tab = st.tabs(["Profile", "Clean", "Analyze", "Visualize"])

    with profile_tab:
        st.subheader("Raw data profile")
        profile_summary_columns = st.columns(3)
        profile_summary_columns[0].metric("Detected numeric columns", f"{len(raw_profile['numeric_columns'])}")
        profile_summary_columns[1].metric("Detected categorical columns", f"{len(raw_profile['categorical_columns'])}")
        profile_summary_columns[2].metric("Detected datetime columns", f"{len(raw_profile['datetime_columns'])}")

        table_columns = st.columns([1.15, 0.85])
        with table_columns[0]:
            render_data_table("Column overview", raw_profile["column_summary"], height=360)
        with table_columns[1]:
            render_data_table("Missing columns", raw_profile["missing_summary"], height=360)

        summary_columns = st.columns(2)
        with summary_columns[0]:
            render_data_table("Numeric summary", raw_profile["numeric_summary"], height=300)
        with summary_columns[1]:
            render_data_table("Categorical summary", raw_profile["categorical_summary"], height=300)

        if not raw_profile["datetime_summary"].empty:
            render_data_table("Datetime summary", raw_profile["datetime_summary"], height=220)

        st.subheader("Raw dataset before cleaning")
        st.caption("This is the full dataset loaded into the app before any cleaning rules are applied.")
        st.dataframe(raw_dataframe, use_container_width=True)
        st.plotly_chart(missing_values_figure(raw_dataframe), use_container_width=True)

    with clean_tab:
        st.subheader("Cleaning audit")
        render_metric_row(
            [
                ("Rows before", f"{audit_report['rows_before']:,}"),
                ("Rows after", f"{audit_report['rows_after']:,}"),
                ("Missing before", f"{audit_report['missing_before']:,}"),
                ("Missing after", f"{audit_report['missing_after']:,}"),
            ]
        )

        if audit_report["duplicate_rows_removed"] or audit_report["invalid_date_rows_removed"]:
            render_metric_row(
                [
                    ("Duplicate rows removed", f"{audit_report['duplicate_rows_removed']:,}"),
                    ("Invalid rows removed", f"{audit_report['invalid_date_rows_removed']:,}"),
                ]
            )

        if audit_report["columns_renamed"]:
            renamed_frame = pd.DataFrame(
                sorted(audit_report["columns_renamed"].items()),
                columns=["original_name", "cleaned_name"],
            )
            render_data_table("Column rename map", renamed_frame, height=220)

        if audit_report["messages"]:
            st.markdown("<div class='panel-card'><h3>Applied actions</h3></div>", unsafe_allow_html=True)
            render_bullet_list(list(audit_report["messages"]))
        else:
            st.info("No automatic cleaning changes were required for the selected settings.")

        cleaned_summary_columns = st.columns(2)
        with cleaned_summary_columns[0]:
            render_data_table("Cleaned preview", cleaned_profile["sample"], height=320)
        with cleaned_summary_columns[1]:
            render_data_table("Cleaned column overview", cleaned_profile["column_summary"], height=320)

        st.markdown("<div class='panel-card'><h3>Original vs cleaned comparison</h3></div>", unsafe_allow_html=True)
        comparison_columns = st.columns(2)
        with comparison_columns[0]:
            render_data_table("Original sample", raw_profile["sample"], height=280)
        with comparison_columns[1]:
            render_data_table("Cleaned sample", cleaned_profile["sample"], height=280)

        change_log = build_change_log(raw_dataframe, cleaned_dataframe, audit_report["columns_renamed"])
        if not change_log.empty:
            change_summary = (
                change_log.groupby("column", as_index=False)
                .size()
                .rename(columns={"size": "changed_cells"})
                .sort_values("changed_cells", ascending=False)
                .head(12)
                .reset_index(drop=True)
            )
            summary_and_log = st.columns([0.9, 1.1])
            with summary_and_log[0]:
                render_data_table("Columns with most changes", change_summary, height=260)
            with summary_and_log[1]:
                render_change_log(change_log, height=260)
            st.caption(
                "The comparison log aligns surviving rows after cleaning, then highlights cells whose values changed during the cleanup pass."
            )
        else:
            st.info("No overlapping row-level value changes were detected after cleaning.")

        csv_bytes = dataframe_to_csv_bytes(cleaned_dataframe)
        st.download_button(
            label="Download cleaned CSV",
            data=csv_bytes,
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with analyze_tab:
        st.subheader("Headline insights")
        render_bullet_list(list(analysis_report["headline_insights"]))

        frequency_source = (
            cleaned_profile["categorical_summary"][["column", "top_value", "top_count", "top_share_pct", "unique_values"]]
            if not cleaned_profile["categorical_summary"].empty
            else cleaned_profile["categorical_summary"]
        )

        if not frequency_source.empty:
            render_data_table("Most frequent values", frequency_source, height=260)

        insight_columns = st.columns(2)
        with insight_columns[0]:
            render_data_table("Numeric summary", analysis_report["numeric_summary"], height=320)
        with insight_columns[1]:
            render_data_table("Outlier report", analysis_report["outlier_report"], height=320)

        if not analysis_report["top_correlations"].empty:
            render_data_table("Top correlations", analysis_report["top_correlations"], height=240)

        if analysis_report["domain_tables"]:
            st.subheader("Domain-specific tables")
            for title, table in analysis_report["domain_tables"].items():
                render_data_table(title, table, height=260)

    with visualize_tab:
        st.subheader("Interactive dashboard")

        numeric_columns = cleaned_dataframe.select_dtypes(include=["number"]).columns.tolist()
        categorical_columns = cleaned_dataframe.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
        datetime_columns = cleaned_dataframe.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()

        chart_mode = st.selectbox(
            "Choose a chart",
            [
                "Bar chart",
                "Line chart",
                "Pie chart",
                "Missing values",
                "Correlation heatmap",
                "Numeric distribution",
                "Scatter plot",
            ],
        )

        if chart_mode == "Bar chart":
            if not categorical_columns:
                st.info("No categorical columns are available for a bar chart.")
            else:
                selected_bar_column = st.selectbox("Categorical column", categorical_columns, key="bar_chart_column")
                st.plotly_chart(category_counts_figure(cleaned_dataframe, selected_bar_column), use_container_width=True)
        elif chart_mode == "Line chart":
            if not datetime_columns:
                st.info("No datetime columns are available for a line chart. Enable date parsing or upload a dataset with dates.")
            elif not numeric_columns:
                st.info("At least one numeric measure is needed for a line chart.")
            else:
                trend_columns = st.columns(2)
                date_column = trend_columns[0].selectbox("Date column", datetime_columns)
                value_column = trend_columns[1].selectbox("Value column", numeric_columns)
                st.plotly_chart(trend_figure(cleaned_dataframe, date_column, value_column), use_container_width=True)
        elif chart_mode == "Pie chart":
            if not categorical_columns:
                st.info("No categorical columns are available for a pie chart.")
            else:
                selected_pie_column = st.selectbox("Categorical column", categorical_columns, key="pie_chart_column")
                st.plotly_chart(pie_chart_figure(cleaned_dataframe, selected_pie_column), use_container_width=True)
        elif chart_mode == "Missing values":
            st.plotly_chart(missing_values_figure(cleaned_dataframe), use_container_width=True)
        elif chart_mode == "Correlation heatmap":
            st.plotly_chart(correlation_heatmap_figure(cleaned_dataframe), use_container_width=True)
        elif chart_mode == "Numeric distribution":
            if not numeric_columns:
                st.info("No numeric columns are available for a distribution chart.")
            else:
                selected_numeric_column = st.selectbox("Numeric column", numeric_columns)
                st.plotly_chart(distribution_figure(cleaned_dataframe, selected_numeric_column), use_container_width=True)
        elif chart_mode == "Category counts":
            if not categorical_columns:
                st.info("No categorical columns are available for a category chart.")
            else:
                selected_category_column = st.selectbox("Categorical column", categorical_columns)
                st.plotly_chart(category_counts_figure(cleaned_dataframe, selected_category_column), use_container_width=True)
        elif chart_mode == "Scatter plot":
            if len(numeric_columns) < 2:
                st.info("At least two numeric columns are needed for a scatter plot.")
            else:
                scatter_columns = st.columns(3)
                x_column = scatter_columns[0].selectbox("X axis", numeric_columns, index=0)
                y_column = scatter_columns[1].selectbox("Y axis", numeric_columns, index=min(1, len(numeric_columns) - 1))
                color_choices = ["None"] + categorical_columns
                color_column = scatter_columns[2].selectbox("Color by", color_choices)
                st.plotly_chart(
                    scatter_figure(cleaned_dataframe, x_column, y_column, None if color_column == "None" else color_column),
                    use_container_width=True,
                )

        st.markdown("<div class='panel-card'><h3>Dashboard snapshot</h3></div>", unsafe_allow_html=True)
        snapshot_columns = st.columns(2)
        with snapshot_columns[0]:
            st.plotly_chart(missing_values_figure(cleaned_dataframe), use_container_width=True)
        with snapshot_columns[1]:
            st.plotly_chart(correlation_heatmap_figure(cleaned_dataframe), use_container_width=True)

        st.caption(
            "The dashboard updates from the current dataset and cleaning settings."
        )


if __name__ == "__main__":
    main()
