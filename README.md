# Data Cleaning and Analytics System

A Streamlit-based analytics workspace for uploading raw tabular datasets, profiling data quality, cleaning messy fields, and exploring interactive visualizations.

## Workflow

`Upload → Profile → Clean → Analyze → Visualize`

## What This Project Does

- Loads CSV and Excel datasets
- Profiles missing values, data types, duplicates, and uniqueness
- Normalizes column names, trims text, parses date-like columns, filters invalid date rows, and fills missing values
- Generates summary insights, correlation checks, and outlier reports
- Shows original vs cleaned data with a highlighted comparison log
- Renders interactive Plotly bar, line, pie, scatter, and correlation views
- Ships with a built-in demo dataset so the workflow works immediately
- Surfaces frequent categorical values to support quick interpretation

## Getting Started

1. Create a virtual environment.
2. Install dependencies.
3. Launch the app.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

- `app.py` - Streamlit entrypoint and UI workflow
- `data_cleaning_analytics/cleaning.py` - cleaning rules and audit trail
- `data_cleaning_analytics/profiling.py` - dataset profiling helpers
- `data_cleaning_analytics/analysis.py` - insight and anomaly summaries
- `data_cleaning_analytics/visualization.py` - Plotly chart builders
- `data_cleaning_analytics/sample_data.py` - generated demo dataset with intentional data quality issues
- `data_cleaning_analytics/io.py` - CSV and Excel loading helpers

## Notes

- Excel uploads require `openpyxl`.
- The demo dataset includes duplicated rows, missing values, inconsistent text, and mixed date formats to simulate a real workflow.
- The cleaning panel can be adjusted in the sidebar without modifying code.
