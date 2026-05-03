# Data Cleaning and Analytics System

This workspace contains a Streamlit-based data cleaning and analytics app.

## Project Focus

- Support CSV and Excel uploads.
- Follow the workflow: Upload → Profile → Clean → Analyze → Visualize.
- Use pandas for data transformations, Plotly for charts, and Streamlit for the UI.
- Keep the code modular inside `data_cleaning_analytics/`.
- Prefer reusable helper functions for loading, profiling, cleaning, analysis, and visualization.

## Implementation Notes

- Preserve the current dark teal dashboard styling unless the user asks for a redesign.
- Keep data-cleaning behavior explicit and auditable.
- Keep the demo dataset messy enough to demonstrate profiling and cleaning.
- Maintain compatibility with Python 3.10.
