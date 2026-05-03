from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xls", ".xlsx"}


def load_tabular_file(uploaded_file) -> pd.DataFrame:
    """Load a CSV or Excel file from a Streamlit upload widget."""

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Please upload a CSV or Excel file.")

    file_bytes = uploaded_file.getvalue()
    if suffix == ".csv":
        return pd.read_csv(BytesIO(file_bytes))

    return pd.read_excel(BytesIO(file_bytes), engine="openpyxl")


def dataframe_to_csv_bytes(dataframe: pd.DataFrame) -> bytes:
    return dataframe.to_csv(index=False).encode("utf-8")
