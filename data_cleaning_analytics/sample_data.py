from __future__ import annotations

import numpy as np
import pandas as pd


def _messy_text(value: str) -> str:
    return f" {value.lower()} "


def build_demo_dataset(rows: int = 320, seed: int = 42) -> pd.DataFrame:
    """Build a realistic but intentionally messy sales-style dataset."""

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=rows, freq="D")

    regions = ["North America", "Europe", "Asia Pacific", "Latin America", "Middle East & Africa"]
    segments = ["Enterprise", "Mid-Market", "Small Business", "Consumer"]
    categories = ["Software", "Hardware", "Services", "Accessories"]
    channels = ["Direct", "Partner", "Online", "Reseller"]

    units_sold = rng.integers(1, 25, size=rows)
    unit_price = rng.uniform(25, 500, size=rows).round(2)
    discount_rate = rng.choice([0.0, 0.05, 0.1, 0.15, 0.2], size=rows, p=[0.3, 0.2, 0.2, 0.2, 0.1])
    customer_rating = rng.choice([1, 2, 3, 4, 5], size=rows, p=[0.06, 0.12, 0.22, 0.34, 0.26])

    formatted_dates = [date.strftime("%Y-%m-%d") if index % 3 else date.strftime("%m/%d/%Y") for index, date in enumerate(dates)]

    dataset = pd.DataFrame(
        {
            "Order ID": [f"ORD-{100000 + index:06d}" for index in range(rows)],
            "Customer Segment": rng.choice(segments, size=rows),
            "Region": rng.choice(regions, size=rows),
            "Product Category": rng.choice(categories, size=rows),
            "Order Date": formatted_dates,
            "Units Sold": units_sold,
            "Unit Price": unit_price,
            "Discount Rate": discount_rate,
            "Customer Rating": customer_rating,
            "Sales Channel": rng.choice(channels, size=rows),
        }
    )

    dataset["Revenue"] = (dataset["Units Sold"] * dataset["Unit Price"] * (1 - dataset["Discount Rate"])).round(2)
    dataset["Profit Margin"] = rng.uniform(0.12, 0.38, size=rows).round(3)

    text_noise_indices = rng.choice(dataset.index, size=max(1, rows // 12), replace=False)
    category_noise_indices = rng.choice(dataset.index, size=max(1, rows // 14), replace=False)
    channel_noise_indices = rng.choice(dataset.index, size=max(1, rows // 16), replace=False)

    dataset.loc[text_noise_indices, "Region"] = dataset.loc[text_noise_indices, "Region"].map(lambda value: value.upper())
    dataset.loc[category_noise_indices, "Product Category"] = dataset.loc[category_noise_indices, "Product Category"].map(_messy_text)
    dataset.loc[channel_noise_indices, "Sales Channel"] = dataset.loc[channel_noise_indices, "Sales Channel"].map(lambda value: f"  {value}  ")

    missing_plan = {
        "Discount Rate": max(1, rows // 10),
        "Sales Channel": max(1, rows // 14),
        "Customer Rating": max(1, rows // 12),
        "Region": max(1, rows // 18),
        "Order Date": max(1, rows // 20),
    }
    for column, count in missing_plan.items():
        missing_indices = rng.choice(dataset.index, size=count, replace=False)
        dataset.loc[missing_indices, column] = np.nan

    duplicate_rows = dataset.sample(n=max(5, rows // 20), random_state=seed)
    noisy_dataset = pd.concat([dataset, duplicate_rows], ignore_index=True)
    return noisy_dataset.sample(frac=1.0, random_state=seed).reset_index(drop=True)
