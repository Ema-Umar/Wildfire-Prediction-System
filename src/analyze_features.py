
from pathlib import Path

import pandas as pd


def analyze_features() -> None:
    """Analyze numerical features, date coverage, and region-year distribution."""

    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "dataset" / "cleaned_wildfire.csv"

    dataframe = pd.read_csv(dataset_path)

    print("\n========== NUMERICAL FEATURE SUMMARY ==========")
    print(dataframe.describe().round(2).to_string())

    print("\n========== DATE COVERAGE ==========")
    dates = pd.to_datetime(dataframe["DATE"], errors="coerce")

    print(f"Earliest date: {dates.min()}")
    print(f"Latest date: {dates.max()}")
    print(f"Invalid dates: {dates.isna().sum()}")
    print("\n========== DATE YEARS BY REGION-YEAR ==========")

    date_years = pd.crosstab(
        dataframe["Region_Year"],
        dates.dt.year
    )

    print(date_years.to_string())

    print("\n========== DATE RANGE BY REGION-YEAR ==========")

    group_date_summary = dataframe.assign(
        Date_Year=dates.dt.year
    ).groupby("Region_Year")["Date_Year"].agg(
        ["min", "max", "nunique"]
    )

    print(group_date_summary.to_string())
    print("\n========== REGION-YEAR GROUPS ==========")
    print(dataframe["Region_Year"].value_counts().sort_index().to_string())

    print("\n========== FIRE DISTRIBUTION BY REGION-YEAR ==========")
    distribution = pd.crosstab(
        dataframe["Region_Year"],
        dataframe["Classes"]
    )

    print(distribution.to_string())


if __name__ == "__main__":
    analyze_features()
