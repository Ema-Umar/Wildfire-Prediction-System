
from pathlib import Path

import pandas as pd


def inspect_dataset() -> None:
    """Load and inspect the cleaned wildfire dataset."""

    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "dataset" / "cleaned_wildfire.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    dataframe = pd.read_csv(dataset_path)

    print("\n========== DATASET SHAPE ==========")
    print(dataframe.shape)

    print("\n========== COLUMN NAMES ==========")
    print(dataframe.columns.tolist())

    print("\n========== DATA TYPES ==========")
    print(dataframe.dtypes)

    print("\n========== FIRST FIVE ROWS ==========")
    print(dataframe.head())

    print("\n========== MISSING VALUES ==========")
    print(dataframe.isnull().sum())

    print("\n========== TARGET DISTRIBUTION ==========")
    if "Classes" in dataframe.columns:
        print(dataframe["Classes"].value_counts(dropna=False))
        print("\nTarget percentages:")
        print(dataframe["Classes"].value_counts(normalize=True) * 100)
    else:
        print("Target column 'Classes' was not found.")


if __name__ == "__main__":
    inspect_dataset()
