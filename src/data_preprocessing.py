
from pathlib import Path
import pandas as pd


# Find the project root automatically
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Original dataset location
DATASET_PATH = PROJECT_ROOT / "dataset" / "wildfire.xlsx"


def load_and_clean_data():
    """
    Load the original wildfire dataset and perform cleaning.
    Returns a cleaned Pandas DataFrame.
    """

    # 1. Load Excel dataset
    df = pd.read_excel(DATASET_PATH)

    # 2. Clean column names
    df.columns = df.columns.str.strip()

    # 3. Rename region column
    df = df.rename(columns={"Bejaia 2021": "Region_Year"})
    

    # 4. Clean region names (remove extra spaces)
    df["Region_Year"] = df["Region_Year"].str.strip()
    
    # 4. Clean class labels
    df["Classes"] = df["Classes"].str.strip().str.lower()

    # 5. Convert dates, including Excel serial dates
    def convert_date(value):
        if isinstance(value, (int, float)):
            return pd.Timestamp("1899-12-30") + pd.to_timedelta(
                value, unit="D"
            )
        return pd.to_datetime(value, errors="coerce")

    df["DATE"] = df["DATE"].apply(convert_date)

    # 6. Remove duplicate records
    df = df.drop_duplicates().reset_index(drop=True)

    return df


if __name__ == "__main__":

    data = load_and_clean_data()
    
    # Save the cleaned dataset
    output_path = PROJECT_ROOT / "dataset" / "cleaned_wildfire.csv"
    data.to_csv(output_path, index=False)

    print("\nCleaned dataset saved successfully!")
    print("Saved at:", output_path)
    print("Dataset loaded successfully!")
    print("Shape:", data.shape)

    print("\nClass distribution:")
    print(data["Classes"].value_counts())

    print("\nMissing values:")
    print(data.isnull().sum())
