
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "wildfire_model.joblib"
DATASET_PATH = PROJECT_ROOT / "dataset" / "cleaned_wildfire.csv"


def verify_saved_model():
    """
    Load the saved model and verify that it can predict wildfire classes.

    Returns:
        None. Prints the verification results.
    """
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    feature_names = artifact["feature_names"]

    dataset = pd.read_csv(DATASET_PATH)

    sample_input = dataset[feature_names].head(5)

    predictions = model.predict(sample_input)
    probabilities = model.predict_proba(sample_input)

    print("Model loaded successfully!")
    print("Features:", feature_names)
    print("Classes:", artifact["class_names"])
    print("\nPredictions:")
    print(predictions)
    print("\nProbabilities:")
    print(probabilities)

    assert len(predictions) == 5
    assert len(feature_names) == 9

    print("\nMODEL VERIFICATION PASSED!")


if __name__ == "__main__":
    verify_saved_model()
