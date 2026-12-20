from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

# Locate the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load the cleaned dataset prepared during preprocessing.
DATASET_PATH = PROJECT_ROOT / "dataset" / "cleaned_wildfire.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(df.head())

# Define the input features used for prediction.
FEATURES = [
    "Temperature",
    "Ws",
    "Rain",
    "RH",
    "FFMC",
    "DMC",
    "DC",
    "ISI",
    "BUI",
    "FWI"
]

# Separate input variables from the target variable.
X = df[FEATURES]
y = df["Classes"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())


from sklearn.model_selection import train_test_split

# Divide the dataset into training and testing sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Create training and testing datasets without the FWI feature.
X_train_without_fwi = X_train.drop(columns=["FWI"])
X_test_without_fwi = X_test.drop(columns=["FWI"])

print("\n========== DATA WITHOUT FWI ==========")
print("Training features:", X_train_without_fwi.shape)
print("Testing features:", X_test_without_fwi.shape)


print("\n========== DATA SPLIT ==========")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

# Create a pipeline that scales features before training Logistic Regression.
logistic_model = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model using only the training data.
logistic_model.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully!")


# Predict wildfire occurrence using unseen test data.
y_pred = logistic_model.predict(X_test)

print("\n========== MODEL PREDICTIONS ==========")
print("Actual values:")
print(y_test.head(10).tolist())

print("\nPredicted values:")
print(y_pred[:10].tolist())


# Evaluate predictions against the actual test labels.
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="fire"
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="fire"
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="fire"
)

print("\n========== MODEL EVALUATION ==========")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))


# Show the number of correct and incorrect predictions for each class.
matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=["fire", "not fire"]
)

print("\n========== CONFUSION MATRIX ==========")
print(matrix)








# Create a Decision Tree model with a limited depth.
decision_tree_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

# Train the model using the same training data.
decision_tree_model.fit(X_train, y_train)

print("\nDecision Tree model trained successfully!")


# Predict wildfire occurrence using unseen test data.
tree_predictions = decision_tree_model.predict(X_test)

print("\n========== DECISION TREE PREDICTIONS ==========")
print("Actual values:")
print(y_test.head(10).tolist())

print("\nPredicted values:")
print(tree_predictions[:10].tolist())



# Calculate evaluation metrics for the Decision Tree model.
tree_accuracy = accuracy_score(y_test, tree_predictions)

tree_precision = precision_score(
    y_test,
    tree_predictions,
    pos_label="fire"
)

tree_recall = recall_score(
    y_test,
    tree_predictions,
    pos_label="fire"
)

tree_f1 = f1_score(
    y_test,
    tree_predictions,
    pos_label="fire"
)

print("\n========== DECISION TREE EVALUATION ==========")
print(f"Accuracy:  {tree_accuracy:.4f}")
print(f"Precision: {tree_precision:.4f}")
print(f"Recall:    {tree_recall:.4f}")
print(f"F1-score:  {tree_f1:.4f}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, tree_predictions))


# Create a Random Forest model using multiple decision trees.
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the model using the same training dataset.
random_forest_model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")

# Predict wildfire occurrence using the trained Random Forest model.
forest_predictions = random_forest_model.predict(X_test)

print("\n========== RANDOM FOREST PREDICTIONS ==========")
print("Actual values:")
print(y_test.head(10).tolist())

print("\nPredicted values:")
print(forest_predictions[:10].tolist())


# Calculate evaluation metrics for the Random Forest model.
forest_accuracy = accuracy_score(y_test, forest_predictions)

forest_precision = precision_score(
    y_test,
    forest_predictions,
    pos_label="fire"
)

forest_recall = recall_score(
    y_test,
    forest_predictions,
    pos_label="fire"
)

forest_f1 = f1_score(
    y_test,
    forest_predictions,
    pos_label="fire"
)

print("\n========== RANDOM FOREST EVALUATION ==========")
print(f"Accuracy:  {forest_accuracy:.4f}")
print(f"Precision: {forest_precision:.4f}")
print(f"Recall:    {forest_recall:.4f}")
print(f"F1-score:  {forest_f1:.4f}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, forest_predictions))

# Create a Logistic Regression pipeline for data without FWI.
logistic_model_without_fwi = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model using the reduced feature set.
logistic_model_without_fwi.fit(
    X_train_without_fwi,
    y_train
)

print("\nLogistic Regression without FWI trained successfully!")

# Generate predictions using the test dataset.
logistic_predictions_without_fwi = (
    logistic_model_without_fwi.predict(X_test_without_fwi)
)



# Calculate evaluation metrics for Logistic Regression without FWI.
lr_no_fwi_accuracy = accuracy_score(
    y_test, logistic_predictions_without_fwi
)
lr_no_fwi_precision = precision_score(
    y_test, logistic_predictions_without_fwi, pos_label="fire"
)
lr_no_fwi_recall = recall_score(
    y_test, logistic_predictions_without_fwi, pos_label="fire"
)
lr_no_fwi_f1 = f1_score(
    y_test, logistic_predictions_without_fwi, pos_label="fire"
)

print("\n========== LOGISTIC REGRESSION WITHOUT FWI ==========")
print(f"Accuracy:  {lr_no_fwi_accuracy:.4f}")
print(f"Precision: {lr_no_fwi_precision:.4f}")
print(f"Recall:    {lr_no_fwi_recall:.4f}")
print(f"F1-score:  {lr_no_fwi_f1:.4f}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, logistic_predictions_without_fwi))




# Create a Decision Tree model without the FWI feature.
decision_tree_without_fwi = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

# Train the model using the reduced training dataset.
decision_tree_without_fwi.fit(
    X_train_without_fwi,
    y_train
)

print("\nDecision Tree without FWI trained successfully!")




# Predict wildfire occurrence using the test dataset.
tree_predictions_without_fwi = (
    decision_tree_without_fwi.predict(X_test_without_fwi)
)

print("\n========== DECISION TREE WITHOUT FWI PREDICTIONS ==========")
print("Actual values:")
print(y_test.head(10).tolist())

print("\nPredicted values:")
print(tree_predictions_without_fwi[:10].tolist())


# Calculate evaluation metrics for Decision Tree without FWI.
tree_no_fwi_accuracy = accuracy_score(
    y_test, tree_predictions_without_fwi
)

tree_no_fwi_precision = precision_score(
    y_test, tree_predictions_without_fwi, pos_label="fire"
)

tree_no_fwi_recall = recall_score(
    y_test, tree_predictions_without_fwi, pos_label="fire"
)

tree_no_fwi_f1 = f1_score(
    y_test, tree_predictions_without_fwi, pos_label="fire"
)

print("\n========== DECISION TREE WITHOUT FWI EVALUATION ==========")
print(f"Accuracy:  {tree_no_fwi_accuracy:.4f}")
print(f"Precision: {tree_no_fwi_precision:.4f}")
print(f"Recall:    {tree_no_fwi_recall:.4f}")
print(f"F1-score:  {tree_no_fwi_f1:.4f}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, tree_predictions_without_fwi))


# Create a Random Forest model without the FWI feature.
random_forest_without_fwi = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the model using the reduced training dataset.
random_forest_without_fwi.fit(
    X_train_without_fwi,
    y_train
)

print("\nRandom Forest without FWI trained successfully!")


# Predict wildfire occurrence using the test dataset.
forest_predictions_without_fwi = (
    random_forest_without_fwi.predict(X_test_without_fwi)
)

print("\n========== RANDOM FOREST WITHOUT FWI PREDICTIONS ==========")
print("Actual values:")
print(y_test.head(10).tolist())

print("\nPredicted values:")
print(forest_predictions_without_fwi[:10].tolist())


# Calculate evaluation metrics for Random Forest without FWI.
forest_no_fwi_accuracy = accuracy_score(
    y_test, forest_predictions_without_fwi
)

forest_no_fwi_precision = precision_score(
    y_test, forest_predictions_without_fwi, pos_label="fire"
)

forest_no_fwi_recall = recall_score(
    y_test, forest_predictions_without_fwi, pos_label="fire"
)

forest_no_fwi_f1 = f1_score(
    y_test, forest_predictions_without_fwi, pos_label="fire"
)

print("\n========== RANDOM FOREST WITHOUT FWI EVALUATION ==========")
print(f"Accuracy:  {forest_no_fwi_accuracy:.4f}")
print(f"Precision: {forest_no_fwi_precision:.4f}")
print(f"Recall:    {forest_no_fwi_recall:.4f}")
print(f"F1-score:  {forest_no_fwi_f1:.4f}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, forest_predictions_without_fwi))



def display_confusion_matrix(model_name, predictions):
    """
    Calculate and display the confusion matrix for a classification model.

    Parameters:
        model_name: Name of the model being evaluated.
        predictions: Predicted class labels for the test dataset.

    Returns:
        The confusion matrix with fire and not-fire labels.
    """
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["fire", "not fire"]
    )

    print(f"\n========== {model_name} CONFUSION MATRIX ==========")
    print(matrix)

    return matrix


    # Generate confusion matrices for all six model configurations.
lr_matrix = display_confusion_matrix(
    "Logistic Regression WITH FWI", y_pred
)

lr_no_fwi_matrix = display_confusion_matrix(
    "Logistic Regression WITHOUT FWI",
    logistic_predictions_without_fwi
)

tree_matrix = display_confusion_matrix(
    "Decision Tree WITH FWI", tree_predictions
)

tree_no_fwi_matrix = display_confusion_matrix(
    "Decision Tree WITHOUT FWI",
    tree_predictions_without_fwi
)

forest_matrix = display_confusion_matrix(
    "Random Forest WITH FWI", forest_predictions
)

forest_no_fwi_matrix = display_confusion_matrix(
    "Random Forest WITHOUT FWI",
    forest_predictions_without_fwi
)

def calculate_roc_auc(model_name, model, test_features):
    """
    Calculate the ROC-AUC score using predicted probabilities for the fire class.

    Parameters:
        model_name: Name of the model being evaluated.
        model: Trained classification model.
        test_features: Test features in the format expected by the model.

    Returns:
        ROC-AUC score for the fire class.
    """
    fire_class_index = list(model.classes_).index("fire")

    fire_probabilities = model.predict_proba(test_features)[
        :, fire_class_index
    ]

    auc_score = roc_auc_score(
        y_test == "fire",
        fire_probabilities
    )

    print(f"{model_name}: {auc_score:.4f}")

    return auc_score



    print("\n========== ROC-AUC COMPARISON ==========")

lr_auc = calculate_roc_auc(
    "Logistic Regression WITH FWI",
    logistic_model,
    X_test
)

lr_no_fwi_auc = calculate_roc_auc(
    "Logistic Regression WITHOUT FWI",
    logistic_model_without_fwi,
    X_test_without_fwi
)

tree_auc = calculate_roc_auc(
    "Decision Tree WITH FWI",
    decision_tree_model,
    X_test
)

tree_no_fwi_auc = calculate_roc_auc(
    "Decision Tree WITHOUT FWI",
    decision_tree_without_fwi,
    X_test_without_fwi
)

forest_auc = calculate_roc_auc(
    "Random Forest WITH FWI",
    random_forest_model,
    X_test
)

forest_no_fwi_auc = calculate_roc_auc(
    "Random Forest WITHOUT FWI",
    random_forest_without_fwi,
    X_test_without_fwi
)


def evaluate_group_validation(
    model_name,
    model_template,
    feature_columns,
    features,
    target,
    groups,
    splitter
):
    """
    Evaluate a model using stratified group cross-validation.

    Each Region_Year group is kept entirely within either the training
    or validation portion of a fold.

    Parameters:
        model_name: Name of the model being evaluated.
        model_template: Unfitted model configuration to clone for each fold.
        feature_columns: Feature names required by the model.
        features: Complete feature dataset.
        target: Complete target labels.
        groups: Region-year group identifiers.
        splitter: Stratified group cross-validation strategy.

    Returns:
        Average accuracy, precision, recall, F1, and ROC-AUC across folds.
    """
    fold_metrics = []

    selected_features = features[feature_columns]

    for fold_number, (train_indices, test_indices) in enumerate(
        splitter.split(selected_features, target, groups),
        start=1
    ):
        X_train_fold = selected_features.iloc[train_indices]
        X_test_fold = selected_features.iloc[test_indices]

        y_train_fold = target.iloc[train_indices]
        y_test_fold = target.iloc[test_indices]

        fold_model = clone(model_template)
        fold_model.fit(X_train_fold, y_train_fold)

        predictions = fold_model.predict(X_test_fold)

        fire_class_index = list(fold_model.classes_).index("fire")

        fire_probabilities = fold_model.predict_proba(X_test_fold)[
            :, fire_class_index
        ]

        fold_metrics.append({
            "Accuracy": accuracy_score(y_test_fold, predictions),
            "Precision": precision_score(
                y_test_fold, predictions,
                pos_label="fire",
                zero_division=0
            ),
            "Recall": recall_score(
                y_test_fold, predictions,
                pos_label="fire",
                zero_division=0
            ),
            "F1": f1_score(
                y_test_fold, predictions,
                pos_label="fire",
                zero_division=0
            ),
            "ROC-AUC": roc_auc_score(
                y_test_fold == "fire",
                fire_probabilities
            )
        })

    results = pd.DataFrame(fold_metrics)
    average_results = results.mean()

    print(f"\n========== {model_name} GROUP VALIDATION ==========")
    print(results.round(4))
    print("\nAverage performance:")
    print(average_results.round(4))

    return average_results



    print("\n========== REGION-AWARE VALIDATION ==========")

group_cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

groups = df["Region_Year"]

features_without_fwi = [
    feature for feature in FEATURES
    if feature != "FWI"
]

model_configurations = [
    (
        "Logistic Regression WITH FWI",
        logistic_model,
        FEATURES
    ),
    (
        "Logistic Regression WITHOUT FWI",
        logistic_model_without_fwi,
        features_without_fwi
    ),
    (
        "Decision Tree WITH FWI",
        decision_tree_model,
        FEATURES
    ),
    (
        "Decision Tree WITHOUT FWI",
        decision_tree_without_fwi,
        features_without_fwi
    ),
    (
        "Random Forest WITH FWI",
        random_forest_model,
        FEATURES
    ),
    (
        "Random Forest WITHOUT FWI",
        random_forest_without_fwi,
        features_without_fwi
    )
]

group_validation_results = {}

for model_name, model, feature_columns in model_configurations:
    group_validation_results[model_name] = evaluate_group_validation(
        model_name,
        model,
        feature_columns,
        X,
        y,
        groups,
        group_cv
    )



    print("\n========== REGION-YEAR FOLD DISTRIBUTION ==========")

for fold_number, (_, test_indices) in enumerate(
    group_cv.split(X, y, groups),
    start=1
):
    validation_groups = groups.iloc[test_indices].unique()
    validation_labels = y.iloc[test_indices].value_counts()

    print(f"\nFold {fold_number}")
    print("Validation groups:", list(validation_groups))
    print("Fire records:", validation_labels.get("fire", 0))
    print("Not-fire records:", validation_labels.get("not fire", 0))



    # ==========================================================
# SAVE THE SELECTED MODEL
# ==========================================================

print("\n========== SAVING FINAL MODEL ==========")

# Use the same nine features used during training without FWI.
FINAL_FEATURES = [
    feature for feature in FEATURES
    if feature != "FWI"
]

# Create a fresh model and train it on the complete dataset.
final_model = clone(logistic_model_without_fwi)
final_model.fit(df[FINAL_FEATURES], y)

# Store the model together with the input schema and target details.
model_artifact = {
    "model": final_model,
    "feature_names": FINAL_FEATURES,
    "target_name": "Classes",
    "class_names": list(final_model.classes_),
    "positive_class": "fire",
    "model_name": "Logistic Regression WITHOUT FWI"
}

# Save the model artifact in the project's models directory.
MODEL_PATH = PROJECT_ROOT / "models" / "wildfire_model.joblib"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model_artifact, MODEL_PATH)

print(f"Selected model saved successfully: {MODEL_PATH}")
print("Features required by the model:")
print(FINAL_FEATURES)
print("Target classes:", model_artifact["class_names"])