# Wildfire Occurrence Prediction System
## Model Training and Evaluation Report

**Project:** Wildfire Occurrence Prediction System
**Responsibility:** Member 2 – Model Training, Evaluation, Comparison and Selection
---

## 1. Objective

The objective of this phase was to train and evaluate machine learning models to classify wildfire occurrence using the cleaned dataset.

Three classification algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest

Each algorithm was trained and evaluated in two configurations:

- With the Fire Weather Index (FWI).
- Without the Fire Weather Index (FWI).

The purpose of the comparison was to identify a suitable model while considering fire detection performance, false alarms, missed fires and generalization across region-year groups.

## 2. Dataset Overview

The cleaned dataset was provided by Member 1.

| Property | Value |
|---|---|
| Dataset file | `dataset/cleaned_wildfire.csv` |
| Total records | 1,215 |
| Total columns | 13 |
| Missing values | 0 |
| Region-year groups | 10 |
| Fire records | 633 (52.10%) |
| Not-fire records | 582 (47.90%) |
| Date range | 2012-06-01 to 2025-09-30 |

### Target variable

`Classes`

The target contains two classes:

- `fire`
- `not fire`

### Input features

The original model configuration used these ten features:

- Temperature
- Ws
- Rain
- RH
- FFMC
- DMC
- DC
- ISI
- BUI
- FWI

The raw `DATE` and `Region_Year` columns were excluded from the baseline feature set.

## 3. Data Splitting and Validation Strategy

### 3.1 Random train/test split

A stratified random split was used for baseline evaluation.

| Parameter | Value |
|---|---|
| Training proportion | 70% |
| Testing proportion | 30% |
| Random state | 42 |
| Stratification | Target class |

The resulting dataset sizes were:

- Training records: 850
- Testing records: 365

Stratification was used to maintain approximately the same fire/not-fire class distribution in both sets.

### 3.2 Region-aware cross-validation

A five-fold `StratifiedGroupKFold` validation strategy was also used.

The `Region_Year` column was supplied as the grouping variable. This ensured that records belonging to the same region-year group were not divided between training and validation within a fold.

The five validation folds were:

| Fold | Validation groups |
|---|---|
| 1 | Tipaza2017, Setif 2021 |
| 2 | Tiaret 2021, Tizi-Ouzou2021 |
| 3 | Bejaia_2012, Sidi-Bel-Abass2012 |
| 4 | Bouira 2021, Khenchela 2021 |
| 5 | Bejaia 2021, Blida 2021 |

This additional evaluation provides insight into performance on held-out region-year groups.

## 4. Algorithms and Training Configuration

### 4.1 Logistic Regression

Logistic Regression was trained using a pipeline containing:

- `StandardScaler`
- `LogisticRegression(max_iter=1000)`

Feature scaling was applied because Logistic Regression can be sensitive to differences in feature scales.

### 4.2 Decision Tree

Configuration:

- Maximum depth: 5
- Random state: 42

### 4.3 Random Forest

Configuration:

- Number of estimators: 100
- Random state: 42
- Parallel processing: enabled using `n_jobs=-1`

## 5. Evaluation Metrics

The following metrics were used:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Proportion of predicted fires that were actual fires.
- **Recall:** Proportion of actual fires correctly detected.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between fire and not-fire cases across classification thresholds.
- **Confusion Matrix:** Shows correct and incorrect predictions for both classes.

The positive class for precision, recall and F1-score was `fire`.

## 6. Random Test Set Results

The following results were obtained using the 365-record test set.

| Model | FWI | Accuracy | Fire Precision | Fire Recall | Fire F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Yes | 86.58% | 88.11% | 85.79% | 86.93% | 0.9540 |
| Logistic Regression | No | 86.85% | 87.37% | 87.37% | 87.37% | 0.9526 |
| Decision Tree | Yes | 87.67% | 95.03% | 80.53% | 87.18% | 0.9282 |
| Decision Tree | No | 85.21% | 90.48% | 80.00% | 84.92% | 0.9379 |
| Random Forest | Yes | 88.22% | 92.49% | 84.21% | 88.15% | 0.9585 |
| Random Forest | No | 88.22% | 92.49% | 84.21% | 88.15% | 0.9606 |

### 6.1 Random test set confusion matrices

The matrices use the class order:

`fire`, `not fire`

Therefore:

- Top-left: True Positives (TP)
- Top-right: False Negatives (FN)
- Bottom-left: False Positives (FP)
- Bottom-right: True Negatives (TN)

**Logistic Regression WITH FWI**

```text
[[163  27]
 [ 22 153]]
```

**Logistic Regression WITHOUT FWI**

```text
[[166  24]
 [ 24 151]]
```

**Decision Tree WITH FWI**

```text
[[153  37]
 [  8 167]]
```

**Decision Tree WITHOUT FWI**

```text
[[152  38]
 [ 16 159]]
```

**Random Forest WITH FWI**

```text
[[160  30]
 [ 13 162]]
```

**Random Forest WITHOUT FWI**

```text
[[160  30]
 [ 13 162]]
```

### 6.2 Interpretation

- Logistic Regression without FWI detected 166 actual fires and missed 24.
- Decision Tree with FWI produced the fewest false alarms (8), but missed 37 actual fires.
- Random Forest with and without FWI produced identical predictions on this test split.
- Random Forest achieved the highest accuracy and F1-score among the six configurations.
- Logistic Regression without FWI achieved the highest fire recall.

## 7. Region-Aware Cross-Validation Results

The following table presents the average results across five region-aware validation folds.

| Model | FWI | Accuracy | Fire Precision | Fire Recall | Fire F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Yes | 84.96% | 87.12% | 86.74% | 83.40% | 0.9893 |
| Logistic Regression | No | 84.63% | 86.42% | 87.06% | 83.19% | 0.9866 |
| Decision Tree | Yes | 87.28% | 92.78% | 83.23% | 85.06% | 0.9019 |
| Decision Tree | No | 83.80% | 86.96% | 83.80% | 82.16% | 0.8994 |
| Random Forest | Yes | 86.54% | 90.49% | 85.07% | 84.50% | 0.9499 |
| Random Forest | No | 85.71% | 89.46% | 84.51% | 83.86% | 0.9535 |

### 7.1 Interpretation

- Decision Tree with FWI achieved the highest average accuracy, precision and F1-score.
- Logistic Regression without FWI achieved the highest average fire recall.
- Random Forest without FWI achieved the highest average ROC-AUC.
- All models showed a noticeable performance decrease on the third validation fold.

### 7.2 Difficult validation group

Fold 3 contained:

- Bejaia_2012
- Sidi-Bel-Abass2012

All six models showed low fire recall on this fold.

For example:

- Logistic Regression with FWI: 36.23% recall.
- Logistic Regression without FWI: 36.96% recall.
- Decision Tree with FWI: 36.96% recall.
- Decision Tree without FWI: 36.96% recall.
- Random Forest with FWI: 35.51% recall.
- Random Forest without FWI: 36.96% recall.

This suggests that performance varies across region-year groups. Generalization to these held-out groups requires further investigation.

## 8. FWI Comparison and Leakage Investigation

FWI was evaluated separately to investigate its predictive contribution.

### 8.1 Observations

**Logistic Regression**

Removing FWI slightly improved random test accuracy and fire recall.

Region-aware validation also showed slightly higher fire recall without FWI.

**Decision Tree**

Removing FWI reduced random test accuracy and F1-score. Region-aware performance was also generally lower without FWI.

**Random Forest**

Both configurations produced identical random test predictions and metrics. However, region-aware validation showed differences between the two configurations.

### 8.2 Leakage consideration

The observed relationship between FWI and wildfire occurrence does not automatically establish data leakage.

A definitive leakage conclusion requires understanding how the target labels were generated and whether FWI, or information derived from it, was used to create those labels.

The label-generation process has not been independently verified in this evaluation.

Therefore, the results are treated as a predictive comparison rather than proof of leakage.

The final selected model excludes FWI to avoid depending on this unresolved input.

## 9. Final Model Selection

The selected model is:

**Logistic Regression WITHOUT FWI**

The selection prioritizes fire recall because missing an actual fire can have serious consequences.

Supporting results:

| Metric | Random test | Region-aware average |
|---|---:|---:|
| Accuracy | 86.85% | 84.63% |
| Fire Precision | 87.37% | 86.42% |
| Fire Recall | 87.37% | 87.06% |
| Fire F1 | 87.37% | 83.19% |
| ROC-AUC | 0.9526 | 0.9866 |

Although Random Forest achieved higher random test accuracy and F1-score, Logistic Regression without FWI achieved higher fire recall in both evaluation approaches.

This selection reflects the project's priority of detecting actual fires rather than optimizing accuracy alone.

The selected model was retrained using the complete cleaned dataset after evaluation.

## 10. Saved Model and Feature Schema

The selected fitted model was saved using Joblib.

**Saved file:**

`models/wildfire_model.joblib`

The saved artifact contains:

- Fitted Logistic Regression pipeline.
- Required feature names and their order.
- Target variable name.
- Target class names.
- Positive class.
- Model name.

### 10.1 Required input features

The model expects exactly these nine features in this order:

1. Temperature
2. Ws
3. Rain
4. RH
5. FFMC
6. DMC
7. DC
8. ISI
9. BUI

FWI is excluded.

### 10.2 Loading the model

```python
import joblib

artifact = joblib.load("models/wildfire_model.joblib")

model = artifact["model"]
feature_names = artifact["feature_names"]

print("Required features:", feature_names)
print("Classes:", artifact["class_names"])
```

### 10.3 Making a prediction

The input must contain all nine required features.

```python
input_data = input_data[feature_names]

prediction = model.predict(input_data)
probabilities = model.predict_proba(input_data)
```

The returned prediction is either `fire` or `not fire`.

The model's probability output is a model-estimated score and should not be interpreted as a calibrated real-world fire probability without further calibration analysis.

## 11. Limitations

1. The dataset contains only 1,215 records and ten region-year groups.
2. Performance varies across held-out region-year groups.
3. Fold 3 showed particularly low fire recall across all evaluated models.
4. The Setif 2021 group contains 117 records dated in 2021 and five records dated in 2025. This inconsistency was not modified during training.
5. The target-label generation process has not been independently verified, so FWI leakage cannot be confirmed or ruled out.
6. The random split is not a chronological validation strategy.
7. The region-aware validation does not establish future-year forecasting performance.
8. The model has not been validated for operational or real-time wildfire warning.

## 12. Reproducibility and Execution

The training script uses project-relative paths and fixed random states for reproducibility.

From the repository root, run:

```powershell
python .\src\model_training.py
```

The script reads:

`dataset/cleaned_wildfire.csv`

The selected model is saved to:

`models/wildfire_model.joblib`

The Python environment must have the required project dependencies installed, including pandas, scikit-learn and joblib.

## 13. Handover to Member 3

Member 3 can use the saved model for the Streamlit user interface.

Important integration requirements:

- Load `models/wildfire_model.joblib`.
- Read the feature schema from the artifact.
- Collect all nine required input features.
- Preserve the exact feature order.
- Do not include FWI.
- Use the fitted pipeline directly; it already includes feature scaling.
- Display the predicted class and, if displaying probabilities, label them as model-estimated scores.

The model is intended for historical binary wildfire occurrence classification based on the available dataset.

---

**Status:** Model training, random test evaluation, region-aware validation, FWI comparison, model selection and model saving completed.
**Selected artifact:** `models/wildfire_model.joblib`
