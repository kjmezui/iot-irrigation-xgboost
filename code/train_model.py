"""
XGBoost Training Pipeline
IEEE Internet of Things Journal

This script:
1. Loads the irrigation dataset.
2. Splits the data into training and test sets.
3. Handles class imbalance using scale_pos_weight.
4. Performs stratified 5-fold cross-validation.
5. Trains the final XGBoost classifier.
6. Evaluates the model on the hold-out test set.
7. Generates publication-ready figures.
8. Saves the trained model.
"""

# =============================================================================
# IMPORTS
# =============================================================================

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)

# Suppress non-critical warnings to keep the output readable.
warnings.filterwarnings("ignore")


# =============================================================================
# 0. PROJECT PATHS
# =============================================================================

# Resolve the directory containing this script.
SCRIPT_DIR = Path(__file__).resolve().parent

# If this script is located in "scripts/", the project root is its parent.
BASE_DIR = SCRIPT_DIR.parent

# Input dataset path.
DATA_PATH = BASE_DIR / "data" / "irrigation_dataset_v2.csv"

# Output directories.
FIGURES_DIR = BASE_DIR / "figures"
MODEL_DIR = BASE_DIR / "models"

# Create output directories automatically if they do not exist.
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. LOAD DATA
# =============================================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at:\n{DATA_PATH}\n\n"
        "Please check the project structure and DATA_PATH."
    )

df = pd.read_csv(DATA_PATH)

# Define input features and target variable.
TARGET_COLUMN = "irrigation_required"

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' was not found in the dataset.\n"
        f"Available columns: {list(df.columns)}"
    )

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

print("=" * 60)
print("XGBOOST PIPELINE — SMART IRRIGATION SYSTEM")
print("=" * 60)

print(f"Dataset path     : {DATA_PATH}")
print(f"Dataset shape    : {df.shape}")
print(f"Feature count    : {X.shape[1]}")
print(f"Class distribution:\n{y.value_counts().to_string()}")


# =============================================================================
# 2. TRAIN / TEST SPLIT
# =============================================================================

# Split the dataset into:
# - 80% training data
# - 20% independent hold-out test data
#
# Stratification preserves the original class proportions in both subsets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print(f"\nTrain set size   : {X_train.shape[0]} observations")
print(f"Test set size    : {X_test.shape[0]} observations")


# =============================================================================
# 3. HANDLE CLASS IMBALANCE
# =============================================================================

# For binary classification, scale_pos_weight is commonly calculated as:
#
#       number of negative samples
#       --------------------------
#       number of positive samples
#
# This gives more importance to the minority positive class during training.

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

if positive_count == 0:
    raise ValueError(
        "No positive samples (class 1) were found in the training set."
    )

scale_pos_weight = negative_count / positive_count

print(f"\nNegative samples : {negative_count}")
print(f"Positive samples : {positive_count}")
print(f"scale_pos_weight : {scale_pos_weight:.2f}")


# =============================================================================
# 4. DEFINE THE XGBOOST MODEL
# =============================================================================

model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
)


# =============================================================================
# 5. STRATIFIED 5-FOLD CROSS-VALIDATION
# =============================================================================

print("\n" + "=" * 60)
print("STRATIFIED 5-FOLD CROSS-VALIDATION")
print("=" * 60)

# StratifiedKFold ensures that each fold approximately preserves
# the class distribution of the complete training set.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

cv_results = cross_validate(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring=[
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "roc_auc",
    ],
    return_train_score=True,
)

# Collect the test-fold results for each evaluation metric.
metrics_cv = {
    "Accuracy": cv_results["test_accuracy"],
    "Precision": cv_results["test_precision_weighted"],
    "Recall": cv_results["test_recall_weighted"],
    "F1-score": cv_results["test_f1_weighted"],
    "ROC-AUC": cv_results["test_roc_auc"],
}

print(f"\n{'Metric':<12} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
print("-" * 48)

for metric, values in metrics_cv.items():
    print(
        f"{metric:<12} "
        f"{values.mean():>8.4f} "
        f"{values.std():>8.4f} "
        f"{values.min():>8.4f} "
        f"{values.max():>8.4f}"
    )


# =============================================================================
# 6. FINAL MODEL TRAINING
# =============================================================================

# Train the final model using the complete training set.
# The test set remains untouched until the final evaluation.
model.fit(X_train, y_train)


# =============================================================================
# 7. EVALUATE THE MODEL ON THE HOLD-OUT TEST SET
# =============================================================================

print("\n" + "=" * 60)
print("HOLD-OUT TEST SET EVALUATION (20%)")
print("=" * 60)

# Generate class predictions.
y_pred = model.predict(X_test)

# Generate probabilities for the positive class.
y_pred_prob = model.predict_proba(X_test)[:, 1]

# Calculate evaluation metrics.
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)
recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)
f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)
roc_auc = roc_auc_score(y_test, y_pred_prob)

print(f"\nAccuracy          : {accuracy:.4f}")
print(f"Precision (w.)    : {precision:.4f}")
print(f"Recall (w.)       : {recall:.4f}")
print(f"F1-score (w.)     : {f1:.4f}")
print(f"ROC-AUC           : {roc_auc:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Irrigation (0)",
            "Irrigation (1)",
        ],
        zero_division=0,
    )
)


# =============================================================================
# 8. CONFUSION MATRIX
# =============================================================================

cm = confusion_matrix(y_test, y_pred)

print(f"Confusion Matrix:\n{cm}")

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "No Irrigation",
        "Irrigation",
    ],
    yticklabels=[
        "No Irrigation",
        "Irrigation",
    ],
)

plt.title("Confusion Matrix — XGBoost Irrigation Classifier")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()

# Save the figure inside the dedicated figures directory.
confusion_matrix_path = FIGURES_DIR / "Figure_5_ConfusionMatrix.png"

plt.savefig(
    confusion_matrix_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print(f"\nFigure saved to: {confusion_matrix_path}")


# =============================================================================
# 9. ROC CURVE
# =============================================================================

# Compute the False Positive Rate and True Positive Rate.
fpr, tpr, _ = roc_curve(
    y_test,
    y_pred_prob,
)

plt.figure(figsize=(6, 5))

plt.plot(
    fpr,
    tpr,
    lw=2,
    label=f"XGBoost (AUC = {roc_auc:.4f})",
)

# Add the random-classifier reference line.
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    lw=1,
    label="Random classifier",
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — XGBoost Irrigation Classifier")
plt.legend(loc="lower right")
plt.tight_layout()

roc_curve_path = FIGURES_DIR / "Figure_6_ROC_Curve.png"

plt.savefig(
    roc_curve_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print(f"Figure saved to: {roc_curve_path}")


# =============================================================================
# 10. FEATURE IMPORTANCE
# =============================================================================

# Extract XGBoost feature importance scores.
feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns,
).sort_values(ascending=True)

plt.figure(figsize=(7, 4))

feature_importance.plot(
    kind="barh",
)

plt.title("Feature Importance — XGBoost Irrigation Classifier")
plt.xlabel("Importance Score")
plt.tight_layout()

feature_importance_path = FIGURES_DIR / "Figure_7_FeatureImportance.png"

plt.savefig(
    feature_importance_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print(f"Figure saved to: {feature_importance_path}")


# =============================================================================
# 11. SAVE THE TRAINED MODEL
# =============================================================================

# Save the trained XGBoost model in the dedicated models directory.
model_path = MODEL_DIR / "xgboost_irrigation_model.joblib"

joblib.dump(
    model,
    model_path,
)

print(f"\nModel saved to: {model_path}")


# =============================================================================
# 12. PIPELINE SUMMARY
# =============================================================================

print("\n" + "=" * 60)
print("PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated files:")

print(f"  • Model : {model_path}")
print(f"  • Figure: {confusion_matrix_path}")
print(f"  • Figure: {roc_curve_path}")
print(f"  • Figure: {feature_importance_path}")

print("\nFinal test-set performance:")
print(f"  • Accuracy : {accuracy:.4f}")
print(f"  • Precision: {precision:.4f}")
print(f"  • Recall   : {recall:.4f}")
print(f"  • F1-score : {f1:.4f}")
print(f"  • ROC-AUC  : {roc_auc:.4f}")

print("=" * 60)
