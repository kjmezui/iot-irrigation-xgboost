"""
XGBoost Training Pipeline
Smart Irrigation System
Target journal: Smart Agricultural Technology (Elsevier)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from xgboost import XGBClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

# ── 1. CHARGEMENT DES DONNÉES ─────────────────────────────────────────────
#df = pd.read_csv('irrigation_dataset.csv')
df = pd.read_csv('irrigation_dataset_v2.csv')

X = df.drop('irrigation_required', axis=1)
y = df['irrigation_required']

print("=" * 60)
print("PIPELINE XGBOOST — SMART IRRIGATION SYSTEM")
print("=" * 60)
print(f"Dataset shape    : {df.shape}")
print(f"Class distribution:\n{y.value_counts().to_string()}")

# ── 2. TRAIN/TEST SPLIT (80/20, stratifié) ───────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y  # Préserve le ratio de classes dans les deux splits
)

print(f"\nTrain set size   : {X_train.shape[0]} observations")
print(f"Test set size    : {X_test.shape[0]} observations")

# ── 3. GESTION DU DÉSÉQUILIBRE DE CLASSES ───────────────────────────────
# scale_pos_weight = nb_négatifs / nb_positifs
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"\nscale_pos_weight : {scale_pos_weight:.2f}")

# ── 4. DÉFINITION DU MODÈLE XGBOOST ─────────────────────────────────────
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

# ── 5. VALIDATION CROISÉE STRATIFIÉE (5-fold) ────────────────────────────
print("\n" + "=" * 60)
print("VALIDATION CROISÉE — 5-FOLD STRATIFIÉE")
print("=" * 60)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = cross_validate(
    model, X_train, y_train,
    cv=cv,
    scoring=['accuracy', 'precision_weighted',
             'recall_weighted', 'f1_weighted', 'roc_auc'],
    return_train_score=True
)

metrics_cv = {
    'Accuracy'  : cv_results['test_accuracy'],
    'Precision' : cv_results['test_precision_weighted'],
    'Recall'    : cv_results['test_recall_weighted'],
    'F1-score'  : cv_results['test_f1_weighted'],
    'ROC-AUC'   : cv_results['test_roc_auc']
}

print(f"\n{'Metric':<12} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
print("-" * 48)
for metric, values in metrics_cv.items():
    print(f"{metric:<12} "
          f"{values.mean():>8.4f} "
          f"{values.std():>8.4f} "
          f"{values.min():>8.4f} "
          f"{values.max():>8.4f}")

# ── 6. ENTRAÎNEMENT FINAL SUR TRAIN COMPLET ──────────────────────────────
model.fit(X_train, y_train)

# ── 7. ÉVALUATION SUR TEST SET ───────────────────────────────────────────
print("\n" + "=" * 60)
print("ÉVALUATION SUR TEST SET (hold-out 20%)")
print("=" * 60)

y_pred      = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall    = recall_score(y_test, y_pred, average='weighted')
f1        = f1_score(y_test, y_pred, average='weighted')
roc_auc   = roc_auc_score(y_test, y_pred_prob)

print(f"\nAccuracy          : {accuracy:.4f}")
print(f"Precision (w.)    : {precision:.4f}")
print(f"Recall (w.)       : {recall:.4f}")
print(f"F1-score (w.)     : {f1:.4f}")
print(f"ROC-AUC           : {roc_auc:.4f}")

print(f"\nClassification Report :\n")
print(classification_report(
    y_test, y_pred,
    target_names=['No Irrigation (0)', 'Irrigation (1)']
))

# ── 8. MATRICE DE CONFUSION ───────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
print(f"Confusion Matrix :\n{cm}")

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=['No Irrigation', 'Irrigation'],
    yticklabels=['No Irrigation', 'Irrigation']
)
plt.title('Confusion Matrix — XGBoost Irrigation Classifier')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('Figure_5_ConfusionMatrix.png', dpi=300)
plt.close()
print("\nFigure sauvegardée : Figure_5_ConfusionMatrix.png")

# ── 9. COURBE ROC ─────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='steelblue',
         lw=2, label=f'XGBoost (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='gray',
         linestyle='--', lw=1, label='Random classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve — XGBoost Irrigation Classifier')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('Figure_6_ROC_Curve.png', dpi=300)
plt.close()
print("Figure sauvegardée : Figure_6_ROC_Curve.png")

# ── 10. IMPORTANCE DES FEATURES ──────────────────────────────────────────
feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=True)

plt.figure(figsize=(7, 4))
feature_importance.plot(kind='barh', color='steelblue')
plt.title('Feature Importance — XGBoost Irrigation Classifier')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('Figure_7_FeatureImportance.png', dpi=300)
plt.close()
print("Figure sauvegardée : Figure_7_FeatureImportance.png")

# ── 11. SAUVEGARDE DU MODÈLE ─────────────────────────────────────────────
joblib.dump(model, 'xgboost_irrigation_model.joblib')
print("\nModèle sauvegardé : xgboost_irrigation_model.joblib")

print("\n" + "=" * 60)
print("PIPELINE TERMINÉ AVEC SUCCÈS")
print("=" * 60)