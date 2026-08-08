"""
Complete Figure Generation Script — IoT Smart Irrigation System
Produces all figures consistently from the dataset:
  Figure 5 — Confusion Matrix
  Figure 6 — ROC Curve
  Figure 7 — Feature Importance
  Figure 8 — Precision-Recall Curve
  Figure 9 — Multi-Algorithm Comparison
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    matthews_corrcoef, cohen_kappa_score, balanced_accuracy_score
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parents[1]
DATA_PATH  = BASE_DIR / "data" / "irrigation_dataset_v2.csv"
OUT_DIR    = BASE_DIR / "figures"
MODEL_DIR  = BASE_DIR / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── STYLE ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
})
BLUE   = '#2E86AB'
GREEN  = '#1B998B'
RED    = '#E84855'
ORANGE = '#F4A261'
GRAY   = '#6C757D'

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
X  = df.drop('irrigation_required', axis=1)
y  = df['irrigation_required']
FEATURE_NAMES = list(X.columns)

print(f"Dataset: {df.shape[0]} observations, {len(FEATURE_NAMES)} features")
print(f"Class distribution: {y.value_counts().to_dict()}")

# ── TRAIN/TEST SPLIT ──────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# ── TRAIN XGBOOST ─────────────────────────────────────────────────────────────
print("Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42,
    verbosity=0,
)
xgb.fit(X_train, y_train)
joblib.dump(xgb, MODEL_DIR / "xgboost_irrigation_model.joblib")

y_pred      = xgb.predict(X_test)
y_prob      = xgb.predict_proba(X_test)[:, 1]
acc         = accuracy_score(y_test, y_pred)
f1_w        = f1_score(y_test, y_pred, average='weighted')
auc         = roc_auc_score(y_test, y_prob)
ap          = average_precision_score(y_test, y_prob)

print(f"XGBoost — Acc={acc:.4f}, F1={f1_w:.4f}, AUC={auc:.4f}, AP={ap:.4f}")

# ── FIGURE 5 — CONFUSION MATRIX ───────────────────────────────────────────────
print("Generating Figure 5 — Confusion Matrix...")
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=['No Irrigation\n(Class 0)', 'Irrigation\n(Class 1)'],
    yticklabels=['No Irrigation\n(Class 0)', 'Irrigation\n(Class 1)'],
    linewidths=0.5, linecolor='gray',
    annot_kws={'size': 16, 'weight': 'bold'},
    ax=ax
)
ax.set_title('Fig. 5. Confusion Matrix — XGBoost Irrigation Classifier',
             pad=14, fontweight='bold')
ax.set_ylabel('True Label', labelpad=10)
ax.set_xlabel('Predicted Label', labelpad=10)
ax.text(0.5, -0.18,
        f'Accuracy = {acc:.4f}  |  F1 (weighted) = {f1_w:.4f}  |  ROC-AUC = {auc:.4f}',
        ha='center', transform=ax.transAxes, fontsize=9, color=GRAY)
plt.tight_layout()
plt.savefig(OUT_DIR / "Figure_5_ConfusionMatrix.png")
plt.close()
print("  → Figure 5 saved")

# ── FIGURE 6 — ROC CURVE ──────────────────────────────────────────────────────
print("Generating Figure 6 — ROC Curve...")
fpr, tpr, thresh = roc_curve(y_test, y_prob)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color=BLUE, lw=2.5,
        label=f'XGBoost (AUC = {auc:.4f})')
ax.plot([0, 1], [0, 1], color=GRAY, lw=1.5,
        linestyle='--', label='Random classifier (AUC = 0.5000)')
ax.fill_between(fpr, tpr, alpha=0.08, color=BLUE)
# Operating point at default 0.5 threshold
op_idx = np.argmin(np.abs(thresh - 0.5))
ax.scatter(fpr[op_idx], tpr[op_idx], color=RED, s=80, zorder=5,
           label=f'Operating point (FPR={fpr[op_idx]:.2f}, TPR={tpr[op_idx]:.2f})')
ax.set_xlabel('False Positive Rate (1 − Specificity)')
ax.set_ylabel('True Positive Rate (Sensitivity)')
ax.set_title('Fig. 6. ROC Curve — XGBoost Irrigation Classifier',
             fontweight='bold', pad=14)
ax.legend(loc='lower right', fontsize=9)
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.05])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "Figure_6_ROC_Curve.png")
plt.close()
print("  → Figure 6 saved")

# ── FIGURE 7 — FEATURE IMPORTANCE ─────────────────────────────────────────────
print("Generating Figure 7 — Feature Importance...")
importance = pd.Series(xgb.feature_importances_, index=FEATURE_NAMES).sort_values()
colors = [GREEN if v == importance.max() else BLUE for v in importance]
fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.barh(importance.index, importance.values, color=colors, edgecolor='white', height=0.6)
for bar, val in zip(bars, importance.values):
    ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', ha='left', fontsize=10, color='#333')
ax.set_xlabel('Importance Score (F-score gain)')
ax.set_title('Fig. 7. Feature Importance — XGBoost Irrigation Classifier',
             fontweight='bold', pad=14)
ax.set_xlim([0, importance.max() * 1.18])
ax.grid(True, axis='x', alpha=0.3)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
plt.tight_layout()
plt.savefig(OUT_DIR / "Figure_7_FeatureImportance.png")
plt.close()
print("  → Figure 7 saved")

# ── FIGURE 8 — PRECISION-RECALL CURVE ────────────────────────────────────────
print("Generating Figure 8 — Precision-Recall Curve...")
prec, rec, pr_thresh = precision_recall_curve(y_test, y_prob)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(rec, prec, color=GREEN, lw=2.5,
        label=f'XGBoost (AP = {ap:.4f})')
baseline = y_test.mean()
ax.axhline(y=baseline, color=GRAY, lw=1.5, linestyle='--',
           label=f'Random classifier (AP = {baseline:.4f})')
ax.fill_between(rec, prec, alpha=0.08, color=GREEN)
# Operating point
op_idx2 = np.argmin(np.abs(pr_thresh - 0.5)) if len(pr_thresh) > 0 else 0
ax.scatter(rec[op_idx2], prec[op_idx2], color=RED, s=80, zorder=5,
           label=f'Operating point (R={rec[op_idx2]:.2f}, P={prec[op_idx2]:.2f})')
ax.set_xlabel('Recall (Sensitivity)')
ax.set_ylabel('Precision (Positive Predictive Value)')
ax.set_title('Fig. 8. Precision-Recall Curve — XGBoost Irrigation Classifier',
             fontweight='bold', pad=14)
ax.legend(loc='upper right', fontsize=9)
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.05])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "Figure_8_PrecisionRecall.png")
plt.close()
print("  → Figure 8 saved")

# ── FIGURE 9 — MULTI-ALGORITHM COMPARISON ─────────────────────────────────────
print("Generating Figure 9 — Multi-Algorithm Comparison...")

algorithms = {
    'Logistic\nRegression': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
    'Decision\nTree':       DecisionTreeClassifier(class_weight='balanced', random_state=42),
    'Random\nForest':       RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100),
    'KNN':                  KNeighborsClassifier(n_neighbors=5),
    'SVM':                  SVC(class_weight='balanced', probability=True, random_state=42),
    'XGBoost':              xgb,
}

metrics_list = ['Accuracy','Precision','Recall','F1 (W)','ROC-AUC','MCC','Kappa','Bal. Acc.']
results = {}

for name, clf in algorithms.items():
    if name != 'XGBoost':
        clf.fit(X_train, y_train)
    yp  = clf.predict(X_test)
    ypr = clf.predict_proba(X_test)[:, 1]
    results[name] = [
        accuracy_score(y_test, yp),
        precision_score(y_test, yp, average='weighted', zero_division=0),
        recall_score(y_test, yp, average='weighted', zero_division=0),
        f1_score(y_test, yp, average='weighted', zero_division=0),
        roc_auc_score(y_test, ypr),
        matthews_corrcoef(y_test, yp),
        cohen_kappa_score(y_test, yp),
        balanced_accuracy_score(y_test, yp),
    ]

df_res = pd.DataFrame(results, index=metrics_list).T

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Fig. 9. Multi-Algorithm Performance Comparison — Irrigation Classification',
             fontweight='bold', fontsize=13, y=1.02)

algo_names = list(df_res.index)
bar_colors = [BLUE if n != 'XGBoost' else GREEN for n in algo_names]

for idx, (metric, ax) in enumerate(zip(metrics_list, axes.flatten())):
    vals = df_res[metric].values
    bars = ax.bar(range(len(algo_names)), vals, color=bar_colors, edgecolor='white', width=0.6)
    xgb_idx = algo_names.index('XGBoost')
    bars[xgb_idx].set_edgecolor(RED)
    bars[xgb_idx].set_linewidth(2)
    ax.set_title(metric, fontweight='bold', fontsize=11)
    ax.set_xticks(range(len(algo_names)))
    ax.set_xticklabels(algo_names, fontsize=8.5, rotation=15, ha='right')
    ymin = max(0, vals.min() - 0.05)
    ymax = min(1.0, vals.max() + 0.06)
    ax.set_ylim([ymin, ymax])
    ax.grid(True, axis='y', alpha=0.3)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=7.5)

plt.tight_layout()
plt.savefig(OUT_DIR / "Figure_9_ModelComparison.png")
plt.close()
print("  → Figure 9 saved")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print()
print("=" * 55)
print("ALL FIGURES GENERATED SUCCESSFULLY")
print("=" * 55)
print(f"Output directory: {OUT_DIR}")
for f in sorted(OUT_DIR.glob("Figure_*.png")):
    size_kb = f.stat().st_size // 1024
    print(f"  {f.name:45s} {size_kb:5d} KB")

print()
print("XGBoost Final Metrics:")
print(f"  Accuracy  : {acc:.4f}")
print(f"  F1 (w.)   : {f1_w:.4f}")
print(f"  ROC-AUC   : {auc:.4f}")
print(f"  Avg Prec. : {ap:.4f}")