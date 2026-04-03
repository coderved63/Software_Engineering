"""
Predicting Maintainability of a Software Application Using Machine Learning
=============================================================================
This script loads the KC1 NASA dataset, computes the Maintainability Index,
trains multiple ML models (regression + classification), and generates all
figures and result tables for the term paper.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier

warnings.filterwarnings('ignore')
np.random.seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
DATA_DIR = os.path.join(BASE_DIR, 'data')

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Plot styling
plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
})
sns.set_style("whitegrid")

# ============================================================================
# SECTION 1: DATA LOADING
# ============================================================================
print("=" * 60)
print("STEP 1: Loading Dataset")
print("=" * 60)

def load_kc1_dataset():
    """Load KC1 dataset from OpenML. Falls back to synthetic data if unavailable."""
    try:
        print("Attempting to fetch KC1 dataset from OpenML (ID=1067)...")
        data = fetch_openml(data_id=1067, as_frame=True, parser='auto')
        df = data.data.copy()
        df['defect'] = data.target
        print(f"Successfully loaded KC1: {df.shape[0]} instances, {df.shape[1]} features")
        return df
    except Exception as e:
        print(f"OpenML download failed: {e}")
        print("Generating synthetic dataset based on KC1 statistical properties...")
        return generate_synthetic_data()

def generate_synthetic_data():
    """Generate synthetic data mimicking KC1 statistical properties."""
    n = 2109
    df = pd.DataFrame({
        'LOC_TOTAL': np.random.lognormal(mean=3.5, sigma=1.2, size=n).astype(int) + 1,
        'v(g)': np.random.lognormal(mean=1.5, sigma=0.8, size=n).astype(int) + 1,
        'ev(g)': np.random.lognormal(mean=1.2, sigma=0.7, size=n).astype(int) + 1,
        'iv(g)': np.random.lognormal(mean=1.3, sigma=0.7, size=n).astype(int) + 1,
        'N': np.random.lognormal(mean=4.0, sigma=1.3, size=n),
        'V': np.random.lognormal(mean=5.5, sigma=1.5, size=n),
        'L': np.random.uniform(0.01, 1.0, size=n),
        'D': np.random.lognormal(mean=2.0, sigma=1.0, size=n),
        'I': np.random.lognormal(mean=3.0, sigma=1.2, size=n),
        'E': np.random.lognormal(mean=7.0, sigma=2.0, size=n),
        'B': np.random.lognormal(mean=0.5, sigma=0.8, size=n),
        'T': np.random.lognormal(mean=5.0, sigma=1.8, size=n),
        'LOC_CODE_AND_COMMENT': np.random.lognormal(mean=2.0, sigma=1.0, size=n).astype(int),
        'LOC_BLANK': np.random.lognormal(mean=2.5, sigma=1.0, size=n).astype(int),
        'LOC_COMMENTS': np.random.lognormal(mean=2.0, sigma=1.2, size=n).astype(int),
        'LOC_EXECUTABLE': np.random.lognormal(mean=3.0, sigma=1.1, size=n).astype(int) + 1,
        'UNIQUE_OPERANDS': np.random.lognormal(mean=2.0, sigma=0.8, size=n).astype(int) + 1,
        'UNIQUE_OPERATORS': np.random.lognormal(mean=1.5, sigma=0.6, size=n).astype(int) + 1,
        'TOTAL_OPERANDS': np.random.lognormal(mean=3.0, sigma=1.1, size=n).astype(int) + 1,
        'TOTAL_OPERATORS': np.random.lognormal(mean=2.8, sigma=1.0, size=n).astype(int) + 1,
        'BRANCH_COUNT': np.random.lognormal(mean=1.5, sigma=0.9, size=n).astype(int),
    })
    defect_prob = 0.15 + 0.3 * (df['v(g)'] > df['v(g)'].median()).astype(float)
    df['defect'] = np.random.binomial(1, defect_prob).astype(str)
    df.loc[df['defect'] == '1', 'defect'] = 'true'
    df.loc[df['defect'] == '0', 'defect'] = 'false'
    print(f"Generated synthetic KC1: {df.shape[0]} instances, {df.shape[1]} features")
    return df

df = load_kc1_dataset()

# ============================================================================
# SECTION 2: PREPROCESSING & MAINTAINABILITY INDEX COMPUTATION
# ============================================================================
print("\n" + "=" * 60)
print("STEP 2: Preprocessing & Computing Maintainability Index")
print("=" * 60)

# Identify numeric columns (exclude target)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'defect' in numeric_cols:
    numeric_cols.remove('defect')

print(f"Numeric feature columns: {len(numeric_cols)}")

# Handle missing values
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# Replace zeros and negatives for log computation
for col in numeric_cols:
    df[col] = df[col].apply(lambda x: max(x, 0.001))

# Compute Maintainability Index (MI)
# MI = 171 - 5.2 * ln(aveV) - 0.23 * aveV(g) - 16.2 * ln(aveLOC)
# We use Halstead Volume (V), Cyclomatic Complexity v(g), and LOC

# Find the right column names (they vary between OpenML versions)
vol_col = None
vg_col = None
loc_col = None

for col in df.columns:
    col_lower = col.lower()
    if col_lower in ['v', 'halstead_volume', 'volume']:
        vol_col = col
    elif col_lower in ['v(g)', 'cyclomatic_complexity', 'vg']:
        vg_col = col
    elif col_lower in ['loc_total', 'loc', 'lines_of_code', 'loc_executable']:
        loc_col = col

# Fallback: use available columns
if vol_col is None:
    # Try to find a volume-like column
    for col in df.columns:
        if 'v' == col.lower() or 'vol' in col.lower():
            vol_col = col
            break
    if vol_col is None and 'E' in df.columns:
        # Approximate: V ≈ E / D
        if 'D' in df.columns:
            df['V_computed'] = df['E'] / df['D'].replace(0, 0.001)
            vol_col = 'V_computed'
        else:
            vol_col = 'E'  # Use effort as proxy

if vg_col is None:
    for col in df.columns:
        if 'v(g)' in col.lower() or 'vg' in col.lower() or 'cyclomatic' in col.lower():
            vg_col = col
            break
    if vg_col is None:
        # Use first complexity-like column
        for col in df.columns:
            if 'complex' in col.lower() or 'branch' in col.lower():
                vg_col = col
                break

if loc_col is None:
    for col in df.columns:
        if 'loc' in col.lower():
            loc_col = col
            break

print(f"Volume column: {vol_col}")
print(f"Cyclomatic complexity column: {vg_col}")
print(f"LOC column: {loc_col}")

# Compute MI
if vol_col and vg_col and loc_col:
    df['MI'] = (171
                - 5.2 * np.log(df[vol_col].clip(lower=1))
                - 0.23 * df[vg_col]
                - 16.2 * np.log(df[loc_col].clip(lower=1)))
else:
    # Fallback: compute from whatever metrics are available
    print("WARNING: Could not find all required columns. Using available metrics.")
    available = [c for c in numeric_cols[:5]]
    df['MI'] = 171 - df[available].apply(lambda row: sum(np.log(max(v, 1)) * 3 for v in row), axis=1)

# Clip MI to reasonable range [0, 171]
df['MI'] = df['MI'].clip(0, 171)

print(f"MI Statistics:\n  Mean: {df['MI'].mean():.2f}\n  Std: {df['MI'].std():.2f}")
print(f"  Min: {df['MI'].min():.2f}\n  Max: {df['MI'].max():.2f}")

# Bin MI into classes
def classify_mi(mi):
    if mi >= 85:
        return 'High'
    elif mi >= 65:
        return 'Medium'
    else:
        return 'Low'

df['MI_class'] = df['MI'].apply(classify_mi)
print(f"\nMI Class Distribution:\n{df['MI_class'].value_counts()}")

# Save processed data
df.to_csv(os.path.join(DATA_DIR, 'processed_data.csv'), index=False)

# ============================================================================
# SECTION 3: EXPLORATORY DATA ANALYSIS
# ============================================================================
print("\n" + "=" * 60)
print("STEP 3: Exploratory Data Analysis")
print("=" * 60)

# Select top features for visualization (limit to avoid cluttered plots)
feature_cols = [c for c in numeric_cols if c in df.columns][:12]

# 3a. Correlation Heatmap
print("Generating correlation heatmap...")
fig, ax = plt.subplots(figsize=(10, 8))
corr_cols = feature_cols + ['MI']
corr_matrix = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, ax=ax, square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Heatmap of Software Metrics and MI')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'correlation_heatmap.png'), bbox_inches='tight')
plt.close()

# 3b. MI Distribution
print("Generating MI distribution plot...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(df['MI'], bins=40, color='steelblue', edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Maintainability Index')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Distribution of Maintainability Index')
axes[0].axvline(x=85, color='green', linestyle='--', label='High threshold (85)')
axes[0].axvline(x=65, color='orange', linestyle='--', label='Medium threshold (65)')
axes[0].legend()

class_counts = df['MI_class'].value_counts()
colors = {'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'}
bars = axes[1].bar(class_counts.index, class_counts.values,
                   color=[colors.get(c, 'gray') for c in class_counts.index],
                   edgecolor='black')
axes[1].set_xlabel('Maintainability Class')
axes[1].set_ylabel('Count')
axes[1].set_title('Distribution of Maintainability Classes')
for bar, val in zip(bars, class_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 str(val), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'mi_distribution.png'), bbox_inches='tight')
plt.close()

# 3c. Box plots of key metrics by MI class
print("Generating metrics boxplot...")
top_features = feature_cols[:6]
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
axes = axes.flatten()
for i, feat in enumerate(top_features):
    if i < len(axes):
        data_to_plot = [df[df['MI_class'] == c][feat].values for c in ['Low', 'Medium', 'High']]
        bp = axes[i].boxplot(data_to_plot, labels=['Low', 'Medium', 'High'], patch_artist=True)
        bp_colors = ['#e74c3c', '#f39c12', '#2ecc71']
        for patch, color in zip(bp['boxes'], bp_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        axes[i].set_title(feat)
        axes[i].set_xlabel('MI Class')
for j in range(len(top_features), len(axes)):
    axes[j].set_visible(False)
plt.suptitle('Software Metrics Distribution by Maintainability Class', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'metrics_boxplot.png'), bbox_inches='tight')
plt.close()

# ============================================================================
# SECTION 4: MODEL TRAINING — REGRESSION
# ============================================================================
print("\n" + "=" * 60)
print("STEP 4: Regression — Predicting Maintainability Index")
print("=" * 60)

# Prepare features and target
X = df[feature_cols].values
y_reg = df['MI'].values
y_cls = LabelEncoder().fit_transform(df['MI_class'].values)
class_names = ['High', 'Low', 'Medium']  # alphabetical from LabelEncoder

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split
X_train, X_test, y_train_reg, y_test_reg, y_train_cls, y_test_cls = \
    train_test_split(X_scaled, y_reg, y_cls, test_size=0.2, random_state=42)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Regression models
reg_models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'SVR': SVR(kernel='rbf', C=10, gamma='scale'),
    'MLP': MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42, early_stopping=True),
}

kf = KFold(n_splits=10, shuffle=True, random_state=42)
reg_results = []

for name, model in reg_models.items():
    print(f"\n  Training {name}...")
    model.fit(X_train, y_train_reg)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred))
    mae = mean_absolute_error(y_test_reg, y_pred)
    r2 = r2_score(y_test_reg, y_pred)

    # Cross-validation R²
    cv_scores = cross_val_score(model, X_scaled, y_reg, cv=kf, scoring='r2')
    cv_r2_mean = cv_scores.mean()
    cv_r2_std = cv_scores.std()

    reg_results.append({
        'Model': name,
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4),
        'R2_Score': round(r2, 4),
        'CV_R2_Mean': round(cv_r2_mean, 4),
        'CV_R2_Std': round(cv_r2_std, 4),
    })
    print(f"    RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}  CV-R²={cv_r2_mean:.4f}±{cv_r2_std:.4f}")

reg_df = pd.DataFrame(reg_results)
reg_df.to_csv(os.path.join(RESULTS_DIR, 'regression_results.csv'), index=False)
print(f"\nRegression results saved.")

# ============================================================================
# SECTION 5: MODEL TRAINING — CLASSIFICATION
# ============================================================================
print("\n" + "=" * 60)
print("STEP 5: Classification — Predicting MI Class")
print("=" * 60)

cls_models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial'),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'SVM': SVC(kernel='rbf', C=10, gamma='scale', random_state=42),
    'MLP': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42, early_stopping=True),
}

cls_results = []
best_cls_model = None
best_cls_f1 = -1
best_cls_name = ''

for name, model in cls_models.items():
    print(f"\n  Training {name}...")
    model.fit(X_train, y_train_cls)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test_cls, y_pred)
    prec = precision_score(y_test_cls, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test_cls, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test_cls, y_pred, average='weighted', zero_division=0)

    # Cross-validation
    cv_scores = cross_val_score(model, X_scaled, y_cls, cv=kf, scoring='f1_weighted')
    cv_f1_mean = cv_scores.mean()
    cv_f1_std = cv_scores.std()

    cls_results.append({
        'Model': name,
        'Accuracy': round(acc, 4),
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'F1_Score': round(f1, 4),
        'CV_F1_Mean': round(cv_f1_mean, 4),
        'CV_F1_Std': round(cv_f1_std, 4),
    })
    print(f"    Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}  CV-F1={cv_f1_mean:.4f}±{cv_f1_std:.4f}")

    if f1 > best_cls_f1:
        best_cls_f1 = f1
        best_cls_model = model
        best_cls_name = name

cls_df = pd.DataFrame(cls_results)
cls_df.to_csv(os.path.join(RESULTS_DIR, 'classification_results.csv'), index=False)
print(f"\nClassification results saved.")

# ============================================================================
# SECTION 6: RESULT VISUALIZATIONS
# ============================================================================
print("\n" + "=" * 60)
print("STEP 6: Generating Result Visualizations")
print("=" * 60)

# 6a. Regression comparison bar chart
print("Generating regression comparison chart...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
models = reg_df['Model']
x = np.arange(len(models))
width = 0.6

axes[0].bar(x, reg_df['RMSE'], width, color='#e74c3c', edgecolor='black', alpha=0.8)
axes[0].set_xlabel('Model')
axes[0].set_ylabel('RMSE')
axes[0].set_title('RMSE (Lower is Better)')
axes[0].set_xticks(x)
axes[0].set_xticklabels(models, rotation=30, ha='right')

axes[1].bar(x, reg_df['MAE'], width, color='#f39c12', edgecolor='black', alpha=0.8)
axes[1].set_xlabel('Model')
axes[1].set_ylabel('MAE')
axes[1].set_title('MAE (Lower is Better)')
axes[1].set_xticks(x)
axes[1].set_xticklabels(models, rotation=30, ha='right')

axes[2].bar(x, reg_df['R2_Score'], width, color='#2ecc71', edgecolor='black', alpha=0.8)
axes[2].set_xlabel('Model')
axes[2].set_ylabel('R² Score')
axes[2].set_title('R² Score (Higher is Better)')
axes[2].set_xticks(x)
axes[2].set_xticklabels(models, rotation=30, ha='right')

plt.suptitle('Regression Model Comparison', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'regression_comparison.png'), bbox_inches='tight')
plt.close()

# 6b. Classification comparison bar chart
print("Generating classification comparison chart...")
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
models_cls = cls_df['Model']
x = np.arange(len(models_cls))

metrics_cls = ['Accuracy', 'Precision', 'Recall', 'F1_Score']
colors_cls = ['#3498db', '#9b59b6', '#1abc9c', '#e67e22']
titles_cls = ['Accuracy', 'Precision', 'Recall', 'F1 Score']

for i, (metric, color, title) in enumerate(zip(metrics_cls, colors_cls, titles_cls)):
    axes[i].bar(x, cls_df[metric], width, color=color, edgecolor='black', alpha=0.8)
    axes[i].set_xlabel('Model')
    axes[i].set_ylabel(title)
    axes[i].set_title(f'{title} (Higher is Better)')
    axes[i].set_xticks(x)
    axes[i].set_xticklabels(models_cls, rotation=30, ha='right')
    axes[i].set_ylim(0, 1.05)

plt.suptitle('Classification Model Comparison', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'classification_comparison.png'), bbox_inches='tight')
plt.close()

# 6c. Feature Importance (Random Forest)
print("Generating feature importance plot...")
rf_reg = reg_models['Random Forest']
importances = rf_reg.feature_importances_
indices = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 6))
top_n = min(12, len(feature_cols))
ax.barh(range(top_n), importances[indices[:top_n]], color='steelblue', edgecolor='black', alpha=0.8)
ax.set_yticks(range(top_n))
ax.set_yticklabels([feature_cols[i] for i in indices[:top_n]])
ax.invert_yaxis()
ax.set_xlabel('Feature Importance')
ax.set_title('Random Forest Feature Importance for MI Prediction')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'feature_importance.png'), bbox_inches='tight')
plt.close()

# 6d. Confusion Matrix (Best Classifier)
print(f"Generating confusion matrix for best classifier ({best_cls_name})...")
y_pred_best = best_cls_model.predict(X_test)
cm = confusion_matrix(y_test_cls, y_pred_best)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=class_names, yticklabels=class_names)
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title(f'Confusion Matrix — {best_cls_name}')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'confusion_matrix.png'), bbox_inches='tight')
plt.close()

# 6e. Actual vs Predicted (Best Regressor)
print("Generating actual vs predicted scatter plot...")
# Find best regressor by R²
best_reg_idx = reg_df['R2_Score'].idxmax()
best_reg_name = reg_df.loc[best_reg_idx, 'Model']
best_reg_model = reg_models[best_reg_name]
y_pred_reg = best_reg_model.predict(X_test)

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y_test_reg, y_pred_reg, alpha=0.5, color='steelblue', edgecolors='navy', s=30)
min_val = min(y_test_reg.min(), y_pred_reg.min())
max_val = max(y_test_reg.max(), y_pred_reg.max())
ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal (y=x)')
ax.set_xlabel('Actual Maintainability Index')
ax.set_ylabel('Predicted Maintainability Index')
ax.set_title(f'Actual vs Predicted MI — {best_reg_name} (R²={reg_df.loc[best_reg_idx, "R2_Score"]:.4f})')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'actual_vs_predicted.png'), bbox_inches='tight')
plt.close()

# ============================================================================
# SECTION 7: SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("EXPERIMENT COMPLETE — SUMMARY")
print("=" * 60)

print("\n--- Regression Results ---")
print(reg_df.to_string(index=False))

print("\n--- Classification Results ---")
print(cls_df.to_string(index=False))

print(f"\nBest Regressor: {best_reg_name} (R² = {reg_df.loc[best_reg_idx, 'R2_Score']:.4f})")
print(f"Best Classifier: {best_cls_name} (F1 = {best_cls_f1:.4f})")

# List generated files
print("\n--- Generated Files ---")
for root, dirs, files in os.walk(FIGURES_DIR):
    for f in files:
        print(f"  figures/{f}")
for root, dirs, files in os.walk(RESULTS_DIR):
    for f in files:
        print(f"  results/{f}")

print("\nAll done! Results ready for the paper.")
