
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.decomposition import PCA

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed_data"
RESULT_DIR = BASE_DIR / "results" / "feature_selection"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("FEATURE SELECTION AND PCA")
print("=" * 55)

# ==========================================
# LOAD TRAINING DATA ONLY
# ==========================================

X = pd.read_csv(DATA_DIR / "X_train.csv")
y = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]

# Select numerical features for statistical selection and PCA
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()

X_numeric = X[numeric_cols].copy()

print("\nOriginal training records:", X.shape[0])
print("Original total features:", X.shape[1])
print("Numerical features:", len(numeric_cols))

# ==========================================
# 1. REMOVE ZERO-VARIANCE FEATURES
# ==========================================

variance_selector = VarianceThreshold(threshold=0)

X_variance = variance_selector.fit_transform(X_numeric)

variance_features = [
    col for col, selected
    in zip(numeric_cols, variance_selector.get_support())
    if selected
]

X_variance_df = pd.DataFrame(
    X_variance,
    columns=variance_features
)

print("\nFeatures after variance selection:", len(variance_features))

# ==========================================
# 2. STATISTICAL FEATURE SELECTION
# ==========================================

k = min(10, len(variance_features))

selector = SelectKBest(
    score_func=f_classif,
    k=k
)

X_selected = selector.fit_transform(X_variance_df, y)

selected_features = [
    col for col, selected
    in zip(variance_features, selector.get_support())
    if selected
]

scores = selector.scores_

feature_scores = pd.DataFrame({
    "Feature": variance_features,
    "F_Score": scores
}).sort_values("F_Score", ascending=False)

X_selected_df = pd.DataFrame(
    X_selected,
    columns=selected_features
)

feature_scores.to_csv(
    RESULT_DIR / "feature_scores.csv",
    index=False
)

X_selected_df.to_csv(
    RESULT_DIR / "selected_features_train.csv",
    index=False
)

print("\nSelected features:")
print(selected_features)

# ==========================================
# 3. FEATURE IMPORTANCE GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_scores.head(10),
    x="F_Score",
    y="Feature"
)

plt.title("Top Numerical Features - ANOVA F-Scores")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

# ==========================================
# 4. PCA
# ==========================================

# Standardize selected features
pca_scaler = StandardScaler()

X_scaled = pca_scaler.fit_transform(X_selected_df)

# Calculate full explained variance
pca_full = PCA()

pca_full.fit(X_scaled)

cumulative_variance = np.cumsum(
    pca_full.explained_variance_ratio_
)

# Retain enough components for 95% variance
n_components = np.searchsorted(
    cumulative_variance, 0.95
) + 1

pca = PCA(n_components=n_components)

X_pca = pca.fit_transform(X_scaled)

pca_columns = [
    f"PC{i+1}" for i in range(n_components)
]

pca_df = pd.DataFrame(
    X_pca,
    columns=pca_columns
)

pca_df.to_csv(
    RESULT_DIR / "pca_training_data.csv",
    index=False
)

# Save PCA model and scaler
joblib.dump(
    pca_scaler,
    RESULT_DIR / "pca_scaler.pkl"
)

joblib.dump(
    pca,
    RESULT_DIR / "pca_model.pkl"
)

# ==========================================
# 5. EXPLAINED VARIANCE GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o"
)

plt.axhline(
    y=0.95,
    linestyle="--",
    label="95% Variance"
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")

plt.title("PCA - Explained Variance")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "pca_explained_variance.png",
    dpi=300
)

plt.close()

# ==========================================
# 6. PCA 2D VISUALIZATION
# ==========================================

if n_components >= 2:

    plt.figure(figsize=(9, 6))

    sample_size = min(3000, len(pca_df))

    sample_indices = np.random.default_rng(42).choice(
        len(pca_df),
        sample_size,
        replace=False
    )

    plt.scatter(
        pca_df.iloc[sample_indices, 0],
        pca_df.iloc[sample_indices, 1],
        c=y.iloc[sample_indices],
        cmap="viridis",
        alpha=0.6,
        s=12
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.title("PCA - 2D Feature Projection")

    plt.colorbar(label="Readmission Class")

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "pca_2d_visualization.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 7. SAVE REPORT
# ==========================================

report = {
    "original_feature_count": len(numeric_cols),
    "features_after_variance_selection": len(variance_features),
    "selected_feature_count": len(selected_features),
    "selected_features": selected_features,
    "pca_components": int(n_components),
    "individual_explained_variance": (
        pca.explained_variance_ratio_.tolist()
    ),
    "cumulative_explained_variance": float(
        pca.explained_variance_ratio_.sum()
    ),
    "variance_threshold": 0.95,
    "selection_method": "ANOVA F-test"
}

with open(
    RESULT_DIR / "feature_selection_report.json",
    "w"
) as file:

    json.dump(report, file, indent=4)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print("Original numerical features:", len(numeric_cols))
print("After variance selection:", len(variance_features))
print("Selected features:", len(selected_features))
print("PCA components retained:", n_components)

print(
    "Explained variance:",
    round(pca.explained_variance_ratio_.sum() * 100, 2),
    "%"
)

print("\nResults saved in:", RESULT_DIR)

print("\nFEATURE SELECTION AND PCA COMPLETED!")
