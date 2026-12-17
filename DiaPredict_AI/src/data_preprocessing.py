
import pandas as pd
import json
import joblib

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "processed_data" / "cleaned_raw.csv"
OUTPUT_DIR = BASE_DIR / "processed_data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("=" * 55)
print("FEATURE TRANSFORMATION AND SCALING")
print("=" * 55)

print("\nLoading cleaned dataset...")

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset shape:", df.shape)


# ==========================================
# 2. TARGET ENCODING
# ==========================================

target_mapping = {
    "NO": 0,
    "<30": 1,
    ">30": 2
}

df["readmitted"] = df["readmitted"].map(target_mapping)

if df["readmitted"].isnull().any():
    raise ValueError("Invalid target labels found!")

print("\nTarget encoding completed.")


# ==========================================
# 3. PATIENT GROUP INFORMATION
# ==========================================

groups = df["patient_nbr"]

if groups.isnull().any():
    raise ValueError("Missing patient IDs found!")


# ==========================================
# 4. FEATURE AND TARGET SEPARATION
# ==========================================

X = df.drop(
    columns=["encounter_id", "patient_nbr", "readmitted"]
)

y = df["readmitted"]

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCategorical features:", len(categorical_columns))
print("Numerical features:", len(numerical_columns))


# ==========================================
# 5. GROUP-BASED TRAIN TEST SPLIT
# ==========================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()

y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

groups_train = groups.iloc[train_idx].copy()
groups_test = groups.iloc[test_idx].copy()

print("\nPatient-level train-test split completed.")


# ==========================================
# 6. CATEGORICAL FEATURE TRANSFORMATION
# ==========================================

for col in categorical_columns:

    X_train[col] = (
        X_train[col].fillna("Unknown").astype(str)
    )

    X_test[col] = (
        X_test[col].fillna("Unknown").astype(str)
    )

print("Categorical feature transformation completed.")


# ==========================================
# 7. NUMERICAL IMPUTATION
# ==========================================

training_medians = {}

for col in numerical_columns:

    median_value = X_train[col].median()

    if pd.isna(median_value):
        raise ValueError(
            f"No valid training values in {col}"
        )

    training_medians[col] = float(median_value)

    X_train[col] = X_train[col].fillna(median_value)
    X_test[col] = X_test[col].fillna(median_value)

print("Numerical missing-value handling completed.")


# ==========================================
# 8. FEATURE SCALING
# ==========================================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

# Fit only on training numerical features
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numerical_columns] = scaler.fit_transform(
    X_train[numerical_columns]
)

# Transform test data using the training scaler
X_test_scaled[numerical_columns] = scaler.transform(
    X_test[numerical_columns]
)

# Save scaler for future use
joblib.dump(
    scaler,
    OUTPUT_DIR / "standard_scaler.pkl"
)

print("Standard scaling completed.")
print("Categorical columns retained without scaling.")


# ==========================================
# 9. MISSING VALUE VALIDATION
# ==========================================

for name, dataset in {
    "Training": X_train,
    "Testing": X_test,
    "Scaled Training": X_train_scaled,
    "Scaled Testing": X_test_scaled
}.items():

    missing = int(dataset.isnull().sum().sum())

    print(f"{name} missing values:", missing)

    if missing != 0:
        raise ValueError(
            f"Missing values detected in {name} data!"
        )


# ==========================================
# 10. PATIENT LEAKAGE VALIDATION
# ==========================================

train_patients = set(groups_train)
test_patients = set(groups_test)

overlap = len(train_patients.intersection(test_patients))

print("\nPatient overlap:", overlap)

if overlap != 0:
    raise ValueError("Patient leakage detected!")


# ==========================================
# 11. SAVE ORIGINAL MODEL DATASETS
# ==========================================

# These remain unscaled to preserve
# CatBoost and LightGBM compatibility.

X_train.to_csv(
    OUTPUT_DIR / "X_train.csv",
    index=False
)

X_test.to_csv(
    OUTPUT_DIR / "X_test.csv",
    index=False
)

y_train.to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False
)

y_test.to_csv(
    OUTPUT_DIR / "y_test.csv",
    index=False
)

groups_train.to_csv(
    OUTPUT_DIR / "groups_train.csv",
    index=False
)

groups_test.to_csv(
    OUTPUT_DIR / "groups_test.csv",
    index=False
)


# ==========================================
# 12. SAVE SCALED DATASETS
# ==========================================

X_train_scaled.to_csv(
    OUTPUT_DIR / "X_train_scaled.csv",
    index=False
)

X_test_scaled.to_csv(
    OUTPUT_DIR / "X_test_scaled.csv",
    index=False
)


# ==========================================
# 13. SAVE PREPROCESSING METADATA
# ==========================================

metadata = {

    "categorical_columns": categorical_columns,

    "numerical_columns": numerical_columns,

    "training_medians": training_medians,

    "feature_columns": X_train.columns.tolist(),

    "target_mapping": target_mapping,

    "scaling_method": "StandardScaler",

    "scaling_applied_to": numerical_columns,

    "scaler_file": "standard_scaler.pkl",

    "test_size": 0.20,

    "random_state": 42,

    "group_split": "patient_nbr",

    "categorical_encoding": "Native categorical values retained"
}

with open(
    OUTPUT_DIR / "preprocessing_metadata.json",
    "w"
) as file:

    json.dump(metadata, file, indent=4)


# ==========================================
# 14. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("PREPROCESSING SUMMARY")
print("=" * 55)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting target distribution:")
print(y_test.value_counts().sort_index())

print("\nNumerical features scaled:", len(numerical_columns))
print("Categorical features retained:", len(categorical_columns))

print("\nPatient overlap:", overlap)

print("\nSaved files:")
print("- X_train.csv")
print("- X_test.csv")
print("- y_train.csv")
print("- y_test.csv")
print("- X_train_scaled.csv")
print("- X_test_scaled.csv")
print("- standard_scaler.pkl")
print("- preprocessing_metadata.json")

print("\nFEATURE TRANSFORMATION COMPLETED SUCCESSFULLY!")
print("Output directory:", OUTPUT_DIR)
