
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed_data"
MODEL_DIR = BASE_DIR / "models"

# Load training data and patient groups
X = pd.read_csv(DATA_DIR / "X_train.csv")
y = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
groups = pd.read_csv(DATA_DIR / "groups_train.csv").squeeze()

# Create patient-level validation split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx].copy()
X_val = X.iloc[val_idx].copy()

y_train = y.iloc[train_idx]
y_val = y.iloc[val_idx]

# Identify categorical columns
categorical_columns = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()

for col in categorical_columns:
    X_train[col] = X_train[col].fillna("Unknown").astype(str)
    X_val[col] = X_val[col].fillna("Unknown").astype(str)

# Hyperparameter experiments
experiments = [
    {"depth": 4, "learning_rate": 0.05, "iterations": 500},
    {"depth": 6, "learning_rate": 0.05, "iterations": 500},
    {"depth": 8, "learning_rate": 0.05, "iterations": 500},
]

results = []
best_score = -1
best_model = None

for i, params in enumerate(experiments, start=1):

    print(f"\nExperiment {i}: {params}")

    model = CatBoostClassifier(
        iterations=params["iterations"],
        depth=params["depth"],
        learning_rate=params["learning_rate"],
        loss_function="MultiClass",
        eval_metric="TotalF1",
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=100,
        allow_writing_files=False
    )

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_columns,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=100
    )

    predictions = model.predict(X_val).ravel()

    macro_f1 = f1_score(
        y_val, predictions, average="macro"
    )

    accuracy = accuracy_score(y_val, predictions)

    print("Validation Accuracy:", accuracy)
    print("Validation Macro F1:", macro_f1)

    results.append({
        **params,
        "validation_accuracy": accuracy,
        "validation_macro_f1": macro_f1,
        "best_iteration": model.get_best_iteration()
    })

    if macro_f1 > best_score:
        best_score = macro_f1
        best_model = model

# Save best model
best_model.save_model(
    str(MODEL_DIR / "catboost_tuned.cbm")
)

# Save experiment results
results_df = pd.DataFrame(results)

results_df.to_csv(
    BASE_DIR / "results" / "catboost_tuning_results.csv",
    index=False
)

print("\nTUNING COMPLETED")
print(results_df.to_string(index=False))
print("\nBest validation Macro F1:", best_score)
print("Best model saved: models/catboost_tuned.cbm")
