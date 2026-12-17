
import pandas as pd
import json
from pathlib import Path

from catboost import CatBoostClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed_data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "catboost_optimization"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD TRAINING DATA
# --------------------------------------------------

print("\nLOADING TRAINING DATA")

X = pd.read_csv(DATA_DIR / "X_train.csv")
y = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
groups = pd.read_csv(DATA_DIR / "groups_train.csv").squeeze()

y = y.astype(int)

print("Training shape:", X.shape)
print("Target distribution:")
print(y.value_counts().sort_index())

# --------------------------------------------------
# IDENTIFY CATEGORICAL FEATURES
# --------------------------------------------------

categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

for col in categorical_columns:
    X[col] = X[col].fillna("Unknown").astype(str)

print("\nCategorical features:", len(categorical_columns))

# --------------------------------------------------
# PATIENT-LEVEL VALIDATION SPLIT
# --------------------------------------------------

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

train_groups = set(groups.iloc[train_idx])
val_groups = set(groups.iloc[val_idx])

assert train_groups.isdisjoint(val_groups), \
    "Patient leakage detected!"

print("\nTRAINING RECORDS:", len(X_train))
print("VALIDATION RECORDS:", len(X_val))
print("PATIENT OVERLAP:", len(train_groups & val_groups))

# --------------------------------------------------
# HYPERPARAMETER EXPERIMENTS
# --------------------------------------------------

experiments = []

weight_options = [
    None,
    "Balanced",
    "SqrtBalanced"
]

depth_options = [6, 8]

best_score = -1
best_model = None
best_config = None

print("\nSTARTING CATBOOST OPTIMIZATION")

for weights in weight_options:

    for depth in depth_options:

        print("\n--------------------------------")
        print("Class weights:", weights)
        print("Depth:", depth)
        print("--------------------------------")

        params = {
            "iterations": 1200,
            "depth": depth,
            "learning_rate": 0.05,
            "loss_function": "MultiClass",
            "eval_metric": "MultiClass",
            "random_seed": 42,
            "verbose": False,
            "allow_writing_files": False,
            "thread_count": -1,
            "early_stopping_rounds": 100
        }

        if weights is not None:
            params["auto_class_weights"] = weights

        model = CatBoostClassifier(**params)

        model.fit(
            X_train,
            y_train,
            cat_features=categorical_columns,
            eval_set=(X_val, y_val),
            early_stopping_rounds=100,
            verbose=200
        )

        predictions = model.predict(X_val).reshape(-1).astype(int)

        accuracy = accuracy_score(y_val, predictions)

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        class_report = classification_report(
            y_val,
            predictions,
            labels=[0, 1, 2],
            target_names=["NO", "<30", ">30"],
            output_dict=True,
            zero_division=0
        )

        early_recall = class_report["<30"]["recall"]

        result = {
            "depth": depth,
            "class_weights": weights or "None",
            "best_iteration": int(model.get_best_iteration()),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "early_readmission_recall": early_recall
        }

        experiments.append(result)

        print("Accuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("Early readmission recall:", round(early_recall, 4))

        # Select using validation Macro F1
        if macro_f1 > best_score:

            best_score = macro_f1
            best_model = model
            best_config = result.copy()

# --------------------------------------------------
# SAVE EXPERIMENT RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(experiments)

results_df = results_df.sort_values(
    by="macro_f1",
    ascending=False
)

results_df.to_csv(
    RESULT_DIR / "optimization_results.csv",
    index=False
)

# --------------------------------------------------
# SAVE BEST MODEL
# --------------------------------------------------

best_model.save_model(
    str(MODEL_DIR / "catboost_optimized.cbm")
)

with open(RESULT_DIR / "best_config.json", "w") as f:
    json.dump(best_config, f, indent=4)

# --------------------------------------------------
# FINAL VALIDATION SUMMARY
# --------------------------------------------------

print("\n===================================")
print("CATBOOST OPTIMIZATION COMPLETED")
print("===================================")

print("\nEXPERIMENT COMPARISON:")
print(results_df.to_string(index=False))

print("\nBEST CONFIGURATION:")
print(best_config)

print("\nBEST VALIDATION MACRO F1:", best_score)

print("\nModel saved:")
print(MODEL_DIR / "catboost_optimized.cbm")

print("\nResults saved:")
print(RESULT_DIR)
