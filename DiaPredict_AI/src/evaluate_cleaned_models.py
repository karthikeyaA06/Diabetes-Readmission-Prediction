
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path

from catboost import CatBoostClassifier
from lightgbm import Booster
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed_data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results" / "cleaned_model_evaluation"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Load test data
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

# Load metadata
with open(DATA_DIR / "preprocessing_metadata.json") as f:
    metadata = json.load(f)

categorical_columns = metadata["categorical_columns"]

# Prepare categorical values for CatBoost
X_cat = X_test.copy()

for col in categorical_columns:
    X_cat[col] = X_cat[col].fillna("Unknown").astype(str)

# Prepare categorical values for LightGBM
X_lgb = X_test.copy()

for col in categorical_columns:
    X_lgb[col] = X_lgb[col].fillna("Unknown").astype("category")

# Load CatBoost model
cat_model = CatBoostClassifier()
cat_model.load_model(str(MODEL_DIR / "catboost_balanced.cbm"))

# Load LightGBM model
lgb_model = Booster(
    model_file=str(MODEL_DIR / "lightgbm_balanced.txt")
)

# Predict
cat_predictions = np.asarray(
    cat_model.predict(X_cat)
).reshape(-1).astype(int)

lgb_probabilities = lgb_model.predict(X_lgb)
lgb_predictions = np.asarray(lgb_probabilities).argmax(axis=1)

models = {
    "CatBoost Balanced": cat_predictions,
    "LightGBM Balanced": lgb_predictions
}

results = []

class_names = [
    "No Readmission",
    "Within 30 Days",
    "After 30 Days"
]

for model_name, predictions in models.items():

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    results.append({
        "Model": model_name,
        "Accuracy": round(accuracy * 100, 2),
        "Macro F1": round(macro_f1 * 100, 2)
    })

    print("\n================================")
    print(model_name)
    print("================================")

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(macro_f1 * 100, 2), "%")

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=class_names,
        zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title(model_name + " Confusion Matrix")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    plt.savefig(
        RESULT_DIR / f"{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

# Save comparison
comparison = pd.DataFrame(results)

comparison.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

print("\nEvaluation completed successfully!")
print("Results saved at:", RESULT_DIR)
