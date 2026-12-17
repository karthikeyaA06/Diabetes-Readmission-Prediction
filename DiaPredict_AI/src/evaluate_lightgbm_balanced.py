
import pandas as pd
from pathlib import Path
from lightgbm import Booster
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed_data"
MODEL_PATH = BASE_DIR / "models" / "lightgbm_balanced.txt"

# Load test data
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

# Restore categorical columns
categorical_columns = X_test.select_dtypes(
    include=["object", "str"]
).columns.tolist()

for col in categorical_columns:
    X_test[col] = X_test[col].fillna("Unknown").astype("category")

# Load balanced LightGBM model
model = Booster(model_file=str(MODEL_PATH))

# Predict probabilities and classes
probabilities = model.predict(X_test)
y_pred = probabilities.argmax(axis=1)

# Evaluation
print("\nBALANCED LIGHTGBM EVALUATION")

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Macro F1 Score:", f1_score(y_test, y_pred, average="macro"))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    target_names=["NO", "<30", ">30"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
