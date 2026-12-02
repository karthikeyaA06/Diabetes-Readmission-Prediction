
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier
import joblib

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed_data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Load processed data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

# Identify categorical columns
categorical_columns = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()

# Convert categorical values to strings
for col in categorical_columns:
    X_train[col] = X_train[col].fillna("Unknown").astype(str)

# Train CatBoost model
model = CatBoostClassifier(
    iterations=500,
    depth=6,
    learning_rate=0.05,
    loss_function="MultiClass",
    eval_metric="TotalF1",
    random_seed=42,
    verbose=100,
    allow_writing_files=False
)

print("Starting CatBoost training...")

model.fit(
    X_train,
    y_train,
    cat_features=categorical_columns
)

# Save trained model
model_path = MODEL_DIR / "catboost_model.cbm"
model.save_model(str(model_path))

print("\nCatBoost training completed successfully!")
print("Model saved at:", model_path)
