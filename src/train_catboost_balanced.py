
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed_data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Load training data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

# Identify categorical columns
categorical_columns = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()

for col in categorical_columns:
    X_train[col] = X_train[col].fillna("Unknown").astype(str)

# Balanced CatBoost model
model = CatBoostClassifier(
    iterations=500,
    depth=6,
    learning_rate=0.05,
    loss_function="MultiClass",
    eval_metric="TotalF1",
    auto_class_weights="Balanced",
    random_seed=42,
    verbose=100,
    allow_writing_files=False
)

print("Starting balanced CatBoost training...")

model.fit(
    X_train,
    y_train,
    cat_features=categorical_columns
)

# Save separately to preserve baseline
model_path = MODEL_DIR / "catboost_balanced.cbm"
model.save_model(str(model_path))

print("\nBalanced CatBoost training completed!")
print("Model saved at:", model_path)