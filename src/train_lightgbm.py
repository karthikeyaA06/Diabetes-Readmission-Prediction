
import pandas as pd
from pathlib import Path
from lightgbm import LGBMClassifier
import joblib

# Project paths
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

# Convert categorical columns into category dtype
for col in categorical_columns:
    X_train[col] = X_train[col].fillna("Unknown").astype("category")

# Create LightGBM model
model = LGBMClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    objective="multiclass",
    num_class=3,
    class_weight=None,
    random_state=42,
    verbosity=-1,
    n_jobs=-1
)

print("Starting LightGBM training...")

# Train model
model.fit(
    X_train,
    y_train,
    categorical_feature=categorical_columns
)

# Save trained model
model_path = MODEL_DIR / "lightgbm_model.txt"
model.booster_.save_model(str(model_path))

print("\nLightGBM training completed successfully!")
print("Number of trees:", model.booster_.num_trees())
print("Model saved at:", model_path)

