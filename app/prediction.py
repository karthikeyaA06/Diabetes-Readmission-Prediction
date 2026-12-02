
import pandas as pd
import json
from pathlib import Path
from catboost import CatBoostClassifier
import lightgbm as lgb

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "processed_data"

# Load feature schema
with open(APP_DIR / "model_schema.json", "r") as f:
    schema = json.load(f)

# Load training features to preserve exact feature order
X_train = pd.read_csv(DATA_DIR / "X_train.csv")

FEATURES = X_train.columns.tolist()
CATEGORICAL = schema["categorical_columns"]

# Load CatBoost model
cat_model = CatBoostClassifier()
cat_model.load_model(
    str(MODEL_DIR / "catboost_balanced.cbm")
)

# Load LightGBM model
lgb_model = lgb.Booster(
    model_file=str(MODEL_DIR / "lightgbm_balanced.txt")
)

# Get the category levels used during LightGBM training
lgb_categories = {}

for col in CATEGORICAL:
    values = X_train[col].fillna("Unknown").astype(str)
    lgb_categories[col] = pd.Categorical(values).categories


def prepare_input(patient_data):

    # Preserve exact training feature order
    df = pd.DataFrame([patient_data])
    df = df[FEATURES]

    # CatBoost input
    cat_df = df.copy()

    for col in CATEGORICAL:
        cat_df[col] = cat_df[col].fillna("Unknown").astype(str)

    # LightGBM input
    lgb_df = df.copy()

    for col in CATEGORICAL:
        lgb_df[col] = pd.Categorical(
            lgb_df[col].fillna("Unknown").astype(str),
            categories=lgb_categories[col]
        )

    return cat_df, lgb_df


def predict_both(patient_data):

    cat_df, lgb_df = prepare_input(patient_data)

    cat_prediction = int(cat_model.predict(cat_df).ravel()[0])
    lgb_prediction = int(
        lgb_model.predict(lgb_df).argmax(axis=1)[0]
    )

    labels = {
        0: "No Readmission",
        1: "Readmission Within 30 Days",
        2: "Readmission After 30 Days"
    }

    return {
        "CatBoost": labels[cat_prediction],
        "LightGBM": labels[lgb_prediction]
    }
