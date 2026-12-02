
from prediction import predict_both
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

X_train = pd.read_csv(
    BASE_DIR / "processed_data" / "X_train.csv"
)

# Use one real training row to test the model-loading pipeline
sample = X_train.iloc[0].to_dict()

results = predict_both(sample)

print("\nPrediction test successful!")
print("CatBoost:", results["CatBoost"])
print("LightGBM:", results["LightGBM"])
