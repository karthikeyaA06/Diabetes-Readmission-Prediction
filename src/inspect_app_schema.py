
import pandas as pd
import json
from pathlib import Path
from pandas.api.types import is_numeric_dtype

BASE_DIR = Path(__file__).resolve().parent.parent

# Load training dataset
X_train = pd.read_csv(
    BASE_DIR / "processed_data" / "X_train.csv"
)

schema = {
    "features": {},
    "categorical_columns": [],
    "numerical_columns": []
}

for col in X_train.columns:

    # Identify numerical columns by their actual data type
    if is_numeric_dtype(X_train[col]):

        schema["numerical_columns"].append(col)

        schema["features"][col] = {
            "type": "numerical",
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max()),
            "median": float(X_train[col].median())
        }

    else:
        # Treat all non-numerical columns as categorical
        values = (
            X_train[col]
            .fillna("Unknown")
            .astype(str)
            .unique()
            .tolist()
        )

        schema["categorical_columns"].append(col)

        schema["features"][col] = {
            "type": "categorical",
            "values": values,
            "default": (
                "Unknown" if "Unknown" in values else values[0]
            )
        }

# Create app folder
output = BASE_DIR / "app"
output.mkdir(exist_ok=True)

# Save schema
with open(output / "model_schema.json", "w") as f:
    json.dump(schema, f, indent=4)

print("\nSchema generated successfully!")
print("Total features:", len(X_train.columns))
print("Categorical features:", len(schema["categorical_columns"]))
print("Numerical features:", len(schema["numerical_columns"]))

print("\nCategorical columns:")
print(schema["categorical_columns"])

print("\nNumerical columns:")
print(schema["numerical_columns"])

print("\nSaved to:", output / "model_schema.json")
