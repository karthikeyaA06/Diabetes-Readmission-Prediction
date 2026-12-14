import json
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
schema = json.load(open(BASE / "app" / "model_schema.json"))
features = schema["features"]

# how many rows we need so every dropdown option shows up
n = max(len(f["values"]) for f in features.values() if f["type"] == "categorical")

data = {}
for name, info in features.items():
    if info["type"] == "categorical":
        values = info["values"]
        cycle = [values[i % len(values)] for i in range(n)]
        data[name] = cycle + [info["default"]] * (n + 5)
    else:
        data[name] = [info["min"], info["max"]] + [info["median"]] * (2 * n + 3)

out = BASE / "processed_data" / "X_train.csv"
if out.exists():
    raise SystemExit(f"{out} already exists. Not overwriting real data with fake rows.")
out.parent.mkdir(exist_ok=True)
pd.DataFrame(data).to_csv(out, index=False)
print("Done! Created", out)