"""Find real patient IDs from the dataset for each predicted outcome, to use in demos.

Run:  python src/find_demo_patients.py
Scans a random sample of patients (latest visit each), runs the saved CatBoost and LightGBM models,
and prints IDs where BOTH models agree. These are model predictions, not guaranteed outcomes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "app"))
from prediction import predict_proba_both  # noqa: E402

LABELS = ["No readmission", "Readmission within 30 days", "Readmission after 30 days"]
ACTUAL = {"NO": "No readmission", "<30": "Within 30 days", ">30": "After 30 days"}
SAMPLE = 1500  # patients to scan; raise it if a class has no match

data = pd.read_csv(BASE / "processed_data" / "cleaned_raw.csv", dtype={"patient_nbr": "string"})
train = pd.read_csv(BASE / "processed_data" / "X_train.csv")
latest = data.sort_values("encounter_id").groupby("patient_nbr").tail(1)
latest = latest.sample(min(SAMPLE, len(latest)), random_state=7)


def record(row):
    out = {}
    for c in train.columns:
        v = row.get(c)
        if pd.api.types.is_numeric_dtype(train[c]):
            v = pd.to_numeric(v, errors="coerce")
            out[c] = float(train[c].median() if pd.isna(v) else v)
        else:
            if pd.isna(v):
                levels = train[c].astype(str)
                v = "Unknown" if (levels == "Unknown").any() else levels.mode().iloc[0]
            out[c] = str(v)
    return out


found = {0: [], 1: [], 2: []}
for _, row in latest.iterrows():
    p = predict_proba_both(record(row))
    a, b = int(np.argmax(p["CatBoost"])), int(np.argmax(p["LightGBM"]))
    if a == b:
        found[a].append((p["CatBoost"][a], str(row["patient_nbr"]), row.get("readmitted", "?")))

print("\nPatients where both models agree (type the ID in 'Patient prediction'):\n")
for k in (0, 1, 2):
    best = sorted(found[k], reverse=True)[:4]
    print(f"== {LABELS[k]} ==")
    if not best:
        print("   none found in this sample - raise SAMPLE at the top of the file")
    for conf, pid, actual in best:
        print(f"   ID {pid}   CatBoost confidence {conf:.0%}   recorded outcome in data: {actual}")
    print()
