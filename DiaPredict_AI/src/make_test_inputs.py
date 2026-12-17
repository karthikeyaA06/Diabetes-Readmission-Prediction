"""Made-up test inputs for the 'new patient' form, one set per predicted outcome.

Run:  python src/make_test_inputs.py
Tries thousands of random made-up combinations of the form fields, runs your saved models, and prints
inputs where BOTH models agree. Nothing here is real patient data. These are for testing the app only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "app"))
from prediction import CATEGORICAL, FEATURES, cat_model, lgb_categories, lgb_model  # noqa: E402

LABELS = ["No readmission", "Readmission within 30 days", "Readmission after 30 days"]
TRIES = 3000

train = pd.read_csv(BASE / "processed_data" / "X_train.csv")
ages = sorted(train["age"].dropna().astype(str).unique())
genders = [g for g in sorted(train["gender"].dropna().astype(str).unique()) if g in ("Male", "Female")]
insulin = sorted(train["insulin"].dropna().astype(str).unique())
rng = np.random.default_rng(11)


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


rows = [{"age": rng.choice(ages), "gender": rng.choice(genders), "insulin": rng.choice(insulin),
         "time_in_hospital": int(rng.integers(1, 15)), "num_medications": int(rng.integers(1, 40)),
         "number_diagnoses": int(rng.integers(1, 16)), "number_inpatient": int(rng.integers(0, 6)),
         "number_emergency": int(rng.integers(0, 5))} for _ in range(TRIES)]
for r in rows[TRIES // 2:]:  # half the tries are heavy-use patients, which is where early readmission shows up
    r.update(number_inpatient=int(rng.integers(2, 9)), number_emergency=int(rng.integers(1, 7)),
             num_medications=int(rng.integers(15, 50)), time_in_hospital=int(rng.integers(4, 15)))
frame = pd.DataFrame([record(r) for r in rows])[FEATURES]
cat_df, lgb_df = frame.copy(), frame.copy()
for c in CATEGORICAL:
    cat_df[c] = cat_df[c].fillna("Unknown").astype(str)
    lgb_df[c] = pd.Categorical(lgb_df[c].fillna("Unknown").astype(str), categories=lgb_categories[c])
cat_p, lgb_p = cat_model.predict_proba(cat_df), lgb_model.predict(lgb_df)  # whole batch at once
found = {0: [], 1: [], 2: []}
for i, r in enumerate(rows):
    a, b = int(np.argmax(cat_p[i])), int(np.argmax(lgb_p[i]))
    if a == b:
        found[a].append((cat_p[i][a] + lgb_p[i][a], r, cat_p[i][a]))

print("\nMade-up test inputs (both models agree). Use a NEW patient ID, then type these in the form.")
print("Admission and discharge dates: pick dates that are exactly 'Days in hospital' apart.\n")
for k in (0, 1, 2):
    print(f"== {LABELS[k]} ==")
    best = sorted(found[k], key=lambda x: -x[0])[:2]
    if not best:
        print("   none found - raise TRIES at the top of the file\n")
    for n, (_, r, conf) in enumerate(best, 1):
        print(f"   Test {n}  (CatBoost confidence {conf:.0%})")
        print(f"     Age group: {r['age']}   Gender: {r['gender']}   Insulin: {r['insulin']}")
        print(f"     Days in hospital: {r['time_in_hospital']}   Medications: {r['num_medications']}   "
              f"Diagnoses: {r['number_diagnoses']}")
        print(f"     Inpatient visits: {r['number_inpatient']}   Emergency visits: {r['number_emergency']}")
    print()
