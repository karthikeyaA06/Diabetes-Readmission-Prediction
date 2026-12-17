"""Audit ICD-9-CM diabetes codes in diag_1..diag_3.

Run from the project root:  python src/research_diabetes_types.py
Writes: processed_data/diabetes_type_code_audit.csv
        processed_data/diabetes_type_summary.csv

Labels are derived from billing codes, not clinically confirmed diagnoses.
"""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "processed_data"
DIAG = ["diag_1", "diag_2", "diag_3"]


def classify(code):
    """Return the category for one ICD-9 code string, or None if not diabetes."""
    code = str(code).strip()
    head, _, tail = code.partition(".")
    if head == "250":
        # 250.xy: x = complication, y = type. The CSV drops trailing zeros
        # ("250" = 250.00, "250.8" = 250.80), so pad to two digits.
        if len(tail) > 2 or (tail and not tail.isdigit()):
            return "Invalid 250 code"
        fifth = tail.ljust(2, "0")[1]
        if fifth in "13":
            return "Type 1"
        if fifth in "02":
            return "Type 2 or unspecified"
        return "Invalid 250 code"
    if head == "249":
        return "Secondary"
    if head == "648" and tail.startswith("8"):
        return "Gestational or abnormal glucose in pregnancy"
    if head == "648" and tail.startswith("0"):
        return "Pre-existing diabetes in pregnancy"
    if code == "775.1":
        return "Neonatal"
    return None


def encounter_label(codes):
    """One label per encounter. Conflicting types stay 'Ambiguous'."""
    found = {c for c in map(classify, codes) if c}
    if not found:
        return "No diabetes code recorded"
    # 648.0x only says diabetes existed before pregnancy; a 250 code gives the type
    if len(found) > 1:
        found.discard("Pre-existing diabetes in pregnancy")
    return found.pop() if len(found) == 1 else "Ambiguous"


def main():
    path = OUT / "cleaned_raw.csv"
    df = pd.read_csv(path, usecols=["patient_nbr", *DIAG], dtype=str)

    long = df.melt(id_vars="patient_nbr", value_vars=DIAG,
                   var_name="field", value_name="code").dropna(subset=["code"])
    long["category"] = long["code"].map(classify)
    audit = (long.dropna(subset=["category"])
             .groupby(["category", "code", "field"]).size()
             .rename("occurrences").reset_index())
    audit.to_csv(OUT / "diabetes_type_code_audit.csv", index=False)

    df["label"] = [encounter_label(row) for row in df[DIAG].itertuples(index=False)]
    summary = df.groupby("label").agg(encounters=("label", "size"),
                                      patients=("patient_nbr", "nunique"))
    summary.sort_values("encounters", ascending=False).to_csv(OUT / "diabetes_type_summary.csv")
    print(summary.sort_values("encounters", ascending=False))


if __name__ == "__main__":
    main()
