
import pandas as pd
import json
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "diabetic_data.csv"
OUTPUT_DIR = BASE_DIR / "processed_data"
REPORT_DIR = BASE_DIR / "results" / "data_quality"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATASET
# ==========================================

def load_dataset():
    print("Loading original dataset...")

    df = pd.read_csv(
        DATA_PATH,
        na_values=["?", " ?"],
        low_memory=False
    )

    # Remove unnecessary spaces from categorical values
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    print("Dataset loaded:", df.shape)
    return df


# ==========================================
# DATA QUALITY REPORT
# ==========================================

def generate_quality_report(df, stage):

    report = {
        "stage": stage,
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_columns": {
            str(col): int(count)
            for col, count in df.isna().sum().items()
            if count > 0
        },
        "data_types": {
            str(col): str(dtype)
            for col, dtype in df.dtypes.items()
        }
    }

    return report


# ==========================================
# OUTLIER DETECTION
# ==========================================

def detect_outliers(df):

    numeric_cols = df.select_dtypes(
        include=["number"]
    ).columns

    # Exclude identifiers from outlier analysis
    excluded = [
        "encounter_id",
        "patient_nbr",
        "admission_type_id",
        "discharge_disposition_id",
        "admission_source_id"
    ]

    outlier_report = {}

    for col in numeric_cols:

        if col in excluded:
            continue

        series = df[col].dropna()

        if series.empty:
            continue

        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        count = int(
            ((series < lower) | (series > upper)).sum()
        )

        outlier_report[col] = {
            "lower_limit": float(lower),
            "upper_limit": float(upper),
            "outlier_count": count
        }

    return outlier_report


# ==========================================
# DATA CLEANING AND IMPUTATION
# ==========================================

def clean_dataset(df):

    print("\nStarting data cleaning...")

    cleaned_df = df.copy()

    # 1. Remove exact duplicate rows only
    before = len(cleaned_df)

    cleaned_df = cleaned_df.drop_duplicates()

    duplicates_removed = before - len(cleaned_df)

    # 2. Remove weight due to excessive missing values
    if "weight" in cleaned_df.columns:
        cleaned_df.drop(columns=["weight"], inplace=True)

    # 3. Handle invalid gender values
    if "gender" in cleaned_df.columns:
        cleaned_df["gender"] = cleaned_df["gender"].replace(
            ["Unknown/Invalid", ""],
            "Unknown"
        )

    # 4. Separate target column
    target = "readmitted"

    # 5. Impute missing categorical values
    categorical_cols = cleaned_df.select_dtypes(
        include=["object"]
    ).columns.tolist()

    for col in categorical_cols:

        if col == target:
            continue

        cleaned_df[col] = cleaned_df[col].fillna("Unknown")

    # 6. Impute missing numerical values using median
    numeric_cols = cleaned_df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    for col in numeric_cols:

        if cleaned_df[col].isna().any():

            median_value = cleaned_df[col].median()

            cleaned_df[col] = cleaned_df[col].fillna(
                median_value
            )

    # 7. Preserve all repeated patient encounters
    print("Exact duplicates removed:", duplicates_removed)
    print("Repeated patient encounters preserved.")
    print("Categorical missing values imputed with Unknown.")
    print("Numerical missing values imputed with median.")
    print("Weight column removed.")

    return cleaned_df, duplicates_removed


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    df = load_dataset()

    print("\nOriginal Dataset Shape:", df.shape)

    # Before cleaning report
    before_report = generate_quality_report(
        df,
        "Before Cleaning"
    )

    # Detect outliers before cleaning
    outlier_report = detect_outliers(df)

    # Perform cleaning
    cleaned_df, duplicates_removed = clean_dataset(df)

    # After cleaning report
    after_report = generate_quality_report(
        cleaned_df,
        "After Cleaning and Imputation"
    )

    after_report["duplicates_removed"] = duplicates_removed

    # Save cleaned dataset
    output_path = OUTPUT_DIR / "cleaned_raw.csv"

    cleaned_df.to_csv(
        output_path,
        index=False
    )

    # Save quality reports
    with open(
        REPORT_DIR / "before_cleaning.json",
        "w"
    ) as file:
        json.dump(before_report, file, indent=4)

    with open(
        REPORT_DIR / "after_cleaning.json",
        "w"
    ) as file:
        json.dump(after_report, file, indent=4)

    # Save outlier report
    with open(
        REPORT_DIR / "outlier_report.json",
        "w"
    ) as file:
        json.dump(outlier_report, file, indent=4)

    # Final summary
    print("\n========== CLEANING SUMMARY ==========")

    print("Original Shape:", df.shape)
    print("Cleaned Shape:", cleaned_df.shape)

    print("Duplicates Removed:", duplicates_removed)

    print(
        "Missing Cells Before:",
        before_report["missing_cells"]
    )

    print(
        "Missing Cells After:",
        after_report["missing_cells"]
    )

    print("\nCleaned dataset saved:", output_path)
    print("Quality reports saved:", REPORT_DIR)

    print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
