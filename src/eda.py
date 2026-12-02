
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "diabetic_data.csv"
OUTPUT_DIR = BASE_DIR / "eda_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Theme
sns.set_theme(style="whitegrid", palette="deep")

# Load dataset
df = pd.read_csv(DATA_PATH, na_values=["?"], low_memory=False)

print("=" * 55)
print("DIABETES READMISSION - EXPLORATORY DATA ANALYSIS")
print("=" * 55)

print("\nDataset Shape:", df.shape)
print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all").T)

# 1. Readmission distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="readmitted",
              order=["NO", "<30", ">30"])
plt.title("Readmission Distribution")
plt.xlabel("Readmission Category")
plt.ylabel("Number of Encounters")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_readmission_distribution.png")
plt.close()

# 2. Age distribution
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="age",
              order=[
                  "[0-10)", "[10-20)", "[20-30)",
                  "[30-40)", "[40-50)", "[50-60)",
                  "[60-70)", "[70-80)", "[80-90)",
                  "[90-100)"
              ])
plt.title("Patient Age Distribution")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_age_distribution.png")
plt.close()

# 3. Gender distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="gender")
plt.title("Patient Gender Distribution")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_gender_distribution.png")
plt.close()

# 4. Hospital stay distribution
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="time_in_hospital",
             bins=14, kde=True)
plt.title("Hospital Stay Duration")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_hospital_stay.png")
plt.close()

# 5. Number of medications
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="num_medications",
             bins=30, kde=True)
plt.title("Distribution of Number of Medications")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_medications.png")
plt.close()

# 6. Readmission by age
plt.figure(figsize=(12, 6))
sns.countplot(data=df, x="age", hue="readmitted",
              order=[
                  "[0-10)", "[10-20)", "[20-30)",
                  "[30-40)", "[40-50)", "[50-60)",
                  "[60-70)", "[70-80)", "[80-90)",
                  "[90-100)"
              ])
plt.title("Readmission Patterns Across Age Groups")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "06_readmission_by_age.png")
plt.close()

# 7. Readmission by gender
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="gender", hue="readmitted")
plt.title("Readmission by Gender")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "07_readmission_by_gender.png")
plt.close()

# 8. Correlation heatmap
numeric_columns = df.select_dtypes(include="number").columns
correlation = df[numeric_columns].corr()

plt.figure(figsize=(15, 11))
sns.heatmap(correlation, cmap="coolwarm",
            center=0, linewidths=0.3)
plt.title("Numerical Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "08_correlation_heatmap.png")
plt.close()

# 9. Outlier analysis
outlier_columns = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_medications",
    "number_inpatient",
    "number_emergency"
]

for col in outlier_columns:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=df[col])
    plt.title(f"Outlier Analysis - {col}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"outlier_{col}.png")
    plt.close()

# 10. Missing value analysis
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

plt.figure(figsize=(11, 6))
sns.barplot(x=missing.values, y=missing.index)
plt.title("Missing Values by Feature")
plt.xlabel("Missing Records")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "10_missing_values.png")
plt.close()

print("\nEDA completed successfully!")
print("Graphs saved in:", OUTPUT_DIR)
