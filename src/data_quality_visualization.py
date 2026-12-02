
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "diabetic_data.csv"
CLEANED_PATH = BASE_DIR / "processed_data" / "cleaned_raw.csv"
REPORT_DIR = BASE_DIR / "results" / "data_quality"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def plot_missing_values():
    print("Generating missing values graph...")

    df = pd.read_csv(DATA_PATH, na_values=["?"], low_memory=False)

    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    plt.figure(figsize=(12, 7))
    missing.plot(kind="bar")

    plt.title("Missing Values by Column Before Cleaning")
    plt.xlabel("Dataset Columns")
    plt.ylabel("Number of Missing Values")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "missing_values_before.png", dpi=300)
    plt.close()


def plot_dataset_comparison():
    print("Generating dataset comparison graph...")

    with open(REPORT_DIR / "before_cleaning.json") as f:
        before = json.load(f)

    with open(REPORT_DIR / "after_cleaning.json") as f:
        after = json.load(f)

    labels = ["Before Cleaning", "After Cleaning"]
    rows = [before["total_rows"], after["total_rows"]]
    columns = [before["total_columns"], after["total_columns"]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    axes[0].bar(labels, rows)
    axes[0].set_title("Dataset Row Comparison")
    axes[0].set_ylabel("Number of Rows")

    axes[1].bar(labels, columns)
    axes[1].set_title("Dataset Column Comparison")
    axes[1].set_ylabel("Number of Columns")

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "dataset_comparison.png", dpi=300)
    plt.close()


def plot_missing_cells_comparison():
    print("Generating missing cells comparison graph...")

    with open(REPORT_DIR / "before_cleaning.json") as f:
        before = json.load(f)

    with open(REPORT_DIR / "after_cleaning.json") as f:
        after = json.load(f)

    labels = ["Before Cleaning", "After Cleaning"]
    values = [
        before["missing_cells"],
        after["missing_cells"]
    ]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values)

    plt.title("Missing Cells Before and After Structural Cleaning")
    plt.ylabel("Number of Missing Cells")

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "missing_cells_comparison.png", dpi=300)
    plt.close()


def main():
    plot_missing_values()
    plot_dataset_comparison()
    plot_missing_cells_comparison()

    print("\nAll visualizations generated successfully!")
    print("Saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
