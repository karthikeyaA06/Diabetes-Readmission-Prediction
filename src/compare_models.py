
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

results = pd.DataFrame({
    "Model": [
        "CatBoost",
        "LightGBM",
        "CatBoost Balanced",
        "LightGBM Balanced"
    ],
    "Accuracy": [60.45, 58.52, 51.87, 52.34],
    "Macro F1": [40.37, 41.08, 45.39, 44.53]
})

print("\nMODEL COMPARISON")
print(results.to_string(index=False))

results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

# Accuracy comparison
plt.figure(figsize=(10, 5))
plt.bar(results["Model"], results["Accuracy"])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "accuracy_comparison.png", dpi=200)
plt.show()

# Macro F1 comparison
plt.figure(figsize=(10, 5))
plt.bar(results["Model"], results["Macro F1"])
plt.title("Model Macro F1 Comparison")
plt.ylabel("Macro F1 (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "macro_f1_comparison.png", dpi=200)
plt.show()

print("\nComparison files saved successfully!")