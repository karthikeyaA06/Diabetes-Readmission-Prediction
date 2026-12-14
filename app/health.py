"""Start-up check: tells the user exactly what is missing and how to fix it."""
from pathlib import Path

CHECKS = [  # label, file, fix command, required to run
    ("Training data", "processed_data/X_train.csv", "python src/data_preprocessing.py", True),
    ("CatBoost readmission model", "models/catboost_balanced.cbm", "python src/train_catboost_balanced.py", True),
    ("LightGBM readmission model", "models/lightgbm_balanced.txt", "python src/train_lightgbm_balanced.py", True),
    ("Cleaned dataset", "processed_data/cleaned_raw.csv", "python src/data_cleaning.py", False),
    ("Data-quality results", "results/data_quality/after_cleaning.json", "python src/data_quality_visualization.py", False),
    ("Model comparison table", "results/model_comparison.csv", "python src/compare_models.py", False),
    ("Detailed model scores", "results/readmission/metrics.json", "python src/build_all.py", False),
    ("Diabetes type models", "models/diabetes_type_catboost.cbm", "python src/build_all.py", False),
    ("Diabetes detection models", "models/diabetes_detect_catboost.cbm", "python src/train_diabetes_detection.py", False),
]


def check(base):
    base = Path(base)
    return [{"label": label, "ok": (base / file).exists(), "fix": fix, "required": required}
            for label, file, fix, required in CHECKS]
