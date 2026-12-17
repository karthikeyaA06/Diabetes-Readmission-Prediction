"""Diabetes detection (has diabetes: yes/no) on the public Pima Indians dataset.

    python src/train_diabetes_detection.py

Separate from readmission: this predicts whether a person has diabetes from
measurements, using dataset/pima_diabetes.csv (768 women, aged 21+, Pima heritage).
Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI mean "not measured",
so they are treated as missing instead of real zeros.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from build_all import metrics, save

BASE = Path(__file__).resolve().parent.parent
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
NOT_MEASURED_IF_ZERO = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
CLASSES = ["No diabetes", "Diabetes"]


def make_models():
    return {
        "CatBoost": CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, random_seed=42,
                                       verbose=0, allow_writing_files=False),
        "LightGBM": lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=8,
                                       min_child_samples=15, random_state=42, verbosity=-1),
    }


def main():
    df = pd.read_csv(BASE / "dataset" / "pima_diabetes.csv")
    df[NOT_MEASURED_IF_ZERO] = df[NOT_MEASURED_IF_ZERO].replace(0, np.nan)
    X, y = df[FEATURES], df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    results, cross = {}, {}
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    for name, model in make_models().items():
        # 5-fold cross-validation too: 154 test rows alone give a noisy score
        proba = cross_val_predict(model, X, y, cv=folds, method="predict_proba")
        cross[name] = metrics(y, proba, CLASSES)
        model.fit(X_train, y_train)
        results[name] = metrics(y_test, model.predict_proba(X_test), CLASSES)
        if name == "CatBoost":
            model.save_model(str(BASE / "models" / "diabetes_detect_catboost.cbm"))
            importance = dict(zip(FEATURES, [float(v) for v in model.get_feature_importance()]))
        else:
            model.booster_.save_model(str(BASE / "models" / "diabetes_detect_lightgbm.txt"))
        print(f"{name}: test accuracy {results[name]['accuracy']:.1f}%  macro F1 {results[name]['macro_f1']:.1f}%  "
              f"| 5-fold accuracy {cross[name]['accuracy']:.1f}%  ROC-AUC {cross[name]['roc_auc']:.3f}")

    ranges = {c: {"min": float(df[c].min()), "max": float(df[c].max()), "median": float(df[c].median())}
              for c in FEATURES}
    save({"features": FEATURES, "classes": CLASSES, "rows": len(df),
          "train_rows": len(X_train), "test_rows": len(X_test),
          "class_counts": {CLASSES[i]: int((y == i).sum()) for i in (0, 1)},
          "majority_baseline_accuracy": float(max(y.mean(), 1 - y.mean()) * 100),
          "missing_zeros": {c: int((df[c].isna()).sum()) for c in NOT_MEASURED_IF_ZERO},
          "ranges": ranges, "importance": importance,
          "models": results, "cross_validated": cross},
         BASE / "results" / "diabetes_detection" / "metrics.json")
    print("Saved models and results/diabetes_detection/metrics.json")


if __name__ == "__main__":
    main()
