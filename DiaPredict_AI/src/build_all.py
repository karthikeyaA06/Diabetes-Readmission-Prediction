"""One command to produce every result the dashboard needs.

    python src/build_all.py

Needs processed_data/cleaned_raw.csv. Existing readmission models are only
evaluated, never overwritten.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit

from research_diabetes_types import DIAG, encounter_label, main as run_audit

BASE = Path(__file__).resolve().parent.parent
DATA, MODELS, RESULTS = BASE / "processed_data", BASE / "models", BASE / "results"
ITERATIONS = int(os.environ.get("ITERATIONS", 500))
TARGET = {"NO": 0, "<30": 1, ">30": 2}
READMIT_NAMES = ["No readmission", "Within 30 days", "After 30 days"]
TYPE_NAMES = ["Type 2 or unspecified", "Type 1"]  # 0, 1


def load():
    schema = json.loads((BASE / "app" / "model_schema.json").read_text())
    cats = schema["categorical_columns"]  # same columns the saved models were trained on
    df = pd.read_csv(DATA / "cleaned_raw.csv", dtype={c: str for c in cats}, low_memory=False)
    y = df["readmitted"].map(TARGET)
    X = df.drop(columns=["encounter_id", "patient_nbr", "readmitted"])
    for c in X.columns:
        X[c] = X[c].fillna("Unknown").astype(str) if c in cats else X[c]
    # same split settings as src/data_preprocessing.py
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train, test = next(split.split(X, y, groups=df["patient_nbr"]))
    return df, X, y, cats, train, test


def as_category(frame, cats):
    frame = frame.copy()
    for c in cats:
        frame[c] = frame[c].astype("category")
    return frame


def metrics(y_true, proba, names):
    pred = proba.argmax(axis=1)
    labels = list(range(len(names)))
    report = classification_report(y_true, pred, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    auc = (roc_auc_score(y_true, proba[:, 1]) if len(names) == 2 else
           roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=labels))
    return {
        "accuracy": accuracy_score(y_true, pred) * 100,
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0) * 100,
        "macro_precision": report["macro avg"]["precision"] * 100,
        "macro_recall": report["macro avg"]["recall"] * 100,
        "roc_auc": float(auc),
        "per_class": {n: {k: report[n][k] for k in ("precision", "recall", "support")} for n in names},
        "confusion_matrix": confusion_matrix(y_true, pred, labels=labels).tolist(),
        "classes": names,
    }


def evaluate_readmission(X_test, y_test, cats):
    out = {}
    for name, file in [("CatBoost", "catboost_model.cbm"), ("LightGBM", "lightgbm_model.txt"),
                       ("CatBoost Balanced", "catboost_balanced.cbm"),
                       ("LightGBM Balanced", "lightgbm_balanced.txt")]:
        try:
            if file.endswith(".cbm"):
                model = CatBoostClassifier()
                model.load_model(str(MODELS / file))
                proba = model.predict_proba(X_test[model.feature_names_])
            else:
                model = lgb.Booster(model_file=str(MODELS / file))
                proba = model.predict(as_category(X_test, cats)[model.feature_name()])
            out[name] = metrics(y_test, np.asarray(proba), READMIT_NAMES)
            print(f"{name}: accuracy {out[name]['accuracy']:.2f}  macro F1 {out[name]['macro_f1']:.2f}")
        except Exception as error:
            print(f"Skipped {name}: {error}")
    save(out, RESULTS / "readmission" / "metrics.json")


def train_catboost(X, y, cats):
    model = CatBoostClassifier(iterations=ITERATIONS, depth=6, learning_rate=0.05,
                               auto_class_weights="Balanced", random_seed=42,
                               loss_function="MultiClass", verbose=100,
                               allow_writing_files=False)
    model.fit(X, y, cat_features=cats)
    return model


def train_type_models(df, X, cats, train, test):
    label = pd.Series([encounter_label(r) for r in df[DIAG].astype(str).itertuples(index=False)])
    y = label.map({name: i for i, name in enumerate(TYPE_NAMES)})  # others -> NaN
    train, test = train[y.iloc[train].notna()], test[y.iloc[test].notna()]
    counts = {part: {n: int((y.iloc[idx] == i).sum()) for i, n in enumerate(TYPE_NAMES)}
              for part, idx in (("train", train), ("test", test))}
    print("Type label counts:", counts)
    if min(min(c.values()) for c in counts.values()) < 100:
        print("Not enough records in one class - type models NOT trained.")
        return label

    features = [c for c in X.columns if c not in DIAG]  # diag codes made the labels
    type_cats = [c for c in cats if c in features]
    X_train, X_test = X.iloc[train][features], X.iloc[test][features]
    y_train, y_test = y.iloc[train].astype(int), y.iloc[test].astype(int)

    cat = train_catboost(X_train, y_train, type_cats)
    light = lgb.LGBMClassifier(n_estimators=ITERATIONS, max_depth=6, learning_rate=0.05,
                               class_weight="balanced", random_state=42, verbosity=-1)
    light.fit(as_category(X_train, type_cats), y_train)

    MODELS.mkdir(exist_ok=True)
    cat.save_model(str(MODELS / "diabetes_type_catboost.cbm"))
    light.booster_.save_model(str(MODELS / "diabetes_type_lightgbm.txt"))
    save({
        "counts": counts,
        "features": features,
        "categorical": type_cats,
        "majority_baseline_accuracy": float(max(y_test.mean(), 1 - y_test.mean()) * 100),
        "models": {
            "CatBoost": metrics(y_test, cat.predict_proba(X_test), TYPE_NAMES),
            "LightGBM": metrics(y_test, light.predict_proba(as_category(X_test, type_cats)), TYPE_NAMES),
        },
    }, RESULTS / "diabetes_type" / "metrics.json")
    return label


def type_feature_experiment(X, y, cats, train, test, label):
    """Does adding the code-derived type help readmission prediction?"""
    X = X.assign(diabetes_type=label.values)
    model = train_catboost(X.iloc[train], y.iloc[train], cats + ["diabetes_type"])
    result = metrics(y.iloc[test], model.predict_proba(X.iloc[test]), READMIT_NAMES)
    save({"CatBoost Balanced + diabetes type": result}, RESULTS / "readmission" / "with_type_feature.json")


def save(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    if not (DATA / "cleaned_raw.csv").exists():
        raise SystemExit("Missing processed_data/cleaned_raw.csv - run src/data_cleaning.py first.")
    run_audit()
    df, X, y, cats, train, test = load()
    print(f"Train {len(train):,} | Test {len(test):,}")
    evaluate_readmission(X.iloc[test], y.iloc[test], cats)
    label = train_type_models(df, X, cats, train, test)
    type_feature_experiment(X, y, cats, train, test, label)
    try:
        import train_diabetes_detection
        train_diabetes_detection.main()
    except Exception as error:
        print("Diabetes detection training skipped:", error)
    print("\nDONE. Now run:  streamlit run app/app1.py")


if __name__ == "__main__":
    main()
