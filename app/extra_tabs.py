"""Data cleaning, diabetes type, performance and records tabs."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import storage

BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"
sys.path.insert(0, str(BASE / "src"))


def read_json(*parts):
    path = RESULTS.joinpath(*parts)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def show(fig, key):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#eeeeee"), margin=dict(t=45, b=10, l=10, r=10))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def bar(frame, x, y, title, key, **kwargs):
    show(px.bar(frame, x=x, y=y, title=title, barmode="group", **kwargs), key)


def missing_chart(before, after, key):
    columns = list(before)
    frame = pd.DataFrame({"Column": columns * 2,
                          "Missing": [before[c] for c in columns] + [after.get(c, 0) for c in columns],
                          "Stage": ["Before"] * len(columns) + ["After"] * len(columns)})
    bar(frame, "Column", "Missing", "Missing values before and after cleaning", key, color="Stage")


def cleaning_tab(features, prepare_record):
    st.subheader("How the data was cleaned")
    before = read_json("data_quality", "before_cleaning.json")
    after = read_json("data_quality", "after_cleaning.json")
    if before and after:
        st.dataframe(pd.DataFrame({
            "Measure": ["Records", "Columns", "Missing cells", "Duplicate rows"],
            "Before": [before[k] for k in ("total_rows", "total_columns", "missing_cells", "duplicate_rows")],
            "After": [after[k] for k in ("total_rows", "total_columns", "missing_cells", "duplicate_rows")],
        }), width="stretch", hide_index=True)
        missing_chart(before["missing_columns"], after["missing_columns"], "stored_missing")
        st.caption("weight was removed (mostly missing). Other categorical gaps became 'Unknown'; "
                   "numeric gaps use the median.")
        types = pd.DataFrame(before["data_types"].items(), columns=["Column", "Data type"])
        with st.expander("Data types, numeric and categorical columns"):
            st.dataframe(types, width="stretch", hide_index=True)
    raw = BASE / "dataset" / "diabetic_data.csv"
    if raw.exists():
        with st.expander("Raw dataset preview"):
            st.dataframe(pd.read_csv(raw, nrows=100), width="stretch")

    st.subheader("Feature selection and PCA")
    report = read_json("feature_selection", "feature_selection_report.json")
    if report:
        a, b, c = st.columns(3)
        a.metric("Numeric features", report["original_feature_count"])
        b.metric("Selected by ANOVA", report["selected_feature_count"])
        c.metric("PCA components", report["pca_components"],
                 f"{report['cumulative_explained_variance']:.2%} variance", delta_color="off")
        st.caption("PCA is analysis only. The prediction models use the original 46 features.")
    for name in ("pca_explained_variance.png", "feature_importance.png"):
        if (RESULTS / "feature_selection" / name).exists():
            st.image(str(RESULTS / "feature_selection" / name))

    st.subheader("Try it on new raw data")
    upload = st.file_uploader("Upload raw CSV in the UCI column format", type="csv")
    if upload is None:
        return
    try:
        from data_cleaning import clean_dataset
        data = pd.read_csv(upload, na_values=["?", " ?"], low_memory=False)
        if data.empty:
            st.error("The file has no rows.")
            return
        cleaned, removed = clean_dataset(data)
    except Exception as error:
        st.error(f"Could not read or clean this file: {error}")
        return
    st.dataframe(data.head(20), width="stretch")
    a, b, c = st.columns(3)
    a.metric("Rows before", len(data))
    b.metric("Rows after", len(cleaned))
    c.metric("Duplicates removed", removed)
    gaps = data.isna().sum()
    if gaps.any():
        missing_chart(gaps[gaps > 0].to_dict(), cleaned.isna().sum().to_dict(), "upload_missing")
    absent = [f for f in features if f not in cleaned.columns]
    if absent:
        st.error("Not predicting. These required columns are missing: " + ", ".join(absent))
        return
    if st.button("Predict cleaned rows"):
        from prediction import predict_both
        rows = cleaned.head(500)
        out = pd.DataFrame([predict_both(prepare_record(r)) for _, r in rows.iterrows()])
        st.caption(f"Predicted the first {len(rows)} rows.")
        long = out.melt(var_name="Model", value_name="Prediction").value_counts().reset_index(name="Rows")
        bar(long, "Prediction", "Rows", "Predictions on the uploaded data", "upload_pred", color="Model")
        st.dataframe(out, width="stretch")
        st.download_button("Download predictions CSV", out.to_csv(index=False), "predictions.csv")


def model_table(models):
    return pd.DataFrame([{"Model": n, "Accuracy": m["accuracy"], "Precision": m["macro_precision"],
                          "Recall": m["macro_recall"], "Macro F1": m["macro_f1"],
                          "ROC-AUC": m["roc_auc"]} for n, m in models.items()]).round(3)


def model_charts(models, prefix):
    table = model_table(models)
    st.dataframe(table, width="stretch", hide_index=True)
    long = table.melt("Model", ["Accuracy", "Precision", "Recall", "Macro F1"], "Metric", "Percent")
    bar(long, "Metric", "Percent", "Accuracy, precision, recall and F1", prefix + "m", color="Model")
    recall = pd.DataFrame([{"Class": c, "Model": n, "Recall": v["recall"]}
                           for n, m in models.items() for c, v in m["per_class"].items()])
    bar(recall, "Class", "Recall", "Recall for each class", prefix + "r", color="Model")
    columns = st.columns(2)
    for i, (name, m) in enumerate(models.items()):
        with columns[i % 2]:
            fig = px.imshow(m["confusion_matrix"], x=m["classes"], y=m["classes"], text_auto=True,
                            labels=dict(x="Predicted", y="Actual"), title=name,
                            color_continuous_scale="Reds")
            show(fig, f"{prefix}cm{i}")


def performance_tab():
    st.subheader("Readmission models")
    path = RESULTS / "model_comparison.csv"
    if path.exists():
        recorded = pd.read_csv(path)
        st.dataframe(recorded, width="stretch", hide_index=True)
        left, right = st.columns(2)
        with left:
            bar(recorded, "Model", "Accuracy", "Accuracy (%)", "acc")
        with right:
            bar(recorded, "Model", "Macro F1", "Macro F1 (%)", "f1")
    detail = read_json("readmission", "metrics.json")
    if detail:
        st.markdown("**Detailed evaluation of the saved models**")
        model_charts(detail, "read")
    else:
        st.info("Run `python src/build_all.py` for precision, recall, ROC-AUC and confusion matrices.")
    extra = read_json("readmission", "with_type_feature.json")
    if extra:
        st.markdown("**Experiment: diabetes type added as a feature**")
        rows = {**{k: v for k, v in (detail or {}).items() if k == "CatBoost Balanced"}, **extra}
        st.dataframe(model_table(rows), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Diabetes type models (a separate task)")
    types = read_json("diabetes_type", "metrics.json")
    if types:
        st.caption(f"Always guessing the larger class would score "
                   f"{types['majority_baseline_accuracy']:.2f}% accuracy, so compare Macro F1 and recall.")
        model_charts(types["models"], "type")
    else:
        st.info("Not trained yet. Run `python src/build_all.py`.")


def types_tab(cleaned, features, prepare_record, normalize):
    st.subheader("Diabetes types in the dataset")
    st.warning("Types are derived from ICD-9 diagnosis codes. They are not clinically confirmed.")
    st.markdown("""
- **Type 1:** the body produces little or no insulin (codes 250.x1, 250.x3)
- **Type 2:** insulin resistance; shared here with unspecified (250.x0, 250.x2)
- **Gestational:** arises during pregnancy (648.8x, which also covers abnormal glucose tolerance)
- **Other:** secondary (249, introduced October 2008) and monogenic forms (no dedicated code)
""")
    summary = BASE / "processed_data" / "diabetes_type_summary.csv"
    audit = BASE / "processed_data" / "diabetes_type_code_audit.csv"
    if summary.exists():
        frame = pd.read_csv(summary)
        bar(frame, "label", "encounters", "Encounters by code-derived category", "typedist", text_auto=True)
        st.dataframe(frame, width="stretch", hide_index=True)
    if audit.exists():
        with st.expander("Diagnosis code audit"):
            st.dataframe(pd.read_csv(audit, dtype={"code": str}), width="stretch", hide_index=True)

    st.subheader("Predict diabetes type")
    info = read_json("diabetes_type", "metrics.json")
    if not info or cleaned is None:
        st.info("Needs cleaned_raw.csv and trained type models: run `python src/build_all.py`.")
        return
    pid = normalize(st.text_input("Patient ID from the dataset", key="type_pid"))
    if not pid:
        return
    rows = cleaned[cleaned["patient_nbr"].astype(str).map(normalize) == pid]
    if rows.empty:
        st.error("Patient ID not found in the dataset.")
        return
    record = prepare_record(rows.sort_values("encounter_id").iloc[-1])
    from catboost import CatBoostClassifier
    import lightgbm as lgb
    frame = pd.DataFrame([record])[info["features"]]
    cat = CatBoostClassifier()
    cat.load_model(str(BASE / "models" / "diabetes_type_catboost.cbm"))
    light = lgb.Booster(model_file=str(BASE / "models" / "diabetes_type_lightgbm.txt"))
    encoded = frame.copy()
    for c in info["categorical"]:
        encoded[c] = encoded[c].astype("category")
    scores = {"CatBoost": float(cat.predict_proba(frame)[0][1]),
              "LightGBM": float(light.predict(encoded)[0])}
    for column, (name, p) in zip(st.columns(2), scores.items()):
        column.metric(name, "Type 1" if p >= 0.5 else "Type 2 or unspecified",
                      f"Type 1 score {p:.1%}", delta_color="off")
    st.caption("Uses the latest encounter. Diagnosis codes are not model inputs.")


def records_tab(cleaned):
    st.subheader("Registered demo patients")
    st.caption("Entered manually in this app. Kept separate from the historical UCI records.")
    registry = storage.load_registry()
    st.dataframe(registry, width="stretch", hide_index=True)
    st.download_button("Download patient records CSV", registry.to_csv(index=False), "patient_records.csv")
    st.subheader("Saved predictions")
    saved = storage.predictions()
    st.dataframe(saved, width="stretch", hide_index=True)
    st.download_button("Download predictions CSV", saved.to_csv(index=False), "saved_predictions.csv")
    if cleaned is not None:
        st.subheader("Historical UCI dataset")
        search = st.text_input("Filter by patient ID", key="dataset_filter").strip()
        view = cleaned[cleaned["patient_nbr"].astype(str) == search] if search else cleaned.head(200)
        st.caption(f"{len(cleaned):,} records in total; showing {len(view):,}.")
        st.dataframe(view, width="stretch", hide_index=True)
