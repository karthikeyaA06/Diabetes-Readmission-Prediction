"""The four dashboard tabs."""
import json
import sys
import plotly.graph_objects as go
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import effects
import storage
from report import build_pdf, build_records_pdf

BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"
sys.path.insert(0, str(BASE / "src"))

OUTCOMES = ["No readmission", "Within 30 days", "After 30 days"]
COLORS = ["#60A5FA", "#2DD4BF", "#F59E0B", "#3B82F6"]
FIELDS = {"age": "Age group", "gender": "Gender", "time_in_hospital": "Days in hospital",
          "num_medications": "Number of medications", "number_diagnoses": "Number of diagnoses",
          "number_inpatient": "Inpatient visits (past year)",
          "number_emergency": "Emergency visits (past year)", "insulin": "Insulin"}
REQUIRED = ["age", "gender", "num_medications", "number_diagnoses"]
VISIT = {"hospital_name": "Hospital", "appointment_date": "Appointment date", "admission_date": "Date of admission",
         "discharge_date": "Date of discharge"}
HELP = {"age": "Patient's age range in years", "gender": "Gender as recorded at admission",
        "num_medications": "Different medicines given during this stay",
        "number_diagnoses": "Total diagnoses entered for this stay",
        "number_inpatient": "Times admitted in the year before this visit",
        "number_emergency": "Emergency visits in the year before this visit",
        "insulin": "No, Steady, Up (dose raised) or Down (dose lowered)"}


# ---------- helpers ----------
def normalize(value):
    value = str(value).strip()
    return value[:-2] if value.endswith(".0") else value


def read_json(*parts):
    path = RESULTS.joinpath(*parts)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def show(fig, key):
    fig.update_layout(template="plotly_dark", colorway=COLORS, margin=dict(t=50, b=10, l=10, r=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#E6EDF7"), legend_title_text="")
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def bar(frame, x, y, title, key, **kwargs):
    show(px.bar(frame, x=x, y=y, title=title, barmode="group",
                color_discrete_sequence=COLORS, **kwargs), key)


def make_record(row, X_train):
    """The exact feature row the models expect; gaps filled the same way every time."""
    record = {}
    for column in X_train.columns:
        value = row.get(column)
        if pd.api.types.is_numeric_dtype(X_train[column]):
            value = pd.to_numeric(value, errors="coerce")
            record[column] = float(X_train[column].median() if pd.isna(value) else value)
        else:
            if pd.isna(value):
                levels = X_train[column].astype(str)
                value = "Unknown" if (levels == "Unknown").any() else levels.mode().iloc[0]
            record[column] = str(value)
    return record


# ---------- plain-language result, confidence and explanation ----------
def summarize(probabilities):
    cat_p, light_p = probabilities["CatBoost"], probabilities["LightGBM"]
    cat_i, light_i = cat_p.index(max(cat_p)), light_p.index(max(light_p))
    top = max(cat_p)
    level = "high" if top >= .6 else "moderate" if top >= .45 else "low"
    text = (f"CatBoost expects {OUTCOMES[cat_i].lower()}, with {level} model confidence ({top:.0%}). ")
    text += ("LightGBM agrees." if cat_i == light_i else
             f"LightGBM expects {OUTCOMES[light_i].lower()}, so the models disagree and this result should be "
             "treated with extra caution.")
    return text, cat_i, cat_i == light_i


def insight(probabilities, record):
    text, cat_i, agree = summarize(probabilities)
    st.markdown("#### In plain words")
    (st.success if agree else st.warning)(text + " These scores are model scores, not calibrated medical risk.")
    effects.speak_button(text)
    columns = st.columns(2)
    for column, (model, p) in zip(columns, probabilities.items()):
        i = p.index(max(p))
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=max(p) * 100, number={"suffix": "%"},
            title={"text": f"{model}: {OUTCOMES[i]}"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#60A5FA"},
                   "steps": [{"range": [0, 45], "color": "#7F1D1D"}, {"range": [45, 60], "color": "#78350F"},
                             {"range": [60, 100], "color": "#134E4A"}]}))
        fig.update_layout(height=250, margin=dict(t=60, b=10, l=30, r=30), paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#E6EDF7"))
        with column:
            st.plotly_chart(fig, width="stretch", theme=None, key=f"gauge_{model}")
    st.caption("Red: low confidence, yellow: moderate, green: high.")
    try:
        from prediction import explain_catboost
        why = explain_catboost(record, cat_i)
        why["Label"] = why["Feature"] + " = " + why["Value"]
        why["Direction"] = why["Effect"].map(lambda x: "Raises this outcome" if x > 0 else "Lowers this outcome")
        fig = px.bar(why, x="Effect", y="Label", orientation="h", color="Direction",
                     color_discrete_map={"Raises this outcome": "#0FA3A3", "Lowers this outcome": "#F59E0B"},
                     title=f"Why CatBoost said '{OUTCOMES[cat_i]}' (top 8 inputs)")
        show(fig, "why")
        st.caption("Bars show how much each input moved CatBoost's score for this outcome (SHAP values).")
    except Exception as error:
        st.caption(f"Explanation unavailable: {error}")


# ---------- about ----------
def about_tab():
    st.markdown("#### How it works")
    steps = [("Raw data", "101,766 hospital encounters"), ("Cleaning", "Fix gaps, drop weight, remove duplicates"),
             ("Patient-level split", "81,613 train, 20,153 test"), ("Features", "46 inputs, PCA as analysis"),
             ("Models", "CatBoost and LightGBM"), ("Dashboard", "Predict, explain, report")]
    html = '<div class="flow">' + '<span class="arrow">→</span>'.join(
        f'<div class="step"><b>{a}</b><small>{b}</small></div>' for a, b in steps) + "</div>"
    st.markdown(html, unsafe_allow_html=True)
    st.markdown("""
**Data:** UCI Diabetes 130-US Hospitals, 1999 to 2008. Patients are split so nobody appears in both training and testing.
Names are not in the data; they are typed in manually.

**Two separate tasks:** predicting hospital readmission (no readmission, within 30 days, after 30 days), and
classifying diabetes type. Diabetes type comes from ICD-9 diagnosis codes, so it is derived, not confirmed.
""")
    path = RESULTS / "model_comparison.csv"
    if path.exists():
        st.markdown("**Readmission models on the held-out test data**")
        st.dataframe(pd.read_csv(path), width="stretch", hide_index=True)
    st.markdown("#### Limitations")
    st.markdown("""
- Accuracy is modest (about 52% to 60% across three classes), so results are estimates, not diagnoses.
- Gestational and secondary diabetes are counted but not modelled. There are no separate readmission models per type.
- Diabetes detection from measurements uses 768 women of Pima Indian heritage aged 21 or older.
- Model scores are not calibrated probabilities.
- Do not enter real patient information. This is an academic research prototype.
""")
    st.markdown("#### Related research")
    for title, url in [
            ("Strack et al., 2014: Impact of HbA1c measurement on hospital readmission rates (the dataset paper)",
             "https://pubmed.ncbi.nlm.nih.gov/24804245/"),
            ("The 30-days hospital readmission risk in diabetic patients: predictive modeling with machine learning classifiers",
             "https://pmc.ncbi.nlm.nih.gov/articles/PMC8323261"),
            ("Comparative analysis of LSTM and traditional machine learning for diabetes patient readmission",
             "https://arxiv.org/abs/2406.19980v1"),
            ("Classifying type 1 and 2 diabetes using electronic health records",
             "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7038546/"),
            ("Machine learning and deep learning predictive models for type 2 diabetes: a systematic review",
             "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8686642/"),
            ("Machine learning for gestational diabetes: a narrative review",
             "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11197257/")]:
        st.markdown(f"- [{title}]({url})")
    st.caption("Tip: add ?intro=off to the web address to skip the opening animation.")


# ---------- home ----------
def pick_demo_patient(cleaned):
    """A real patient with several visits and a diabetes diagnosis code, so the demo shows everything."""
    codes = cleaned[["diag_1", "diag_2", "diag_3"]].astype(str)
    has_code = codes.apply(lambda c: c.str.startswith("250")).any(axis=1)
    visits = cleaned["patient_nbr"].map(cleaned["patient_nbr"].value_counts())
    pool = cleaned[has_code & (visits >= 2)]
    return normalize((pool if len(pool) else cleaned).iloc[0]["patient_nbr"])


def home_tab(cleaned, health):
    effects.greeting()
    problems = [h for h in health if not h["ok"]]
    st.markdown(f'<span class="badge {"warn" if problems else "ok"}">'
                f'{"%d item(s) need attention" % len(problems) if problems else "All system checks passed"}</span>',
                unsafe_allow_html=True)
    with st.expander("System check"):
        for h in health:
            st.markdown(("✅ " if h["ok"] else "⚠️ ") + h["label"] + ("" if h["ok"] else f" — run `{h['fix']}`"))
    if cleaned is not None and st.button("▶ Start demo with a real patient", type="primary",
                                         help="Opens a real patient from the dataset and runs both models"):
        st.session_state["saved_pid"] = pick_demo_patient(cleaned)
        st.session_state.pop("pid_box", None)
        st.session_state["page"] = "Patient prediction"
        st.rerun()
    for column, (label, value, tip) in zip(st.columns(4), [
            ("Hospital encounters", "101,766", "UCI Diabetes 130-US Hospitals, 1999 to 2008"),
            ("Training records", "81,613", "Split by patient, so no patient is in both sets"),
            ("Testing records", "20,153", "Held back to check the models"),
            ("Models used", "2", "CatBoost and LightGBM are both used for every prediction")]):
        column.metric(label, value, help=tip)
    st.markdown("#### What would you like to do?")
    cards = [("Patient prediction", "🧑\u200d⚕️", "Patient prediction",
              "Look up or register a patient and get both results."),
             ("Data cleaning", "🧹", "Clean raw data",
              "Upload a file, watch it cleaned and see the predictions."),
             ("Model performance", "📊", "Compare the models",
              "Accuracy, recall, confusion matrices and 3D charts."),
             ("Records & reports", "🗂️", "Records and reports",
              "Saved predictions with PDF and CSV downloads.")]
    for column, (page, icon, title, text) in zip(st.columns(4), cards):
        with column:
            st.markdown(f'<div class="tile"><span>{icon}</span><b>{title}</b><p>{text}</p></div>',
                        unsafe_allow_html=True)
            if st.button("Open", key="home_" + page, width="stretch"):
                st.session_state["page"] = page
                st.rerun()
    st.caption("Academic research prototype. Diabetes types come from diagnosis codes and are not "
               "confirmed diagnoses. Not for medical use.")


# ---------- patient ----------
def report_inputs(latest):
    """Visit and clinical details shown in a patient report."""
    stay = {label: latest[c] for c, label in VISIT.items() if pd.notna(latest.get(c))}
    return {**stay, **{label: latest[c] for c, label in FIELDS.items() if pd.notna(latest.get(c))}}


def individual_report(pid, X_train, cleaned):
    """The same PDF as on the patient page, built for any saved patient."""
    from prediction import predict_proba_both
    registry = storage.load_registry()
    history = registry[registry["patient_nbr"] == pid]
    registered = not history.empty
    if not registered and cleaned is not None:
        history = cleaned[cleaned["patient_nbr"].astype(str).map(normalize) == pid].sort_values("encounter_id")
    if history.empty:
        return None
    latest = history.iloc[-1]
    if registered:
        name, source = str(latest["patient_name"]), "Registered demo record"
        assumed = [c for c in X_train.columns if pd.isna(latest.get(c))]
    else:
        names = storage.predictions(pid)["patient_name"]
        name = names.iloc[-1] if len(names) and names.iloc[-1] != "Not provided" else ""
        source, assumed = "Historical UCI record", []
    probabilities = predict_proba_both(make_record(latest, X_train))
    return build_pdf(pid, name, source, report_inputs(latest), assumed, probabilities, history,
                     diabetes_info(latest, history, X_train), st.session_state.get("detections", {}).get(pid))


def patient_form(X_train, key, button, current_name=""):
    followup = key == "visit"  # a next visit has an appointment date, not admission and discharge dates
    with st.form(key):
        left, right = st.columns(2)
        name = left.text_input("Patient name", value=current_name, key=key + "_name",
                               help="Full name of the patient")
        hospital = right.text_input("Hospital name", key=key + "_hospital",
                                    help="Hospital where the patient was admitted")
        first, second = st.columns(2)
        if followup:
            appointment = first.date_input("Appointment date", key=key + "_appt", value=None, format="DD/MM/YYYY",
                                           min_value=date.today(), max_value=date.today() + timedelta(days=730),
                                           help="Date of the patient's next visit")
            admitted = discharged = None
        else:
            limits = dict(value=None, min_value=date(1990, 1, 1), max_value=date.today(), format="DD/MM/YYYY")
            admitted = first.date_input("Date of admission", key=key + "_in",
                                        help="Day the patient was admitted", **limits)
            discharged = second.date_input("Date of discharge", key=key + "_out",
                                           help="Days in hospital are calculated from these two dates", **limits)
        values, grid = {}, st.columns(4)
        for i, (column, label) in enumerate((c, t) for c, t in FIELDS.items() if c != "time_in_hospital"):
            with grid[i % 4]:
                if pd.api.types.is_numeric_dtype(X_train[column]):
                    values[column] = st.number_input(
                        label, int(X_train[column].min()), int(X_train[column].max()),
                        value=None, step=1, key=f"{key}_{column}", help=HELP[column])
                else:
                    values[column] = st.selectbox(
                        label, sorted(X_train[column].dropna().astype(str).unique()),
                        index=None, key=f"{key}_{column}", help=HELP[column])
        if st.form_submit_button(button, type="primary", help="Saves this visit and runs both models"):
            if followup:
                if (not name.strip() or not hospital.strip() or appointment is None
                        or any(values[c] is None for c in REQUIRED)):
                    st.warning("Enter name, hospital, appointment date, age, gender, medications and diagnoses.")
                    return None
                values.update(hospital_name=hospital.strip(), appointment_date=appointment.strftime("%d/%m/%Y"))
                return name.strip(), values
            if (not name.strip() or not hospital.strip() or admitted is None or discharged is None
                    or any(values[c] is None for c in REQUIRED)):
                st.warning("Enter name, hospital, both dates, age, gender, medications and diagnoses.")
                return None
            if discharged < admitted:
                st.warning("Date of discharge cannot be before date of admission.")
                return None
            days = max(1, (discharged - admitted).days)
            values.update(time_in_hospital=days, hospital_name=hospital.strip(),
                          admission_date=admitted.strftime("%d/%m/%Y"),
                          discharge_date=discharged.strftime("%d/%m/%Y"))
            return name.strip(), values
    return None


def patient_tab(X_train, cleaned):
    pid = normalize(st.text_input("Patient ID", value=st.session_state.get("saved_pid", ""), key="pid_box",
                                  placeholder="Type an ID and press Enter"))
    st.session_state["saved_pid"] = pid
    if not pid:
        st.info("Enter a patient ID. A new ID opens the registration form.")
        return
    registry = storage.load_registry()
    history = registry[registry["patient_nbr"] == pid]
    registered = not history.empty
    if not registered and cleaned is not None:
        history = cleaned[cleaned["patient_nbr"].astype(str).map(normalize) == pid]
        history = history.sort_values("encounter_id")
    if history.empty:
        st.markdown("#### New patient")
        entry = patient_form(X_train, "register", "Save and predict")
        if entry:
            storage.add_encounter(pid, *entry)
            st.rerun()
        return

    latest = history.iloc[-1]
    if registered:
        name, source = str(latest["patient_name"]), "Registered demo record"
        assumed = [c for c in X_train.columns if pd.isna(latest.get(c))]
    else:
        name = st.text_input("Patient name (not in the hospital data)", key="name_" + pid).strip()
        source, assumed = "Historical UCI record", []

    try:
        from prediction import predict_proba_both
        probabilities = predict_proba_both(make_record(latest, X_train))
    except Exception as error:
        st.error(f"Prediction failed: {error}")
        return
    results = {m: OUTCOMES[p.index(max(p))] for m, p in probabilities.items()}
    # CatBoost balanced has the higher Macro F1 of the two models used here
    saved = storage.predictions(pid)
    current = [name or "Not provided", source, results["CatBoost"], results["LightGBM"]]
    if saved.empty or list(saved.iloc[-1][["patient_name", "source", "catboost", "lightgbm"]]) != current:
        storage.save_prediction(pid, name or "Not provided", source, results)

    effects.analysing(f"{pid}-{len(history)}")
    effects.result_banner(results["CatBoost"], max(probabilities["CatBoost"]))
    a, b, c = st.columns(3)
    a.metric("Prediction (CatBoost)", results["CatBoost"], help="Main result: CatBoost has the higher Macro F1")
    b.metric("Second opinion (LightGBM)", results["LightGBM"], help="Compare with the main result")
    c.metric("Visits on record", len(history), help="All saved visits for this patient ID")
    stay = {label: latest[c] for c, label in VISIT.items() if pd.notna(latest.get(c))}
    if stay:
        for column, (label, value) in zip(st.columns(len(stay)), stay.items()):
            column.metric(label, value, help="From the latest visit")
    if registered and float(latest.get("time_in_hospital", 1)) > 14:
        st.caption("The models were trained on stays of 1 to 14 days, so treat this result with caution.")
    chart = pd.DataFrame([{"Model": m, "Outcome": o, "Probability": v}
                          for m, p in probabilities.items() for o, v in zip(OUTCOMES, p)])
    bar(chart, "Outcome", "Probability", "Prediction probabilities", "pred", color="Model")
    insight(probabilities, make_record(latest, X_train))

    diabetes = diabetes_section(latest, history, X_train)
    with st.expander("Check diabetes from measurements (glucose, BMI, age...)"):
        detection_tab(pid)
    st.download_button("Download this patient's report (PDF)", build_pdf(
        pid, name, source, report_inputs(latest), assumed, probabilities, history,
        diabetes, st.session_state.get("detections", {}).get(pid)),
        f"report_{pid}.pdf", "application/pdf", type="primary",
        help="Includes the prediction, the diabetes section, and every visit for this patient")

    with st.expander("Patient history"):
        columns = [c for c in ["encounter_id", "recorded_at", *VISIT, *FIELDS, "readmitted"] if c in history]
        st.dataframe(history[columns], width="stretch", hide_index=True)
    if registered:
        with st.expander("Add a new visit"):
            entry = patient_form(X_train, "visit", "Save visit and predict", name)
            if entry:
                storage.add_encounter(pid, *entry)
                st.rerun()


# ---------- data cleaning ----------
def missing_chart(before, after, key):
    columns = list(before)
    frame = pd.DataFrame({"Column": columns * 2,
                          "Missing values": [before[c] for c in columns] + [after.get(c, 0) for c in columns],
                          "Stage": ["Before"] * len(columns) + ["After"] * len(columns)})
    bar(frame, "Column", "Missing values", "Missing values before and after cleaning", key, color="Stage")


def cleaning_tab(X_train):
    st.markdown("#### 1. Give raw data")
    upload = st.file_uploader("Upload a raw CSV (same columns as diabetic_data.csv)", type="csv")
    raw_path = BASE / "dataset" / "diabetic_data.csv"
    sample = raw_path.exists() and st.toggle("Or use 50 sample rows from my dataset")
    if upload is not None or sample:
        process(upload if upload is not None else raw_path,
                None if upload is not None else 50, X_train)

    st.markdown("#### How the full dataset was cleaned")
    before = read_json("data_quality", "before_cleaning.json")
    after = read_json("data_quality", "after_cleaning.json")
    if before and after:
        for column, (label, key) in zip(st.columns(4), [
                ("Records", "total_rows"), ("Columns", "total_columns"),
                ("Missing cells", "missing_cells"), ("Duplicates", "duplicate_rows")]):
            column.metric(label, f"{after[key]:,}", f"before: {before[key]:,}", delta_color="off")
        missing_chart(before["missing_columns"], after["missing_columns"], "full_missing")
    with st.expander("Feature selection and PCA"):
        st.caption("Analysis only. The models use the original 46 features.")
        for name in ("feature_importance.png", "pca_explained_variance.png"):
            if (RESULTS / "feature_selection" / name).exists():
                st.image(str(RESULTS / "feature_selection" / name))


def process(source, rows, X_train):
    try:
        from data_cleaning import clean_dataset
        data = pd.read_csv(source, na_values=["?", " ?"], low_memory=False, nrows=rows)
        if data.empty:
            st.error("The file has no rows.")
            return
        cleaned, removed = clean_dataset(data)
    except Exception as error:
        st.error(f"Could not read or clean this file: {error}")
        return
    effects.analysing(f"file-{getattr(source, 'name', source)}-{getattr(source, 'size', rows)}")
    st.markdown("#### 2. Raw data")
    st.dataframe(data.head(20), width="stretch")
    st.markdown("#### 3. Cleaning")
    a, b, c = st.columns(3)
    a.metric("Rows before", len(data))
    b.metric("Rows after", len(cleaned))
    c.metric("Duplicates removed", removed)
    gaps = data.isna().sum()
    if gaps.any():
        missing_chart(gaps[gaps > 0].to_dict(), cleaned.isna().sum().to_dict(), "new_missing")
    absent = [f for f in X_train.columns if f not in cleaned.columns]
    if absent:
        st.error("Cannot predict. Missing columns: " + ", ".join(absent))
        return

    st.markdown("#### 4. Prediction")
    from prediction import predict_both
    cleaned = cleaned.head(500)
    names = {"Readmission Within 30 Days": OUTCOMES[1], "Readmission After 30 Days": OUTCOMES[2],
             "No Readmission": OUTCOMES[0]}
    out = pd.DataFrame([predict_both(make_record(r, X_train)) for _, r in cleaned.iterrows()]
                       ).apply(lambda column: column.map(names))
    counts = out.melt(var_name="Model", value_name="Prediction").value_counts().reset_index(name="Rows")
    bar(counts, "Prediction", "Rows", f"Predictions for {len(out)} cleaned rows", "new_pred", color="Model")
    ids = cleaned["patient_nbr"].astype(str).tolist() if "patient_nbr" in cleaned else ["-"] * len(out)
    table = pd.concat([pd.Series(ids, name="patient_nbr"), out], axis=1)
    st.dataframe(table, width="stretch", hide_index=True)
    left, right = st.columns(2)
    left.download_button("Download results (CSV)", table.to_csv(index=False), "predictions.csv")
    if right.button("Save these to records"):
        for pid, row in zip(ids, out.to_dict("records")):
            storage.save_prediction(normalize(pid), "Not provided", "Uploaded file", row)
        st.success(f"Saved {len(out)} records. See Records & reports.")
        st.rerun()


# ---------- diabetes type inside the patient page ----------
@st.cache_resource(show_spinner=False)
def _type_models(cat_path, light_path):
    """Load the Type 1 vs Type 2 models once, not on every click."""
    from catboost import CatBoostClassifier
    import lightgbm as lgb
    cat = CatBoostClassifier()
    cat.load_model(cat_path)
    return cat, lgb.Booster(model_file=light_path)


def diabetes_info(latest, history, X_train):
    """Diabetes category (from ICD-9 codes) and Type 1 vs Type 2 model scores. No screen output."""
    from research_diabetes_types import DIAG, encounter_label
    codes = [c for c in DIAG if c in history.columns]
    if codes and history[codes].notna().any().any():
        labels = [encounter_label(list(r)) for r in history[codes].astype(str).itertuples(index=False)]
        category = ", ".join(dict.fromkeys(labels))
        used = [str(latest.get(c)) for c in codes if pd.notna(latest.get(c))]
        codes_used = ", ".join(used) if used else "none recorded on the latest visit"
    else:
        category, codes_used = "Not available (no diagnosis codes for this patient)", "none"
    info = read_json("diabetes_type", "metrics.json")
    model_files = [BASE / "models" / "diabetes_type_catboost.cbm", BASE / "models" / "diabetes_type_lightgbm.txt"]
    scores, error = None, None
    if info and all(f.exists() for f in model_files):
        try:
            import lightgbm  # noqa: F401  (fails early with a clear message if missing)
            frame = pd.DataFrame([make_record(latest, X_train)])[info["features"]]
            cat, light = _type_models(str(model_files[0]), str(model_files[1]))
            encoded = frame.copy()
            for c in info["categorical"]:
                encoded[c] = encoded[c].astype("category")
            scores = {"CatBoost": float(cat.predict_proba(frame)[0][1]), "LightGBM": float(light.predict(encoded)[0])}
        except Exception as problem:
            error = str(problem)
    types = {n: f"{'Type 1' if p >= .5 else 'Type 2 or unspecified'} (Type 1 score {p:.1%})"
             for n, p in (scores or {}).items()}
    return {"category": category, "codes": codes_used, "scores": scores, "error": error, "types": types}


def diabetes_section(latest, history, X_train):
    """Diabetes type for this patient: from ICD-9 codes, and from the Type 1 vs Type 2 model."""
    st.markdown("#### Diabetes")
    d = diabetes_info(latest, history, X_train)
    if d["error"]:
        st.caption(f"Type model unavailable: {d['error']}")
    st.info("**From diagnosis codes:** " + d["category"]
            + "  \nBilling codes, not a confirmed diagnosis. 250.x1 and 250.x3 mean Type 1; "
            "250.x0 and 250.x2 mean Type 2 or unspecified.")
    b, c = st.columns(2)
    if d["scores"]:
        for column, (name, p) in zip((b, c), d["scores"].items()):
            column.metric(f"{name}: type model", "Type 1" if p >= .5 else "Type 2 or unspecified",
                          f"Type 1 score {p:.1%}", delta_color="off",
                          help="Predicted without using the diagnosis codes, so it is a separate estimate")
    else:
        b.caption("Type model results appear after python src/build_all.py has finished.")
    st.caption(f"What this considers: the diagnosis codes on the latest visit ({d['codes']}) for the category; "
               "the visit details (age, stay, medications, lab results and so on, without the diagnosis codes) "
               "for the two type models. It is separate from the readmission result.")
    return d


# ---------- diabetes detection ----------
DETECT_LABELS = {"Pregnancies": "Pregnancies", "Glucose": "Glucose (mg/dL)",
                 "BloodPressure": "Blood pressure (mm Hg)", "SkinThickness": "Skin thickness (mm)",
                 "Insulin": "Insulin (mu U/ml)", "BMI": "BMI", "DiabetesPedigreeFunction": "Family history score",
                 "Age": "Age (years)"}
DETECT_HELP = {"Glucose": "Blood sugar from a glucose tolerance test. Required.",
               "BloodPressure": "Diastolic blood pressure. Leave empty if not measured.",
               "SkinThickness": "Triceps skin fold thickness. Leave empty if not measured.",
               "Insulin": "2-hour serum insulin. Leave empty if not measured.",
               "BMI": "Body mass index. Leave empty if not measured.",
               "DiabetesPedigreeFunction": "Score of diabetes in relatives, usually 0.1 to 2.5",
               "Pregnancies": "Number of times pregnant", "Age": "Age in years. Required."}


@st.cache_resource(show_spinner=False)
def _detect_models(cat_path, light_path):
    from catboost import CatBoostClassifier
    import lightgbm as lgb
    cat = CatBoostClassifier()
    cat.load_model(cat_path)
    return cat, lgb.Booster(model_file=light_path)


MIN_ALLOWED = {"Glucose": 40.0, "BMI": 10.0, "Age": 1.0}  # below these the value is almost certainly a typing mistake


def detection_tab(pid=None):
    info = read_json("diabetes_detection", "metrics.json")
    if not info:
        st.error("Diabetes detection results are missing. Run: python src/train_diabetes_detection.py")
        return
    st.caption("Trained on 768 women of Pima heritage aged 21+, so it does not represent everyone. "
               "Academic prototype, not a diagnosis.")
    main = ("Glucose", "BMI", "Age")

    def field(column):
        r = info["ranges"][column]
        step = 0.01 if column == "DiabetesPedigreeFunction" else (0.1 if column == "BMI" else 1.0)
        return st.number_input(DETECT_LABELS[column], min_value=MIN_ALLOWED.get(column, 0.0),
                               max_value=float(r["max"]) * 1.5, value=None, step=step, key="d_" + column,
                               help=DETECT_HELP[column], placeholder="Enter value")

    with st.form("detect"):
        values = {}
        for column, box in zip(main, st.columns(3)):
            with box:
                values[column] = field(column)
        with st.expander("More measurements (optional)"):
            others = [c for c in info["features"] if c not in main]
            for column, box in zip(others, st.columns(len(others))):
                with box:
                    values[column] = field(column)
        go = st.form_submit_button("Check for diabetes", type="primary", help="Runs both models")
    key = pid or "_"
    results = st.session_state.setdefault("detections", {})
    if go:
        if not values["Glucose"] or values["Age"] is None:
            st.warning("Please enter glucose and age.")
            return
        import numpy as np
        zero_means_missing = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")  # as in training
        row = pd.DataFrame([{c: np.nan if values[c] is None or (values[c] == 0 and c in zero_means_missing)
                             else values[c] for c in info["features"]}])
        cat, light = _detect_models(str(BASE / "models" / "diabetes_detect_catboost.cbm"),
                                    str(BASE / "models" / "diabetes_detect_lightgbm.txt"))
        scores = {"CatBoost": float(cat.predict_proba(row)[0][1]), "LightGBM": float(light.predict(row)[0])}
        effects.analysing(str(sorted(values.items(), key=str)), "analysed_detect")
        outside = [f"{DETECT_LABELS[c]} {values[c]:g} is outside the {info['ranges'][c]['min']:g} to "
                   f"{info['ranges'][c]['max']:g} seen in training" for c in info["features"]
                   if values[c] and not info["ranges"][c]["min"] <= values[c] <= info["ranges"][c]["max"]]
        if values["Age"] < 21:
            outside.append("Age is under 21, the youngest age in training")
        results[key] = {"values": {DETECT_LABELS[c]: (None if row.iloc[0][c] != row.iloc[0][c] else float(row.iloc[0][c]))
                                   for c in info["features"]},
                        "scores": scores, "outside": outside,
                        "agree": (scores["CatBoost"] >= .5) == (scores["LightGBM"] >= .5)}
    elif key not in results:
        st.info("Enter glucose and age (BMI helps). Anything left empty is treated as not measured. "
                "The result is added to the patient report.")
        return
    shown = results[key]
    scores = shown["scores"]
    effects.detection_banner(scores["CatBoost"] >= 0.5, scores["CatBoost"])
    for text in shown["outside"]:
        st.warning(text + ". Treat the result with caution.")
    if not shown["agree"]:
        st.warning("The two models disagree, so this result is uncertain.")
    a, b = st.columns(2)
    for column, (name, p) in zip((a, b), scores.items()):
        column.metric(name, "Diabetes likely" if p >= 0.5 else "Not likely", f"Diabetes score {p:.1%}", delta_color="off")
    st.caption("What this considers: only the measurements entered above. Empty boxes count as not measured. "
               "It does not use the hospital record or the readmission result.")
    chart = pd.DataFrame([{"Model": m, "Outcome": o, "Probability": q}
                          for m, p in scores.items() for o, q in (("No diabetes", 1 - p), ("Diabetes", p))])
    bar(chart, "Outcome", "Probability", "Model probabilities", "detect_prob", color="Model")
    imp = pd.DataFrame({"Measurement": [DETECT_LABELS[k] for k in info["importance"]],
                        "Importance": list(info["importance"].values())}).sort_values("Importance")
    show(px.bar(imp, x="Importance", y="Measurement", orientation="h", title="What the model relies on most",
                color_discrete_sequence=COLORS), "detect_imp")


# ---------- performance ----------
def model_table(models):
    return pd.DataFrame([{"Model": n, "Accuracy": m["accuracy"], "Precision": m["macro_precision"],
                          "Recall": m["macro_recall"], "Macro F1": m["macro_f1"],
                          "ROC-AUC": m["roc_auc"]} for n, m in models.items()]).round(3)


def details(models, prefix):
    st.dataframe(model_table(models), width="stretch", hide_index=True)
    recall = pd.DataFrame([{"Class": c, "Model": n, "Recall": v["recall"]}
                           for n, m in models.items() for c, v in m["per_class"].items()])
    bar(recall, "Class", "Recall", "Recall for each class", prefix + "recall", color="Model")
    columns = st.columns(2)
    for i, (name, m) in enumerate(models.items()):
        with columns[i % 2]:
            show(px.imshow(m["confusion_matrix"], x=m["classes"], y=m["classes"], text_auto=True,
                           labels=dict(x="Predicted", y="Actual"), title=name,
                           color_continuous_scale=["#16223A", "#0B3D91", "#2DD4BF"]), f"{prefix}cm{i}")


def performance_tab():
    st.markdown("#### Readmission models")
    path = RESULTS / "model_comparison.csv"
    if path.exists():
        recorded = pd.read_csv(path)
        long = recorded.melt("Model", ["Accuracy", "Macro F1"], "Metric", "Percent")
        bar(long, "Model", "Percent", "Accuracy and Macro F1 (%)", "main", color="Metric", text_auto=".2f")
        three_d(recorded)
    outcomes = pd.DataFrame({"Outcome": OUTCOMES, "Encounters": [54864, 11357, 35545]})
    left, right = st.columns(2)
    with left:
        show(px.pie(outcomes, names="Outcome", values="Encounters", hole=.55,
                    color_discrete_sequence=COLORS, title="Readmission outcomes in the data"), "outcomes")
    summary = BASE / "processed_data" / "diabetes_type_summary.csv"
    with right:
        if summary.exists():
            bar(pd.read_csv(summary), "label", "encounters", "Diabetes types (from ICD-9 codes)", "types")
        else:
            st.info("Diabetes type chart appears after python src/build_all.py finishes.")
    detail = read_json("readmission", "metrics.json")
    if detail:
        with st.expander("Precision, recall, ROC-AUC and confusion matrices"):
            details(detail, "read")

    st.markdown("#### Diabetes detection models: has diabetes or not")
    detect = read_json("diabetes_detection", "metrics.json")
    if detect:
        st.caption(f"Pima Indians dataset, {detect['rows']} people. Always guessing 'no diabetes' would score "
                   f"{detect['majority_baseline_accuracy']:.1f}%. The test set is small ({detect['test_rows']} rows), "
                   "so 5-fold cross-validated scores are shown too.")
        details(detect["models"], "detect")
        st.markdown("**5-fold cross-validated scores (more reliable)**")
        st.dataframe(model_table(detect["cross_validated"]), width="stretch", hide_index=True)

    st.markdown("#### Diabetes type models: Type 1 vs Type 2 or unspecified")
    types = read_json("diabetes_type", "metrics.json")
    if not types:
        st.info("Not trained yet. Run python src/build_all.py")
        return
    st.caption("Types come from diagnosis codes, not confirmed diagnoses. Always guessing the larger "
               f"class would score {types['majority_baseline_accuracy']:.2f}% accuracy.")
    details(types["models"], "type")


def three_d(recorded):
    st.markdown("#### 3D model view")
    st.caption("Drag to rotate, scroll to zoom, point at a bar to see its value.")
    models = [m.replace(" Balanced", "<br>Balanced") for m in recorded["Model"]]
    metrics = ["Macro F1", "Accuracy"]  # shorter bars in front
    st.plotly_chart(effects.bars_3d("Model comparison in 3D", models, metrics,
                                    [list(recorded[m]) for m in metrics], "Percent", "%"),
                    width="stretch", theme=None, key="three_models")
    detail = read_json("readmission", "metrics.json")
    if detail:
        name = st.selectbox("Confusion matrix in 3D for", list(detail))
        m = detail[name]
        st.plotly_chart(effects.bars_3d(f"{name}: actual vs predicted",
                                        [f"Predicted: {c}" for c in m["classes"]],
                                        [f"Actual: {c}" for c in m["classes"]],
                                        m["confusion_matrix"], "Records"),
                        width="stretch", theme=None, key="three_confusion")


# ---------- records ----------
def records_tab(cleaned, X_train=None):
    saved = storage.predictions()
    registry = storage.load_registry()
    a, b, c = st.columns(3)
    a.metric("Predictions saved", len(saved))
    b.metric("Registered visits", len(registry))
    c.metric("Dataset records", 0 if cleaned is None else f"{len(cleaned):,}")
    if len(saved):
        counts = saved["catboost"].value_counts().rename_axis("Outcome").reset_index(name="Records")
        bar(counts, "Outcome", "Records", "Saved predictions by outcome (CatBoost)", "saved_chart")
        st.dataframe(saved, width="stretch", hide_index=True)
        st.markdown("#### Individual patient report")
        names = saved.drop_duplicates("patient_nbr", keep="last").set_index("patient_nbr")["patient_name"]
        pick = st.selectbox("Choose a patient", list(names.index), index=None, key="report_pick",
                            format_func=lambda p: f"{p} - {names[p]}", placeholder="Choose a patient ID",
                            help="Downloads the report for this one patient")
        if pick and X_train is not None:
            pdf = individual_report(pick, X_train, cleaned)
            if pdf:
                st.download_button(f"Download report for patient {pick} (PDF)", pdf, f"report_{pick}.pdf",
                                   "application/pdf", type="primary")
        st.markdown("#### All records")
        x, y = st.columns(2)
        x.download_button("Download all records report (PDF)", build_records_pdf(saved), "records_report.pdf",
                          "application/pdf")
        y.download_button("Download records (CSV)", saved.to_csv(index=False), "records.csv")
    else:
        st.info("No predictions saved yet. Make one in Patient prediction.")
    if len(registry):
        st.markdown("#### Visit records")
        st.dataframe(registry, width="stretch", hide_index=True)
        st.download_button("Download visit records (CSV)", registry.to_csv(index=False), "visits.csv")
    if cleaned is not None:
        with st.expander("Browse the hospital dataset"):
            search = normalize(st.text_input("Filter by patient ID", key="filter"))
            view = cleaned[cleaned["patient_nbr"].astype(str) == search] if search else cleaned.head(200)
            st.dataframe(view, width="stretch", hide_index=True)