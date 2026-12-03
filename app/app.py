import sys
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "app"))

st.set_page_config(
    page_title="Diabetes Readmission Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_ERROR = None

# --------------------------------------------------
# DESIGN: dark, cinematic streaming look
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Manrope:wght@600;700;800&display=swap');

:root {
  --bg:#0F171E; --panel:#1A242F; --panel2:#232F3E; --line:rgba(255,255,255,.09);
  --blue:#1399FF; --cyan:#00D1FF; --violet:#8B5CF6; --pink:#F472B6;
  --text:#F2F6FA; --muted:#8A9BB0;
  --glow:0 0 0 1px rgba(19,153,255,.55), 0 14px 44px rgba(19,153,255,.28);
}
html, body, [class*="css"] { font-family:'Inter',sans-serif; }
.stApp {
  color:var(--text);
  background:
    radial-gradient(900px 500px at 85% -5%, rgba(19,153,255,.20), transparent 60%),
    radial-gradient(700px 500px at 0% 40%, rgba(139,92,246,.12), transparent 60%),
    var(--bg);
}
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1500px; padding:1.4rem 2.6rem 4rem; }
h1,h2,h3,h4 { font-family:'Manrope',sans-serif !important; color:var(--text) !important; letter-spacing:-.5px; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] li { color:var(--text); }
[data-testid="stCaptionContainer"], .stCaption { color:var(--muted) !important; font-size:.74rem !important; }
[data-testid="stWidgetLabel"] p, label { color:#C5D1DE !important; font-weight:600 !important; font-size:.84rem !important; }

/* ---------- animations ---------- */
@keyframes rise { from {opacity:0; transform:translateY(22px)} to {opacity:1; transform:none} }
@keyframes aurora { 0%,100% {transform:translate(0,0) scale(1)} 50% {transform:translate(-40px,30px) scale(1.15)} }
@keyframes shine { 0% {transform:translateX(-120%)} 100% {transform:translateX(320%)} }
@keyframes grow { from {transform:scaleX(0)} to {transform:scaleX(1)} }
@keyframes pop { 0% {opacity:0; transform:scale(.88)} 70% {transform:scale(1.03)} 100% {opacity:1; transform:none} }
@keyframes beat { 0%,100% {box-shadow:0 8px 24px rgba(19,153,255,.35)} 50% {box-shadow:0 8px 40px rgba(0,209,255,.65)} }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background:#0A1118; border-right:1px solid var(--line); }
[data-testid="stSidebar"] * { color:#DCE6F2 !important; }
[data-testid="stSidebar"] hr { border-color:var(--line) !important; }
[data-testid="stSidebar"] h2 { font-size:1.25rem; font-weight:800; }

/* ---------- top bar ---------- */
.topbar { display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem; animation:rise .5s ease both; }
.brand { font-family:'Manrope'; font-weight:800; font-size:1.35rem; letter-spacing:-.5px; }
.brand span { color:var(--blue); }
.pill { border:1px solid var(--line); background:rgba(255,255,255,.05); padding:.35rem .9rem; border-radius:99px; font-size:.78rem; color:var(--muted); }

/* ---------- hero ---------- */
.hero {
  position:relative; overflow:hidden; isolation:isolate; min-height:340px;
  padding:3.4rem 3rem; border-radius:26px; margin-bottom:1.8rem;
  background:linear-gradient(100deg, rgba(10,17,24,.96) 15%, rgba(10,17,24,.55) 60%, rgba(10,17,24,.2));
  border:1px solid var(--line); box-shadow:0 30px 70px rgba(0,0,0,.5);
  animation:rise .8s ease both;
}
.hero:before, .hero:after {
  content:""; position:absolute; z-index:-1; border-radius:50%; filter:blur(70px); animation:aurora 12s ease-in-out infinite;
}
.hero:before { width:480px; height:480px; right:-60px; top:-140px; background:var(--blue); opacity:.55; }
.hero:after { width:380px; height:380px; right:240px; bottom:-200px; background:var(--violet); opacity:.45; animation-delay:-5s; }
.badge { display:inline-block; background:var(--blue); color:#fff; font-weight:700; font-size:.78rem; padding:.3rem .8rem; border-radius:7px; margin-bottom:1rem; }
.hero h1 { font-size:clamp(2.6rem,5.6vw,4.6rem); font-weight:800; line-height:1.03; letter-spacing:-2.5px; margin:0 0 1rem; max-width:780px; }
.hero p { color:#B8C6D6; font-size:1.08rem; line-height:1.7; max-width:600px; margin:0 0 1.6rem; }
.chips { display:flex; gap:.6rem; flex-wrap:wrap; }
.chip { background:rgba(255,255,255,.09); border:1px solid var(--line); backdrop-filter:blur(8px); padding:.45rem 1rem; border-radius:99px; font-size:.84rem; font-weight:600; }

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap:1.6rem; border-bottom:1px solid var(--line); background:transparent; }
.stTabs [data-baseweb="tab"] { height:3rem; padding:0 .2rem; background:transparent; color:var(--muted); font-weight:700; font-size:1rem; transition:color .2s ease; }
.stTabs [data-baseweb="tab"]:hover { color:#fff; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { color:#fff; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--blue); height:3px; box-shadow:0 0 14px var(--blue); }
.stTabs [data-baseweb="tab-border"] { display:none; }
.stTabs [data-baseweb="tab-panel"] { animation:rise .45s ease both; }

/* ---------- row titles and poster tiles ---------- */
.row-title { font-family:'Manrope'; font-size:1.45rem; font-weight:800; margin:1.6rem 0 .8rem; letter-spacing:-.6px; }
.row-title small { font-family:'Inter'; font-weight:500; color:var(--muted); font-size:.85rem; margin-left:.6rem; letter-spacing:0; }
.tiles { display:grid; grid-template-columns:repeat(4,1fr); gap:1.1rem; }
.tile {
  position:relative; overflow:hidden; border-radius:20px; padding:1.5rem 1.5rem 1.7rem; min-height:170px;
  border:1px solid var(--line); animation:rise .7s ease both;
  transition:transform .35s cubic-bezier(.2,.8,.2,1), box-shadow .35s ease, opacity .3s ease;
}
.tile:before { content:""; position:absolute; top:0; bottom:0; width:40%; left:0; background:linear-gradient(100deg,transparent,rgba(255,255,255,.18),transparent); transform:translateX(-120%); }
.tile:hover:before { animation:shine 1s ease; }
.tile:hover { transform:scale(1.07) translateY(-6px); box-shadow:0 26px 50px rgba(0,0,0,.55); z-index:5; }
.tiles:hover .tile:not(:hover) { opacity:.5; transform:scale(.97); }
.t1 { background:linear-gradient(145deg,#0B5CAD,#1399FF); }
.t2 { background:linear-gradient(145deg,#5B21B6,#8B5CF6); }
.t3 { background:linear-gradient(145deg,#0E7490,#00D1FF); }
.t4 { background:linear-gradient(145deg,#9D174D,#F472B6); }
.tile .ico { font-size:1.6rem; }
.tile .lab { font-weight:600; font-size:.9rem; opacity:.85; margin-top:1.4rem; }
.tile .val { font-family:'Manrope'; font-size:2.9rem; font-weight:800; letter-spacing:-2px; line-height:1.1; }

/* ---------- outcome bars ---------- */
.bar-row { margin-bottom:1.3rem; }
.bar-top { display:flex; justify-content:space-between; font-weight:600; font-size:.95rem; }
.bar-bg { height:11px; border-radius:99px; background:rgba(255,255,255,.08); margin:.45rem 0 .25rem; overflow:hidden; }
.bar-fill { height:100%; border-radius:99px; transform-origin:left; animation:grow 1.2s cubic-bezier(.2,.8,.2,1) both; }
.bar-note { color:var(--muted); font-size:.74rem; }

/* ---------- collapsible panels ---------- */
[data-testid="stExpander"] {
  background:var(--panel); border:1px solid var(--line) !important; border-radius:18px !important;
  overflow:hidden; box-shadow:0 12px 34px rgba(0,0,0,.35); animation:rise .55s ease both;
  transition:box-shadow .3s ease, border-color .3s ease, transform .3s ease;
}
[data-testid="stExpander"]:hover { box-shadow:var(--glow); transform:translateY(-3px); border-color:transparent !important; }
[data-testid="stExpander"] summary { padding:1rem 1.3rem; font-family:'Manrope'; font-weight:700; font-size:1.1rem; color:var(--text); }
[data-testid="stExpander"] summary:hover { background:var(--panel2); }
[data-testid="stExpander"] summary svg { fill:var(--blue); color:var(--blue); }
[data-testid="stExpander"] details[open] > div { animation:rise .35s ease both; }

/* ---------- inputs ---------- */
div[data-baseweb="select"] > div, div[data-testid="stNumberInput"] input, div[data-baseweb="input"] {
  background:var(--panel2) !important; border:1px solid var(--line) !important; border-radius:12px !important; min-height:44px; color:var(--text) !important;
  transition:all .2s ease;
}
div[data-baseweb="select"] *, div[data-testid="stNumberInput"] input { color:var(--text) !important; }
div[data-baseweb="select"] svg { fill:var(--muted) !important; }
div[data-testid="stNumberInput"] button { background:var(--panel2) !important; color:var(--text) !important; }
div[data-baseweb="select"] > div:hover { border-color:var(--blue) !important; }
div[data-baseweb="select"] > div:focus-within, div[data-testid="stNumberInput"] input:focus { border-color:var(--blue) !important; box-shadow:0 0 0 4px rgba(19,153,255,.25) !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="menu"] { background:var(--panel2) !important; }
div[data-baseweb="popover"] li { color:var(--text) !important; background:transparent !important; }
div[data-baseweb="popover"] li:hover { background:rgba(19,153,255,.25) !important; }
[data-baseweb="tag"] { background:var(--blue) !important; border-radius:8px !important; }
[data-testid="stForm"] { border:0; padding:0; background:transparent; }

/* ---------- play-style button ---------- */
.stButton > button, .stFormSubmitButton > button {
  border:0 !important; border-radius:12px !important; color:#fff !important; font-weight:800 !important; font-size:1.05rem !important;
  min-height:3.2rem; background:linear-gradient(100deg,#1399FF,#00D1FF) !important;
  animation:beat 2.6s ease-in-out infinite; transition:transform .25s ease, filter .25s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover { transform:translateY(-3px) scale(1.015); filter:brightness(1.12); }

/* ---------- prediction results ---------- */
.result {
  position:relative; overflow:hidden; background:linear-gradient(145deg,var(--panel2),var(--panel));
  border:1px solid var(--line); border-radius:22px; padding:1.8rem 1.9rem; min-height:170px; animation:pop .6s ease both;
}
.result:before { content:""; position:absolute; left:0; top:0; bottom:0; width:7px; background:var(--c); box-shadow:0 0 28px var(--c); }
.result .model { color:var(--muted); font-weight:700; font-size:.85rem; }
.result .label { font-family:'Manrope'; font-size:2.3rem; font-weight:800; margin:.5rem 0; letter-spacing:-1px; line-height:1.15; color:var(--c); text-shadow:0 0 28px var(--c); }
.result .meaning { color:#B8C6D6; font-size:.95rem; }

/* ---------- table, alerts, misc ---------- */
.tbl { width:100%; border-collapse:collapse; font-size:.92rem; }
.tbl th { text-align:left; color:var(--muted); font-weight:600; padding:.7rem 1rem; border-bottom:1px solid var(--line); }
.tbl td { padding:.8rem 1rem; border-bottom:1px solid rgba(255,255,255,.05); transition:background .2s ease; }
.tbl tr:hover td { background:rgba(19,153,255,.12); }
[data-testid="stAlert"] { background:var(--panel) !important; border:1px solid var(--line); border-radius:14px; }
[data-testid="stAlert"] * { color:var(--text) !important; }
::-webkit-scrollbar { width:10px; } ::-webkit-scrollbar-thumb { background:linear-gradient(var(--blue),var(--violet)); border-radius:10px; }
.footer { text-align:center; color:var(--muted); font-size:.78rem; padding:2.5rem 0 .5rem; }

@media (max-width:900px) {
  .block-container { padding:1rem; } .tiles { grid-template-columns:repeat(2,1fr); }
  .hero { padding:2rem 1.4rem; min-height:0; }
}
@media (prefers-reduced-motion: reduce) { *, *:before, *:after { animation:none !important; transition:none !important; } }
</style>
""", unsafe_allow_html=True)


def section(title, sub="", expanded=True):
    """Collapsible card. Use with: with section('Title'):"""
    box = st.expander(title, expanded=expanded)
    if sub:
        box.caption(sub)
    return box


def row_title(title, sub=""):
    st.markdown(f'<div class="row-title">{title}<small>{sub}</small></div>', unsafe_allow_html=True)


def style_fig(fig, height):
    fig.update_layout(
        height=height, margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#C5D1DE"),
    )
    return fig


# --------------------------------------------------
# LOAD PROJECT DATA
# --------------------------------------------------

@st.cache_data
def load_training_data():
    return pd.read_csv(BASE_DIR / "processed_data" / "X_train.csv")


@st.cache_data
def load_schema():
    with open(BASE_DIR / "app" / "model_schema.json", "r") as file:
        return json.load(file)


X_train = load_training_data()
schema = load_schema()

categorical_columns = schema["categorical_columns"]
numerical_columns = schema["numerical_columns"]
feature_columns = X_train.columns.tolist()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 🏥 Diabetes Readmission")
    st.caption("Machine learning project")
    st.markdown("---")
    st.markdown("**Dataset**")
    st.write("UCI Diabetes 130-US Hospitals, 1999–2008")
    st.markdown("**Models**")
    st.write("CatBoost (balanced)")
    st.write("LightGBM (balanced)")
    st.markdown("---")
    st.caption("Academic demonstration. Not for clinical use.")

# --------------------------------------------------
# TOP BAR AND HERO
# --------------------------------------------------

st.markdown("""
<div class="topbar">
    <div class="brand">diabetes<span>.ai</span></div>
    <div class="pill">Academic demo · not for clinical use</div>
</div>
<div class="hero">
    <div class="badge">NEW ANALYSIS</div>
    <h1>Will this patient come back?</h1>
    <p>Compare two machine-learning models on 101,766 hospital encounters and see who gets readmitted, and when.</p>
    <div class="chips">
        <span class="chip">🧠 2 models</span><span class="chip">🏥 130 hospitals</span><span class="chip">📅 1999–2008</span>
    </div>
</div>
""", unsafe_allow_html=True)

tab_overview, tab_predict, tab_perf, tab_about = st.tabs(
    ["Overview", "Predict", "Model performance", "About"]
)

# ==================================================
# OVERVIEW
# ==================================================

with tab_overview:
    row_title("Trending in the data", "Dataset at a glance")
    tiles = [
        ("t1", "🏥", "Hospital encounters", "101,766"),
        ("t2", "👥", "Unique patients", "71,518"),
        ("t3", "🧬", "Original features", "50"),
        ("t4", "🏢", "Hospitals", "130"),
    ]
    html = '<div class="tiles">'
    for i, (cls, icon, label, value) in enumerate(tiles):
        html += (f'<div class="tile {cls}" style="animation-delay:{i * 0.12}s">'
                 f'<div class="ico">{icon}</div><div class="lab">{label}</div>'
                 f'<div class="val">{value}</div></div>')
    st.markdown(html + '</div>', unsafe_allow_html=True)

    row_title("Readmission outcomes", "What happens after discharge")

    distribution = pd.DataFrame({
        "Category": ["No readmission", "After 30 days", "Within 30 days"],
        "Encounters": [54864, 35545, 11357],
    })
    total = distribution["Encounters"].sum()
    bar_colors = ["#34D399", "#FBBF24", "#FB7185"]

    left, right = st.columns([1.3, 1], gap="large")

    with left:
        with section("📊 Share of encounters", "Each of the three target classes"):
            fig = px.pie(
                distribution, names="Category", values="Encounters", hole=0.62,
                color="Category", color_discrete_map=dict(zip(distribution["Category"], bar_colors)),
            )
            fig.update_traces(textposition="outside", textinfo="percent",
                              marker=dict(line=dict(color="#1A242F", width=3)))
            fig.update_layout(legend=dict(orientation="h", y=-0.08))
            st.plotly_chart(style_fig(fig, 350), use_container_width=True,
                            config={"displayModeBar": False})

    with right:
        with section("🔢 Encounter counts", "Number of encounters per outcome"):
            html = ""
            for (_, row), color in zip(distribution.iterrows(), bar_colors):
                pct = row["Encounters"] / total * 100
                html += (
                    f'<div class="bar-row"><div class="bar-top"><span>{row["Category"]}</span>'
                    f'<b>{row["Encounters"]:,}</b></div>'
                    f'<div class="bar-bg"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};'
                    f'box-shadow:0 0 14px {color};"></div></div>'
                    f'<div class="bar-note">{pct:.1f}% of total</div></div>'
                )
            st.markdown(html, unsafe_allow_html=True)

# ==================================================
# PREDICT
# ==================================================

def create_input(column):
    """Create an input using the training data's feature type."""
    label = column.replace("_", " ").title()

    if column in categorical_columns:
        values = sorted(X_train[column].dropna().astype(str).unique().tolist())
        if not values:
            values = ["Unknown"]

        mode = X_train[column].mode()
        default_value = str(mode.iloc[0]) if not mode.empty else values[0]
        if default_value not in values:
            values.insert(0, default_value)

        return st.selectbox(label, options=values,
                            index=values.index(default_value),
                            key=f"input_{column}")

    median_value = X_train[column].median()
    if pd.isna(median_value):
        median_value = 0

    return st.number_input(label, value=float(median_value), step=1.0,
                           key=f"input_{column}")


MEDICATION_PREFIXES = (
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "glipizide", "glyburide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "insulin", "change", "diabetesMed",
)

NO_READMIT = ("No readmission", "#34D399", "Not expected to return to hospital.")
AFTER_30 = ("After 30 days", "#FBBF24", "Expected to return, but later than 30 days.")
WITHIN_30 = ("Within 30 days", "#FB7185", "Expected to return within 30 days.")

OUTCOMES = {
    "No Readmission": NO_READMIT,
    "Readmission After 30 Days": AFTER_30,
    "Readmission Within 30 Days": WITHIN_30,
    "NO": NO_READMIT,
    ">30": AFTER_30,
    "<30": WITHIN_30,
}


def result_card(model_name, prediction):
    title, color, meaning = OUTCOMES.get(str(prediction), (str(prediction), "#1399FF", ""))
    st.markdown(f"""
    <div class="result" style="--c:{color};">
        <div class="model">{model_name}</div>
        <div class="label">{title}</div>
        <div class="meaning">{meaning}</div>
    </div>
    """, unsafe_allow_html=True)


with tab_predict:
    row_title("Patient details", "Fields start at typical values. Change what applies.")

    if MODEL_ERROR is not None:
        st.warning(f"Predictions are unavailable because the models failed to load: {MODEL_ERROR}")

    with st.form("combined_prediction_form"):
        patient_data = {}

        with st.expander("👤 Demographics", expanded=True):
            cols = st.columns(3)
            for i, column in enumerate(["race", "gender", "age", "payer_code", "medical_specialty"]):
                if column in feature_columns:
                    with cols[i % 3]:
                        patient_data[column] = create_input(column)

        with st.expander("🏥 Admission", expanded=True):
            cols = st.columns(3)
            for i, column in enumerate([
                "admission_type_id", "discharge_disposition_id", "admission_source_id",
                "time_in_hospital", "number_outpatient", "number_emergency", "number_inpatient",
            ]):
                if column in feature_columns:
                    with cols[i % 3]:
                        patient_data[column] = create_input(column)

        with st.expander("🧪 Clinical"):
            cols = st.columns(3)
            for i, column in enumerate([
                "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses",
                "max_glu_serum", "A1Cresult", "diag_1", "diag_2", "diag_3",
            ]):
                if column in feature_columns:
                    with cols[i % 3]:
                        patient_data[column] = create_input(column)

        with st.expander("💊 Medications"):
            medication_fields = [
                c for c in feature_columns
                if c.startswith(MEDICATION_PREFIXES) and c not in patient_data
            ]
            cols = st.columns(3)
            for i, column in enumerate(medication_fields):
                with cols[i % 3]:
                    patient_data[column] = create_input(column)

        remaining_fields = [c for c in feature_columns if c not in patient_data]
        if remaining_fields:
            with st.expander("📋 Other"):
                cols = st.columns(3)
                for i, column in enumerate(remaining_fields):
                    with cols[i % 3]:
                        patient_data[column] = create_input(column)

        submitted = st.form_submit_button("▶  Predict readmission", use_container_width=True)

    if submitted:
        try:
            from prediction import predict_both
        except Exception as import_error:
            predict_both = None
            st.error(f"The models failed to load: {import_error}")

        if predict_both is not None:
            try:
                patient_data = {c: patient_data[c] for c in feature_columns}
                predictions = predict_both(patient_data)

                row_title("Results", "Both models, side by side")
                r1, r2 = st.columns(2, gap="large")
                with r1:
                    result_card("CatBoost", predictions["CatBoost"])
                with r2:
                    result_card("LightGBM", predictions["LightGBM"])

                st.write("")
                if predictions["CatBoost"] == predictions["LightGBM"]:
                    st.success("Both models agree.")
                else:
                    st.warning("The models disagree. Treat this prediction with extra caution.")

                st.caption("Predictions come from historical data. They are not a medical diagnosis.")
            except Exception as error:
                st.error(f"Prediction failed: {error}")

# ==================================================
# MODEL PERFORMANCE
# ==================================================

with tab_perf:
    performance_file = next(
        (p for p in [
            BASE_DIR / "results" / "cleaned_model_evaluation" / "model_comparison.csv",
            BASE_DIR / "results" / "model_comparison.csv",
        ] if p.exists()),
        None,
    )

    if performance_file is None:
        st.info("No model comparison file found. Run your evaluation script to create "
                "results/model_comparison.csv, then reload this page.")
    else:
        performance = pd.read_csv(performance_file)
        row_title("Scoreboard", "How the models performed")

        with section("📋 Model comparison", "Results from the evaluation script"):
            st.markdown(
                performance.to_html(index=False, classes="tbl", border=0,
                                    float_format=lambda x: f"{x:.4f}"),
                unsafe_allow_html=True,
            )

        numeric_cols = performance.select_dtypes(include="number").columns.tolist()
        text_cols = performance.select_dtypes(exclude="number").columns.tolist()

        if numeric_cols:
            with section("📈 Compare metrics", "Pick the metrics to plot"):
                chosen = st.multiselect("Metrics", numeric_cols, default=numeric_cols[:2])
                if chosen:
                    id_col = text_cols[0] if text_cols else None
                    data = performance.copy()
                    if id_col is None:
                        data["Model"] = data.index.astype(str)
                        id_col = "Model"
                    long = data.melt(id_vars=id_col, value_vars=chosen,
                                     var_name="Metric", value_name="Score")
                    fig = px.bar(long, x=id_col, y="Score", color="Metric", barmode="group",
                                 color_discrete_sequence=["#1399FF", "#8B5CF6", "#00D1FF", "#F472B6"])
                    fig.update_layout(xaxis_title=None,
                                      xaxis=dict(gridcolor="rgba(255,255,255,.06)"),
                                      yaxis=dict(gridcolor="rgba(255,255,255,.08)"))
                    st.plotly_chart(style_fig(fig, 390), use_container_width=True,
                                    config={"displayModeBar": False})

    row_title("Meet the models")
    m1, m2 = st.columns(2, gap="large")
    with m1:
        with section("🐱 CatBoost", "Gradient boosting built for categorical data", expanded=False):
            st.write("Trained with class balancing so the smaller readmission classes are not ignored.")
    with m2:
        with section("⚡ LightGBM", "Fast, memory-efficient gradient boosting", expanded=False):
            st.write("Trained with class balancing so the smaller readmission classes are not ignored.")

# ==================================================
# ABOUT
# ==================================================

with tab_about:
    row_title("The story", "Why this project exists")
    with section("🩺 Diabetes hospital readmission prediction", "Classifying readmission outcomes from hospital records"):
        st.write(
            "This project uses historical electronic health records to classify "
            "whether a patient with diabetes is readmitted, and compares two "
            "machine learning models: CatBoost and LightGBM."
        )

    a1, a2 = st.columns(2, gap="large")

    with a1:
        with section("🎯 What this project does"):
            st.markdown("""
- Cleans and preprocesses hospital encounter data
- Explores readmission patterns and key features
- Trains CatBoost and LightGBM classifiers
- Compares models on accuracy, Macro-F1 and class-wise recall
- Demonstrates predictions in this dashboard
""")
        with section("🏷️ Prediction classes", expanded=False):
            st.markdown("""
- **NO:** no readmission
- **<30:** readmitted within 30 days
- **>30:** readmitted after 30 days
""")

    with a2:
        with section("🗂️ Dataset"):
            st.markdown("""
**Diabetes 130-US Hospitals, 1999–2008**
- 101,766 hospital encounters
- 71,518 unique patients
- 130 hospitals
""")
        with section("🛠️ Tools", expanded=False):
            st.markdown("Python, Pandas, NumPy, Scikit-learn, CatBoost, LightGBM, Plotly, Streamlit")

    st.warning("Academic demonstration only. Do not use for real patient-care decisions.")

st.markdown(
    '<div class="footer">Diabetes Readmission Prediction · Academic machine learning project</div>',
    unsafe_allow_html=True,
)
