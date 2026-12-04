import sys
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Save as: Diabetes-Readmission-Prediction/app/app.py
BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
sys.path.insert(0, str(APP_DIR))

st.set_page_config(
    page_title="Diabetes Readmission Insights",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------- DATA ---------------------------
@st.cache_data
def load_training_data():
    path = BASE_DIR / "processed_data" / "X_train.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing training data: {path}")
    return pd.read_csv(path)

@st.cache_data
def load_schema():
    path = APP_DIR / "model_schema.json"
    if not path.exists():
        return {"categorical_columns": [], "numerical_columns": []}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

try:
    X_train = load_training_data()
    schema = load_schema()
except Exception as exc:
    st.error(f"Could not load project data: {exc}")
    st.stop()

FEATURES = X_train.columns.tolist()
CATEGORICAL = schema.get("categorical_columns", [])
NUMERICAL = schema.get("numerical_columns", [])

# --------------------------- DESIGN ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
:root {
 --navy:#142541; --blue:#527DBB; --blue2:#3767A6; --pale:#EAF1FA;
 --ink:#24344D; --muted:#78869B; --line:#E1E8F1; --canvas:#F4F7FC;
 --red:#D95F6A; --amber:#E6B65F; --green:#65A58C;
}
html,body,[class*="css"] {font-family:'DM Sans',sans-serif;color:var(--ink);}
.stApp {
 background:
 radial-gradient(circle at 88% 0%,rgba(132,174,229,.18),transparent 25%),
 radial-gradient(circle at 8% 22%,rgba(181,174,220,.13),transparent 26%),
 var(--canvas);
}
.block-container {max-width:1450px;padding:1.6rem 2.3rem 3.5rem;}
h1,h2,h3,h4,[data-testid="stMetricValue"] {font-family:'Plus Jakarta Sans',sans-serif!important;color:var(--navy);}
[data-testid="stHeader"] {background:transparent!important;}
[data-testid="stToolbar"],[data-testid="stDecoration"],#MainMenu {visibility:hidden!important;height:0!important;}
header {background:transparent!important;}
footer {visibility:hidden;}
/* Collapsible navigation drawer */
[data-testid="stSidebar"] {
 background:linear-gradient(180deg,#192F50,#10213B);
 border-right:1px solid #FFFFFF18;
}
[data-testid="stSidebar"] * {color:#EEF4FD!important;}
[data-testid="stSidebar"] > div:first-child {padding:1.4rem 1rem;}
[data-testid="stSidebar"] hr {border-color:#FFFFFF25!important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#B8C9E1!important;}
[data-testid="stSidebar"] [data-testid="stButton"] button {
 background:#FFFFFF12!important;border:1px solid #FFFFFF20!important;
 color:white!important;box-shadow:none!important;
}
/* Header / hero */
.brandline {display:flex;align-items:center;justify-content:space-between;margin:.2rem 0 1rem;}
.brand {font:800 1rem 'Plus Jakarta Sans';color:var(--navy);letter-spacing:.4px;}
.brandicon {display:inline-grid;place-items:center;width:32px;height:32px;margin-right:9px;
 border-radius:10px;color:white;background:linear-gradient(135deg,#78B6F5,#526ED0);}
.badge {font-size:.68rem;font-weight:800;letter-spacing:1px;color:#58749C;
 background:#E8EFF8;border:1px solid #D9E4F2;border-radius:99px;padding:7px 12px;}
.hero {position:relative;overflow:hidden;padding:2.1rem 2.3rem;margin-bottom:1.3rem;
 border:1px solid #DCE6F2;border-radius:23px;
 background:linear-gradient(112deg,#FFFFFF 0%,#EFF4FB 57%,#E5EDF9 100%);
 box-shadow:0 14px 35px #20365B0D;}
.hero:before,.hero:after {content:"";position:absolute;border-radius:50%;pointer-events:none;}
.hero:before {width:245px;height:245px;right:5%;top:-125px;border:1px solid #83A9D844;
 background:radial-gradient(circle at 35% 35%,#FFFFFFB0,#8EB5E51C 70%);
 animation:floaty 9s ease-in-out infinite;}
.hero:after {width:100px;height:100px;right:25%;bottom:-58px;background:#9AADE52B;
 border:1px solid #8DA9D833;animation:floaty 7s ease-in-out -2s infinite;}
@keyframes floaty {0%,100%{transform:translateY(0)}50%{transform:translateY(13px)}}
.eyebrow {position:relative;z-index:1;color:#527DBB;font-size:.7rem;font-weight:800;letter-spacing:1.8px;}
.hero h1 {position:relative;z-index:1;font-size:clamp(1.9rem,3.4vw,2.7rem)!important;
 line-height:1.15;letter-spacing:-1.3px;margin:.7rem 0;color:#172D4C!important;}
.hero p {position:relative;z-index:1;color:#718098;max-width:760px;line-height:1.7;margin:0;}
/* Tabs */
.stTabs [data-baseweb="tab-list"] {gap:.45rem;background:#E8EEF7;border:1px solid #DDE6F1;
 padding:.38rem;border-radius:14px;}
.stTabs [data-baseweb="tab"] {height:2.65rem;padding:0 1.15rem;border-radius:10px;
 color:#718098;font-weight:700;background:transparent;transition:all .2s ease;}
.stTabs [data-baseweb="tab"]:hover {color:#274A78;background:#FFFFFF80;}
.stTabs [data-baseweb="tab"][aria-selected="true"] {color:#1B365A;background:white;
 box-shadow:0 3px 11px #20365B18;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"] {display:none;}
/* Cards and metrics */
div[data-testid="stVerticalBlockBorderWrapper"] {background:#FFFFFFF2;border:1px solid var(--line);
 border-radius:18px;padding:.45rem;box-shadow:0 8px 25px #20365B0D;
 transition:transform .2s ease,box-shadow .2s ease;}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {transform:translateY(-2px);box-shadow:0 13px 28px #20365B16;}
[data-testid="stMetric"] {background:white;border:1px solid var(--line);border-radius:16px;
 padding:1rem 1.15rem;min-height:112px;box-shadow:0 6px 19px #20365B09;transition:transform .2s;}
[data-testid="stMetric"]:hover {transform:translateY(-3px);}
[data-testid="stMetricLabel"] {color:var(--muted)!important;font-weight:600;}
[data-testid="stMetricValue"] {color:var(--navy)!important;font-weight:800;}
.panel-title {font:800 1.05rem 'Plus Jakarta Sans';color:var(--navy);margin:.1rem 0 .2rem;}
.panel-sub {font-size:.82rem;color:var(--muted);margin:0 0 .7rem;}
/* Inputs */
.stSelectbox label,.stNumberInput label,.stTextInput label,.stMultiSelect label {
 color:#53647D!important;font-weight:700!important;font-size:.84rem!important;}
div[data-baseweb="select"]>div,div[data-testid="stNumberInput"] input,div[data-testid="stTextInput"] input {
 background:#FBFCFE!important;border:1px solid #DDE5F0!important;border-radius:10px!important;}
div[data-baseweb="select"]>div:focus-within,div[data-testid="stNumberInput"] input:focus,
div[data-testid="stTextInput"] input:focus {border-color:#527DBB!important;box-shadow:0 0 0 3px #527DBB20!important;}
[data-testid="stExpander"] {border:1px solid var(--line);border-radius:13px;background:#FFFFFF;}
[data-testid="stExpander"] summary {font-weight:700;color:var(--navy);}
.stButton>button,.stFormSubmitButton>button {border:0!important;border-radius:11px!important;
 background:linear-gradient(110deg,#5D91D0,#426DAE)!important;color:white!important;
 font-weight:800!important;min-height:2.8rem;box-shadow:0 7px 17px #426DAE30;transition:all .2s;}
.stButton>button:hover,.stFormSubmitButton>button:hover {transform:translateY(-2px);box-shadow:0 11px 22px #426DAE40;}
.result {background:linear-gradient(145deg,#FFFFFF,#F9FBFE);border:1px solid var(--line);
 border-left:6px solid #527DBB;border-radius:16px;padding:1.25rem;min-height:132px;
 box-shadow:0 8px 22px #20365B0D;animation:rise .35s ease-out;}
@keyframes rise {from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
.result .model {font-size:.7rem;color:#8794A7;font-weight:800;letter-spacing:1.1px;text-transform:uppercase;}
.result .label {font:800 1.4rem 'Plus Jakarta Sans';margin:.45rem 0;color:var(--navy);}
.result .meaning {font-size:.83rem;color:var(--muted);}
[data-testid="stAlert"] {border-radius:13px;}
.footer {text-align:center;color:#91A0B4;font-size:.76rem;padding:2rem 0 .3rem;}
@media(max-width:850px){.block-container{padding:1rem}.hero{padding:1.5rem}.stTabs [data-baseweb="tab"]{padding:0 .55rem;font-size:.8rem}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important}}
</style>
""", unsafe_allow_html=True)

# Netflix-inspired dark interface overrides
st.markdown("""
<style>
:root{--navy:#fff;--ink:#f5f5f1;--muted:#a7a7a7;--line:#303030;--canvas:#080808;}
html,body,[class*="css"]{color:#f5f5f1!important;font-family:'DM Sans',sans-serif;}
.stApp{background:radial-gradient(ellipse at 85% 0%,#351010 0%,transparent 32%),linear-gradient(180deg,#101010 0%,#080808 65%);}
.block-container{max-width:1500px;padding:1.2rem 2.1rem 3rem;}
h1,h2,h3,h4,[data-testid="stMetricValue"]{color:#fff!important;}
[data-testid="stHeader"],header{background:transparent!important;}
[data-testid="stToolbar"],[data-testid="stDecoration"],#MainMenu{display:none!important;height:0!important;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#171717,#090909)!important;border-right:1px solid #303030!important;}
[data-testid="stSidebar"] *{color:#eee!important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:#aaa!important;}
.brand{color:#fff!important;letter-spacing:1.5px;}
.brandicon{background:#e50914!important;border-radius:5px!important;}
.badge{color:#ffd6d6!important;background:#291010!important;border:1px solid #542020!important;}
.hero{background:linear-gradient(110deg,#181818 0%,#211010 58%,#330d10 100%)!important;border:1px solid #3a2525!important;box-shadow:0 18px 45px #0008!important;}
.hero h1{color:#fff!important;}.hero p{color:#e0e0e0!important;}.eyebrow{color:#ff777d!important;}
.stTabs [data-baseweb="tab-list"]{gap:.35rem;background:#171717!important;border:1px solid #303030!important;padding:.4rem;border-radius:10px;}
.stTabs [data-baseweb="tab"]{color:#aaa!important;background:transparent!important;border-radius:7px!important;font-weight:700;}
.stTabs [data-baseweb="tab"][aria-selected="true"]{color:#fff!important;background:#e50914!important;box-shadow:none!important;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none!important;}
div[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stMetric"]{background:#171717!important;border:1px solid #303030!important;border-radius:12px!important;box-shadow:0 8px 22px #0005!important;}
[data-testid="stMetricLabel"],[data-testid="stMetricDelta"]{color:#d0d0d0!important;}[data-testid="stMetricValue"]{color:#fff!important;}
.panel-title{color:#fff!important;}.panel-sub{color:#c9c9c9!important;}
.stSelectbox label,.stNumberInput label,.stTextInput label,.stMultiSelect label{color:#f0f0f0!important;}
div[data-baseweb="select"]>div,div[data-testid="stNumberInput"] input,div[data-testid="stTextInput"] input{background:#222!important;color:#fff!important;border:1px solid #444!important;}
[data-testid="stExpander"]{background:#171717!important;border:1px solid #333!important;}
[data-testid="stExpander"] summary{color:#fff!important;}
.stButton>button,.stFormSubmitButton>button{background:#e50914!important;color:#fff!important;border-radius:7px!important;box-shadow:0 6px 18px #e5091433!important;}
.stButton>button:hover,.stFormSubmitButton>button:hover{background:#b80710!important;}
.result{background:#191919!important;border-top:1px solid #333!important;}
.result .meaning,.result .model{color:#bbb!important;}
[data-testid="stAlert"]{background:#211616!important;color:#eee!important;}
.footer{color:#777!important;}
[data-testid="stDataFrame"]{background:#171717!important;}
@media(max-width:850px){.block-container{padding:1rem}.hero{padding:1.5rem}}
</style>
""",unsafe_allow_html=True)

# Readability fixes: keep every text light on the dark background
st.markdown("""
<style>
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong{color:#f2f2f2!important;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#c4c4c4!important;opacity:1!important;}
[data-testid="stWidgetLabel"] p{color:#fff!important;font-weight:700!important;}
.stTabs [data-baseweb="tab"] p,.stTabs [role="tab"] p{color:inherit!important;}
.stTabs [role="tab"]{color:#c4c4c4!important;padding:.4rem 1rem!important;border-radius:7px!important;}
.stTabs [role="tab"][aria-selected="true"]{color:#fff!important;background:#e50914!important;}
.brand,.panel-title{color:#fff!important;}
/* inputs */
div[data-baseweb="select"]>div,div[data-baseweb="input"],div[data-baseweb="base-input"],
div[data-testid="stTextInput"] input,div[data-testid="stNumberInput"] input,
div[data-testid="stNumberInputContainer"],[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"]{background:#222!important;border-color:#555!important;}
input,div[data-baseweb="select"] *,[data-testid="stSelectbox"] input,[data-testid="stSelectbox"] button,
[data-testid="stMultiSelect"] input,[data-testid="stMultiSelect"] button{
 color:#fff!important;-webkit-text-fill-color:#fff!important;}
input:-webkit-autofill,input:-webkit-autofill:hover,input:-webkit-autofill:focus{
 -webkit-box-shadow:0 0 0 1000px #222 inset!important;-webkit-text-fill-color:#fff!important;caret-color:#fff;}
input::placeholder{color:#999!important;-webkit-text-fill-color:#999!important;}
[data-testid="stNumberInput"] button{background:#333!important;color:#fff!important;}
/* dropdown lists */
div[data-baseweb="popover"] ul,div[data-baseweb="menu"],[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stSelectboxPopover"],[role="listbox"]{background:#222!important;}
[role="option"],[role="option"] *{color:#fff!important;}
[role="option"]:hover,[role="option"][aria-selected="true"]{background:#4a1a1c!important;}
[data-testid="stForm"]{border-color:#333!important;}
[data-testid="stMetricDelta"]{background:#2b2b2b!important;}
[data-testid="stAlertContainer"]{background:#2a1c1c!important;border:1px solid #4a2c2c!important;}
[data-testid="stExpander"] summary p{color:#fff!important;}
[data-testid="stExpander"] summary:hover{background:#242424!important;}
</style>
""",unsafe_allow_html=True)

def panel_header(title, subtitle=""):
    st.markdown(f'<div class="panel-title">{title}</div><div class="panel-sub">{subtitle}</div>',
                unsafe_allow_html=True)

# Sidebar is a native Streamlit drawer: users can collapse it with the arrow.
with st.sidebar:
    st.markdown("## ✦ Project details")
    st.markdown("**DATA SOURCE**")
    st.write("UCI Diabetes 130-US Hospitals")
    st.markdown("**DATA YEARS**")
    st.write("1999–2008")
    st.markdown("**MODELS USED**")
    st.write("✦ CatBoost")
    st.write("✦ LightGBM")

st.markdown("""
<div class="brandline">
 <div class="brand"><span class="brandicon">✦</span>CARE INSIGHT</div>
 <div class="badge">MACHINE LEARNING · ACADEMIC DEMO</div>
</div>
<div class="hero">
 <div class="eyebrow">HEALTHCARE INTELLIGENCE&nbsp;&nbsp; / &nbsp;&nbsp;PATIENT OUTCOMES</div>
 <h1>Diabetes readmission insights</h1>
 <p>Explore hospital encounter patterns, compare machine-learning models, and try a simplified readmission prediction using patient information.</p>
</div>
""", unsafe_allow_html=True)

tab_overview, tab_predict, tab_perf, tab_visuals, tab_models, tab_dataset = st.tabs(
    ["⌂  Overview", "✦  Prediction", "▥  Model performance", "◉  Visualisations", "⚙  Models", "▤  Dataset"]
)

# --------------------------- OVERVIEW ---------------------------
with tab_overview:
    st.caption("DATASET SNAPSHOT  ·  UCI DIABETES 130-US HOSPITALS")
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Hospital encounters","101,766")
    k2.metric("Unique patients","71,518")
    k3.metric("Original features","50")
    k4.metric("Hospitals","130")

    distribution = pd.DataFrame({
        "Category":["No readmission","After 30 days","Within 30 days"],
        "Encounters":[54864,35545,11357]
    })
    total = int(distribution["Encounters"].sum())
    left,right = st.columns([1.3,1],gap="large")
    with left:
        with st.container(border=True):
            panel_header("Readmission outcomes","Share of encounters across the three target classes")
            fig = px.pie(distribution,names="Category",values="Encounters",hole=.64,
                color="Category",color_discrete_map={
                    "No readmission":"#527DBB","After 30 days":"#E6B65F","Within 30 days":"#D95F6A"})
            fig.update_traces(textposition="outside",textinfo="percent")
            fig.update_layout(height=345,margin=dict(t=12,b=8,l=8,r=8),
                paper_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color="#eeeeee"),
                legend=dict(orientation="h",y=-.08))
            fig.update_xaxes(automargin=True,gridcolor="#2a2a2a")
            fig.update_yaxes(automargin=True,gridcolor="#2a2a2a")
            st.plotly_chart(fig,use_container_width=True,theme=None,config={"displayModeBar":False})
    with right:
        with st.container(border=True):
            panel_header("Encounter counts","Number of encounters in each outcome")
            for _,row in distribution.iterrows():
                st.metric(row["Category"],f'{row["Encounters"]:,}',
                          f'{row["Encounters"]/total*100:.1f}% of total',delta_color="off")
    with st.container(border=True):
        panel_header("What the categories mean","The target variable contains three possible outcomes.")
        c1,c2,c3 = st.columns(3)
        c1.markdown("**No readmission**")
        c1.caption("The patient was not readmitted.")
        c2.markdown("**After 30 days**")
        c2.caption("The patient returned after 30 days.")
        c3.markdown("**Within 30 days**")
        c3.caption("The patient returned within 30 days.")

# --------------------------- PREDICT ---------------------------
def normalize_patient_id(value):
    value = str(value).strip()
    return value[:-2] if value.endswith(".0") else value


@st.cache_data
def load_cleaned_dataset():
    path = BASE_DIR / "processed_data" / "cleaned_raw.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, dtype={"patient_nbr": "string"})


def prepare_model_record(record):
    """Exact feature row expected by the models."""
    data = {}
    for column in FEATURES:
        value = record.get(column)
        if column in CATEGORICAL or not pd.api.types.is_numeric_dtype(X_train[column]):
            data[column] = "Unknown" if pd.isna(value) else str(value)
        else:
            value = pd.to_numeric(value, errors="coerce")
            data[column] = float(X_train[column].median() if pd.isna(value) else value)
    return data


def row_title(title, sub=""):
    panel_header(title, sub)


def result_card(model, prediction):
    label = str(prediction).strip()
    low = label.lower()
    if "<30" in low or "within" in low or low == "1":
        text, color, meaning = "Within 30 days", "#ff5c66", "Readmission within 30 days predicted."
    elif ">30" in low or "after" in low or low == "2":
        text, color, meaning = "After 30 days", "#E6B65F", "Readmission after 30 days predicted."
    elif low.startswith("no") or low == "0":
        text, color, meaning = "No readmission", "#65c9a0", "No readmission predicted."
    else:
        text, color, meaning = label, "#8fb4ee", "Model output."
    st.markdown(f"""<div class="result" style="border-left-color:{color}">
<div class="model">{model}</div><div class="label" style="color:{color}">{text}</div>
<div class="meaning">{meaning}</div></div>""", unsafe_allow_html=True)


REGISTRY_FILE = BASE_DIR / "processed_data" / "registered_patients.csv"

# The only details asked at registration. All other model features are auto-filled.
REGISTER_FIELDS = {
    "age": "Age group",
    "gender": "Gender",
    "time_in_hospital": "Days in hospital",
    "number_inpatient": "Inpatient visits (past year)",
    "number_emergency": "Emergency visits (past year)",
    "num_medications": "Number of medications",
    "number_diagnoses": "Number of diagnoses",
    "discharge_disposition_id": "Discharge type (code)",
    "insulin": "Insulin",
}


def load_registry():
    if not REGISTRY_FILE.exists():
        return pd.DataFrame(columns=["patient_nbr", "patient_name"])
    # keep_default_na=False so values such as "None" are not read as missing
    return pd.read_csv(REGISTRY_FILE, dtype="string", keep_default_na=False, na_values=[""])


def dataset_ids(data):
    if data is None or "patient_nbr" not in data.columns:
        return pd.Series(dtype="string")
    return data["patient_nbr"].astype("string").map(normalize_patient_id)


def default_value(column):
    """Typical value from the training data, for details that are not asked."""
    if column in CATEGORICAL or not pd.api.types.is_numeric_dtype(X_train[column]):
        return str(X_train[column].fillna("Unknown").mode().iloc[0])
    return float(X_train[column].median())


def register_input(column, label, key, current=None):
    """Input for one detail. 'current' pre-fills a saved value when editing."""
    if current is None or pd.isna(current):
        current = default_value(column)
    if column in CATEGORICAL or not pd.api.types.is_numeric_dtype(X_train[column]):
        options = sorted(X_train[column].fillna("Unknown").astype(str).unique())
        if str(current) not in options:
            options.append(str(current))
        return st.selectbox(label, options, index=options.index(str(current)), key=key)
    values = X_train[column].dropna()
    low, high = int(values.min()), int(values.max())
    return st.number_input(
        label, min_value=low, max_value=high,
        value=min(max(int(float(current)), low), high), step=1, key=key,
    )


def best_model():
    """Model with the higher Macro-F1 in the saved evaluation file, as (name, score)."""
    for path in [BASE_DIR / "results" / "cleaned_model_evaluation" / "model_comparison.csv",
                 BASE_DIR / "results" / "model_comparison.csv"]:
        if not path.exists():
            continue
        table = pd.read_csv(path)
        f1 = next((c for c in table.columns if "macro" in c.lower() and "f1" in c.lower()), None)
        names = next((c for c in table.columns if "model" in c.lower()), None)
        if f1 is None or names is None:
            return None
        scores = {}
        for model, key in [("CatBoost", "catboost"), ("LightGBM", "lightgbm")]:
            rows = table[table[names].astype(str).str.lower().str.replace(" ", "").str.contains(key)]
            # the dashboard uses the balanced models, so prefer those rows
            label = rows[names].astype(str).str.lower()
            balanced = rows[label.str.contains("balanced") & ~label.str.contains("unbalanced")]
            rows = balanced if not balanced.empty else rows
            values = pd.to_numeric(rows[f1], errors="coerce").dropna()
            if len(values) != 1:  # missing or ambiguous: do not guess
                return None
            scores[model] = float(values.iloc[0])
        winner = max(scores, key=scores.get)
        return winner, scores[winner]
    return None


def final_result(predictions):
    """One headline answer, taken from the better-scoring model."""
    best = best_model()
    if best is None:
        st.info("No final prediction: Macro-F1 for both models was not found in model_comparison.csv.")
        return
    name, score = best
    result_card(f"Final prediction · from {name} (Macro-F1 {score:g})", predictions[name])
    if str(predictions["CatBoost"]) != str(predictions["LightGBM"]):
        st.caption("Low confidence: the two models disagree.")


def show_patient(result):
    history = result["history"]
    latest = history.iloc[-1]

    row_title("Prediction result")
    try:
        from prediction import predict_both
        predictions = predict_both(prepare_model_record(latest))
        final_result(predictions)
        # one answer on screen; the two model outputs stay available but closed
        with st.expander("Compare individual models", expanded=best_model() is None):
            r1, r2 = st.columns(2, gap="large")
            with r1:
                result_card("CatBoost", predictions["CatBoost"])
            with r2:
                result_card("LightGBM", predictions["LightGBM"])
    except Exception as error:
        st.error(f"Prediction failed: {error}")

    row_title("Patient profile", "Filled automatically from the saved record")
    st.markdown(f"**Patient:** {result['name']} \u00a0\u00a0 **Patient ID:** `{result['id']}`")

    m1, m2, m3 = st.columns(3)
    m1.metric("Recorded encounters", f"{len(history):,}")
    stay = latest.get("time_in_hospital")
    m2.metric("Latest hospital stay", f"{stay} days" if pd.notna(stay) else "Not available")
    actual = latest.get("readmitted")
    labels = {"NO": "No readmission", "<30": "Within 30 days", ">30": "After 30 days"}
    m3.metric("Recorded outcome", labels.get(str(actual), str(actual)) if pd.notna(actual) else "Not available")

    if result["registered"]:
        with st.expander("\U0001F9EC Registered details", expanded=False):
            fields = [c for c in REGISTER_FIELDS if c in history.columns]
            st.dataframe(pd.DataFrame({"Field": [REGISTER_FIELDS[c] for c in fields],
                                       "Value": [str(latest[c]) for c in fields]}),
                         use_container_width=True, hide_index=True)
            st.caption("Details not asked at registration use typical values from the training data, "
                       "so treat this prediction as a rough estimate.")
    else:
        with st.expander("\U0001F3E5 Hospital encounter history", expanded=False):
            columns = [c for c in ["encounter_id", "admission_type_id", "admission_source_id", "discharge_disposition_id", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient", "readmitted"] if c in history.columns]
            st.dataframe(history[columns].iloc[::-1], use_container_width=True, hide_index=True)
        with st.expander("\U0001F9EC Patient details", expanded=False):
            fields = [c for c in ["race", "gender", "age", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult"] if c in history.columns]
            st.dataframe(pd.DataFrame({"Field": fields, "Recorded value": [str(latest[c]) for c in fields]}),
                         use_container_width=True, hide_index=True)

    st.caption("Academic prediction, not a medical diagnosis.")


def typical_value(col):
    series = X_train[col]
    if pd.api.types.is_numeric_dtype(series):
        value = series.median()
        return 0.0 if pd.isna(value) else float(value)
    modes = series.mode(dropna=True)
    return str(modes.iloc[0]) if not modes.empty else "Unknown"

def input_widget(col, label=None):
    label = label or col.replace("_"," ").title()
    if col in CATEGORICAL or not pd.api.types.is_numeric_dtype(X_train[col]):
        options = sorted(X_train[col].dropna().astype(str).unique().tolist())
        if not options:
            options = ["Unknown"]
        default = str(typical_value(col))
        if default not in options:
            options.insert(0,default)
        return st.selectbox(label,options,index=options.index(default),key=f"patient_{col}")
    default = max(0.0,float(typical_value(col)))
    return st.number_input(label,min_value=0.0,value=default,step=1.0,key=f"patient_{col}")

# Minimal visible inputs; remaining model features use typical training-set values.
SIMPLE_INPUTS = [
    ("age", "Age group"),
    ("number_diagnoses", "Number of diagnoses"),
]
with tab_predict:
    cleaned_data = load_cleaned_dataset()
    find_tab, register_tab, edit_tab = st.tabs(
        ["Find patient", "Register patient", "Edit patient"])

    # Register is filled first so a new patient is searchable immediately.
    with register_tab:
        row_title("Register new patient", "Enter the key details once")
        with st.form("register_form"):
            c1, c2 = st.columns(2)
            new_id = c1.text_input("Patient ID", key="new_id")
            new_name = c2.text_input("Patient name", key="new_name")
            values = {}
            grid = st.columns(3)
            fields = [c for c in REGISTER_FIELDS if c in FEATURES]
            for i, column in enumerate(fields):
                with grid[i % 3]:
                    values[column] = register_input(column, REGISTER_FIELDS[column], key=f"reg_{column}")
            register_submitted = st.form_submit_button("Register patient", use_container_width=True)

        if register_submitted:
            pid = normalize_patient_id(new_id)
            registry = load_registry()
            if not pid or not new_name.strip():
                st.warning("Please enter both Patient ID and Patient name.")
            elif (registry["patient_nbr"] == pid).any() or (dataset_ids(cleaned_data) == pid).any():
                st.error("This Patient ID already exists. Use a different ID.")
            else:
                record = {c: default_value(c) for c in FEATURES}
                record.update(values)
                record.update({"patient_nbr": pid, "patient_name": new_name.strip()})
                REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
                pd.concat([registry, pd.DataFrame([record]).astype("string")]).to_csv(REGISTRY_FILE, index=False)
                st.success(f"{new_name.strip()} registered. Open 'Find patient' and enter the ID.")

    # Edit runs before Find so saved changes are used immediately.
    with edit_tab:
        row_title("Edit saved details", "For patients registered in this dashboard")
        with st.form("edit_load_form"):
            edit_id = st.text_input("Patient ID", key="edit_id")
            load_submitted = st.form_submit_button("Load saved details", use_container_width=True)

        if load_submitted:
            st.session_state.pop("editing", None)
            pid = normalize_patient_id(edit_id)
            registry = load_registry()
            match = registry.loc[registry["patient_nbr"] == pid]
            if not pid:
                st.warning("Please enter the Patient ID.")
            elif match.empty:
                st.error("Only registered patients can be edited. Original dataset records are read-only.")
            else:
                st.session_state["editing"] = pid

        if "editing" in st.session_state:
            pid = st.session_state["editing"]
            registry = load_registry()
            match = registry.loc[registry["patient_nbr"] == pid]
            if not match.empty:
                saved = match.iloc[-1]
                with st.form(f"edit_form_{pid}"):
                    updated_name = st.text_input("Patient name", value=str(saved["patient_name"]),
                                                 key=f"edit_{pid}_name")
                    changes = {}
                    grid = st.columns(3)
                    fields = [c for c in REGISTER_FIELDS if c in FEATURES]
                    for i, column in enumerate(fields):
                        with grid[i % 3]:
                            changes[column] = register_input(column, REGISTER_FIELDS[column],
                                                             key=f"edit_{pid}_{column}",
                                                             current=saved.get(column))
                    save_submitted = st.form_submit_button("Save changes", use_container_width=True)

                if save_submitted:
                    if not updated_name.strip():
                        st.warning("Patient name cannot be empty.")
                    else:
                        changes["patient_name"] = updated_name.strip()
                        for column, value in changes.items():
                            registry.loc[match.index, column] = str(value)
                        registry.to_csv(REGISTRY_FILE, index=False)
                        st.session_state.pop("lookup", None)  # drop the outdated prediction
                        st.success("Changes saved. Run the prediction again in 'Find patient'.")

    with find_tab:
        row_title("Patient lookup", "Enter the Patient ID to get the history and prediction")
        search_id = normalize_patient_id(st.text_input("Patient ID", placeholder="Enter patient ID"))

        if not search_id:
            st.caption("Type the Patient ID, then press Enter.")
        else:
            registry = load_registry()
            history = registry.loc[registry["patient_nbr"] == search_id]
            registered = not history.empty
            if not registered and cleaned_data is not None:
                history = cleaned_data.loc[dataset_ids(cleaned_data) == search_id]
                if "encounter_id" in history.columns:
                    history = history.sort_values("encounter_id")
            if history.empty:
                st.error("This Patient ID is not registered. Register the patient first.")
            else:
                name = str(history.iloc[-1]["patient_name"]) if registered else "Name not available"
                show_patient({"id": search_id, "name": name,
                              "history": history, "registered": registered})

# --------------------------- MODEL PERFORMANCE ---------------------------
with tab_perf:
    panel_header("Model performance","Evaluation results generated by your model evaluation pipeline.")
    possible_files = [
        BASE_DIR/"results"/"cleaned_model_evaluation"/"model_comparison.csv",
        BASE_DIR/"results"/"model_comparison.csv",
    ]
    performance_file = next((p for p in possible_files if p.exists()),None)
    if performance_file is not None:
        performance = pd.read_csv(performance_file)
        with st.container(border=True):
            panel_header("Model comparison table","Metrics saved by your evaluation script.")
            st.dataframe(performance,use_container_width=True,hide_index=True)
        numeric_cols = performance.select_dtypes(include="number").columns.tolist()
        text_cols = performance.select_dtypes(exclude="number").columns.tolist()
        if numeric_cols:
            with st.container(border=True):
                panel_header("Compare evaluation metrics","Choose which metrics to visualise.")
                selected = st.multiselect("Metrics",numeric_cols,default=numeric_cols[:2])
                if selected:
                    label_col = text_cols[0] if text_cols else None
                    chart_data = performance.copy()
                    if label_col is None:
                        chart_data["Model"] = chart_data.index.astype(str)
                        label_col = "Model"
                    long = chart_data.melt(id_vars=label_col,value_vars=selected,
                                           var_name="Metric",value_name="Score")
                    fig = px.bar(long,x=label_col,y="Score",color="Metric",barmode="group",
                                 color_discrete_sequence=["#527DBB","#E6B65F","#D95F6A","#8E9BCB"])
                    fig.update_layout(height=370,margin=dict(t=15,b=10,l=10,r=10),
                        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="DM Sans",color="#eeeeee"),xaxis_title=None)
                    fig.update_xaxes(automargin=True,gridcolor="#2a2a2a")
                    fig.update_yaxes(automargin=True,gridcolor="#2a2a2a")
                    st.plotly_chart(fig,use_container_width=True,theme=None,config={"displayModeBar":False})
    else:
        st.info("The model_comparison.csv file was not found in the expected results folders. The dashboard will show the charts automatically when that evaluation file is present.")
    a,b = st.columns(2,gap="large")
    with a:
        with st.container(border=True):
            panel_header("CatBoost","Gradient boosting algorithm with strong categorical-feature handling.")
            st.write("Your project trains a balanced CatBoost classifier for the three readmission classes.")
    with b:
        with st.container(border=True):
            panel_header("LightGBM","Gradient boosting framework designed for efficient learning on structured data.")
            st.write("Your project trains a balanced LightGBM classifier and compares its results with CatBoost.")

# --------------------------- ABOUT ---------------------------
with tab_visuals:
    panel_header("Readmission visualisations","Explore the distribution of outcomes in the dataset.")
    distribution = pd.DataFrame({"Outcome":["No readmission","After 30 days","Within 30 days"],"Encounters":[54864,35545,11357]})
    v1,v2 = st.columns(2,gap="large")
    with v1:
        with st.container(border=True):
            panel_header("Outcome distribution","Share of encounters by readmission class")
            fig = px.pie(distribution,names="Outcome",values="Encounters",hole=.58,
                color="Outcome",color_discrete_map={"No readmission":"#e50914","After 30 days":"#777777","Within 30 days":"#e6b65f"})
            fig.update_layout(height=360,margin=dict(t=10,b=10,l=10,r=10),paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="DM Sans",color="#eeeeee"),legend=dict(orientation="h",y=-.08))
            fig.update_traces(textposition="outside",textinfo="percent")
            fig.update_xaxes(automargin=True,gridcolor="#2a2a2a")
            fig.update_yaxes(automargin=True,gridcolor="#2a2a2a")
            st.plotly_chart(fig,use_container_width=True,theme=None,config={"displayModeBar":False})
    with v2:
        with st.container(border=True):
            panel_header("Encounter volume","Number of encounters in each outcome class")
            fig2 = px.bar(distribution,x="Outcome",y="Encounters",color="Outcome",
                color_discrete_map={"No readmission":"#e50914","After 30 days":"#777777","Within 30 days":"#e6b65f"},text_auto=True)
            fig2.update_layout(height=360,showlegend=False,margin=dict(t=10,b=10,l=10,r=10),
                paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#eeeeee"),xaxis_title=None)
            fig2.update_xaxes(automargin=True,gridcolor="#2a2a2a")
            fig2.update_yaxes(automargin=True,gridcolor="#2a2a2a")
            st.plotly_chart(fig2,use_container_width=True,theme=None,config={"displayModeBar":False})

# --------------------------- MODELS ---------------------------
with tab_models:
    panel_header("Machine learning models","Two gradient-boosting models are trained and compared.")
    m1,m2 = st.columns(2,gap="large")
    with m1:
        with st.container(border=True):
            panel_header("CatBoost","Gradient boosting with strong categorical-feature handling.")
            st.write("CatBoost is trained with class balancing to help address the uneven distribution of readmission classes.")
            st.markdown("**Role in this project**")
            st.write("Predicts one of three outcomes: NO, <30, or >30.")
    with m2:
        with st.container(border=True):
            panel_header("LightGBM","Efficient gradient boosting for structured/tabular data.")
            st.write("LightGBM provides a second model for comparison and prediction cross-checking.")
            st.markdown("**Role in this project**")
            st.write("Its prediction is compared with CatBoost to see whether both models agree.")
    st.info("Both models are evaluated using the metrics saved by the model evaluation pipeline.")

# --------------------------- DATASET ---------------------------
with tab_dataset:
    with st.container(border=True):
        panel_header("Diabetes 130-US Hospitals dataset","Historical hospital encounters used to study readmission patterns.")
        st.write("This project uses historical electronic health records to classify whether a patient with diabetes is readmitted, and compares two machine-learning models: CatBoost and LightGBM.")
    a,b = st.columns(2,gap="large")
    with a:
        with st.container(border=True):
            panel_header("What this project does")
            st.markdown("""
- Loads and preprocesses the diabetes hospital dataset
- Explores readmission patterns through data visualisation
- Trains CatBoost and LightGBM classifiers
- Applies class balancing to address the target-class imbalance
- Evaluates and compares model performance
- Demonstrates predictions through an interactive dashboard
""")
            panel_header("Prediction classes")
            st.markdown("""
- **NO:** no readmission
- **<30:** readmitted within 30 days
- **>30:** readmitted after 30 days
""")
    with b:
        with st.container(border=True):
            panel_header("Dataset")
            st.markdown("""
**Diabetes 130-US Hospitals, 1999–2008**
- 101,766 hospital encounters
- 71,518 unique patients
- 130 hospitals
- 50 original features
""")
            panel_header("Technologies")
            st.write("Python · Pandas · NumPy · Scikit-learn · CatBoost · LightGBM · Plotly · Streamlit")
    st.warning("Academic demonstration only. It is not validated for clinical use.")

st.markdown('<div class="footer">CARE INSIGHT · Diabetes Readmission Prediction · Academic machine-learning project</div>',unsafe_allow_html=True)