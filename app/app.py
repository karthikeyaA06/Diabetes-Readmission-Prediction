
import sys
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "app"))

from prediction import predict_both

st.set_page_config(
    page_title="Diabetes AI | Readmission Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F3F7F4;
    color: #193B2D;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #153B2C, #245B43);
}

[data-testid="stSidebar"] * {
    color: #F4FAF5 !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #D4E6D9 !important;
}

[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 16px;
    border: 1px solid #E1EBE3;
    box-shadow: 0 5px 18px rgba(25,59,45,0.04);
}

[data-testid="stMetricLabel"] {
    color: #718078;
}

[data-testid="stMetricValue"] {
    color: #193B2D;
    font-weight: 800;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #245B43;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
    transition: all 0.25s ease;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #153B2C;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 5px 14px rgba(21,59,44,0.2);
}

.hero {
    background: linear-gradient(115deg, #153B2C, #347653);
    padding: 34px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 12px 30px rgba(21,59,44,0.14);
    animation: fadeUp 0.65s ease;
}

.hero h1 {
    color: white !important;
    font-size: 31px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #DCEBE0 !important;
    margin: 8px 0 0;
    font-size: 15px;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.2);
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 12px;
    margin-bottom: 13px;
}

.section-heading {
    font-size: 23px;
    font-weight: 800;
    color: #193B2D;
    margin-top: 35px;
    margin-bottom: 5px;
}

.section-description {
    color: #7A8B80;
    font-size: 13px;
    margin-bottom: 18px;
}

.kpi-card {
    background: white;
    border: 1px solid #E2EBE3;
    border-radius: 17px;
    padding: 21px;
    min-height: 135px;
    box-shadow: 0 5px 18px rgba(25,59,45,0.04);
    transition: all 0.25s ease;
    animation: fadeUp 0.6s ease;
}

.kpi-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 12px 25px rgba(25,59,45,0.09);
}

.kpi-icon {
    font-size: 23px;
    background: #EAF4EC;
    padding: 9px;
    border-radius: 11px;
}

.kpi-label {
    color: #718078;
    font-size: 13px;
    font-weight: 600;
    margin-top: 16px;
}

.kpi-value {
    color: #193B2D;
    font-size: 28px;
    font-weight: 800;
    margin-top: 4px;
}

.kpi-note {
    color: #94A198;
    font-size: 11px;
    margin-top: 4px;
}

.panel {
    background: white;
    border: 1px solid #E2EBE3;
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 5px 18px rgba(25,59,45,0.04);
    animation: fadeUp 0.6s ease;
}

.panel-title {
    font-size: 17px;
    font-weight: 800;
    color: #193B2D;
}

.panel-subtitle {
    font-size: 12px;
    color: #829087;
    margin-top: 4px;
    margin-bottom: 15px;
}

.model-card {
    background: white;
    border: 1px solid #E2EBE3;
    border-radius: 18px;
    padding: 23px;
    transition: all 0.25s ease;
}

.model-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 25px rgba(25,59,45,0.08);
}

.model-tag {
    background: #EAF4EC;
    color: #286347;
    padding: 6px 11px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 800;
}

.result-card {
    background: white;
    border: 1px solid #DDE9DF;
    border-radius: 18px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 6px 20px rgba(25,59,45,0.05);
}

.result-value {
    color: #286347;
    font-size: 23px;
    font-weight: 800;
    margin-top: 12px;
}

.result-label {
    color: #718078;
    font-size: 13px;
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #91A096;
    font-size: 12px;
    padding: 25px 0 5px;
}

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(15px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

[data-testid="stExpander"] {
    background: white;
    border: 1px solid #E2EBE3;
    border-radius: 13px;
}

hr {
    border-color: #E1EAE3;
}
</style>
""", unsafe_allow_html=True)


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
    st.markdown("# 🏥 Diabetes AI")
    st.caption("READMISSION ANALYTICS PLATFORM")
    st.markdown("---")

    st.markdown("### Project")
    st.write("Diabetes Hospital Readmission Prediction")

    st.markdown("---")
    st.markdown("### Model Information")

    st.success("CatBoost Balanced")
    st.success("LightGBM Balanced")

    st.markdown("---")
    st.markdown("### Dataset")
    st.write("UCI Diabetes 130-US Hospitals")
    st.write("1999–2008")

    st.markdown("---")
    st.caption("Academic Machine Learning Project")


# --------------------------------------------------
# MAIN HERO
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <span class="hero-tag">● MACHINE LEARNING ANALYTICS</span>
    <h1>Diabetes Readmission Prediction</h1>
    <p>
        An intelligent analytics platform to explore hospital readmission
        patterns and compare machine learning predictions.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 1. OVERVIEW SECTION
# ==================================================

st.markdown('<div class="section-heading">Dashboard Overview</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-description">A quick overview of the dataset and project.</div>',
    unsafe_allow_html=True
)

kpis = [
    ("🏥", "Total Encounters", "101,766", "Hospital records"),
    ("👥", "Unique Patients", "71,518", "Individual patients"),
    ("🧬", "Original Features", "50", "Dataset variables"),
    ("🏢", "Hospitals", "130", "Healthcare centres")
]

cols = st.columns(4, gap="medium")

for col, item in zip(cols, kpis):
    icon, label, value, note = item

    with col:
        st.markdown(f"""
        <div class="kpi-card">
            <div><span class="kpi-icon">{icon}</span></div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# READMISSION DISTRIBUTION
# --------------------------------------------------

st.markdown('<div class="section-heading">Readmission Analysis</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-description">Distribution of the three target categories in the original dataset.</div>',
    unsafe_allow_html=True
)

distribution = pd.DataFrame({
    "Category": [
        "No Readmission",
        "After 30 Days",
        "Within 30 Days"
    ],
    "Encounters": [54864, 35545, 11357]
})

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    fig = px.pie(
        distribution,
        names="Category",
        values="Encounters",
        hole=0.65,
        color="Category",
        color_discrete_map={
            "No Readmission": "#286347",
            "After 30 Days": "#83B99A",
            "Within 30 Days": "#E5AE64"
        }
    )

    fig.update_traces(
        textposition="outside",
        textinfo="percent"
    )

    fig.update_layout(
        height=360,
        margin=dict(t=15, b=20, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.12),
        font=dict(family="DM Sans", color="#52665A")
    )

    st.markdown('<div class="panel"><div class="panel-title">Readmission Distribution</div><div class="panel-subtitle">Percentage of encounters by outcome</div>',
                unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel"><div class="panel-title">Category Breakdown</div><div class="panel-subtitle">Number of encounters in each category</div>',
                unsafe_allow_html=True)

    total = distribution["Encounters"].sum()

    for _, row in distribution.iterrows():
        percentage = row["Encounters"] / total * 100

        st.metric(
            row["Category"],
            f'{row["Encounters"]:,}',
            f"{percentage:.2f}%"
        )

    st.markdown('</div>', unsafe_allow_html=True)


# ==================================================
# 2. MAKE PREDICTION SECTION
# ==================================================

st.markdown('<div class="section-heading">Make a Prediction</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-description">Enter encounter information and compare predictions from both trained models.</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="panel">
    <div class="panel-title">Patient Encounter Information</div>
    <div class="panel-subtitle">
        Complete the input fields below. Default values are taken from
        the training dataset and are only starting values.
    </div>
</div>
""", unsafe_allow_html=True)


def create_input(column):
    """Create an input using the training data's feature type."""

    if column in categorical_columns:
        values = X_train[column].dropna().astype(str).unique().tolist()
        values = sorted(values)

        if not values:
            values = ["Unknown"]

        default_value = str(X_train[column].mode().iloc[0]) if not X_train[column].mode().empty else values[0]

        if default_value not in values:
            values.insert(0, default_value)

        return st.selectbox(
            column.replace("_", " ").title(),
            options=values,
            index=values.index(default_value),
            key=f"input_{column}"
        )

    median_value = X_train[column].median()

    if pd.isna(median_value):
        median_value = 0

    return st.number_input(
        column.replace("_", " ").title(),
        value=float(median_value),
        step=1.0,
        key=f"input_{column}"
    )


with st.form("combined_prediction_form"):

    patient_data = {}

    # Demographic fields
    with st.expander("👤 Demographic Information", expanded=True):
        cols = st.columns(3)

        demographic_fields = [
            "race", "gender", "age", "payer_code",
            "medical_specialty"
        ]

        for i, column in enumerate(demographic_fields):
            if column in feature_columns:
                with cols[i % 3]:
                    patient_data[column] = create_input(column)

    # Admission fields
    with st.expander("🏥 Admission Information", expanded=True):
        cols = st.columns(3)

        admission_fields = [
            "admission_type_id",
            "discharge_disposition_id",
            "admission_source_id",
            "time_in_hospital",
            "number_outpatient",
            "number_emergency",
            "number_inpatient"
        ]

        for i, column in enumerate(admission_fields):
            if column in feature_columns:
                with cols[i % 3]:
                    patient_data[column] = create_input(column)

    # Clinical fields
    with st.expander("🧪 Clinical Information"):
        cols = st.columns(3)

        clinical_fields = [
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_diagnoses",
            "max_glu_serum",
            "A1Cresult",
            "diag_1",
            "diag_2",
            "diag_3"
        ]

        for i, column in enumerate(clinical_fields):
            if column in feature_columns:
                with cols[i % 3]:
                    patient_data[column] = create_input(column)

    # Medication fields
    with st.expander("💊 Medication Information"):
        medication_fields = [
            col for col in feature_columns
            if col.startswith("metformin")
            or col.startswith("repaglinide")
            or col.startswith("nateglinide")
            or col.startswith("chlorpropamide")
            or col.startswith("glimepiride")
            or col.startswith("glipizide")
            or col.startswith("glyburide")
            or col.startswith("pioglitazone")
            or col.startswith("rosiglitazone")
            or col.startswith("acarbose")
            or col.startswith("miglitol")
            or col.startswith("insulin")
            or col.startswith("glyburide-metformin")
            or col.startswith("glipizide-metformin")
            or col.startswith("metformin-rosiglitazone")
            or col.startswith("metformin-pioglitazone")
            or col.startswith("change")
            or col.startswith("diabetesMed")
        ]

        cols = st.columns(3)

        for i, column in enumerate(medication_fields):
            if column not in patient_data:
                with cols[i % 3]:
                    patient_data[column] = create_input(column)

    # Remaining features
    remaining_fields = [
        col for col in feature_columns
        if col not in patient_data
    ]

    if remaining_fields:
        with st.expander("📋 Other Encounter Information"):
            cols = st.columns(3)

            for i, column in enumerate(remaining_fields):
                with cols[i % 3]:
                    patient_data[column] = create_input(column)

    submitted = st.form_submit_button(
        "Generate Prediction",
        use_container_width=True
    )


if submitted:
    try:
        # Keep exact model feature order
        patient_data = {
            column: patient_data[column]
            for column in feature_columns
        }

        predictions = predict_both(patient_data)

        st.markdown("### Prediction Results")

        result1, result2 = st.columns(2, gap="large")

        with result1:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">CATBOOST BALANCED</div>
                <div class="result-value">{predictions["CatBoost"]}</div>
            </div>
            """, unsafe_allow_html=True)

        with result2:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">LIGHTGBM BALANCED</div>
                <div class="result-value">{predictions["LightGBM"]}</div>
            </div>
            """, unsafe_allow_html=True)

        if predictions["CatBoost"] == predictions["LightGBM"]:
            st.success("Both models produced the same classification.")
        else:
            st.warning("The models produced different classifications. Review the model outputs carefully.")

        st.caption(
            "These are model classifications from historical data, "
            "not medical diagnoses or clinical recommendations."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# ==================================================
# 3. MODEL PERFORMANCE SECTION
# ==================================================

st.markdown('<div class="section-heading">Model Performance</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-description">Evaluation results for the trained CatBoost and LightGBM models.</div>',
    unsafe_allow_html=True
)

performance_paths = [
    BASE_DIR / "results" / "cleaned_model_evaluation" / "model_comparison.csv",
    BASE_DIR / "results" / "model_comparison.csv"
]

performance_file = next(
    (path for path in performance_paths if path.exists()),
    None
)

if performance_file is not None:
    performance = pd.read_csv(performance_file)

    st.dataframe(
        performance,
        use_container_width=True,
        hide_index=True
    )

    numeric_columns_found = performance.select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_columns_found:
        st.markdown("### Evaluation Metrics")

        chart_columns = st.multiselect(
            "Select metrics to compare",
            options=numeric_columns_found,
            default=numeric_columns_found[:2]
        )

        if chart_columns:
            chart_data = performance[
                chart_columns
            ]

            if len(performance.columns) > 0:
                first_text_column = performance.select_dtypes(
                    exclude="number"
                ).columns

                if len(first_text_column) > 0:
                    chart_data = chart_data.copy()
                    chart_data.index = performance[
                        first_text_column[0]
                    ].astype(str)

            st.bar_chart(chart_data)

else:
    st.info(
        "The latest cleaned-model evaluation report was not found. "
        "Run your evaluation script to generate the model comparison CSV. "
        "The dashboard will display the actual results when that file is available."
    )

st.markdown("### Models Used")

model1, model2 = st.columns(2, gap="large")

with model1:
    st.markdown("""
    <div class="model-card">
        <span class="model-tag">MODEL 01</span>
        <h3>CatBoost</h3>
        <p style="color:#718078;">
            A gradient boosting algorithm designed to handle
            categorical features effectively.
        </p>
        <b style="color:#286347;">Class-balanced training</b>
    </div>
    """, unsafe_allow_html=True)

with model2:
    st.markdown("""
    <div class="model-card">
        <span class="model-tag">MODEL 02</span>
        <h3>LightGBM</h3>
        <p style="color:#718078;">
            An efficient gradient boosting framework designed
            for high-performance learning.
        </p>
        <b style="color:#286347;">Class-balanced training</b>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# 4. ABOUT PROJECT SECTION
# ==================================================

st.markdown('<div class="section-heading">About the Project</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-description">Project background, objectives, dataset and technology stack.</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="panel">
    <div class="panel-title">
        Diabetes Hospital Readmission Prediction Using Machine Learning
    </div>
    <p style="color:#718078;line-height:1.8;margin-top:12px;">
        This project uses historical electronic health record data to
        classify hospital readmission outcomes for patients with diabetes.
        It compares two machine learning algorithms: CatBoost and LightGBM.
    </p>
</div>
""", unsafe_allow_html=True)

about1, about2 = st.columns(2, gap="large")

with about1:
    st.markdown("### Project Objectives")

    st.markdown("""
    - Clean and preprocess hospital encounter data.
    - Explore readmission patterns and important features.
    - Train CatBoost and LightGBM classification models.
    - Compare models using accuracy, Macro-F1 and class-wise recall.
    - Demonstrate predictions through an interactive dashboard.
    """)

    st.markdown("### Dataset")

    st.markdown("""
    **Diabetes 130-US Hospitals for Years 1999–2008**

    - 101,766 hospital encounters
    - 71,518 unique patients
    - 130 hospitals
    - Three readmission outcome categories
    """)

with about2:
    st.markdown("### Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - CatBoost
    - LightGBM
    - Plotly
    - Streamlit
    """)

    st.markdown("### Prediction Categories")

    st.markdown("""
    - **NO:** No readmission
    - **<30:** Readmission within 30 days
    - **>30:** Readmission after 30 days
    """)

st.warning(
    "Academic demonstration only. This application is not a medical "
    "diagnostic tool and must not be used for real patient-care decisions."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    DIABETES AI • READMISSION ANALYTICS PLATFORM<br>
    Academic Machine Learning Project | UCI Historical Dataset
</div>
""", unsafe_allow_html=True)
