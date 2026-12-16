import sys
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "app"))

st.set_page_config(page_title="DiaPredict AI", page_icon=str(BASE_DIR / "app" / "assets" / "icon.png"),
                   layout="wide", initial_sidebar_state="expanded")

import effects
import storage
import views

effects.style()
effects.intro()
page = effects.menu()

import health

checks = health.check(BASE_DIR)
blocking = [c for c in checks if c["required"] and not c["ok"]]
if blocking:
    st.error("DiaPredict AI cannot start yet. Something it needs is missing.")
    for c in blocking:
        st.markdown(f"- **{c['label']}** is missing. Run: `{c['fix']}`")
    st.stop()
@st.cache_resource(show_spinner=False)  # loaded once and shared, no copy on every click
def load_x_train():
    return pd.read_csv(BASE_DIR / "processed_data" / "X_train.csv")


@st.cache_resource(show_spinner=False)
def load_cleaned_dataset():
    path = BASE_DIR / "processed_data" / "cleaned_raw.csv"
    return pd.read_csv(path, dtype={"patient_nbr": "string"}) if path.exists() else None


X_train = load_x_train()
cleaned = load_cleaned_dataset()
if page == "Home":
    views.home_tab(cleaned, checks)
elif page == "Patient prediction":
    views.patient_tab(X_train, cleaned)
elif page == "Data cleaning":
    views.cleaning_tab(X_train)
elif page == "Model performance":
    views.performance_tab()
elif page == "About":
    views.about_tab()
else:
    views.records_tab(cleaned, X_train)
