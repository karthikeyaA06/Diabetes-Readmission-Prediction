# Diabetes Hospital Readmission Prediction

CatBoost and LightGBM on the UCI Diabetes 130-US Hospitals (1999-2008) data, with a Streamlit dashboard.
Academic research prototype, not a clinical tool.

## Run (Windows PowerShell)
```powershell
cd D:\DiabitiesReadmissionPredection
.\.venv313\Scripts\Activate.ps1
pip install -r requirements.txt
python src/build_all.py
streamlit run app/app1.py
```
`build_all.py` needs `processed_data/cleaned_raw.csv` (from `python src/data_cleaning.py`).
The dashboard also needs `processed_data/X_train.csv` (from `python src/data_preprocessing.py`).

## What it does
- Readmission prediction (NO, <30, >30) with the balanced models
- Diabetes type models: Type 1 vs Type 2/unspecified, labelled from ICD-9 codes, diagnosis codes excluded from inputs
- Diabetes detection (yes/no) on the public Pima Indians dataset inside the Patient prediction page (`python src/train_diabetes_detection.py`)
- Data cleaning view with CSV upload, combined model performance, SQLite patient records, PDF and CSV export

## Demo
See `DEMO_SCRIPT.md`. The Home page has a demo button and a system check that lists anything missing.

## Demo helpers
- `python src/find_demo_patients.py` lists real patient IDs where both models agree, for each outcome
- `python src/make_test_inputs.py` prints made-up form inputs for each outcome (not real patients)
- Add a new visit uses an appointment date. Records & reports can download one patient's report or all records

## Limitations
- Diabetes detection uses 768 women of Pima Indian heritage aged 21+, so it does not represent everyone
- Diabetes types come from billing codes and are not clinically confirmed
- Gestational, secondary and neonatal categories are audited only, not modelled
- Separate readmission models per diabetes type were not trained
- The data has no patient names; names are typed in manually
- Predictions are not calibrated clinical risk
- Do not enter real patient information, especially on a public deployment
