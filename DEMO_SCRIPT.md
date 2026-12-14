# DiaPredict AI: 5-minute demo script

Start: `.\.venv313\Scripts\python.exe -m streamlit run app/app1.py`
(Add `?intro=off` to the web address to skip the opening animation.)

1. **Home (30 s).** Point out the greeting, the key numbers and the green "All system checks passed" badge.
2. **Start demo (1 min).** Click "Start demo with a real patient". It opens a real dataset patient and runs both models.
   Explain the result card, the probability graph and the "In plain words" sentence. Click "Read result aloud".
3. **Why this result (1 min).** Show the confidence gauges and the "Why CatBoost said..." chart (SHAP values).
   Then show the Diabetes section: category from ICD-9 codes and the Type 1 vs Type 2 model.
4. **Report (30 s).** Click "Download patient report (PDF)" and open it.
5. **Data cleaning (1 min).** Switch on "Use 50 sample rows" and walk through raw data, cleaning and predictions.
6. **Model performance (1 min).** Show the comparison graph, per-class recall, the 3D chart and the diabetes models.
7. **About (30 s).** Flow diagram, limitations and the research papers.

## Say these honestly
- Diabetes type comes from diagnosis codes, not confirmed diagnoses.
- Accuracy is modest (about 52 to 60 percent across three classes); the scores are not calibrated risk.
- 81,613 records were used for training and 20,153 for testing; patients never appear in both.
- It is an academic prototype, not a diagnosis.
