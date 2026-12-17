"""Printable PDF patient report."""
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import storage

BASE = Path(__file__).resolve().parent.parent
CLASSES = ["No readmission", "Within 30 days", "After 30 days"]


def chart(series, title, ylabel):
    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(next(iter(series.values()))[0]))
    width = 0.8 / len(series)
    for i, (name, (labels, values)) in enumerate(series.items()):
        ax.bar(x + i * width, values, width, label=name)
        ax.set_xticks(x + width * (len(series) - 1) / 2, labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=160)
    plt.close(fig)
    buffer.seek(0)
    return Image(buffer, width=480, height=206)


def logo():
    return Image(str(BASE / "app" / "assets" / "logo.png"), width=220, height=220, kind="proportional")


def table(rows):
    styles = getSampleStyleSheet()
    cells = [[Paragraph(escape(str(v)), styles["BodyText"]) for v in row] for row in rows]
    t = Table(cells, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def visit_tables(history):
    """Every detail of the latest 10 visits: one column per visit, three per table."""
    labels = {"encounter_id": "Encounter ID", "recorded_at": "Recorded at", "hospital_name": "Hospital",
              "appointment_date": "Appointment date", "admission_date": "Date of admission", "discharge_date": "Date of discharge", "age": "Age group",
              "gender": "Gender", "time_in_hospital": "Days in hospital",
              "num_medications": "Number of medications", "number_diagnoses": "Number of diagnoses",
              "number_inpatient": "Inpatient visits (past year)",
              "number_emergency": "Emergency visits (past year)", "insulin": "Insulin",
              "readmitted": "Recorded outcome"}
    total, shown = len(history), history.tail(10).reset_index(drop=True)
    out = []
    for start in range(0, len(shown), 3):
        part = shown.iloc[start:start + 3]
        rows = [["Detail"] + [f"Visit {total - len(shown) + i + 1}" for i in part.index]]
        for column, label in labels.items():
            if column in part:
                rows.append([label] + ["-" if pd.isna(v) else v for v in part[column]])
        out += [table(rows), Spacer(1, 10)]
    return out


def build_pdf(patient_id, name, source, inputs, assumed, probabilities, history, diabetes=None, detection=None):
    styles = getSampleStyleSheet()
    head = lambda text: Paragraph(text, styles["Heading2"])
    story = [logo(), Paragraph("DiaPredict AI - Patient Report", styles["Title"]),
             Paragraph("Academic research prototype. Not a medical diagnosis.", styles["Italic"]),
             head("Patient"), table([["Field", "Value"], ["Patient ID", patient_id],
                                     ["Name (entered manually)", name or "Not provided"],
                                     ["Record source", source]]),
             head("Clinical input"), table([["Field", "Value"]] + [[k, v] for k, v in inputs.items()])]
    if assumed:
        story.append(Paragraph("Not entered, filled by the program for the model: "
                               + escape(", ".join(assumed)), styles["BodyText"]))

    story.append(head("Predictions"))
    rows = [["Model", "Predicted"] + CLASSES]
    for model, p in probabilities.items():
        rows.append([model, CLASSES[int(np.argmax(p))]] + [f"{v:.1%}" for v in p])
    story += [table(rows), Spacer(1, 8),
              chart({m: (CLASSES, p) for m, p in probabilities.items()},
                    "Predicted class probabilities", "Probability"),
              Paragraph("The models use class balancing, so these scores are not calibrated "
                        "real-world risk.", styles["Italic"])]

    if diabetes or detection:
        story.append(head("Diabetes assessment"))
        rows = [["Part", "Result", "What it considers"]]
        if diabetes:
            rows.append(["Diabetes category (ICD-9 codes)", diabetes["category"],
                         f"Diagnosis codes on the latest visit: {diabetes['codes']}. Billing codes, not a confirmed "
                         "diagnosis (250.x1 and 250.x3 = Type 1; 250.x0 and 250.x2 = Type 2 or unspecified)."])
            for model, text in diabetes["types"].items():
                rows.append([f"{model} Type 1 vs Type 2 model", text,
                             "The visit details (age, stay, medications, lab results and so on) without the "
                             "diagnosis codes."])
            if not diabetes["types"]:
                rows.append(["Type 1 vs Type 2 models", "Not available", "Models not trained on this computer"])
        if detection:
            s = detection["scores"]
            rows.append(["Diabetes check from measurements",
                         "; ".join(f"{m}: {'Diabetes likely' if p >= .5 else 'Not likely'} ({p:.1%})"
                                   for m, p in s.items()),
                         "Only the measurements listed below. Pima model, trained on 768 women aged 21 or older."])
        story.append(table(rows))
        if detection:
            story += [Spacer(1, 6), Paragraph("Measurements used for the diabetes check", styles["Heading3"]),
                      table([["Measurement", "Value used"]] +
                            [[k, "Not measured (treated as missing)" if v is None else f"{v:g}"]
                             for k, v in detection["values"].items()])]
            for text in detection["outside"]:
                story.append(Paragraph("Warning: " + escape(text) + ".", styles["BodyText"]))
            if not detection["agree"]:
                story.append(Paragraph("Note: the two models disagree, so this result is uncertain.",
                                       styles["BodyText"]))
        story.append(Paragraph("Academic prototype. These are model estimates, not a medical diagnosis.",
                               styles["Italic"]))

    comparison = BASE / "results" / "model_comparison.csv"
    if comparison.exists():
        c = pd.read_csv(comparison)
        story += [head("Model comparison (held-out test data)"),
                  chart({k: (list(c["Model"].str.replace(" Balanced", "\nBalanced")), c[k])
                         for k in ("Accuracy", "Macro F1")}, "All readmission models", "%")]

    before = BASE / "results" / "data_quality" / "before_cleaning.json"
    after = BASE / "results" / "data_quality" / "after_cleaning.json"
    if before.exists() and after.exists():
        b, a = json.loads(before.read_text()), json.loads(after.read_text())
        story += [head("Data preprocessing summary"), table(
            [["Measure", "Before", "After"]] +
            [[k.replace("_", " "), f"{b[k]:,}", f"{a[k]:,}"]
             for k in ("total_rows", "total_columns", "missing_cells", "duplicate_rows")])]

    if len(history):
        story += [head("Patient history (latest 10 visits)")] + visit_tables(history)

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, title="Patient report").build(story)
    return buffer.getvalue()


def build_records_pdf(saved):
    """All saved predictions, with a chart of the outcomes."""
    styles = getSampleStyleSheet()
    models = {"CatBoost": "catboost", "LightGBM": "lightgbm"}
    series = {name: (CLASSES, [int((saved[col] == c).sum()) for c in CLASSES])
              for name, col in models.items()}
    columns = ["patient_nbr", "patient_name", "source", "created", "catboost", "lightgbm"]
    story = [logo(), Paragraph("DiaPredict AI - Records Report", styles["Title"]),
             Paragraph(f"{len(saved)} saved predictions. Academic prototype, not a medical diagnosis.",
                       styles["Italic"]),
             chart(series, "Saved predictions by outcome", "Records"), Spacer(1, 10),
             table([["Patient ID", "Name", "Source", "Saved", "CatBoost", "LightGBM"]]
                   + saved[columns].fillna("-").values.tolist())]
    registry = storage.load_registry()
    for pid, visits in registry.groupby("patient_nbr", sort=False):
        title = f"Visit details: {visits.iloc[-1]['patient_name']} ({pid})"
        story += [Paragraph(escape(title), styles["Heading2"])] + visit_tables(visits)
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, title="Records report").build(story)
    return buffer.getvalue()
