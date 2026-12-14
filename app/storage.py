"""SQLite storage for manually registered demo patients and saved predictions."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DB = BASE / "processed_data" / "patients.db"


def run(sql, args=()):
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as con, con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS patients(patient_nbr TEXT PRIMARY KEY, patient_name TEXT);
        CREATE TABLE IF NOT EXISTS encounters(id INTEGER PRIMARY KEY, patient_nbr TEXT,
            created TEXT, data TEXT);
        CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY, patient_nbr TEXT,
            patient_name TEXT, source TEXT, created TEXT, catboost TEXT, lightgbm TEXT);
        """)
        return con.execute(sql, args).fetchall()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def add_encounter(patient_nbr, name, values):
    run("INSERT INTO patients VALUES(?,?) ON CONFLICT(patient_nbr) DO UPDATE SET patient_name=excluded.patient_name",
        (patient_nbr, name))
    clean = {k: str(v) for k, v in values.items() if v is not None}  # only what was entered
    run("INSERT INTO encounters(patient_nbr,created,data) VALUES(?,?,?)",
        (patient_nbr, now(), json.dumps(clean)))


def load_registry():
    """One row per saved encounter, oldest first."""
    rows = run("SELECT p.patient_nbr,p.patient_name,e.created,e.data FROM encounters e "
               "JOIN patients p USING(patient_nbr) ORDER BY e.id")
    records = [{"patient_nbr": a, "patient_name": b, "recorded_at": c, **json.loads(d)}
               for a, b, c, d in rows]
    return pd.DataFrame(records) if records else pd.DataFrame(columns=["patient_nbr", "patient_name"])


def save_prediction(patient_nbr, name, source, results):
    run("INSERT INTO predictions(patient_nbr,patient_name,source,created,catboost,lightgbm) VALUES(?,?,?,?,?,?)",
        (patient_nbr, name, source, now(), results["CatBoost"], results["LightGBM"]))


def predictions(patient_nbr=None):
    sql = "SELECT patient_nbr,patient_name,source,created,catboost,lightgbm FROM predictions"
    args = ()
    if patient_nbr:
        sql, args = sql + " WHERE patient_nbr=?", (patient_nbr,)
    return pd.DataFrame(run(sql + " ORDER BY id", args), columns=[
        "patient_nbr", "patient_name", "source", "created", "catboost", "lightgbm"])
