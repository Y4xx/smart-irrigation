"""
Flask API — AquaPredict
Endpoints :
  POST /api/predict        — lance la prédiction LSTM
  GET  /api/history        — retourne tout l'historique
  GET  /api/history/<id>   — retourne une prédiction par id
"""

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

from flask import Flask, request, jsonify
from flask_cors import CORS

import numpy as np
import joblib
import keras

from preprocessing import (
    SENSOR_COLS, WEATHER_COLS,
    SOIL_MOISTURE_APPROX, SOIL_PH_APPROX,
    NOMINAL_PUMP_FLOW_LPM,
)
from weather_api import OpenMeteoClient
from model import OUTPUT_NAMES

# ── Config ───────────────────────────────────────────────────────────────────
MODELS_DIR = Path(__file__).parent / "models"
DB_PATH    = Path(__file__).parent / "outputs/predictions.db"
DB_PATH.parent.mkdir(exist_ok=True)

app = Flask(__name__)
CORS(app)

# ── Chargement modèle (une seule fois au démarrage) ──────────────────────────
model_path = MODELS_DIR / "best_model.keras"
if not model_path.exists():
    model_path = MODELS_DIR / "final_model.keras"

model     = keras.models.load_model(str(model_path))
scaler_X1 = joblib.load(str(MODELS_DIR / "scaler_X1.pkl"))
scaler_X2 = joblib.load(str(MODELS_DIR / "scaler_X2.pkl"))
scaler_y  = joblib.load(str(MODELS_DIR / "scaler_y.pkl"))

with open(MODELS_DIR / "meta.json") as f:
    meta = json.load(f)
WINDOW_SIZE = meta["window_size"]

weather_client = OpenMeteoClient()

print(f"[API] Modèle chargé : {model_path}")
print(f"[API] Window size   : {WINDOW_SIZE}")


# ── Base de données SQLite ───────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id                          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp                   TEXT NOT NULL,
                temperature                 REAL,
                humidity                    REAL,
                water_level                 REAL,
                pump_on                     INTEGER,
                lat                         REAL,
                lon                         REAL,
                water_quantity_optimal_l    REAL,
                hours_until_irrigation      REAL,
                irrigation_duration_min     REAL,
                future_water_consumption_l  REAL
            )
        """)


init_db()


def row_to_dict(row) -> dict:
    return {
        "id": row["id"],
        "timestamp": row["timestamp"],
        "inputs": {
            "temperature":  row["temperature"],
            "humidity":     row["humidity"],
            "water_level":  row["water_level"],
            "pump_on":      row["pump_on"],
            "lat":          row["lat"],
            "lon":          row["lon"],
            "soil_moisture_approx": SOIL_MOISTURE_APPROX,
            "soil_ph_approx":       SOIL_PH_APPROX,
        },
        "water_quantity_optimal_l":   row["water_quantity_optimal_l"],
        "hours_until_irrigation":     row["hours_until_irrigation"],
        "irrigation_duration_min":    row["irrigation_duration_min"],
        "future_water_consumption_l": row["future_water_consumption_l"],
    }


# ── Helpers inférence ────────────────────────────────────────────────────────

def build_X1(temperature: float, humidity: float, water_level: float,
             pump_on: int) -> np.ndarray:
    flow = NOMINAL_PUMP_FLOW_LPM if pump_on == 1 else 0.0
    row  = np.array([temperature, humidity, water_level, flow], dtype=np.float32)
    X1   = np.tile(row, (WINDOW_SIZE, 1))[np.newaxis]      # (1, W, 4)
    n    = X1.shape[2]
    X1s  = scaler_X1.transform(X1.reshape(-1, n)).reshape(X1.shape)
    return X1s.astype(np.float32)


def build_X2(lat: float, lon: float) -> np.ndarray:
    import pandas as pd
    fcast_h = weather_client.get_forecast(lat=lat, lon=lon, days=3)
    fcast_5 = weather_client.resample_to_5min(fcast_h)

    fdf = fcast_5.copy()
    fdf["soil_moisture_approx"] = SOIL_MOISTURE_APPROX
    fdf["soil_ph_approx"]       = SOIL_PH_APPROX

    if len(fdf) >= WINDOW_SIZE:
        fdf = fdf.iloc[:WINDOW_SIZE]
    else:
        extra = pd.DataFrame([fdf.iloc[-1]] * (WINDOW_SIZE - len(fdf)))
        fdf = pd.concat([fdf, extra], ignore_index=True)

    X2  = fdf[WEATHER_COLS].values.astype(np.float32)[np.newaxis]  # (1, W, 4)
    n   = X2.shape[2]
    X2s = scaler_X2.transform(X2.reshape(-1, n)).reshape(X2.shape)
    return X2s.astype(np.float32)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.post("/api/predict")
def api_predict():
    body = request.get_json(force=True)
    try:
        temperature = float(body["temperature"])
        humidity    = float(body["humidity"])
        water_level = float(body["water_level"])
        pump_on     = int(body["pump_on"])
        lat         = float(body["lat"])
        lon         = float(body["lon"])
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Paramètre manquant ou invalide : {e}"}), 400

    X1 = build_X1(temperature, humidity, water_level, pump_on)
    X2 = build_X2(lat, lon)

    preds_raw   = model.predict([X1, X2], verbose=0)
    y_norm      = np.column_stack([p.flatten() for p in preds_raw])
    y_real      = scaler_y.inverse_transform(y_norm)[0]

    wq  = max(0.0, float(y_real[OUTPUT_NAMES.index("water_quantity_optimal_l")]))
    hi  = max(0.0, float(y_real[OUTPUT_NAMES.index("hours_until_irrigation")]))
    id_ = max(0.0, float(y_real[OUTPUT_NAMES.index("irrigation_duration_min")]))
    fc  = max(0.0, float(y_real[OUTPUT_NAMES.index("future_water_consumption_l")]))
    ts  = datetime.now().isoformat()

    with get_db() as conn:
        cur = conn.execute("""
            INSERT INTO predictions
              (timestamp, temperature, humidity, water_level, pump_on, lat, lon,
               water_quantity_optimal_l, hours_until_irrigation,
               irrigation_duration_min, future_water_consumption_l)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (ts, temperature, humidity, water_level, pump_on, lat, lon,
              wq, hi, id_, fc))
        new_id = cur.lastrowid

    return jsonify({
        "id": new_id,
        "timestamp": ts,
        "inputs": {
            "temperature": temperature, "humidity": humidity,
            "water_level": water_level, "pump_on": pump_on,
            "lat": lat, "lon": lon,
            "soil_moisture_approx": SOIL_MOISTURE_APPROX,
            "soil_ph_approx": SOIL_PH_APPROX,
        },
        "water_quantity_optimal_l":   round(wq,  3),
        "hours_until_irrigation":     round(hi,  3),
        "irrigation_duration_min":    round(id_, 3),
        "future_water_consumption_l": round(fc,  3),
    })


@app.get("/api/history")
def api_history():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id ASC"
        ).fetchall()
    return jsonify([row_to_dict(r) for r in rows])


@app.get("/api/history/<int:pred_id>")
def api_history_item(pred_id: int):
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?", (pred_id,)
        ).fetchone()
    if row is None:
        return jsonify({"error": "Not found"}), 404
    return jsonify(row_to_dict(row))


if __name__ == "__main__":
    app.run(port=5002, debug=False)
