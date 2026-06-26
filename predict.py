"""
Inférence en temps réel — Recommandations d'irrigation.

Charge le dernier modèle sauvegardé, récupère une prévision météo fraîche
via Open-Meteo, et produit des recommandations pour la session d'irrigation.

Usage :
    python3 predict.py [options]

Options capteurs (valeurs actuelles) :
    --temperature    température de l'air en °C          (défaut : 20.7)
    --humidity       humidité de l'air en %              (défaut : 26.2)
    --water-level    niveau d'eau du réservoir en %      (défaut : 84.2)
    --pump-on        pompe active ? 1=ON, 0=OFF          (défaut : 0)

Options localisation (pour météo API) :
    --lat            latitude                            (défaut : 48.8566)
    --lon            longitude                           (défaut : 2.3522)

Options avancées :
    --models-dir     chemin vers models/                 (défaut : models/)
    --forecast-days  horizon prévision météo en jours    (défaut : 3)
"""

import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import joblib
import keras

from weather_api import OpenMeteoClient
from preprocessing import (
    SENSOR_COLS, WEATHER_COLS, LABEL_COLS,
    SOIL_MOISTURE_APPROX, SOIL_PH_APPROX,
    NOMINAL_PUMP_FLOW_LPM,
)
from model import OUTPUT_NAMES

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

LABEL_UNITS = {
    "water_quantity_optimal_l":   "L",
    "hours_until_irrigation":     "h",
    "irrigation_duration_min":    "min",
    "future_water_consumption_l": "L",
}


def parse_args():
    p = argparse.ArgumentParser(description="Inférence LSTM Irrigation")

    # ── Capteurs IoT (X1) ─────────────────────────────────────────────────────
    p.add_argument("--temperature",  type=float, default=20.7,
                   help="Température air (°C) — capteur IoT actuel")
    p.add_argument("--humidity",     type=float, default=26.2,
                   help="Humidité air (%%) — capteur IoT actuel")
    p.add_argument("--water-level",  type=float, default=84.2,
                   help="Niveau réservoir (%%) — capteur IoT actuel")
    p.add_argument("--pump-on",      type=int,   default=0, choices=[0, 1],
                   help="Pompe active ? 1=ON (débit ~8 L/min), 0=OFF")

    # ── Localisation (X2 météo via API) ───────────────────────────────────────
    p.add_argument("--lat",          type=float, default=48.8566)
    p.add_argument("--lon",          type=float, default=2.3522)

    # ── Avancé ────────────────────────────────────────────────────────────────
    p.add_argument("--models-dir",   default="models")
    p.add_argument("--forecast-days", type=int, default=3)

    return p.parse_args()


def build_sensor_window(temperature: float, humidity: float,
                         water_level: float, pump_on: int,
                         window_size: int, scaler_X1) -> np.ndarray:
    """
    Construit la fenêtre capteurs X1 à partir des valeurs actuelles.
    On répète les valeurs courantes sur toute la fenêtre (proxy d'un flux stable).
    En production : remplacer par les window_size dernières lectures IoT réelles.

    water_flow_lpm : NOMINAL_PUMP_FLOW_LPM si pompe ON, sinon 0.
    """
    flow = NOMINAL_PUMP_FLOW_LPM if pump_on == 1 else 0.0

    # Répétition des valeurs sur window_size pas
    row = np.array([temperature, humidity, water_level, flow], dtype=np.float32)
    X1_raw = np.tile(row, (window_size, 1))          # (window_size, 4)
    X1_raw = np.expand_dims(X1_raw, axis=0)           # (1, window_size, 4)

    # Normalisation avec le scaler entraîné
    n = X1_raw.shape[2]
    X1_scaled = scaler_X1.transform(X1_raw.reshape(-1, n)).reshape(X1_raw.shape)
    return X1_scaled.astype(np.float32)


def build_weather_window(forecast_df, window_size: int, scaler_X2) -> np.ndarray:
    """
    Construit la fenêtre météo X2 à partir de la prévision Open-Meteo.
    Complète avec les approximations sol statiques.
    """
    import pandas as pd

    fdf = forecast_df.copy()
    fdf["soil_moisture_approx"] = SOIL_MOISTURE_APPROX
    fdf["soil_ph_approx"]       = SOIL_PH_APPROX

    if len(fdf) >= window_size:
        fdf = fdf.iloc[:window_size]
    else:
        extra = pd.DataFrame([fdf.iloc[-1]] * (window_size - len(fdf)))
        fdf = pd.concat([fdf, extra], ignore_index=True)

    X2_raw = fdf[WEATHER_COLS].values.astype(np.float32)
    X2_raw = np.expand_dims(X2_raw, axis=0)

    n = X2_raw.shape[2]
    X2_scaled = scaler_X2.transform(X2_raw.reshape(-1, n)).reshape(X2_raw.shape)
    return X2_scaled.astype(np.float32)


def print_recommendations(pred_real: np.ndarray, args) -> None:
    values = pred_real.flatten()

    print("\n" + "═" * 62)
    print("  RECOMMANDATIONS D'IRRIGATION — LSTM hybride (PROTOTYPE)")
    print(f"  Horodatage : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("═" * 62)

    print("\n  ── Entrées capteurs fournies ──")
    print(f"  Température         : {args.temperature} °C")
    print(f"  Humidité air        : {args.humidity} %")
    print(f"  Niveau réservoir    : {args.water_level} %")
    print(f"  Pompe               : {'ON' if args.pump_on else 'OFF'}")
    print(f"  Sol (moisture)      : {SOIL_MOISTURE_APPROX} % (constante)")
    print(f"  Sol (pH)            : {SOIL_PH_APPROX} (constante)")
    print(f"  Météo (rain/light)  : API Open-Meteo ({args.lat}, {args.lon})")

    print("\n  ── Prédictions ──")
    wq  = values[OUTPUT_NAMES.index("water_quantity_optimal_l")]
    hi  = values[OUTPUT_NAMES.index("hours_until_irrigation")]
    id_ = values[OUTPUT_NAMES.index("irrigation_duration_min")]
    fc  = values[OUTPUT_NAMES.index("future_water_consumption_l")]

    print(f"  Quantité d'eau optimale      : {max(0, wq):.1f} L")
    if hi <= 0.5:
        print(f"  Irrigation recommandée       : MAINTENANT ⚠️")
    else:
        print(f"  Délai avant irrigation       : dans {hi:.1f} h")
    print(f"  Durée d'irrigation estimée   : {max(0, id_):.1f} min "
          f"(pompe {NOMINAL_PUMP_FLOW_LPM} L/min)")
    print(f"  Consommation eau prévue      : {max(0, fc):.1f} L (prochaine fenêtre)")

    print("\n  ⚠️  LIMITES : données serre, débit synthétique, sol constant.")
    print("  Ne pas utiliser en production sans validation terrain.")
    print("═" * 62)


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)

    # Chargement modèle
    model_path = models_dir / "best_model.keras"
    if not model_path.exists():
        model_path = models_dir / "final_model.keras"
    logger.info(f"Chargement modèle : {model_path}")
    model = keras.models.load_model(str(model_path))

    # Chargement scalers
    scaler_X1 = joblib.load(str(models_dir / "scaler_X1.pkl"))
    scaler_X2 = joblib.load(str(models_dir / "scaler_X2.pkl"))
    scaler_y  = joblib.load(str(models_dir / "scaler_y.pkl"))

    # Métadonnées
    with open(models_dir / "meta.json") as f:
        meta = json.load(f)
    window_size = meta["window_size"]

    # ── X1 : fenêtre capteurs depuis les arguments ────────────────────────────
    logger.info(f"Capteurs → température={args.temperature}°C  "
                f"humidité={args.humidity}%  "
                f"niveau={args.water_level}%  "
                f"pompe={'ON' if args.pump_on else 'OFF'}")
    X1_curr = build_sensor_window(
        temperature=args.temperature,
        humidity=args.humidity,
        water_level=args.water_level,
        pump_on=args.pump_on,
        window_size=window_size,
        scaler_X1=scaler_X1,
    )
    logger.info(f"Fenêtre capteurs X1 : shape={X1_curr.shape}")

    # ── X2 : fenêtre météo via API ────────────────────────────────────────────
    logger.info(f"Fetch météo Open-Meteo ({args.lat}, {args.lon}) +{args.forecast_days}j…")
    client  = OpenMeteoClient()
    fcast_h = client.get_forecast(lat=args.lat, lon=args.lon, days=args.forecast_days)
    fcast_5 = client.resample_to_5min(fcast_h)
    X2_curr = build_weather_window(fcast_5, window_size, scaler_X2)
    logger.info(f"Fenêtre météo    X2 : shape={X2_curr.shape}")

    # ── Inférence ─────────────────────────────────────────────────────────────
    preds_raw   = model.predict([X1_curr, X2_curr], verbose=0)
    y_pred_norm = np.column_stack([p.flatten() for p in preds_raw])
    y_pred_real = scaler_y.inverse_transform(y_pred_norm)

    # Affichage
    print_recommendations(y_pred_real, args)

    # Sauvegarde JSON
    out = {name: round(float(max(0, y_pred_real[0, i])), 3)
           for i, name in enumerate(OUTPUT_NAMES)}
    out["timestamp"] = datetime.now().isoformat()
    out["inputs"] = {
        "temperature_c":       args.temperature,
        "air_humidity_pct":    args.humidity,
        "water_level_pct":     args.water_level,
        "pump_on":             args.pump_on,
        "soil_moisture_approx": SOIL_MOISTURE_APPROX,
        "soil_ph_approx":      SOIL_PH_APPROX,
        "lat":                 args.lat,
        "lon":                 args.lon,
    }

    out_path = Path("outputs") / "last_prediction.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"Prédiction sauvegardée : {out_path}")


if __name__ == "__main__":
    main()
