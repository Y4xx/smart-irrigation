"""
Architecture LSTM hybride à deux branches pour le pilotage de l'irrigation.

  Branche capteurs (réelle)  : temperature_c, air_humidity_pct,
                                water_level_pct, water_flow_lpm
    → LSTM(64, return_sequences=True) → LSTM(32) → Dense(16)

  Branche météo/sol (API)    : rainfall_mm, light_proxy,
                                soil_moisture_approx, soil_ph_approx
    → LSTM(32) → Dense(16)

  Fusion : Concatenate → Dense(64,relu) → Dropout(0.2) → Dense(32,relu)

  4 têtes de sortie (une par variable cible) :
    water_quantity_optimal_l, hours_until_irrigation,
    irrigation_duration_min,  future_water_consumption_l

  Pondération de la loss (loss_weights dans compile) :
    - irrigation_duration_min : 0.8 (dérivée de water_quantity via une constante,
      pas directement du débit synthétique)
    - autres sorties : 1.0
    (la pondération par échantillon — fenêtres avec pompe ON → poids 0.5 —
     est gérée via sample_weight dans model.fit dans train.py)
"""

import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
from keras import layers


# ── Noms des sorties (ordre canonique) ───────────────────────────────────────
OUTPUT_NAMES = [
    "water_quantity_optimal_l",
    "hours_until_irrigation",
    "irrigation_duration_min",
    "future_water_consumption_l",
]

LOSS_WEIGHTS = {
    "water_quantity_optimal_l":    1.0,
    "hours_until_irrigation":      1.0,
    "irrigation_duration_min":     0.8,
    "future_water_consumption_l":  1.0,
}


def build_model(
    window_size: int,
    n_sensor:  int = 4,
    n_weather: int = 4,
    lr:        float = 1e-3,
) -> keras.Model:
    """
    Construit et compile le modèle hybride LSTM.

    Args:
        window_size : taille de la fenêtre temporelle (pas de 5 min)
        n_sensor    : nombre de features branche capteurs (4)
        n_weather   : nombre de features branche météo/sol (4)
        lr          : learning rate Adam

    Returns:
        Modèle Keras compilé, prêt pour model.fit().
    """

    # ── Branche 1 : Capteurs réels ────────────────────────────────────────────
    sensor_in = keras.Input(shape=(window_size, n_sensor), name="sensor_input")
    x1 = layers.LSTM(64, return_sequences=True, name="lstm_sensor_1")(sensor_in)
    x1 = layers.LSTM(32, name="lstm_sensor_2")(x1)
    x1 = layers.Dense(16, activation="relu", name="dense_sensor")(x1)

    # ── Branche 2 : Météo + Sol (API + approximations statiques) ─────────────
    weather_in = keras.Input(shape=(window_size, n_weather), name="weather_input")
    x2 = layers.LSTM(32, name="lstm_weather")(weather_in)
    x2 = layers.Dense(16, activation="relu", name="dense_weather")(x2)

    # ── Fusion ────────────────────────────────────────────────────────────────
    x = layers.Concatenate(name="fusion")([x1, x2])
    x = layers.Dense(64, activation="relu", name="dense_64")(x)
    x = layers.Dropout(0.2, name="dropout")(x)
    x = layers.Dense(32, activation="relu", name="dense_32")(x)

    # ── Têtes de sortie (toutes relu : prédictions ≥ 0) ──────────────────────
    out_wq = layers.Dense(1, activation="relu", name="water_quantity_optimal_l")(x)
    out_hi = layers.Dense(1, activation="relu", name="hours_until_irrigation")(x)
    out_id = layers.Dense(1, activation="relu", name="irrigation_duration_min")(x)
    out_fc = layers.Dense(1, activation="relu", name="future_water_consumption_l")(x)

    model = keras.Model(
        inputs=[sensor_in, weather_in],
        outputs=[out_wq, out_hi, out_id, out_fc],
        name="hybrid_irrigation_lstm",
    )

    # Keras 3.x : listes ordonnées identiques à l'ordre des OUTPUT_NAMES
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=[keras.losses.Huber()] * len(OUTPUT_NAMES),
        loss_weights=[LOSS_WEIGHTS[n] for n in OUTPUT_NAMES],
        metrics=[["mae"]] * len(OUTPUT_NAMES),
    )

    return model


if __name__ == "__main__":
    m = build_model(window_size=24)
    m.summary()
    print("\nOutput names :", [o.name for o in m.outputs])
