"""
Pipeline de preprocessing pour le dataset agricole fusionné.

Étapes :
  1. Chargement et séparation réel (SRC2 IoT) / statique (SRC1 Smart Farming)
  2. Nettoyage de la série temporelle : déduplication, rééchantillonnage 5 min
  3. Détection des trous temporels et segmentation :
       - trous ≤ MAX_INTERP_GAP_DAYS → interpolation linéaire
       - trous > MAX_INTERP_GAP_DAYS → coupure de segment (pas de fausse transition)
  4. Enrichissement météo via API Open-Meteo (historique)
  5. Génération des labels par règles métier (documentées ci-dessous)
  6. Fenêtrage glissant par segment (fenêtres non-contaminées)
  7. Split chronologique 70/15/15 par segment entier
  8. Normalisation MinMax + sauvegarde des scalers

HYPOTHÈSES ET LIMITATIONS (documentées explicitement) :
  - TANK_VOLUME_L = 200 L       : volume réservoir nominal (pas mesuré)
  - AREA_M2 = 10 m²             : surface de référence (prototype micro-parcelle)
  - NOMINAL_PUMP_FLOW_LPM = 8.0 : débit nominal pompe (constante, PAS water_flow_lpm synthétique)
  - TARGET_WATER_LEVEL_PCT = 80 : objectif de remplissage (seuil agronomique courant)
  - IRRIGATION_THRESHOLD_PCT=40 : seuil de déclenchement (sol mi-chargé)
  - RAIN_CANCEL_MM = 5.0        : pluie prévue suffisante pour reporter l'irrigation
  - ΔT_HARGREAVES_C = 10.0      : amplitude thermique journalière supposée (pas de
                                   T_max/T_min disponible dans les capteurs 5 min)
  - RA_FACTOR = 4.896           : rayonnement extra-terrestre approx (0.408×12 MJ/m²/j,
                                   latitude mid-range — surestimé en hiver pour >45°N)
  - soil_moisture_approx = 26.75 % : moyenne SRC1 (Smart Farming), PAS une mesure réelle
  - soil_ph_approx = 6.52          : moyenne SRC1, PAS une mesure réelle
  Ces deux valeurs sont constantes dans toutes les fenêtres : elles calibrent l'ordre de
  grandeur mais ne fournissent aucune variation temporelle.
"""

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

from weather_api import OpenMeteoClient

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# ── Constantes physiques et opérationnelles ───────────────────────────────────

TANK_VOLUME_L              = 200.0
AREA_M2                    = 10.0
NOMINAL_PUMP_FLOW_LPM      = 8.0   # PAS water_flow_lpm synthétique
TARGET_WATER_LEVEL_PCT     = 80.0
IRRIGATION_THRESHOLD_PCT   = 40.0
RAIN_CANCEL_MM             = 5.0   # pluie cumulée 24h qui reporte l'irrigation
MAX_INTERP_GAP_DAYS        = 3
MAX_HOURS_UNTIL_IRRIG      = 48.0  # cap : au-delà, on ne prédit pas plus loin

# Hargreaves simplifié (sans mesure T_max/T_min ni rayonnement solaire direct)
RA_FACTOR           = 0.408 * 12.0  # rayonnement extra-terrestre approx. (MJ/m²/j)
DELTA_T_ASSUMED_C   = 10.0          # amplitude journalière supposée

# Approximations sol issues de SRC1 (Smart Farming — statiques)
SOIL_MOISTURE_APPROX = 26.75   # % — moyenne SRC1
SOIL_PH_APPROX       = 6.52    # pH — moyenne SRC1

# Colonnes des deux branches
SENSOR_COLS  = ["temperature_c", "air_humidity_pct", "water_level_pct", "water_flow_lpm"]
WEATHER_COLS = ["rainfall_mm", "light_proxy", "soil_moisture_approx", "soil_ph_approx"]
LABEL_COLS   = [
    "water_quantity_optimal_l",
    "hours_until_irrigation",
    "irrigation_duration_min",
    "future_water_consumption_l",
]


# ═════════════════════════════════════════════════════════════════════════════
# 1. CHARGEMENT ET SÉPARATION
# ═════════════════════════════════════════════════════════════════════════════

def load_and_split(csv_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(csv_path, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    df_real = df[df["source_dataset"] == "iot_agriculture_2024"].copy()
    df_stat = df[df["source_dataset"] == "smart_farming"].copy()

    logger.info(f"SRC2 (série temporelle réelle) : {len(df_real):,} lignes")
    logger.info(f"SRC1 (statique)               : {len(df_stat):,} lignes")
    return df_real, df_stat


# ═════════════════════════════════════════════════════════════════════════════
# 2. NETTOYAGE SÉRIE TEMPORELLE SRC2
# ═════════════════════════════════════════════════════════════════════════════

def clean_real_ts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Déduplication par agrégation à la minute (mean), puis rééchantillonnage
    sur grille 5 min régulière. Les trous sont laissés NaN pour détection ensuite.
    """
    df = df.sort_values("timestamp").copy()

    # Colonnes numériques à conserver
    num_cols = [c for c in SENSOR_COLS + ["meta_watering_pump_on"] if c in df.columns]

    # Agrégation minute (gestion des doublons et des relevés < 5 min)
    df_min = (df.set_index("timestamp")[num_cols]
               .resample("1min")
               .mean())
    n_before = len(df_min.dropna(how="all"))

    # Rééchantillonnage 5 min (mean sur chaque créneau)
    df_5 = df_min.resample("5min").mean()
    n_after = df_5.notna().any(axis=1).sum()

    logger.info(f"Après dédup+resample 5min : {len(df_5):,} créneaux "
                f"({n_after:,} non-vides)")
    return df_5


# ═════════════════════════════════════════════════════════════════════════════
# 3. DÉTECTION DES TROUS ET SEGMENTATION
# ═════════════════════════════════════════════════════════════════════════════

def detect_gaps_and_segment(df: pd.DataFrame,
                             max_interp_gap_days: float = MAX_INTERP_GAP_DAYS
                             ) -> list[pd.DataFrame]:
    """
    - Trous ≤ max_interp_gap_days : interpolation linéaire temporelle.
    - Trous > max_interp_gap_days : coupure → sous-séquences distinctes.
    Retourne une liste de DataFrames continus, triés chronologiquement.
    """
    # Identifier les blocs de NaN consécutifs
    has_data = df.notna().any(axis=1)
    gap_minutes = (~has_data).groupby((has_data != has_data.shift()).cumsum()).sum()

    # Calcul des déltas entre créneaux valides successifs
    valid_idx = df.index[has_data]
    if len(valid_idx) < 2:
        return [df.dropna(how="all")]

    time_diffs = pd.Series(valid_idx).diff().dt.total_seconds() / 86400  # en jours

    # Trous courts → interpoler (remplir linéairement)
    short_gap_mask = (time_diffs > 0.0035) & (time_diffs <= max_interp_gap_days)
    n_short = short_gap_mask.sum()
    df_interp = df.copy().interpolate(method="time", limit_area="inside")

    # Trous longs → points de coupure
    long_gaps = time_diffs[time_diffs > max_interp_gap_days]
    cut_times = [valid_idx[i] for i in long_gaps.index if i < len(valid_idx)]

    gaps_info = []
    for i, gap_d in enumerate(long_gaps.values):
        t0 = valid_idx[long_gaps.index[i] - 1] if long_gaps.index[i] > 0 else valid_idx[0]
        t1 = valid_idx[long_gaps.index[i]] if long_gaps.index[i] < len(valid_idx) else valid_idx[-1]
        gaps_info.append((t0, t1, gap_d))
        logger.warning(f"  Trou long ({gap_d:.1f}j) : {t0.date()} → {t1.date()} — coupure de segment")

    logger.info(f"Trous courts interpolés ≤{max_interp_gap_days}j : ~{n_short}")
    logger.info(f"Trous longs (coupures) > {max_interp_gap_days}j : {len(long_gaps)}")

    # Découpage en segments continus
    segments = []
    prev_cut = df_interp.index[0]
    for t0, t1, _ in gaps_info:
        seg = df_interp[prev_cut:t0].dropna(how="all")
        if len(seg) >= 50:
            segments.append(seg)
        prev_cut = t1

    # Dernier segment
    last_seg = df_interp[prev_cut:].dropna(how="all")
    if len(last_seg) >= 50:
        segments.append(last_seg)

    total_rows = sum(len(s) for s in segments)
    logger.info(f"Segments continus : {len(segments)} | Total lignes valides : {total_rows:,}")
    return segments


# ═════════════════════════════════════════════════════════════════════════════
# 4. ENRICHISSEMENT MÉTÉO
# ═════════════════════════════════════════════════════════════════════════════

def enrich_with_weather(segments: list[pd.DataFrame],
                         weather_5m: pd.DataFrame) -> list[pd.DataFrame]:
    """
    Joint les données météo (API, pas 5 min) à chaque segment sur l'index timestamp.
    Si un créneau 5 min n'a pas de météo correspondante, on propage la valeur précédente.

    Ajoute aussi les approximations sol statiques (constantes, voir hypothèses).
    """
    enriched = []
    for i, seg in enumerate(segments):
        # Jointure gauche sur l'index timestamp (5 min)
        merged = seg.join(weather_5m[["rainfall_mm", "light_proxy"]], how="left")
        merged["rainfall_mm"] = merged["rainfall_mm"].ffill().fillna(0.0)
        merged["light_proxy"] = merged["light_proxy"].ffill().fillna(0.0)

        # Approximations sol statiques — valeur constante sur toute la séquence
        # LIMITE : aucune variation temporelle, calibration d'ordre de grandeur uniquement.
        merged["soil_moisture_approx"] = SOIL_MOISTURE_APPROX
        merged["soil_ph_approx"]       = SOIL_PH_APPROX

        enriched.append(merged)
        logger.debug(f"Segment {i} enrichi : {len(merged)} lignes")

    return enriched


# ═════════════════════════════════════════════════════════════════════════════
# 5. GÉNÉRATION DES LABELS (RÈGLES MÉTIER)
# ═════════════════════════════════════════════════════════════════════════════

def _et_per_step_mm(temperature_c: np.ndarray) -> np.ndarray:
    """
    Évapotranspiration Hargreaves simplifiée, par pas de 5 minutes.

    Formule : ET₀ (mm/j) = 0.0023 × (T_mean + 17.8) × √ΔT × Ra
    Hypothèses :
      - ΔT = DELTA_T_ASSUMED_C = 10°C (amplitude journalière non mesurée)
      - Ra = RA_FACTOR = 0.408 × 12 MJ/m²/j (mid-latitude, saison non ajustée)
    Division par (24×12) pour passer de mm/j à mm/5min.
    """
    et_daily = 0.0023 * (temperature_c + 17.8) * np.sqrt(DELTA_T_ASSUMED_C) * RA_FACTOR
    return np.maximum(0.0, et_daily) / (24 * 12)


def _future_consumption(water_level: np.ndarray, H: int) -> np.ndarray:
    """
    Consommation d'eau future sur H pas de temps.
    Basé sur les diminutions réelles du niveau d'eau (capteur réel, fiabilité 98.7%).
    Formule : sum(max(0, -Δwater_level[t+1:t+H])) / 100 × TANK_VOLUME_L
    """
    wl = pd.Series(water_level)
    delta = wl.diff().fillna(0.0)
    consumed_per_step = np.maximum(0.0, -delta.values) / 100.0 * TANK_VOLUME_L

    cs = np.concatenate([[0.0], np.cumsum(consumed_per_step)])
    future_wc = np.zeros(len(consumed_per_step))
    for i in range(len(consumed_per_step)):
        j = min(i + H, len(cs) - 1)
        future_wc[i] = cs[j] - cs[i]
    return future_wc


def _hours_until_irrigation(pump_on: np.ndarray) -> np.ndarray:
    """
    Temps (en heures) jusqu'à la prochaine activation de la pompe d'arrosage.
    Dérivé de meta_watering_pump_on (données actuateur réelles dans SRC2).
    Plafonné à MAX_HOURS_UNTIL_IRRIG pour éviter les valeurs aberrantes en fin de série.
    """
    n = len(pump_on)
    next_pump = np.full(n, n)  # index de la prochaine pompe
    last = n
    for i in range(n - 1, -1, -1):
        if pump_on[i] > 0.5:
            last = i
        next_pump[i] = last

    steps_ahead  = next_pump - np.arange(n)
    hours_ahead  = np.minimum(steps_ahead * 5.0 / 60.0, MAX_HOURS_UNTIL_IRRIG)
    hours_ahead[pump_on > 0.5] = 0.0   # pompe déjà active = irriguer maintenant
    return hours_ahead


def compute_labels(df: pd.DataFrame, future_horizon_steps: int = 24) -> pd.DataFrame:
    """
    Ajoute les 4 colonnes de labels à df.

    Labels :
      water_quantity_optimal_l
        = max(0, (TARGET - water_level_pct) / 100 × TANK) + ET_next24h_L - rain_next24h_L
        HYPOTHÈSE : ET intégrée sur 24h (288 pas), pluie cumulée sur 24h API.

      hours_until_irrigation
        = temps en h jusqu'à la prochaine activation réelle de la pompe (actuateur SRC2).
        Variable cible réelle — dérivée du signal d'actuateur, pas d'une règle pure.

      irrigation_duration_min
        = water_quantity_optimal_l / NOMINAL_PUMP_FLOW_LPM
        HYPOTHÈSE : débit = 8 L/min constant — PAS water_flow_lpm synthétique.

      future_water_consumption_l
        = consommation eau sur les H prochains pas (delta niveau d'eau × volume réservoir).
        Basé sur water_level_pct réel (98.7% couverture, capteur fiable).
    """
    wl   = df["water_level_pct"].values
    temp = df["temperature_c"].values
    rain = df["rainfall_mm"].values   # mm/5min depuis API

    # ET par pas (mm/5min → L/5min pour AREA_M2)
    et_step_l = _et_per_step_mm(temp) * AREA_M2

    # Intégration ET 24h (288 pas forward) et pluie 24h
    STEPS_24H = 24 * 12
    cs_et   = np.concatenate([[0.0], np.cumsum(et_step_l)])
    cs_rain = np.concatenate([[0.0], np.cumsum(rain * AREA_M2)])  # mm × m² = L
    n = len(wl)

    et_24h   = np.array([cs_et[min(i+STEPS_24H, n)] - cs_et[i] for i in range(n)])
    rain_24h = np.array([cs_rain[min(i+STEPS_24H, n)] - cs_rain[i] for i in range(n)])

    # water_quantity_optimal_l
    deficit_l = np.maximum(0.0, TARGET_WATER_LEVEL_PCT - wl) / 100.0 * TANK_VOLUME_L
    wq = np.maximum(0.0, deficit_l + et_24h - rain_24h)

    # hours_until_irrigation (via actuateur réel)
    pump_on = df["meta_watering_pump_on"].fillna(0.0).values if "meta_watering_pump_on" in df.columns else np.zeros(n)
    hi = _hours_until_irrigation(pump_on)

    # irrigation_duration_min
    id_col = wq / NOMINAL_PUMP_FLOW_LPM

    # future_water_consumption_l
    fc = _future_consumption(wl, future_horizon_steps)

    df = df.copy()
    df["water_quantity_optimal_l"]   = wq
    df["hours_until_irrigation"]     = hi
    df["irrigation_duration_min"]    = id_col
    df["future_water_consumption_l"] = fc
    return df


# ═════════════════════════════════════════════════════════════════════════════
# 6. FENÊTRAGE GLISSANT
# ═════════════════════════════════════════════════════════════════════════════

def create_windows(df: pd.DataFrame,
                   window_size: int = 24,
                   horizon: int = 1
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fenêtrage glissant sur un segment continu.

    Pour chaque fenêtre t : [t-window_size+1 … t] → cible à t+horizon-1
    Retourne :
      X1   (N, window_size, len(SENSOR_COLS))
      X2   (N, window_size, len(WEATHER_COLS))
      y    (N, len(LABEL_COLS))
      pump (N,) fraction de pas avec pompe ON dans la fenêtre (pour sample_weight)
    """
    # Remplissage NaN résiduels avant fenêtrage
    for col in SENSOR_COLS + WEATHER_COLS + LABEL_COLS:
        if col in df.columns:
            df[col] = df[col].ffill().bfill().fillna(0.0)
        else:
            df[col] = 0.0

    pump_arr = df["meta_watering_pump_on"].fillna(0.0).values if "meta_watering_pump_on" in df.columns else np.zeros(len(df))

    X1_list, X2_list, y_list, pw_list = [], [], [], []
    n = len(df)
    end = n - horizon

    sensor_arr  = df[SENSOR_COLS].values.astype(np.float32)
    weather_arr = df[WEATHER_COLS].values.astype(np.float32)
    label_arr   = df[LABEL_COLS].values.astype(np.float32)

    for t in range(window_size, end + 1):
        X1_list.append(sensor_arr[t - window_size:t])
        X2_list.append(weather_arr[t - window_size:t])
        y_list.append(label_arr[t + horizon - 1])
        pw_list.append(pump_arr[t - window_size:t].mean())

    if not X1_list:
        return (np.empty((0, window_size, len(SENSOR_COLS)), dtype=np.float32),
                np.empty((0, window_size, len(WEATHER_COLS)), dtype=np.float32),
                np.empty((0, len(LABEL_COLS)), dtype=np.float32),
                np.empty(0, dtype=np.float32))

    return (np.stack(X1_list), np.stack(X2_list),
            np.array(y_list), np.array(pw_list, dtype=np.float32))


# ═════════════════════════════════════════════════════════════════════════════
# 7. SPLIT CHRONOLOGIQUE PAR SEGMENT
# ═════════════════════════════════════════════════════════════════════════════

def chronological_split(
    windows_per_seg: list[tuple],
    train_ratio: float = 0.70,
    val_ratio:   float = 0.15,
) -> tuple:
    """
    Split chronologique 70/15/15 par INDEX DE FENÊTRE (pas par segment entier).

    Les fenêtres sont déjà garanties non-contaminées (créées par segment) :
    aucune fenêtre ne franchit une coupure de trou. Un split plat par index est
    donc valide — il peut couper à l'intérieur d'un grand segment continu, ce qui
    est acceptable (les fenêtres adjacentes sont simplement décalées d'un pas).
    """
    X1_all = np.concatenate([w[0] for w in windows_per_seg])
    X2_all = np.concatenate([w[1] for w in windows_per_seg])
    y_all  = np.concatenate([w[2] for w in windows_per_seg])
    pw_all = np.concatenate([w[3] for w in windows_per_seg])

    total     = len(X1_all)
    i_train   = int(total * train_ratio)
    i_val     = int(total * (train_ratio + val_ratio))

    train_data = (X1_all[:i_train],  X2_all[:i_train],  y_all[:i_train],  pw_all[:i_train])
    val_data   = (X1_all[i_train:i_val], X2_all[i_train:i_val],
                  y_all[i_train:i_val],  pw_all[i_train:i_val])
    test_data  = (X1_all[i_val:],    X2_all[i_val:],    y_all[i_val:],    pw_all[i_val:])

    logger.info(f"Split chronologique (plat, par fenêtre) : "
                f"train={len(train_data[0]):,} | val={len(val_data[0]):,} | test={len(test_data[0]):,}")
    return train_data, val_data, test_data


# ═════════════════════════════════════════════════════════════════════════════
# 8. SCALING ET SAUVEGARDE
# ═════════════════════════════════════════════════════════════════════════════

def scale_and_save(
    train: tuple, val: tuple, test: tuple, models_dir: str = "models"
) -> tuple:
    """
    MinMaxScaler séparé pour X1, X2 et y. Ajusté uniquement sur train.
    Sauvegarde les scalers avec joblib pour l'inférence.
    """
    models_path = Path(models_dir)
    models_path.mkdir(exist_ok=True)

    X1_tr, X2_tr, y_tr, pw_tr = train
    X1_va, X2_va, y_va, pw_va = val
    X1_te, X2_te, y_te, pw_te = test

    n_tr, ws, nf1 = X1_tr.shape
    _, _, nf2 = X2_tr.shape
    nl = y_tr.shape[1]

    def fit_scale(scaler, X_tr, X_va, X_te, nf, path):
        X_tr_2d = X_tr.reshape(-1, nf)
        scaler.fit(X_tr_2d)
        joblib.dump(scaler, path)
        def sc(X):
            sh = X.shape
            return scaler.transform(X.reshape(-1, nf)).reshape(sh)
        return sc(X_tr), sc(X_va), sc(X_te)

    sc1 = MinMaxScaler()
    X1_tr_s, X1_va_s, X1_te_s = fit_scale(sc1, X1_tr, X1_va, X1_te, nf1,
                                            models_path / "scaler_X1.pkl")

    sc2 = MinMaxScaler()
    X2_tr_s, X2_va_s, X2_te_s = fit_scale(sc2, X2_tr, X2_va, X2_te, nf2,
                                            models_path / "scaler_X2.pkl")

    sc_y = MinMaxScaler()
    sc_y.fit(y_tr)
    y_tr_s = sc_y.transform(y_tr)
    y_va_s = sc_y.transform(y_va)
    y_te_s = sc_y.transform(y_te)
    joblib.dump(sc_y, models_path / "scaler_y.pkl")

    logger.info(f"Scalers sauvegardés dans {models_path}/")
    return (X1_tr_s, X2_tr_s, y_tr_s, pw_tr,
            X1_va_s, X2_va_s, y_va_s, pw_va,
            X1_te_s, X2_te_s, y_te_s, pw_te,
            sc_y)


# ═════════════════════════════════════════════════════════════════════════════
# FONCTION PRINCIPALE : prepare_data()
# ═════════════════════════════════════════════════════════════════════════════

def prepare_data(
    csv_path:    str,
    lat:         float,
    lon:         float,
    window_size: int   = 24,
    horizon:     int   = 1,
    cache_dir:   str   = "cache",
    models_dir:  str   = "models",
) -> dict:
    """
    Pipeline complet de preprocessing. Retourne un dict avec :
      X1_train/val/test, X2_train/val/test, y_train/val/test  (np.ndarray)
      weights_train/val/test                                   (np.ndarray)
      scaler_y                                                 (MinMaxScaler)
      meta                                                     (dict infos)
    """
    logger.info("═" * 60)
    logger.info("DÉBUT DU PREPROCESSING")
    logger.info("═" * 60)

    # 1. Chargement
    df_real, df_static = load_and_split(csv_path)

    # Statistiques df_static pour référence (vérification)
    logger.info(f"SRC1 soil_moisture mean±std : "
                f"{df_static['soil_moisture_pct'].mean():.2f} ± "
                f"{df_static['soil_moisture_pct'].std():.2f} %")
    logger.info(f"SRC1 soil_ph mean±std       : "
                f"{df_static['soil_ph'].mean():.2f} ± "
                f"{df_static['soil_ph'].std():.2f}")

    # 2. Nettoyage série temporelle
    df_clean = clean_real_ts(df_real)

    # 3. Segmentation (gestion trous)
    segments = detect_gaps_and_segment(df_clean)

    # 4. Météo API (historique)
    ts_start = df_clean.index.min().strftime("%Y-%m-%d")
    ts_end   = df_clean.index.max().strftime("%Y-%m-%d")
    logger.info(f"Période SRC2 : {ts_start} → {ts_end}")
    logger.info(f"Fetch météo Open-Meteo pour lat={lat}, lon={lon}…")

    client    = OpenMeteoClient(cache_dir=cache_dir)
    weather_h = client.get_historical(lat, lon, ts_start, ts_end)
    weather_5 = client.resample_to_5min(weather_h)

    # 5. Enrichissement
    segments = enrich_with_weather(segments, weather_5)

    # 6. Labels + fenêtrage par segment
    all_windows = []
    for i, seg in enumerate(segments):
        seg_labeled = compute_labels(seg, future_horizon_steps=window_size)
        w = create_windows(seg_labeled, window_size=window_size, horizon=horizon)
        if len(w[0]) > 0:
            all_windows.append(w)
            logger.info(f"Segment {i:2d} : {len(seg_labeled):5d} lignes → "
                        f"{len(w[0]):5d} fenêtres")

    if not all_windows:
        raise RuntimeError("Aucune fenêtre créée. Vérifiez la longueur minimale des segments.")

    # 7. Split chronologique
    train_data, val_data, test_data = chronological_split(all_windows)

    # 8. Scaling
    scaled = scale_and_save(train_data, val_data, test_data, models_dir)
    (X1_tr, X2_tr, y_tr, pw_tr,
     X1_va, X2_va, y_va, pw_va,
     X1_te, X2_te, y_te, pw_te, sc_y) = scaled

    # sample_weight : 0.5 pour les fenêtres à forte proportion pompe ON (synthétique)
    def make_weights(pump_flags):
        return np.where(pump_flags > 0.5, 0.5, 1.0).astype(np.float32)

    meta = {
        "n_segments":   len(all_windows),
        "ts_start":     ts_start,
        "ts_end":       ts_end,
        "window_size":  window_size,
        "horizon":      horizon,
        "sensor_cols":  SENSOR_COLS,
        "weather_cols": WEATHER_COLS,
        "label_cols":   LABEL_COLS,
        "train_n":      len(X1_tr),
        "val_n":        len(X1_va),
        "test_n":       len(X1_te),
    }

    logger.info("PREPROCESSING TERMINÉ")
    logger.info(f"Train : {len(X1_tr):,} | Val : {len(X1_va):,} | Test : {len(X1_te):,}")

    return dict(
        X1_train=X1_tr, X2_train=X2_tr, y_train=y_tr, weights_train=make_weights(pw_tr),
        X1_val=X1_va,   X2_val=X2_va,   y_val=y_va,   weights_val=make_weights(pw_va),
        X1_test=X1_te,  X2_test=X2_te,  y_test=y_te,  weights_test=make_weights(pw_te),
        pump_flags_test=pw_te,
        scaler_y=sc_y,
        meta=meta,
    )
