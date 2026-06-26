"""
Agricultural IoT Data Fusion Pipeline
--------------------------------------
Fusionne deux datasets agricoles en un schéma IoT commun à 8 capteurs.

Sources :
  - Smart_Farming_Crop_Yield_2024.csv  ("smart_farming")
  - IoTProcessed_Data.csv              ("iot_agriculture_2024")

Sortie :
  - outputs/merged_agriculture_dataset.csv
  - outputs/quality_report.txt
  - outputs/README.md
"""

import os
import warnings
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import truncnorm

warnings.filterwarnings("ignore", category=FutureWarning)

# ──────────────────────────────────────────────────────────────────────────────
# Chemins
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
OUT_DIR   = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

SRC1_PATH = BASE_DIR / "Smart_Farming_Crop_Yield_2024.csv"
SRC2_PATH = BASE_DIR / "IoTProcessed_Data.csv"
OUT_CSV   = OUT_DIR  / "merged_agriculture_dataset.csv"
OUT_REPORT= OUT_DIR  / "quality_report.txt"
OUT_README= OUT_DIR  / "README.md"

RNG_SEED  = 42


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def sample_truncnorm(n: int, mean: float = 8.0, std: float = 1.5,
                     low: float = 3.0, high: float = 15.0,
                     rng: np.random.Generator = None) -> np.ndarray:
    """Tirage d'une loi normale tronquée — débit d'eau réaliste (L/min)."""
    a = (low  - mean) / std
    b = (high - mean) / std
    dist = truncnorm(a, b, loc=mean, scale=std)
    seed = rng.integers(0, 2**31) if rng is not None else RNG_SEED
    return dist.rvs(size=n, random_state=int(seed))


# ──────────────────────────────────────────────────────────────────────────────
# SOURCE 1 — Smart Farming Crop Yield 2024
# ──────────────────────────────────────────────────────────────────────────────

def load_source1(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[SRC1] Chargé : {df.shape[0]} lignes × {df.shape[1]} colonnes")

    # ── Renommage vers schéma cible ──
    rename_map = {
        "soil_moisture_%": "soil_moisture_pct",
        "soil_pH":         "soil_ph",
        "temperature_C":   "temperature_c",
        "rainfall_mm":     "rainfall_mm",       # inchangé
        "sunlight_hours":  "light_proxy",        # proxy luminosité (heures)
        "humidity_%":      "air_humidity_pct",
        # water_level_pct  → absent (NaN)
        # water_flow_lpm   → synthétique
        "timestamp":       "timestamp",
    }
    df = df.rename(columns=rename_map)

    # ── Colonnes métier conservées (contextuel, pas dans schéma cible) ──
    meta_rename = {
        "farm_id":              "meta_farm_id",
        "region":               "meta_region",
        "crop_type":            "meta_crop_type",
        "sensor_id":            "meta_sensor_id",
        "latitude":             "meta_latitude",
        "longitude":            "meta_longitude",
        "irrigation_type":      "meta_irrigation_type",
        "fertilizer_type":      "meta_fertilizer_type",
        "pesticide_usage_ml":   "meta_pesticide_usage_ml",
        "sowing_date":          "meta_sowing_date",
        "harvest_date":         "meta_harvest_date",
        "total_days":           "meta_total_days",
        "yield_kg_per_hectare": "meta_yield_kg_per_ha",
        "NDVI_index":           "meta_ndvi_index",
        "crop_disease_status":  "meta_crop_disease_status",
    }
    df = df.rename(columns=meta_rename)

    # ── Colonnes absentes → NaN ──
    df["water_level_pct"]    = np.nan
    df["water_flow_lpm"]     = np.nan
    df["water_flow_is_synthetic"] = True   # inconnu, sera forcé à 0 ensuite

    # Pas de statut pompe connu → débit inconnu → 0 (par convention spec)
    df["water_flow_lpm"] = 0.0

    df["source_dataset"] = "smart_farming"

    # ── Timestamp ──
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # ── Colonnes IoT-only absentes ──
    for col in ["meta_npk_n", "meta_npk_p", "meta_npk_k",
                "meta_fan_actuator_on", "meta_watering_pump_on",
                "meta_water_pump_actuator_on"]:
        df[col] = np.nan

    print(f"[SRC1] Après nettoyage : {df.shape[0]} lignes")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# SOURCE 2 — IoT Agriculture 2024
# ──────────────────────────────────────────────────────────────────────────────

def load_source2(path: Path, rng: np.random.Generator) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[SRC2] Chargé : {df.shape[0]} lignes × {df.shape[1]} colonnes")

    # ── Timestamp ──
    df["timestamp"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.drop(columns=["date"])

    # ── Renommage vers schéma cible ──
    # "tempreature" est un typo dans le dataset source
    rename_map = {
        "tempreature": "temperature_c",   # typo corrigé
        "humidity":    "air_humidity_pct",
        "water_level": "water_level_pct",
    }
    df = df.rename(columns=rename_map)

    # ── Colonnes absentes dans IoT source ──
    df["soil_moisture_pct"] = np.nan
    df["soil_ph"]           = np.nan
    df["rainfall_mm"]       = np.nan
    df["light_proxy"]       = np.nan  # pas de capteur lumière dans ce dataset

    # ── Décodage des actuateurs (paires ON/OFF one-hot) ──
    # On extrait la valeur booléenne "ON" (1 = actif)
    df["meta_fan_actuator_on"]         = df["Fan_actuator_ON"].fillna(0).astype(int)
    df["meta_watering_pump_on"]        = df["Watering_plant_pump_ON"].fillna(0).astype(int)
    df["meta_water_pump_actuator_on"]  = df["Water_pump_actuator_ON"].fillna(0).astype(int)
    df["meta_npk_n"] = df["N"]
    df["meta_npk_p"] = df["P"]
    df["meta_npk_k"] = df["K"]

    df = df.drop(columns=[
        "Fan_actuator_OFF", "Fan_actuator_ON",
        "Watering_plant_pump_OFF", "Watering_plant_pump_ON",
        "Water_pump_actuator_OFF", "Water_pump_actuator_ON",
        "N", "P", "K",
    ])

    # ── Génération synthétique du débit d'eau ──
    # Si watering_pump_on == 1 → tirage loi normale tronquée
    # Si watering_pump_on == 0 → 0 L/min
    pump_on_mask = df["meta_watering_pump_on"] == 1
    n_on = pump_on_mask.sum()

    flow_values = np.zeros(len(df), dtype=float)
    if n_on > 0:
        flow_values[pump_on_mask.values] = sample_truncnorm(
            n=n_on, mean=8.0, std=1.5, low=3.0, high=15.0, rng=rng
        )

    df["water_flow_lpm"]          = flow_values
    df["water_flow_is_synthetic"] = True

    print(f"[SRC2] Débit synthétique : {n_on:,} valeurs simulées (pompe ON), "
          f"{(~pump_on_mask).sum():,} à 0 (pompe OFF)")

    # ── Colonnes Smart-Farming-only absentes ──
    for col in ["meta_farm_id", "meta_region", "meta_crop_type", "meta_sensor_id",
                "meta_latitude", "meta_longitude", "meta_irrigation_type",
                "meta_fertilizer_type", "meta_pesticide_usage_ml",
                "meta_sowing_date", "meta_harvest_date", "meta_total_days",
                "meta_yield_kg_per_ha", "meta_ndvi_index", "meta_crop_disease_status"]:
        df[col] = np.nan

    df["source_dataset"] = "iot_agriculture_2024"

    print(f"[SRC2] Après nettoyage : {df.shape[0]} lignes")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# FUSION
# ──────────────────────────────────────────────────────────────────────────────

# Ordre canonique des colonnes dans le CSV final
COLUMN_ORDER = [
    # ── Identifiants / traçabilité ──────────────────────────────────────────
    "source_dataset",
    "timestamp",

    # ── Capteurs cibles (schéma IoT commun) ─────────────────────────────────
    "soil_moisture_pct",      # 1. Humidité du sol (%)
    "soil_ph",                # 3. pH du sol
    "temperature_c",          # 2. Température (°C)
    "rainfall_mm",            # 5. Pluie (mm)
    "light_proxy",            # 4. Luminosité proxy (heures d'ensoleillement)
    "air_humidity_pct",       # 2b. Humidité air (%)  — capteur distinct du sol
    "water_level_pct",        # 7. Niveau d'eau (%)
    "water_flow_lpm",         # 6. Débit d'eau (L/min) — synthétique
    "water_flow_is_synthetic",# Indicateur : débit généré algorithmiquement

    # ── Caméra (hors scope tabulaire) ───────────────────────────────────────
    # camera_image_path est un flux séparé (RTSP / fichier image), pas une
    # feature numérique. Il n'est PAS inclus dans les données tabulaires.
    # Colonne NaN réservée pour faciliter les jointures futures si besoin.
    "camera_image_path",

    # ── Métadonnées Source 1 (smart_farming) ────────────────────────────────
    "meta_farm_id",
    "meta_region",
    "meta_crop_type",
    "meta_sensor_id",
    "meta_latitude",
    "meta_longitude",
    "meta_irrigation_type",
    "meta_fertilizer_type",
    "meta_pesticide_usage_ml",
    "meta_sowing_date",
    "meta_harvest_date",
    "meta_total_days",
    "meta_yield_kg_per_ha",
    "meta_ndvi_index",
    "meta_crop_disease_status",

    # ── Métadonnées Source 2 (iot_agriculture_2024) ─────────────────────────
    "meta_npk_n",
    "meta_npk_p",
    "meta_npk_k",
    "meta_fan_actuator_on",
    "meta_watering_pump_on",
    "meta_water_pump_actuator_on",
]


def merge_sources(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    # Concaténation verticale — pas de join sur clé commune
    merged = pd.concat([df1, df2], axis=0, ignore_index=True)

    # Colonne caméra — réservée (flux séparé)
    merged["camera_image_path"] = np.nan

    # Réordonnancement canonique
    existing = [c for c in COLUMN_ORDER if c in merged.columns]
    extra    = [c for c in merged.columns if c not in COLUMN_ORDER]
    merged   = merged[existing + extra]

    print(f"\n[FUSION] Dataset final : {merged.shape[0]:,} lignes × {merged.shape[1]} colonnes")
    return merged


# ──────────────────────────────────────────────────────────────────────────────
# RAPPORT QUALITÉ
# ──────────────────────────────────────────────────────────────────────────────

def quality_report(df: pd.DataFrame) -> str:
    lines = []
    sep = "=" * 70

    lines.append(sep)
    lines.append("RAPPORT DE QUALITÉ — merged_agriculture_dataset")
    lines.append(sep)

    # ── Lignes par source ──
    lines.append("\n── Lignes par source_dataset ──")
    for src, grp in df.groupby("source_dataset"):
        lines.append(f"  {src:<30} {len(grp):>8,} lignes")
    lines.append(f"  {'TOTAL':<30} {len(df):>8,} lignes")

    # ── Valeurs manquantes ──
    lines.append("\n── Valeurs manquantes (%) par colonne ──")
    miss = (df.isnull().mean() * 100).sort_values(ascending=False)
    for col, pct in miss.items():
        bar = "█" * int(pct / 5)
        lines.append(f"  {col:<35} {pct:5.1f}%  {bar}")

    # ── Statistiques descriptives (colonnes numériques cibles) ──
    sensor_cols = [
        "soil_moisture_pct", "soil_ph", "temperature_c",
        "rainfall_mm", "light_proxy", "air_humidity_pct",
        "water_level_pct", "water_flow_lpm",
    ]
    existing_sensor = [c for c in sensor_cols if c in df.columns]
    lines.append("\n── Distribution des capteurs (valeurs non-NaN) ──")
    desc = df[existing_sensor].describe().T
    header = f"  {'colonne':<25} {'count':>7} {'min':>8} {'mean':>8} {'max':>8} {'std':>8}"
    lines.append(header)
    lines.append("  " + "-" * 68)
    for col, row in desc.iterrows():
        lines.append(
            f"  {col:<25} {int(row['count']):>7,} "
            f"{row['min']:>8.2f} {row['mean']:>8.2f} "
            f"{row['max']:>8.2f} {row['std']:>8.2f}"
        )

    # ── Débit synthétique ──
    lines.append("\n── Débit d'eau (water_flow_lpm) — détail synthèse ──")
    src2 = df[df["source_dataset"] == "iot_agriculture_2024"]
    if not src2.empty:
        pump_on  = src2[src2["meta_watering_pump_on"] == 1]["water_flow_lpm"]
        pump_off = src2[src2["meta_watering_pump_on"] == 0]["water_flow_lpm"]
        lines.append(f"  Pompe ON  ({len(pump_on):>6,} lignes) : "
                     f"moy={pump_on.mean():.2f} L/min, "
                     f"min={pump_on.min():.2f}, max={pump_on.max():.2f}")
        lines.append(f"  Pompe OFF ({len(pump_off):>6,} lignes) : 0.0 L/min")
    src1 = df[df["source_dataset"] == "smart_farming"]
    lines.append(f"  Source 1  ({len(src1):>6,} lignes) : 0.0 L/min (état pompe inconnu)")

    lines.append(f"\n{sep}")
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# README
# ──────────────────────────────────────────────────────────────────────────────

README_CONTENT = textwrap.dedent("""
# merged_agriculture_dataset.csv — Documentation

## Vue d'ensemble
Dataset unifié de monitoring agricole IoT, construit par concaténation de deux sources
hétérogènes. Il ne s'agit **pas** d'un join sur clé commune : les fermes et capteurs
des deux sources sont distincts.

| Champ                  | Lignes    | Période couverte          |
|------------------------|-----------|---------------------------|
| smart_farming          | 500       | ~2024 (dates de cycle)    |
| iot_agriculture_2024   | 37 922    | fév–? 2024 (série 5 min)  |
| **TOTAL**              | **38 422**| —                         |

---

## Schéma des colonnes

### Identifiants / Traçabilité

| Colonne          | Type    | Provenance | Description                                 |
|------------------|---------|------------|---------------------------------------------|
| `source_dataset` | string  | Généré     | `smart_farming` ou `iot_agriculture_2024`   |
| `timestamp`      | datetime| Réelle     | Date du relevé (résolution variable : jour pour SRC1, 5 min pour SRC2) |

### Capteurs cibles (schéma IoT commun)

| Colonne               | Unité  | SRC1       | SRC2       | Type           |
|-----------------------|--------|------------|------------|----------------|
| `soil_moisture_pct`   | %      | Réelle     | **NaN**    | Réelle (SRC1)  |
| `soil_ph`             | pH     | Réelle     | **NaN**    | Réelle (SRC1)  |
| `temperature_c`       | °C     | Réelle     | Réelle*    | Réelle         |
| `rainfall_mm`         | mm     | Réelle     | **NaN**    | Réelle (SRC1)  |
| `light_proxy`         | heures | Réelle     | **NaN**    | Proxy (SRC1)   |
| `air_humidity_pct`    | %      | Réelle     | Réelle     | Réelle         |
| `water_level_pct`     | %      | **NaN**    | Réelle     | Réelle (SRC2)  |
| `water_flow_lpm`      | L/min  | **Synthétique (0)** | **Synthétique** | Synthétique |
| `water_flow_is_synthetic` | bool | True  | True       | Indicateur     |

*`temperature_c` en SRC2 est un entier (résolution 1°C, typo `tempreature` corrigé).

### Colonne caméra (hors scope tabulaire)

| Colonne            | Description                                                    |
|--------------------|----------------------------------------------------------------|
| `camera_image_path`| Toujours NaN dans ce dataset. La caméra (état visuel plante) |
|                    | est un **flux séparé** (images/vidéo RTSP ou fichier),        |
|                    | incompatible avec les features numériques tabulaires.          |
|                    | Cette colonne réservée permet de joindre un chemin d'image     |
|                    | dans une pipeline downstream si nécessaire.                    |

### Métadonnées Source 1 (prefix `meta_`, absentes pour SRC2)

`meta_farm_id`, `meta_region`, `meta_crop_type`, `meta_sensor_id`,
`meta_latitude`, `meta_longitude`, `meta_irrigation_type`, `meta_fertilizer_type`,
`meta_pesticide_usage_ml`, `meta_sowing_date`, `meta_harvest_date`, `meta_total_days`,
`meta_yield_kg_per_ha`, `meta_ndvi_index`, `meta_crop_disease_status`

### Métadonnées Source 2 (prefix `meta_`, absentes pour SRC1)

`meta_npk_n`, `meta_npk_p`, `meta_npk_k` — macronutriments sol (0–255, unités brutes capteur)
`meta_fan_actuator_on`, `meta_watering_pump_on`, `meta_water_pump_actuator_on` — états actuateurs (0/1)

---

## Génération synthétique du débit d'eau (`water_flow_lpm`)

Aucune des deux sources ne dispose d'un capteur de débit réel. Les valeurs sont
**entièrement synthétiques** et signalées par `water_flow_is_synthetic = True`.

**Méthode :**
- Source 2 : si `meta_watering_pump_on == 1` → tirage loi **normale tronquée**
  (μ=8 L/min, σ=1.5, bornes [3, 15]), seed fixe pour reproductibilité.
  Si pompe OFF → 0 L/min.
- Source 1 : état de la pompe inconnu → 0 L/min par convention.

**Usage autorisé :** simulation de scénarios, test de dashboards IoT, démonstration.
**Usage interdit :** calibration de modèles de prédiction de consommation d'eau réelle.

---

## Limitations méthodologiques

1. **Granularités incompatibles** : SRC1 = 1 ligne par cycle cultural (mois à
   semestres), SRC2 = 1 relevé toutes les 5 minutes. Toute agrégation temporelle
   jointe est artificielle.

2. **pH du sol absent de SRC2** : `soil_ph` est NaN pour les 37 922 lignes IoT.
   Ne pas imputer sans expertise domaine.

3. **Débit d'eau entièrement synthétique** : aucun flowmètre réel dans les deux
   sources. La colonne `water_flow_lpm` est un proxy simulé, non une mesure.

4. **Pas de timestamp uniforme** : SRC1 contient une date de relevé saisonnière
   (pas d'heure), SRC2 contient des séries au pas de 5 minutes.

5. **Température SRC2 en entier** : résolution 1°C vs float pour SRC1.

6. **NPK (N, P, K) en unités brutes capteur** (0–255) dans SRC2 — pas de mg/L
   ou ppm sans courbe de calibration.

7. **Données SRC2 issues d'une serre** (greenhouse) ; SRC1 est en plein champ.
   Les distributions de température, humidité et eau divergent structurellement.

---

## Reproductibilité

Script : `merge_agriculture_datasets.py`
Seed aléatoire : 42
Dépendances : pandas, numpy, scipy
""").lstrip()


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    rng = np.random.default_rng(RNG_SEED)

    print("=" * 60)
    print("Chargement et nettoyage Source 1 (Smart Farming)...")
    print("=" * 60)
    df1 = load_source1(SRC1_PATH)

    print()
    print("=" * 60)
    print("Chargement et nettoyage Source 2 (IoT Agriculture 2024)...")
    print("=" * 60)
    df2 = load_source2(SRC2_PATH, rng)

    print()
    print("=" * 60)
    print("Fusion par concaténation...")
    print("=" * 60)
    merged = merge_sources(df1, df2)

    # Rapport qualité
    report = quality_report(merged)
    print("\n" + report)

    # Export CSV
    merged.to_csv(OUT_CSV, index=False)
    print(f"\n[EXPORT] CSV  → {OUT_CSV}")

    # Export rapport
    OUT_REPORT.write_text(report, encoding="utf-8")
    print(f"[EXPORT] Rapport → {OUT_REPORT}")

    # Export README
    OUT_README.write_text(README_CONTENT, encoding="utf-8")
    print(f"[EXPORT] README → {OUT_README}")

    print("\nTerminé.")


if __name__ == "__main__":
    main()
