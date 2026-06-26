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
