# Système IoT de Monitoring Agricole — Pipeline Deep Learning

Modèle LSTM hybride à deux branches pour le **pilotage intelligent de l'irrigation**,
entraîné sur un dataset fusionné partiellement synthétique/statique.

---

## Aperçu de l'application mobile

| Tableau de bord | Saisie capteurs | Résultat de prédiction |
|:-:|:-:|:-:|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Formulaire](docs/screenshots/prediction-form.png) | ![Résultat](docs/screenshots/prediction-result.png) |
| Statistiques globales, dernière prédiction et graphique des 20 dernières irrigations | Saisie manuelle des capteurs IoT (température, humidité, niveau réservoir), état de la pompe et localisation GPS pour la météo | Recommandation d'irrigation en temps réel : quantité optimale, délai, durée et consommation prévue |

| Historique | Détail historique |
|:-:|:-:|
| ![Historique](docs/screenshots/history-list.png) | ![Détail](docs/screenshots/history-detail.png) |
| Liste de toutes les prédictions enregistrées avec code couleur d'urgence (rouge = urgent < 30 min, orange = bientôt < 4 h, vert = OK) | Détail complet d'une prédiction passée avec les paramètres capteurs et météo utilisés |

---

## Architecture du modèle

```
Entrée capteurs (réels)              Entrée météo/sol (API + proxy)
temperature_c                        rainfall_mm       ← Open-Meteo
air_humidity_pct                     light_proxy       ← shortwave_radiation API
water_level_pct     ┐               soil_moisture_pct ← APPROXIMATION statique SRC1
water_flow_lpm ⚠️   ┘               soil_ph           ← APPROXIMATION statique SRC1
(window_size × 4)                    (window_size × 4)
       │                                    │
LSTM(64, return_seq=True)            LSTM(32)
LSTM(32)                             Dense(16, relu)
Dense(16, relu)                           │
       └──────────── Concatenate ─────────┘
                          │
                   Dense(64, relu)
                   Dropout(0.2)
                   Dense(32, relu)
          ┌─────────┬─────────┬──────────┐
  water_quantity  hours_until  duration  future_consumption
  _optimal_l     _irrigation  _min      _l
```

**Pondération de la loss :**
- `irrigation_duration_min` : poids 0.8 (dérivée d'une constante, pas de mesure réelle)
- autres sorties : poids 1.0
- Fenêtres avec pompe ON (débit synthétique actif) : `sample_weight = 0.5`

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Utilisation

### Entraînement

```bash
python3 train.py \
  --csv outputs/merged_agriculture_dataset.csv \
  --epochs 50 \
  --batch-size 64 \
  --lr 0.001 \
  --window-size 24 \
  --lat 34.0209 \          # ← ADAPTER à votre localisation
  --lon -6.8416            # ← Rabat, Maroc par exemple
```

### Évaluation

```bash
python3 evaluate.py --models-dir models/ --output-dir outputs/eval/
```

Produit :
- `outputs/eval/metrics.json` — MAE/RMSE/R² par sortie
- `outputs/eval/fig_pred_vs_real.png`
- `outputs/eval/fig_synthetic_impact.png` — analyse du biais synthétique
- `outputs/eval/evaluation_report.txt`

### Inférence (recommandation en direct)

```bash
python3 predict.py --lat 34.0209 --lon -6.8416
```


```bash
python3 predict.py \
  --temperature 28.5 \
  --humidity 45.0 \
  --water-level 60.0 \
  --pump-on 1 \
  --lat 33.9716 \
  --lon -6.8498
```

---

## Fichiers

| Fichier | Rôle |
|---------|------|
| `preprocessing.py` | Pipeline complet : segmentation temporelle, météo API, labels, fenêtrage |
| `weather_api.py` | Client Open-Meteo (historique + prévision) avec cache CSV local |
| `model.py` | Architecture LSTM hybride + compilation |
| `train.py` | Entraînement avec argparse, callbacks, sauvegarde |
| `evaluate.py` | Métriques + figures + analyse impact synthétique |
| `predict.py` | Inférence live (prévision météo fraîche + fenêtre capteurs) |
| `merge_agriculture_datasets.py` | Fusion des deux datasets sources |
| `sensor_coverage_analysis.py` | Analyse de couverture capteurs |

---

## ⚠️ Limites connues — 3 signaux d'alerte du rapport de comparaison

### 1. Décorrélation totale dans SRC1 (Smart Farming)

Toutes les corrélations inter-capteurs dans SRC1 sont **≈ 0** (|r| < 0.06).
Les colonnes `soil_moisture_pct`, `soil_ph`, `rainfall_mm`, `light_proxy` ont été
générées de façon **indépendante** dans ce dataset Kaggle — sans relation physique
modélisée entre pluie et humidité sol, température et humidité, etc.

**Impact sur le modèle :** Ces 4 colonnes proviennent uniquement de SRC1 (1.3% du
dataset total). Elles ne fournissent qu'un "ordre de grandeur" statique, pas une
dynamique temporelle réelle. La branche météo du LSTM est donc quasi-aveugle à la
co-variation pluie → humidité sol.

**Mitigation :** Utilisation de l'API Open-Meteo pour `rainfall_mm` et `light_proxy`
en remplacement des données statiques SRC1.

---

### 2. Biais pluie > 50 mm dans SRC1

La colonne `rainfall_mm` dans SRC1 a un **minimum de 50.17 mm** — aucune valeur nulle
ou proche de zéro. Aucune période sèche n'est représentée dans les données d'entraînement.

**Impact sur le modèle :** Pour les sorties `water_quantity_optimal_l` et
`hours_until_irrigation`, le modèle n'a jamais vu le cas "pas de pluie prévue +
sol sec" — le scénario le plus critique pour l'irrigation. Le modèle risque de
**sous-estimer le besoin d'irrigation** en cas de sécheresse.

**Mitigation :** L'API Open-Meteo fournit des valeurs de précipitation réelles
(incluant des périodes sèches) pour enrichir les données d'entraînement.
La collecte d'un capteur pluviomètre réel reste prioritaire.

---

### 3. Corrélation artificielle débit/humidité (r = -0.88 dans SRC2)

`water_flow_lpm ↔ air_humidity_pct` présentent une **corrélation de -0.88** dans SRC2.
Cette corrélation est un **artefact de la logique de contrôle de la serre** : la pompe
d'arrosage et le ventilateur fonctionnent en alternance selon la même logique de
thermostat — pas une relation physique entre débit d'eau et humidité de l'air.

De plus, `water_flow_lpm` est **100% synthétique** (généré par loi normale tronquée
à partir de l'état binaire pompe ON/OFF).

**Impact sur le modèle :** Le LSTM peut apprendre une fausse causalité
débit → humidité (ou inversement) qui n'existera PAS dans un système IoT plein champ.

**Mitigation :**
- `sample_weight = 0.5` pour les fenêtres où pompe ON (signal synthétique actif)
- `loss_weight = 0.8` pour `irrigation_duration_min` (seule sortie qui utilise
  implicitement le débit via la constante NOMINAL_PUMP_FLOW_LPM)
- `evaluate.py` analyse séparément les performances sur pompe ON vs pompe OFF
  pour quantifier l'impact de ce biais

---

## Hypothèses de modélisation documentées

| Paramètre | Valeur | Justification |
|-----------|--------|---------------|
| `TANK_VOLUME_L` | 200 L | Réservoir de ferme typique — non mesuré |
| `AREA_M2` | 10 m² | Micro-parcelle prototype |
| `NOMINAL_PUMP_FLOW_LPM` | 8 L/min | Spec pompe DC standard (PAS water_flow_lpm) |
| `TARGET_WATER_LEVEL_PCT` | 80% | Seuil agronomique courant |
| `IRRIGATION_THRESHOLD_PCT` | 40% | Seuil de déclenchement |
| `DELTA_T_ASSUMED_C` | 10°C | Amplitude journalière supposée (Hargreaves) |
| `RA_FACTOR` | 4.896 MJ/m²/j | Ra extraterrestre mid-latitude |
| `soil_moisture_approx` | 26.75% | Moyenne SRC1 — approximation statique |
| `soil_ph_approx` | 6.52 pH | Moyenne SRC1 — approximation statique |

---

## Score de readiness du dataset (issu du rapport d'analyse)

**39.4/100** — insuffisant pour un modèle de production, suffisant pour prototyper.

Priorités de collecte pour atteindre un modèle fiable :
1. 🔴 **Capteur de débit d'eau** (YF-S201 ~5€) — actuellement 100% synthétique
2. 🔴 **Capteur d'humidité sol** (capacitif ~2€) — actuellement 1.3% couverture
3. 🟠 **Pluviomètre** (~8€) — actuellement 1.3% avec biais (min > 50 mm)
4. 🟡 **Capteur de luminosité BH1750** (~1€) — proxy indirect uniquement
