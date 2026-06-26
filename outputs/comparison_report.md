# Rapport d'analyse — Couverture capteurs IoT vs Dataset fusionné

> Généré automatiquement par `sensor_coverage_analysis.py`  
> Dataset : `merged_agriculture_dataset.csv` — 38,422 lignes × 33 colonnes

---

## 1. Tableau de couverture par capteur

| # | Capteur cible | Colonne dataset | Type donnée | Lignes valides | Couverture | Capteur physique | Statut |
|---|---------------|-----------------|-------------|----------------|------------|-----------------|--------|
| 1 | Humidité sol | `soil_moisture_pct` | réelle | 500 | 1.3% | capacitif / résistif | ⚠️ Partiel (1.3%) |
| 2 | Température | `temperature_c` | réelle | 38,422 | 100.0% | DS18B20 / DHT22 | ✅ Couvert (100.0%) |
| 3 | pH sol | `soil_ph` | réelle | 500 | 1.3% | électrode pH | ⚠️ Partiel (1.3%) |
| 4 | Luminosité | `light_proxy` | proxy | 500 | 1.3% | BH1750 / capteur UV | ⚠️ Proxy (1.3%) |
| 5 | Pluie | `rainfall_mm` | réelle | 500 | 1.3% | pluviomètre à auget | ⚠️ Partiel (1.3%) |
| 6 | Débit d'eau | `water_flow_lpm` | synthétique | 38,422 | 100.0% | YF-S201 | ⚠️ Synthétique |
| 7 | Niveau d'eau | `water_level_pct` | réelle | 37,922 | 98.7% | HC-SR04 / capteur pression | ✅ Couvert (98.7%) |
| 8 | Caméra plante | `camera_image_path` | absent | 0 | 0.0% | ESP32-CAM | ❌ Absent |

> **Légende :** ✅ = couvert ≥95% données réelles · ⚠️ = partiel/proxy/synthétique · ❌ = absent

**Synthèse :**
- ✅ Vraiment couverts (réel ≥95%) : **temperature_c** (100%), **air_humidity_pct** (100%), **water_level_pct** (98.7%)
- ⚠️ Partiels (SRC1 seulement, 1.3%) : soil_moisture_pct, soil_ph, rainfall_mm
- ⚠️ Proxy indirect (1.3%) : light_proxy (heures/jour ≠ lux)
- ⚠️ Synthétique (100% simulé) : water_flow_lpm
- ❌ Absent (hors scope) : camera_image_path

![fig1](fig1_coverage_bar.png)

---

## 2. Statistiques descriptives et validation des plages capteurs

| # | Capteur | n valides | Min | P25 | Médiane | Moyenne | P75 | Max | Std | Plage réaliste | Outliers | Notes |
|---|---------|-----------|-----|-----|---------|---------|-----|-----|-----|----------------|----------|-------|
| 1 | Humidité sol | 500 | 10.16 | 17.89 | 25.855 | 26.75 | 36.022 | 44.98 | 10.15 | [0, 100] % | 0% | OK |
| 2 | Température | 38,422 | 3.0 | 13.0 | 17.0 | 18.837 | 25.0 | 41.0 | 7.154 | [-10, 60] °C | 0% | SRC2 = entiers (résolution 1°C) |
| 3 | pH sol | 500 | 5.51 | 6.03 | 6.53 | 6.524 | 7.04 | 7.5 | 0.586 | [4, 9] pH | 0% | OK |
| 4 | Luminosité | 500 | 4.01 | 5.668 | 6.995 | 7.03 | 8.47 | 10.0 | 1.692 | [0, 24] h/j | 0% | proxy indirect, non mesure directe |
| 5 | Pluie | 500 | 50.17 | 119.218 | 191.545 | 181.686 | 239.035 | 298.96 | 72.293 | [0, 500] mm | 0% | min=50.2 > 0 (pas de période sèche représentée) |
| 6 | Débit d'eau | 38,422 | 0.0 | 0.0 | 0.0 | 1.883 | 0.0 | 13.574 | 3.474 | [1, 30] L/min | **76.52%** | 76.5% hors plage [1–30]; valeurs simulées |
| 7 | Niveau d'eau | 37,922 | 0.0 | 79.0 | 100.0 | 79.402 | 100.0 | 100.0 | 36.825 | [0, 100] % | 0% | OK |

### Points d'attention

- **`soil_moisture_pct`** : plage [10.2 – 45.0%] — jamais < 10% ni > 45% dans SRC1. Un vrai capteur verra des sols quasi-secs (< 5%) ou saturés (> 80%). Distribution probablement simulée avec contraintes agronomiques bornées.
- **`rainfall_mm`** : minimum = 50.17 mm — **aucune période sans pluie** dans SRC1. Biais critique pour un modèle d'irrigation : toutes les cultures sont présentées avec irrigation >= 50mm.
- **`light_proxy`** : 4.0 – 10.0 h/j — valeurs cohérentes pour des zones tempérées/tropicales. Mais ce n'est pas une mesure de luminosité directe (lux/W·m⁻²) ; incompatible avec les specs d'un BH1750.
- **`water_flow_lpm`** : max = 13.57 L/min < 30 L/min (max YF-S201). Distribution truncnorm(μ=8, σ=1.5, [3–15]) bien paramétrée mais **entièrement fictive**.
- **`temperature_c`** (SRC2) : entiers 3–41°C. Résolution 1°C suffit pour la plupart des modèles mais peut causer des artefacts dans des analyses de précision fine.

![fig2](fig2_distributions.png)
![fig3](fig3_boxplots.png)

---

## 3. Analyse de cohérence inter-capteurs

### 3.1 Corrélations clés

| Paire de variables | Corrélation (r) | Source | Attendu ? | Interprétation |
|-------------------|-----------------|--------|-----------|----------------|
| rainfall_mm ↔ soil_moisture_pct (SRC1) | **0.05** | SRC1 | Oui ≠ 0 | ⚠️ SRC1 : aucune corrélation pluie→humidité sol. Variables générées indépendamment. Bruit pur. |
| temperature_c ↔ air_humidity_pct (SRC1) | **-0.03** | SRC1 | < 0 | ⚠️ Attendu négatif (évaporation), mais ≈ 0 dans SRC1 (données indépendantes). |
| temperature_c ↔ air_humidity_pct (SRC2) | **-0.14** | SRC2 | < 0 ✓ | ✅ Légèrement négatif, cohérent avec la physique (serre). |
| water_flow_lpm ↔ air_humidity_pct (SRC2) | **-0.88** | SRC2 | ≈ 0 attendu | 🚨 Corrélation artificielle forte : la pompe d'arrosage est reliée mécaniquement à l'état du ventilateur dans ce dataset de serre. Artefact de la logique de contrôle automatique, pas une relation physique entre débit et humidité. |
| water_flow_lpm ↔ water_level_pct (SRC2) | **0.01** | SRC2 | > 0 attendu | ⚠️ Pas de relation détectable : le niveau d'eau ne remonte pas quand la pompe est active. Peut s'expliquer si le niveau mesuré est celui du réservoir d'alimentation (qui se vide quand on pompe) → cohérent, mais à vérifier. |
| temperature_c ↔ water_level_pct (SRC2) | **-0.25** | SRC2 | ≈ 0 attendu | ⚠️ Corrélation modérée négative : probable saisonnalité (hiver = températures basses + niveaux eau plus hauts = pluie/refroidissement). Artéfact de la courte fenêtre temporelle (4 mois). |

### 3.2 Constat principal

**Source 1 (Smart Farming)** : Toutes les corrélations inter-capteurs sont **≈ 0** (|r| < 0.06). Cela confirme que les colonnes de SRC1 ont été générées de façon **indépendante et synthétique**, sans modélisation des relations physiques. Ce dataset ne peut PAS servir à entraîner un modèle exploitant les co-variations entre capteurs (ex : rainfall → soil_moisture).

**Source 2 (IoT Agriculture 2024)** : Corrélations partiellement cohérentes sur les 4 variables disponibles, mais la forte corrélation artificielle `water_flow_lpm ↔ air_humidity_pct (-0.88)` est un artefact de la logique de contrôle de la serre (pompe arrosage couplée au ventilateur). Ce signal ne sera PAS généralisable à votre système IoT plein champ.

![fig4](fig4_correlation_heatmap.png)

---

## 4. Visualisations générées

| Fichier | Contenu |
|---------|---------|
| `fig1_coverage_bar.png` | Barres horizontales : % couverture par capteur cible |
| `fig2_distributions.png` | Histogrammes par variable (SRC1 vs SRC2 superposés) |
| `fig3_boxplots.png` | Boxplots par variable et par source (bande verte = plage réaliste) |
| `fig4_correlation_heatmap.png` | Heatmaps de corrélation — SRC1 (gauche) et SRC2 (droite) |
| `fig5_timeseries_iot.png` | Série temporelle journalière SRC2 (nov 2023 → mars 2024) |

![fig5](fig5_timeseries_iot.png)

---

## 5. Score de readiness et recommandations

### 5.1 Score global

Scoring sur 20 points par capteur (présence + qualité + cohérence + utilité irrigation) :

| Capteur | Score /20 | Justification |
|---------|-----------|---------------|
| Humidité sol | **9/20** `▓▓▓▓▓▓▓▓▓░░░░░░░░░░░` | Réelle mais 1.3% coverage ; SRC1 indépendant (corr≈0 avec pluie) |
| Température | **16/20** `▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░` | 100% coverage, 2 sources, plage OK; SRC2 résolution 1°C seulement |
| pH sol | **7/20** `▓▓▓▓▓▓▓░░░░░░░░░░░░░` | Réelle mais 1.3% coverage, plage restreinte (5.5–7.5) |
| Luminosité | **5/20** `▓▓▓▓▓░░░░░░░░░░░░░░░` | Proxy indirect (h/j ≠ lux), 1.3% coverage, pas de capteur SRC2 |
| Pluie | **8/20** `▓▓▓▓▓▓▓▓░░░░░░░░░░░░` | Réelle mais 1.3% coverage ; min=50mm, biais (pas de sécheresse) |
| Débit d'eau | **3/20** `▓▓▓░░░░░░░░░░░░░░░░░` | 100% mais entièrement synthétique ; corrélation artificielle -0.88 avec humidity |
| Niveau d'eau | **15/20** `▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░` | 98.7% coverage, réel, plage [0–100%], cohérent |
| Caméra | **0/20** `░░░░░░░░░░░░░░░░░░░░` | Absent (hors scope tabulaire, flux séparé) |

**Score total : 63/160 = 39.4/100**

> 🔴 **Verdict : 39.4/100 — INSUFFISANT — collecte de données réelles prioritaire**

### 5.2 Analyse par dimension

#### Dimension 1 : Couverture réelle des capteurs (3/8 = 37.5%)
Seuls **temperature_c**, **air_humidity_pct** et **water_level_pct** sont couverts par des données réelles à ≥ 95%. Les 5 autres capteurs sont soit partiels (1.3%), proxys, synthétiques ou absents. **Ce ratio est critique pour un système d'irrigation**, où l'humidité du sol et la pluie sont les variables de décision primaires.

#### Dimension 2 : Qualité et plausibilité des données (mixte)
- SRC2 : données réelles de serre, bien formées, temporellement cohérentes. ✅
- SRC1 : données **probablement simulées** (corrélations ≈ 0 entre toutes les variables, sans aucune relation physique). Utilisable pour tester des pipelines, pas pour entraîner des modèles causaux. ⚠️
- `water_flow_lpm` : entièrement fictif, ne doit pas être utilisé comme feature d'entrainement. ❌

#### Dimension 3 : Cohérence inter-capteurs (SRC2 partielle, SRC1 nulle)
SRC1 : aucune co-variation détectable → dataset de type Kaggle simulé. SRC2 : cohérence partielle mais artefacts de contrôle (pompe-ventilateur). Aucune des deux sources ne modélise la dynamique réelle plein champ.

### 5.3 Recommandations — Priorités de collecte

**Le dataset fusionné est suffisant pour :**
- ✅ Concevoir et tester le schéma de données et les pipelines ETL
- ✅ Prototyper des dashboards de visualisation IoT
- ✅ Valider les API de collecte et de stockage
- ✅ Tests unitaires de modèles ML (avec réserve sur la validité des prédictions)

**Le dataset fusionné est insuffisant pour :**
- ❌ Entraîner un modèle d'irrigation décisionnel fiable
- ❌ Valider des seuils d'alerte capteurs en conditions réelles
- ❌ Calibrer des algorithmes de contrôle de pompe

**Ordre de priorité pour la collecte de données réelles :**

**🔴 CRITIQUE — Débit d'eau (water_flow_lpm)**
> 100% synthétique. Capteur YF-S201 ≈ 5€, indispensable pour contrôle irrigation.

**🔴 CRITIQUE — Humidité sol (soil_moisture_pct)**
> 1.3% coverage (500 lignes SRC1 seulement, synthétique). Variable #1 pour décision d'irrigation. Capteur capacitif V1.2 ≈ 2€.

**🟠 HAUTE — pH du sol (soil_ph)**
> 1.3% coverage, plage 5.5–7.5 trop étroite vs capteur réel [4–9]. Essentiel pour choix de culture/engrais.

**🟠 HAUTE — Pluie (rainfall_mm)**
> 1.3% coverage, aucune valeur < 50mm (biais majeur). Pluviomètre à auget ≈ 8€.

**🟡 MODÉRÉE — Luminosité (light_proxy)**
> Proxy heures d'ensoleillement ≠ capteur lux/UV réel. BH1750 ≈ 1€. Utile pour photo-période et ETp.

**🟢 FAIBLE — Température (temperature_c)**
> Bien couvert (100%), mais SRC2 = entiers 1°C. Résolution suffisante pour la plupart des modèles.

**🟢 FAIBLE — Niveau d'eau (water_level_pct)**
> 98.7% coverage, qualité satisfaisante. Source 2 réelle.


### 5.4 Estimation effort minimal

Pour atteindre un score ≥ 70/100 (prototype fiable), il faut prioritairement déployer les capteurs suivants **pendant au minimum 4–8 semaines** (incluant des cycles pluvieux et secs) :

| Capteur | Coût estimé | Délai données suffisantes |
|---------|-------------|--------------------------|
| Humidité sol (capacitif) | ~2–5€/capteur | 4 semaines, 1 relevé/5 min |
| Débit d'eau (YF-S201) | ~5–8€ | Dès déploiement (continu) |
| Pluviomètre à auget | ~8–15€ | 4–8 semaines (événements pluie) |
| Capteur luminosité BH1750 | ~1–3€ | 2 semaines (cycles jour/nuit) |

---

*Rapport généré par `sensor_coverage_analysis.py` — Seed=42 — pandas + matplotlib + seaborn*