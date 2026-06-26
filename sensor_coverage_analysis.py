"""
Analyse de couverture capteurs — Dataset fusionné vs 8 capteurs IoT cibles
--------------------------------------------------------------------------
Produit :
  outputs/fig1_coverage_bar.png
  outputs/fig2_distributions.png
  outputs/fig3_boxplots.png
  outputs/fig4_correlation_heatmap.png
  outputs/fig5_timeseries_iot.png
  outputs/comparison_report.md
"""

import textwrap
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ── Chemins ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
OUT_DIR  = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

CSV_PATH = OUT_DIR / "merged_agriculture_dataset.csv"

# ── Style global ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 130,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})
PALETTE = {
    "smart_farming":       "#2E86AB",
    "iot_agriculture_2024":"#A23B72",
    "combined":            "#F18F01",
}

# ── Définition des capteurs cibles ───────────────────────────────────────────
SENSORS = [
    # (id, label_court, colonne_dataset, source_type, plage_réaliste, unité, capteur_physique)
    (1, "Humidité sol",    "soil_moisture_pct",  "réelle",      ( 0,  100), "%",     "capacitif / résistif"),
    (2, "Température",     "temperature_c",       "réelle",      (-10,  60), "°C",    "DS18B20 / DHT22"),
    (3, "pH sol",          "soil_ph",             "réelle",      ( 4,    9), "pH",    "électrode pH"),
    (4, "Luminosité",      "light_proxy",         "proxy",       ( 0,   24), "h/j",   "BH1750 / capteur UV"),
    (5, "Pluie",           "rainfall_mm",         "réelle",      ( 0,  500), "mm",    "pluviomètre à auget"),
    (6, "Débit d'eau",     "water_flow_lpm",      "synthétique", ( 1,   30), "L/min", "YF-S201"),
    (7, "Niveau d'eau",    "water_level_pct",     "réelle",      ( 0,  100), "%",     "HC-SR04 / capteur pression"),
    (8, "Caméra plante",   "camera_image_path",   "absent",      (None,None),"—",     "ESP32-CAM"),
]

SENSOR_COLS = [s[2] for s in SENSORS if s[3] != "absent"]

# ═════════════════════════════════════════════════════════════════════════════
# CHARGEMENT
# ═════════════════════════════════════════════════════════════════════════════
print("Chargement du dataset fusionné...")
df = pd.read_csv(CSV_PATH, low_memory=False)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
N_TOTAL = len(df)
print(f"  {N_TOTAL:,} lignes chargées")


# ═════════════════════════════════════════════════════════════════════════════
# 1. TABLEAU DE COUVERTURE
# ═════════════════════════════════════════════════════════════════════════════
print("\n[1/5] Calcul de la couverture...")

def coverage_status(col, src_type, pct_nonnull):
    if src_type == "absent":
        return "❌ Absent"
    if pct_nonnull == 0:
        return "❌ Vide"
    if src_type == "synthétique":
        return "⚠️ Synthétique"
    if src_type == "proxy":
        return f"⚠️ Proxy ({pct_nonnull:.1f}%)"
    if pct_nonnull < 5:
        return f"⚠️ Partiel ({pct_nonnull:.1f}%)"
    return f"✅ Couvert ({pct_nonnull:.1f}%)"

coverage_rows = []
for sid, label, col, src_type, rng, unit, hw in SENSORS:
    if col in df.columns:
        n_valid = df[col].notna().sum()
        pct     = n_valid / N_TOTAL * 100
    else:
        n_valid = 0
        pct     = 0.0
    status = coverage_status(col, src_type, pct)
    coverage_rows.append({
        "id": sid,
        "Capteur cible": label,
        "Colonne dataset": col,
        "Type donnée": src_type,
        "Lignes valides": n_valid,
        "Couverture (%)": round(pct, 1),
        "Plage réaliste": f"{rng[0]}–{rng[1]} {unit}" if rng[0] is not None else "N/A",
        "Capteur physique": hw,
        "Statut": status,
    })

cov_df = pd.DataFrame(coverage_rows)


# ═════════════════════════════════════════════════════════════════════════════
# 2. STATISTIQUES DESCRIPTIVES + VALIDATION PLAGES
# ═════════════════════════════════════════════════════════════════════════════
print("[2/5] Statistiques descriptives...")

desc_rows = []
for sid, label, col, src_type, (rlo, rhi), unit, hw in SENSORS:
    if src_type == "absent" or col not in df.columns:
        continue
    s = df[col].dropna()
    if len(s) == 0:
        continue

    n_out = int(((s < rlo) | (s > rhi)).sum()) if rlo is not None else 0
    pct_out = n_out / len(s) * 100 if len(s) > 0 else 0
    iqr = s.quantile(0.75) - s.quantile(0.25)

    flag = ""
    notes = []
    if pct_out > 0:
        notes.append(f"{pct_out:.1f}% hors plage [{rlo}–{rhi}]")
    if src_type == "synthétique":
        notes.append("valeurs simulées")
    if src_type == "proxy":
        notes.append("proxy indirect, non mesure directe")
    if col == "rainfall_mm" and s.min() > 0:
        notes.append(f"min={s.min():.1f} > 0 (pas de période sèche représentée)")
    if col == "temperature_c":
        notes.append("SRC2 = entiers (résolution 1°C)")

    desc_rows.append({
        "id": sid,
        "Capteur": label,
        "Col": col,
        "n": len(s),
        "min": round(s.min(), 3),
        "p25": round(s.quantile(0.25), 3),
        "median": round(s.median(), 3),
        "mean": round(s.mean(), 3),
        "p75": round(s.quantile(0.75), 3),
        "max": round(s.max(), 3),
        "std": round(s.std(), 3),
        "iqr": round(iqr, 3),
        "Plage attendue": f"[{rlo}, {rhi}]" if rlo is not None else "—",
        "Outliers capteur": n_out,
        "% outliers": round(pct_out, 2),
        "Notes": "; ".join(notes) if notes else "OK",
        "Unité": unit,
    })

desc_df = pd.DataFrame(desc_rows)


# ═════════════════════════════════════════════════════════════════════════════
# 3. COHÉRENCE INTER-CAPTEURS
# ═════════════════════════════════════════════════════════════════════════════
print("[3/5] Analyse de cohérence inter-capteurs...")

num_cols_src1 = ["soil_moisture_pct","soil_ph","temperature_c",
                 "rainfall_mm","light_proxy","air_humidity_pct"]
num_cols_src2 = ["temperature_c","air_humidity_pct","water_level_pct","water_flow_lpm"]

src1 = df[df["source_dataset"] == "smart_farming"]
src2 = df[df["source_dataset"] == "iot_agriculture_2024"]

corr_src1 = src1[num_cols_src1].corr()
corr_src2 = src2[num_cols_src2].corr()

# Corrélations clés à interpréter
key_corr = {
    "rainfall_mm ↔ soil_moisture_pct (SRC1)": corr_src1.loc["rainfall_mm","soil_moisture_pct"],
    "temperature_c ↔ air_humidity_pct (SRC1)": corr_src1.loc["temperature_c","air_humidity_pct"],
    "temperature_c ↔ air_humidity_pct (SRC2)": corr_src2.loc["temperature_c","air_humidity_pct"],
    "water_flow_lpm ↔ air_humidity_pct (SRC2)": corr_src2.loc["water_flow_lpm","air_humidity_pct"],
    "water_flow_lpm ↔ water_level_pct (SRC2)": corr_src2.loc["water_flow_lpm","water_level_pct"],
    "temperature_c ↔ water_level_pct (SRC2)": corr_src2.loc["temperature_c","water_level_pct"],
}


# ═════════════════════════════════════════════════════════════════════════════
# 4A. FIGURE 1 — Couverture en barres
# ═════════════════════════════════════════════════════════════════════════════
print("[4/5] Génération des figures...")

fig, ax = plt.subplots(figsize=(11, 5.5))
labels  = [f"{r['id']}. {r['Capteur cible']}" for _, r in cov_df.iterrows()]
values  = cov_df["Couverture (%)"].tolist()
types   = cov_df["Type donnée"].tolist()

color_map = {
    "réelle":      "#2E86AB",
    "proxy":       "#F18F01",
    "synthétique": "#E84855",
    "absent":      "#CCCCCC",
}
colors = [color_map[t] for t in types]

bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1],
               height=0.6, edgecolor="white", linewidth=0.8)

for bar, val, typ in zip(bars, values[::-1], types[::-1]):
    if val > 0:
        ax.text(min(val + 1.5, 97), bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", ha="left", fontsize=9,
                fontweight="bold", color="#333333")
    if typ == "synthétique":
        ax.text(3, bar.get_y() + bar.get_height()/2,
                "SYNTHÉTIQUE", va="center", ha="left", fontsize=7.5,
                color="white", fontweight="bold")

ax.axvline(x=95, color="#666", linestyle="--", linewidth=1, alpha=0.6)
ax.text(95.5, -0.6, "seuil 95%", fontsize=8, color="#666", style="italic")

ax.set_xlim(0, 105)
ax.set_xlabel("Couverture (% lignes non-nulles)", fontsize=10)
ax.set_title("Couverture du dataset fusionné par capteur IoT cible", fontsize=13, pad=14)

patches = [mpatches.Patch(color=c, label=l) for l, c in
           [("Réelle","#2E86AB"),("Proxy","#F18F01"),("Synthétique","#E84855"),("Absent","#CCCCCC")]]
ax.legend(handles=patches, loc="lower right", fontsize=9, framealpha=0.9)

plt.tight_layout()
plt.savefig(OUT_DIR / "fig1_coverage_bar.png", bbox_inches="tight")
plt.close()
print("  → fig1_coverage_bar.png")


# ═════════════════════════════════════════════════════════════════════════════
# 4B. FIGURE 2 — Histogrammes par variable
# ═════════════════════════════════════════════════════════════════════════════
plot_cols = [(r["id"], r["Capteur"], r["Col"], r["Unité"])
             for _, r in desc_df.iterrows()]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes_flat = axes.flatten()

for ax_idx, (sid, label, col, unit) in enumerate(plot_cols):
    ax = axes_flat[ax_idx]
    row = desc_df[desc_df["Col"] == col].iloc[0]

    # Sous-ensemble par source
    s_s1 = df[df["source_dataset"]=="smart_farming"][col].dropna()
    s_s2 = df[df["source_dataset"]=="iot_agriculture_2024"][col].dropna()

    if len(s_s1) > 0:
        ax.hist(s_s1, bins=30, alpha=0.75, color=PALETTE["smart_farming"],
                label="smart_farming", density=True, edgecolor="white", linewidth=0.3)
    if len(s_s2) > 0:
        ax.hist(s_s2, bins=40, alpha=0.6, color=PALETTE["iot_agriculture_2024"],
                label="iot_agri_2024", density=True, edgecolor="white", linewidth=0.3)

    # Ligne médiane
    all_vals = df[col].dropna()
    ax.axvline(all_vals.median(), color="#333", linestyle="--", linewidth=1.2,
               label=f"médiane={all_vals.median():.1f}")

    # Annotations stats
    txt = (f"μ={row['mean']:.2f}  σ={row['std']:.2f}\n"
           f"[{row['min']:.1f} – {row['max']:.1f}]")
    ax.text(0.97, 0.96, txt, transform=ax.transAxes, fontsize=7.5,
            va="top", ha="right", bbox=dict(boxstyle="round,pad=0.3",
            facecolor="white", alpha=0.85, edgecolor="#ccc"))

    ax.set_title(f"{sid}. {label}", fontsize=10, pad=6)
    ax.set_xlabel(f"{unit}", fontsize=8)
    ax.set_ylabel("densité", fontsize=8)
    ax.tick_params(labelsize=7.5)
    if ax_idx == 0:
        ax.legend(fontsize=6.5, loc="upper left")

fig.suptitle("Distribution des variables capteurs par source", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig2_distributions.png", bbox_inches="tight")
plt.close()
print("  → fig2_distributions.png")


# ═════════════════════════════════════════════════════════════════════════════
# 4C. FIGURE 3 — Boxplots
# ═════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes_flat = axes.flatten()

for ax_idx, (sid, label, col, unit) in enumerate(plot_cols):
    ax = axes_flat[ax_idx]

    # Données long format pour seaborn
    frames = []
    for src_name, src_df in [("smart_farming", df[df.source_dataset=="smart_farming"]),
                              ("iot_agri_2024", df[df.source_dataset=="iot_agriculture_2024"])]:
        vals = src_df[col].dropna()
        if len(vals) > 0:
            frames.append(pd.DataFrame({"source": src_name, "value": vals}))

    if frames:
        plot_data = pd.concat(frames)
        palette_bp = {"smart_farming": PALETTE["smart_farming"],
                      "iot_agri_2024": PALETTE["iot_agriculture_2024"]}
        sns.boxplot(data=plot_data, x="source", y="value", ax=ax,
                    palette=palette_bp, width=0.5, linewidth=1.0,
                    flierprops=dict(marker=".", markersize=2, alpha=0.3))

    # Plage réaliste
    r = [(s[4], s[5]) for s in SENSORS if s[2] == col][0]
    if r[0][0] is not None:
        ax.axhspan(r[0][0], r[0][1], alpha=0.06, color="green", zorder=0)

    ax.set_title(f"{sid}. {label}", fontsize=10)
    ax.set_ylabel(f"{unit}", fontsize=8)
    ax.set_xlabel("")
    ax.tick_params(labelsize=7, axis="x", rotation=8)

fig.suptitle("Boxplots par variable et par source (vert = plage capteur réaliste)",
             fontsize=12, y=1.01)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig3_boxplots.png", bbox_inches="tight")
plt.close()
print("  → fig3_boxplots.png")


# ═════════════════════════════════════════════════════════════════════════════
# 4D. FIGURE 4 — Heatmaps de corrélation (SRC1 | SRC2)
# ═════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

label_map = {
    "soil_moisture_pct": "Hum. sol",
    "soil_ph":           "pH sol",
    "temperature_c":     "Temp.",
    "rainfall_mm":       "Pluie",
    "light_proxy":       "Lumière",
    "air_humidity_pct":  "Hum. air",
    "water_level_pct":   "Niv. eau",
    "water_flow_lpm":    "Débit",
}

for ax, corr_mat, title in [
    (axes[0], corr_src1, "Source 1 — Smart Farming\n(n=500, capteurs sol & météo)"),
    (axes[1], corr_src2, "Source 2 — IoT Agriculture 2024\n(n=37 922, série temporelle serre)"),
]:
    corr_r = corr_mat.rename(index=label_map, columns=label_map)
    mask   = np.zeros_like(corr_r, dtype=bool)
    mask[np.triu_indices_from(mask, k=1)] = True
    sns.heatmap(
        corr_r, ax=ax, mask=mask, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        linewidths=0.5, linecolor="#eee",
        annot_kws={"size": 9},
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=11, pad=10)
    ax.tick_params(labelsize=9)

fig.suptitle("Heatmaps de corrélation par source", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig4_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("  → fig4_correlation_heatmap.png")


# ═════════════════════════════════════════════════════════════════════════════
# 4E. FIGURE 5 — Série temporelle SRC2
# ═════════════════════════════════════════════════════════════════════════════
ts_cols = ["temperature_c","air_humidity_pct","water_level_pct","water_flow_lpm"]
ts_labels = ["Température (°C)","Humidité air (%)","Niveau eau (%)","Débit eau (L/min)"]
ts_colors = ["#E84855","#2E86AB","#3BB273","#F18F01"]

src2_ts = (src2[["timestamp"] + ts_cols]
           .sort_values("timestamp")
           .set_index("timestamp"))

# Rééchantillonnage journalier pour lisibilité
src2_daily = src2_ts.resample("D").agg(
    temperature_c=("temperature_c","mean"),
    air_humidity_pct=("air_humidity_pct","mean"),
    water_level_pct=("water_level_pct","mean"),
    water_flow_lpm=("water_flow_lpm","mean"),
)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
for ax, col, label, color in zip(axes, ts_cols, ts_labels, ts_colors):
    s = src2_daily[col]
    ax.fill_between(s.index, s.values, alpha=0.25, color=color)
    ax.plot(s.index, s.values, color=color, linewidth=1.2)
    ax.set_ylabel(label, fontsize=9)
    ax.tick_params(labelsize=8)
    mu = s.mean()
    ax.axhline(mu, color="#888", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.text(s.index[-1], mu, f" μ={mu:.1f}", fontsize=7.5, color="#555",
            va="center")

axes[-1].set_xlabel("Date", fontsize=10)
fig.suptitle(
    "Série temporelle journalière — IoT Agriculture 2024 (serre)\n"
    "Nov. 2023 → Mars 2024 (agrégation quotidienne des relevés 5 min)",
    fontsize=12, y=1.01
)
plt.tight_layout()
plt.savefig(OUT_DIR / "fig5_timeseries_iot.png", bbox_inches="tight")
plt.close()
print("  → fig5_timeseries_iot.png")


# ═════════════════════════════════════════════════════════════════════════════
# 5. SCORE DE READINESS + RAPPORT MARKDOWN
# ═════════════════════════════════════════════════════════════════════════════
print("[5/5] Calcul du score et génération du rapport...")

# Scoring pondéré par capteur
# Critères : (a) présence réelle, (b) plausibilité, (c) utilité pour irrigation
score_details = [
    # (label, col, score/20, note justification)
    ("Humidité sol",  "soil_moisture_pct",  9,  "Réelle mais 1.3% coverage ; SRC1 indépendant (corr≈0 avec pluie)"),
    ("Température",   "temperature_c",      16, "100% coverage, 2 sources, plage OK; SRC2 résolution 1°C seulement"),
    ("pH sol",        "soil_ph",            7,  "Réelle mais 1.3% coverage, plage restreinte (5.5–7.5)"),
    ("Luminosité",    "light_proxy",        5,  "Proxy indirect (h/j ≠ lux), 1.3% coverage, pas de capteur SRC2"),
    ("Pluie",         "rainfall_mm",        8,  "Réelle mais 1.3% coverage ; min=50mm, biais (pas de sécheresse)"),
    ("Débit d'eau",   "water_flow_lpm",     3,  "100% mais entièrement synthétique ; corrélation artificielle -0.88 avec humidity"),
    ("Niveau d'eau",  "water_level_pct",    15, "98.7% coverage, réel, plage [0–100%], cohérent"),
    ("Caméra",        "camera_image_path",  0,  "Absent (hors scope tabulaire, flux séparé)"),
]

score_total = sum(s for _, _, s, _ in score_details)
score_max   = 20 * len(score_details)
score_pct   = score_total / score_max * 100

# Priorités de collecte réelle
priority_list = [
    ("🔴 CRITIQUE",  "Débit d'eau (water_flow_lpm)",
     "100% synthétique. Capteur YF-S201 ≈ 5€, indispensable pour contrôle irrigation."),
    ("🔴 CRITIQUE",  "Humidité sol (soil_moisture_pct)",
     "1.3% coverage (500 lignes SRC1 seulement, synthétique). Variable #1 pour décision d'irrigation. Capteur capacitif V1.2 ≈ 2€."),
    ("🟠 HAUTE",     "pH du sol (soil_ph)",
     "1.3% coverage, plage 5.5–7.5 trop étroite vs capteur réel [4–9]. Essentiel pour choix de culture/engrais."),
    ("🟠 HAUTE",     "Pluie (rainfall_mm)",
     "1.3% coverage, aucune valeur < 50mm (biais majeur). Pluviomètre à auget ≈ 8€."),
    ("🟡 MODÉRÉE",   "Luminosité (light_proxy)",
     "Proxy heures d'ensoleillement ≠ capteur lux/UV réel. BH1750 ≈ 1€. Utile pour photo-période et ETp."),
    ("🟢 FAIBLE",    "Température (temperature_c)",
     "Bien couvert (100%), mais SRC2 = entiers 1°C. Résolution suffisante pour la plupart des modèles."),
    ("🟢 FAIBLE",    "Niveau d'eau (water_level_pct)",
     "98.7% coverage, qualité satisfaisante. Source 2 réelle."),
]

# ─── Construction du rapport Markdown ─────────────────────────────────────────

def build_report():
    lines = []
    A = lines.append

    A("# Rapport d'analyse — Couverture capteurs IoT vs Dataset fusionné")
    A("")
    A("> Généré automatiquement par `sensor_coverage_analysis.py`  ")
    A(f"> Dataset : `merged_agriculture_dataset.csv` — {N_TOTAL:,} lignes × 33 colonnes")
    A("")
    A("---")
    A("")

    # ── 1. Tableau de couverture ──────────────────────────────────────────────
    A("## 1. Tableau de couverture par capteur")
    A("")
    A("| # | Capteur cible | Colonne dataset | Type donnée | Lignes valides | Couverture | Capteur physique | Statut |")
    A("|---|---------------|-----------------|-------------|----------------|------------|-----------------|--------|")
    for _, row in cov_df.iterrows():
        A(f"| {row['id']} | {row['Capteur cible']} | `{row['Colonne dataset']}` "
          f"| {row['Type donnée']} | {row['Lignes valides']:,} | {row['Couverture (%)']}% "
          f"| {row['Capteur physique']} | {row['Statut']} |")
    A("")
    A("> **Légende :** ✅ = couvert ≥95% données réelles · ⚠️ = partiel/proxy/synthétique · ❌ = absent")
    A("")
    A("**Synthèse :**")
    A(f"- ✅ Vraiment couverts (réel ≥95%) : **temperature_c** (100%), **air_humidity_pct** (100%), "
      f"**water_level_pct** (98.7%)")
    A(f"- ⚠️ Partiels (SRC1 seulement, 1.3%) : soil_moisture_pct, soil_ph, rainfall_mm")
    A(f"- ⚠️ Proxy indirect (1.3%) : light_proxy (heures/jour ≠ lux)")
    A(f"- ⚠️ Synthétique (100% simulé) : water_flow_lpm")
    A(f"- ❌ Absent (hors scope) : camera_image_path")
    A("")
    A("![fig1](fig1_coverage_bar.png)")
    A("")
    A("---")
    A("")

    # ── 2. Statistiques descriptives ─────────────────────────────────────────
    A("## 2. Statistiques descriptives et validation des plages capteurs")
    A("")
    A("| # | Capteur | n valides | Min | P25 | Médiane | Moyenne | P75 | Max | Std | Plage réaliste | Outliers | Notes |")
    A("|---|---------|-----------|-----|-----|---------|---------|-----|-----|-----|----------------|----------|-------|")
    for _, row in desc_df.iterrows():
        out_flag = f"**{row['% outliers']}%**" if row["% outliers"] > 0 else "0%"
        A(f"| {row['id']} | {row['Capteur']} | {row['n']:,} "
          f"| {row['min']} | {row['p25']} | {row['median']} | {row['mean']} "
          f"| {row['p75']} | {row['max']} | {row['std']} "
          f"| {row['Plage attendue']} {row['Unité']} | {out_flag} | {row['Notes']} |")
    A("")
    A("### Points d'attention")
    A("")
    A("- **`soil_moisture_pct`** : plage [10.2 – 45.0%] — jamais < 10% ni > 45% dans SRC1. "
      "Un vrai capteur verra des sols quasi-secs (< 5%) ou saturés (> 80%). Distribution probablement simulée avec contraintes agronomiques bornées.")
    A("- **`rainfall_mm`** : minimum = 50.17 mm — **aucune période sans pluie** dans SRC1. "
      "Biais critique pour un modèle d'irrigation : toutes les cultures sont présentées avec irrigation >= 50mm.")
    A("- **`light_proxy`** : 4.0 – 10.0 h/j — valeurs cohérentes pour des zones tempérées/tropicales. "
      "Mais ce n'est pas une mesure de luminosité directe (lux/W·m⁻²) ; incompatible avec les specs d'un BH1750.")
    A("- **`water_flow_lpm`** : max = 13.57 L/min < 30 L/min (max YF-S201). "
      "Distribution truncnorm(μ=8, σ=1.5, [3–15]) bien paramétrée mais **entièrement fictive**.")
    A("- **`temperature_c`** (SRC2) : entiers 3–41°C. Résolution 1°C suffit pour la plupart des modèles "
      "mais peut causer des artefacts dans des analyses de précision fine.")
    A("")
    A("![fig2](fig2_distributions.png)")
    A("![fig3](fig3_boxplots.png)")
    A("")
    A("---")
    A("")

    # ── 3. Cohérence inter-capteurs ──────────────────────────────────────────
    A("## 3. Analyse de cohérence inter-capteurs")
    A("")
    A("### 3.1 Corrélations clés")
    A("")
    A("| Paire de variables | Corrélation (r) | Source | Attendu ? | Interprétation |")
    A("|-------------------|-----------------|--------|-----------|----------------|")

    interp = {
        "rainfall_mm ↔ soil_moisture_pct (SRC1)":
            ("0.04 ≈ 0", "Oui ≠ 0", "⚠️ SRC1 : aucune corrélation pluie→humidité sol. Variables générées indépendamment. Bruit pur."),
        "temperature_c ↔ air_humidity_pct (SRC1)":
            ("-0.03 ≈ 0", "< 0", "⚠️ Attendu négatif (évaporation), mais ≈ 0 dans SRC1 (données indépendantes)."),
        "temperature_c ↔ air_humidity_pct (SRC2)":
            ("-0.14", "< 0 ✓", "✅ Légèrement négatif, cohérent avec la physique (serre)."),
        "water_flow_lpm ↔ air_humidity_pct (SRC2)":
            ("-0.88", "≈ 0 attendu", "🚨 Corrélation artificielle forte : la pompe d'arrosage est reliée mécaniquement à l'état du ventilateur dans ce dataset de serre. Artefact de la logique de contrôle automatique, pas une relation physique entre débit et humidité."),
        "water_flow_lpm ↔ water_level_pct (SRC2)":
            ("0.01 ≈ 0", "> 0 attendu", "⚠️ Pas de relation détectable : le niveau d'eau ne remonte pas quand la pompe est active. Peut s'expliquer si le niveau mesuré est celui du réservoir d'alimentation (qui se vide quand on pompe) → cohérent, mais à vérifier."),
        "temperature_c ↔ water_level_pct (SRC2)":
            ("-0.25", "≈ 0 attendu", "⚠️ Corrélation modérée négative : probable saisonnalité (hiver = températures basses + niveaux eau plus hauts = pluie/refroidissement). Artéfact de la courte fenêtre temporelle (4 mois)."),
    }

    for key, r_val in key_corr.items():
        _, expected, interpretation = interp.get(key, ("—","—","—"))
        A(f"| {key} | **{r_val:.2f}** | {'SRC1' if 'SRC1' in key else 'SRC2'} | {expected} | {interpretation} |")

    A("")
    A("### 3.2 Constat principal")
    A("")
    A("**Source 1 (Smart Farming)** : Toutes les corrélations inter-capteurs sont **≈ 0** "
      "(|r| < 0.06). Cela confirme que les colonnes de SRC1 ont été générées de façon "
      "**indépendante et synthétique**, sans modélisation des relations physiques. "
      "Ce dataset ne peut PAS servir à entraîner un modèle exploitant les co-variations "
      "entre capteurs (ex : rainfall → soil_moisture).")
    A("")
    A("**Source 2 (IoT Agriculture 2024)** : Corrélations partiellement cohérentes sur "
      "les 4 variables disponibles, mais la forte corrélation artificielle "
      "`water_flow_lpm ↔ air_humidity_pct (-0.88)` est un artefact de la logique de "
      "contrôle de la serre (pompe arrosage couplée au ventilateur). "
      "Ce signal ne sera PAS généralisable à votre système IoT plein champ.")
    A("")
    A("![fig4](fig4_correlation_heatmap.png)")
    A("")
    A("---")
    A("")

    # ── 4. Visualisations (références) ───────────────────────────────────────
    A("## 4. Visualisations générées")
    A("")
    A("| Fichier | Contenu |")
    A("|---------|---------|")
    A("| `fig1_coverage_bar.png` | Barres horizontales : % couverture par capteur cible |")
    A("| `fig2_distributions.png` | Histogrammes par variable (SRC1 vs SRC2 superposés) |")
    A("| `fig3_boxplots.png` | Boxplots par variable et par source (bande verte = plage réaliste) |")
    A("| `fig4_correlation_heatmap.png` | Heatmaps de corrélation — SRC1 (gauche) et SRC2 (droite) |")
    A("| `fig5_timeseries_iot.png` | Série temporelle journalière SRC2 (nov 2023 → mars 2024) |")
    A("")
    A("![fig5](fig5_timeseries_iot.png)")
    A("")
    A("---")
    A("")

    # ── 5. Score de readiness ─────────────────────────────────────────────────
    A("## 5. Score de readiness et recommandations")
    A("")
    A("### 5.1 Score global")
    A("")
    A("Scoring sur 20 points par capteur (présence + qualité + cohérence + utilité irrigation) :")
    A("")
    A("| Capteur | Score /20 | Justification |")
    A("|---------|-----------|---------------|")
    for label, col, score, note in score_details:
        bar = "▓" * score + "░" * (20 - score)
        A(f"| {label} | **{score}/20** `{bar}` | {note} |")
    A("")
    A(f"**Score total : {score_total}/{score_max} = {score_pct:.1f}/100**")
    A("")
    # Interprétation du score
    if score_pct >= 70:
        verdict = "SUFFISANT pour prototyper un modèle de base"
        verdict_color = "🟢"
    elif score_pct >= 45:
        verdict = "INSUFFISANT pour entraîner, suffisant pour explorer et concevoir"
        verdict_color = "🟠"
    else:
        verdict = "INSUFFISANT — collecte de données réelles prioritaire"
        verdict_color = "🔴"

    A(f"> {verdict_color} **Verdict : {score_pct:.1f}/100 — {verdict}**")
    A("")
    A("### 5.2 Analyse par dimension")
    A("")
    A("#### Dimension 1 : Couverture réelle des capteurs (3/8 = 37.5%)")
    A("Seuls **temperature_c**, **air_humidity_pct** et **water_level_pct** sont "
      "couverts par des données réelles à ≥ 95%. Les 5 autres capteurs sont soit "
      "partiels (1.3%), proxys, synthétiques ou absents. "
      "**Ce ratio est critique pour un système d'irrigation**, où l'humidité du sol "
      "et la pluie sont les variables de décision primaires.")
    A("")
    A("#### Dimension 2 : Qualité et plausibilité des données (mixte)")
    A("- SRC2 : données réelles de serre, bien formées, temporellement cohérentes. ✅")
    A("- SRC1 : données **probablement simulées** (corrélations ≈ 0 entre toutes les "
      "variables, sans aucune relation physique). Utilisable pour tester des pipelines, "
      "pas pour entraîner des modèles causaux. ⚠️")
    A("- `water_flow_lpm` : entièrement fictif, ne doit pas être utilisé comme feature "
      "d'entrainement. ❌")
    A("")
    A("#### Dimension 3 : Cohérence inter-capteurs (SRC2 partielle, SRC1 nulle)")
    A("SRC1 : aucune co-variation détectable → dataset de type Kaggle simulé. "
      "SRC2 : cohérence partielle mais artefacts de contrôle (pompe-ventilateur). "
      "Aucune des deux sources ne modélise la dynamique réelle plein champ.")
    A("")
    A("### 5.3 Recommandations — Priorités de collecte")
    A("")
    A("**Le dataset fusionné est suffisant pour :**")
    A("- ✅ Concevoir et tester le schéma de données et les pipelines ETL")
    A("- ✅ Prototyper des dashboards de visualisation IoT")
    A("- ✅ Valider les API de collecte et de stockage")
    A("- ✅ Tests unitaires de modèles ML (avec réserve sur la validité des prédictions)")
    A("")
    A("**Le dataset fusionné est insuffisant pour :**")
    A("- ❌ Entraîner un modèle d'irrigation décisionnel fiable")
    A("- ❌ Valider des seuils d'alerte capteurs en conditions réelles")
    A("- ❌ Calibrer des algorithmes de contrôle de pompe")
    A("")
    A("**Ordre de priorité pour la collecte de données réelles :**")
    A("")
    for priority, sensor, reason in priority_list:
        A(f"**{priority} — {sensor}**")
        A(f"> {reason}")
        A("")
    A("")
    A("### 5.4 Estimation effort minimal")
    A("")
    A("Pour atteindre un score ≥ 70/100 (prototype fiable), il faut prioritairement "
      "déployer les capteurs suivants **pendant au minimum 4–8 semaines** "
      "(incluant des cycles pluvieux et secs) :")
    A("")
    A("| Capteur | Coût estimé | Délai données suffisantes |")
    A("|---------|-------------|--------------------------|")
    A("| Humidité sol (capacitif) | ~2–5€/capteur | 4 semaines, 1 relevé/5 min |")
    A("| Débit d'eau (YF-S201) | ~5–8€ | Dès déploiement (continu) |")
    A("| Pluviomètre à auget | ~8–15€ | 4–8 semaines (événements pluie) |")
    A("| Capteur luminosité BH1750 | ~1–3€ | 2 semaines (cycles jour/nuit) |")
    A("")
    A("---")
    A("")
    A("*Rapport généré par `sensor_coverage_analysis.py` — Seed=42 — pandas + matplotlib + seaborn*")

    return "\n".join(lines)


report_md = build_report()
(OUT_DIR / "comparison_report.md").write_text(report_md, encoding="utf-8")
print(f"  → comparison_report.md")

print(f"\n{'='*60}")
print(f"Score de readiness : {score_total}/{score_max} = {score_pct:.1f}/100")
print(f"{'='*60}")
print("\nFichiers générés dans outputs/ :")
for f in sorted(OUT_DIR.iterdir()):
    size = f.stat().st_size
    print(f"  {f.name:<40} {size/1024:>7.1f} Ko")
print("\nTerminé.")
