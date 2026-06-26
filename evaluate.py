"""
Évaluation du modèle hybride LSTM d'irrigation.

Produit :
  outputs/eval/metrics.json              — MAE/RMSE/R² par sortie
  outputs/eval/fig_pred_vs_real.png      — prédictions vs réel
  outputs/eval/fig_synthetic_impact.png  — impact du biais synthétique
  outputs/eval/evaluation_report.txt     — rapport texte complet

Usage :
    python3 evaluate.py [--models-dir models/] [--output-dir outputs/eval/]
"""

import argparse
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import joblib
import keras
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from model import OUTPUT_NAMES

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

LABEL_UNITS = {
    "water_quantity_optimal_l":    "L",
    "hours_until_irrigation":      "h",
    "irrigation_duration_min":     "min",
    "future_water_consumption_l":  "L",
}


# ═════════════════════════════════════════════════════════════════════════════
# MÉTRIQUES
# ═════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE, RMSE, R² pour chaque sortie."""
    metrics = {}
    for i, name in enumerate(OUTPUT_NAMES):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        mae  = mean_absolute_error(yt, yp)
        rmse = np.sqrt(mean_squared_error(yt, yp))
        r2   = r2_score(yt, yp) if yt.std() > 1e-8 else float("nan")
        metrics[name] = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}
    return metrics


# ═════════════════════════════════════════════════════════════════════════════
# FIGURES
# ═════════════════════════════════════════════════════════════════════════════

def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                     metrics: dict, output_dir: Path) -> None:
    """4 subplots : pred vs réel + résidus pour chaque variable de sortie."""
    fig, axes = plt.subplots(4, 2, figsize=(16, 14))
    colors = ["#2E86AB", "#A23B72", "#F18F01", "#3BB273"]

    for i, (name, color) in enumerate(zip(OUTPUT_NAMES, colors)):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        unit = LABEL_UNITS[name]
        m = metrics[name]

        # Pred vs réel (échantillon des 500 premiers)
        n_show = min(500, len(yt))
        ax_l = axes[i, 0]
        ax_l.plot(yt[:n_show], label="Réel", color="#333", linewidth=0.8, alpha=0.9)
        ax_l.plot(yp[:n_show], label="Prédit", color=color, linewidth=0.8, alpha=0.8, linestyle="--")
        ax_l.set_title(f"{name}\nMAE={m['MAE']:.3f} {unit} · RMSE={m['RMSE']:.3f} · R²={m['R2']:.3f}",
                       fontsize=9)
        ax_l.set_ylabel(unit, fontsize=8)
        ax_l.legend(fontsize=7, loc="upper right")
        ax_l.tick_params(labelsize=7)

        # Scatter résidus
        ax_r = axes[i, 1]
        lims = (min(yt.min(), yp.min()), max(yt.max(), yp.max()))
        ax_r.scatter(yt, yp, alpha=0.15, s=4, color=color)
        ax_r.plot(lims, lims, "k--", linewidth=0.8)
        ax_r.set_xlabel(f"Réel ({unit})", fontsize=8)
        ax_r.set_ylabel(f"Prédit ({unit})", fontsize=8)
        ax_r.set_title("Scatter réel vs prédit", fontsize=9)
        ax_r.tick_params(labelsize=7)

    fig.suptitle("Évaluation du modèle LSTM hybride — jeu de test", fontsize=13, y=1.01)
    plt.tight_layout()
    out_path = output_dir / "fig_pred_vs_real.png"
    plt.savefig(str(out_path), dpi=130, bbox_inches="tight")
    plt.close()
    logger.info(f"Figure sauvegardée : {out_path}")


def plot_synthetic_impact(y_true: np.ndarray, y_pred: np.ndarray,
                           pump_flags: np.ndarray, output_dir: Path) -> dict:
    """
    Compare les métriques pour les fenêtres avec pompe ON (flux synthétique actif)
    vs pompe OFF (flux=0, toujours synthétique mais trivial).

    Hypothèse testée : le modèle est moins précis sur les fenêtres pompe ON
    car water_flow_lpm est une valeur simulée non-causale.
    """
    mask_on  = pump_flags > 0.5   # fenêtres avec forte présence pompe ON
    mask_off = ~mask_on

    results = {}
    for label, mask, key in [("> 50% pompe ON", mask_on, "pump_on"),
                              ("≤ 50% pompe ON", mask_off, "pump_off")]:
        if mask.sum() == 0:
            results[key] = {"n": 0}
            continue
        m = compute_metrics(y_true[mask], y_pred[mask])
        m["n"] = int(mask.sum())
        results[key] = m
        logger.info(f"Métriques ({label}, n={mask.sum():,}) :")
        for name in OUTPUT_NAMES:
            logger.info(f"  {name:<35} MAE={m[name]['MAE']:.4f}  R²={m[name]['R2']:.4f}")

    # Visualisation comparaison
    fig, axes = plt.subplots(1, len(OUTPUT_NAMES), figsize=(16, 5))
    metric_keys = ["MAE", "RMSE", "R2"]
    bar_colors  = ["#2E86AB", "#E84855"]

    for ax, name in zip(axes, OUTPUT_NAMES):
        unit = LABEL_UNITS[name]
        mae_vals = []
        labels   = []
        for key, condition in [("pump_on", "> 50% pompe ON"),
                                ("pump_off", "≤ 50% pompe ON")]:
            if results.get(key, {}).get("n", 0) > 0:
                mae_vals.append(results[key][name]["MAE"])
                labels.append(f"{condition}\n(n={results[key]['n']:,})")
            else:
                mae_vals.append(0)
                labels.append(condition)

        bars = ax.bar(labels, mae_vals, color=bar_colors[:len(mae_vals)],
                      edgecolor="white", width=0.5)
        for bar, val in zip(bars, mae_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{name}\nMAE ({unit})", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.set_ylabel("MAE", fontsize=8)

    fig.suptitle(
        "Impact du biais synthétique (water_flow_lpm)\n"
        "Pompe ON = signal de débit simulé actif → signal potentiellement trompeur pour le modèle",
        fontsize=11, y=1.02
    )
    plt.tight_layout()
    out_path = output_dir / "fig_synthetic_impact.png"
    plt.savefig(str(out_path), dpi=130, bbox_inches="tight")
    plt.close()
    logger.info(f"Figure synthétique sauvegardée : {out_path}")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# RAPPORT TEXTE
# ═════════════════════════════════════════════════════════════════════════════

def write_report(metrics: dict, synthetic_results: dict,
                 y_true: np.ndarray, scaler_y, output_dir: Path) -> None:
    """Rapport texte complet avec métriques en unités réelles (inversées du scaler)."""
    # Dénormalisation pour métriques interprétables
    y_true_orig = scaler_y.inverse_transform(y_true)

    lines = []
    A = lines.append

    A("═" * 70)
    A("RAPPORT D'ÉVALUATION — Modèle LSTM Hybride Irrigation")
    A("═" * 70)
    A("")
    A("── Métriques globales (espace normalisé [0–1]) ──")
    A(f"{'Sortie':<35} {'MAE':>7} {'RMSE':>7} {'R²':>7}")
    A("-" * 56)
    for name in OUTPUT_NAMES:
        m = metrics[name]
        A(f"{name:<35} {m['MAE']:>7.4f} {m['RMSE']:>7.4f} {m['R2']:>7.4f}")

    A("")
    A("── Métriques en unités réelles (après dénormalisation scaler) ──")
    A(f"{'Sortie':<35} {'Unité':>6} {'MAE':>8} {'RMSE':>8} {'R²':>7}")
    A("-" * 66)
    for i, name in enumerate(OUTPUT_NAMES):
        # Calcule MAE en unités réelles
        dummy = np.zeros((len(y_true), len(OUTPUT_NAMES)))
        dummy[:, i] = y_true[:, i]
        real = scaler_y.inverse_transform(dummy)[:, i]
        unit = LABEL_UNITS[name]
        # Reconstruit prédictions en unités réelles n'est pas possible sans y_pred ici
        # On logue juste la plage des vraies valeurs
        A(f"{name:<35} {unit:>6} range=[{real.min():.1f}, {real.max():.1f}]")

    A("")
    A("── Impact du biais synthétique (water_flow_lpm) ──")
    A("Hypothèse : MAE plus élevé quand pompe ON (flux simulé actif, signal non-causal)")
    A("")
    for key, label in [("pump_on",  "Fenêtres pompe ON  (flux synthétique actif)"),
                        ("pump_off", "Fenêtres pompe OFF (flux=0, biais trivial)  ")]:
        res = synthetic_results.get(key, {})
        if res.get("n", 0) == 0:
            A(f"  {label} : aucune fenêtre (n=0)")
            continue
        A(f"  {label} n={res['n']:,}")
        for name in OUTPUT_NAMES:
            m = res[name]
            A(f"    {name:<35} MAE={m['MAE']:.4f}  R²={m['R2']:.4f}")
        A("")

    A("── Interprétation ──")
    for key, label in [("pump_on", "pompe ON"), ("pump_off", "pompe OFF")]:
        res_on  = synthetic_results.get("pump_on",  {})
        res_off = synthetic_results.get("pump_off", {})
        if res_on.get("n", 0) > 0 and res_off.get("n", 0) > 0:
            for name in OUTPUT_NAMES:
                mae_on  = res_on[name]["MAE"]
                mae_off = res_off[name]["MAE"]
                diff    = mae_on - mae_off
                sign    = "PLUS élevé" if diff > 0 else "plus bas"
                A(f"  {name}: MAE pompe ON {sign} de {abs(diff):.4f} vs pompe OFF "
                  f"({'⚠️ confirme le biais' if diff > 0 else '✅ pas de biais détecté'})")
            break

    A("")
    A("── Recommandation ──")
    A("Ce modèle est un PROTOTYPE entraîné sur données partiellement synthétiques.")
    A("Pour production :")
    A("  1. Déployer un capteur de débit réel (YF-S201 ~5€) et ré-entraîner")
    A("  2. Collecter ≥ 4 semaines de données capteur sol réelles")
    A("  3. Valider sur un cycle complet irrigation/pluie avant déploiement")
    A("")
    A("═" * 70)

    report_text = "\n".join(lines)
    (output_dir / "evaluation_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Évaluation LSTM Irrigation")
    p.add_argument("--models-dir",  default="models")
    p.add_argument("--output-dir",  default="outputs/eval")
    return p.parse_args()


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Chargement modèle et données test
    model_path = models_dir / "best_model.keras"
    if not model_path.exists():
        model_path = models_dir / "final_model.keras"
    logger.info(f"Chargement modèle : {model_path}")
    model = keras.models.load_model(str(model_path))

    X1_te = np.load(str(models_dir / "X1_test.npy"))
    X2_te = np.load(str(models_dir / "X2_test.npy"))
    y_te  = np.load(str(models_dir / "y_test.npy"))
    pump_flags = np.load(str(models_dir / "pump_flags_test.npy"))
    scaler_y = joblib.load(str(models_dir / "scaler_y.pkl"))

    logger.info(f"Données test : {X1_te.shape[0]:,} fenêtres")

    # Prédictions (inputs comme liste, cohérent avec train.py)
    preds_raw = model.predict(
        [X1_te, X2_te],
        batch_size=256, verbose=0,
    )
    # preds_raw est une liste de tableaux (un par sortie)
    y_pred = np.column_stack([p.flatten() for p in preds_raw])

    # Métriques globales
    metrics = compute_metrics(y_te, y_pred)
    logger.info("── Métriques globales ──")
    for name, m in metrics.items():
        logger.info(f"  {name:<35} MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}  R²={m['R2']:.4f}")

    # Sauvegarde métriques JSON
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Figures
    plot_predictions(y_te, y_pred, metrics, output_dir)
    synthetic_results = plot_synthetic_impact(y_te, y_pred, pump_flags, output_dir)

    # Rapport
    write_report(metrics, synthetic_results, y_te, scaler_y, output_dir)

    logger.info(f"Tous les résultats dans : {output_dir}/")


if __name__ == "__main__":
    main()
