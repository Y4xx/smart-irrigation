"""
Entraînement du modèle hybride LSTM d'irrigation.

Usage :
    python3 train.py [options]

Options :
    --csv          chemin vers merged_agriculture_dataset.csv
    --epochs       nombre d'epochs (défaut : 30)
    --batch-size   taille de batch (défaut : 64)
    --lr           learning rate Adam (défaut : 1e-3)
    --window-size  taille de fenêtre en pas de 5 min (défaut : 24 = 2h)
    --horizon      horizon de prédiction en pas (défaut : 1 = +5 min)
    --lat          latitude du déploiement (défaut : 48.8566 — Paris, changer !)
    --lon          longitude du déploiement (défaut : 2.3522)
    --cache-dir    répertoire cache météo (défaut : cache/)
    --models-dir   répertoire sauvegarde modèle/scalers (défaut : models/)
    --no-weather   désactive l'appel API (utilise des zéros météo — test local)
"""

import argparse
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import keras

from preprocessing import prepare_data, LABEL_COLS
from model import build_model, OUTPUT_NAMES

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Entraînement LSTM Irrigation")
    p.add_argument("--csv",         default="outputs/merged_agriculture_dataset.csv",
                   help="Chemin vers le CSV fusionné (relatif au répertoire du script)")
    p.add_argument("--epochs",      type=int,   default=30)
    p.add_argument("--batch-size",  type=int,   default=64)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--window-size", type=int,   default=24)
    p.add_argument("--horizon",     type=int,   default=1)
    p.add_argument("--lat",         type=float, default=48.8566,
                   help="Latitude déploiement (défaut=Paris, adapter !)")
    p.add_argument("--lon",         type=float, default=2.3522)
    p.add_argument("--cache-dir",   default="cache")
    p.add_argument("--models-dir",  default="models")
    p.add_argument("--no-weather",  action="store_true",
                   help="Désactive l'API météo (zéros à la place)")
    return p.parse_args()


def make_y_list(y_scaled: np.ndarray) -> list:
    return [y_scaled[:, i] for i in range(y_scaled.shape[1])]


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Localisation déploiement : lat={args.lat}, lon={args.lon}")
    logger.info(f"(modifier --lat/--lon selon la ferme réelle)")

    # ── Preprocessing ─────────────────────────────────────────────────────────
    data = prepare_data(
        csv_path    = args.csv,
        lat         = args.lat,
        lon         = args.lon,
        window_size = args.window_size,
        horizon     = args.horizon,
        cache_dir   = args.cache_dir,
        models_dir  = args.models_dir,
    )

    X1_tr, X2_tr = data["X1_train"], data["X2_train"]
    y_tr          = data["y_train"]
    w_tr          = data["weights_train"]
    X1_va, X2_va = data["X1_val"],   data["X2_val"]
    y_va          = data["y_val"]
    w_va          = data["weights_val"]

    logger.info(f"X1 train shape : {X1_tr.shape}")
    logger.info(f"X2 train shape : {X2_tr.shape}")
    logger.info(f"y  train shape : {y_tr.shape}")
    logger.info(f"Poids train — min={w_tr.min():.2f} max={w_tr.max():.2f} "
                f"(0.5 = fenêtres pompe ON / synthétique)")

    # Sauvegarde des métadonnées
    meta = data["meta"]
    with open(models_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ── Construction du modèle ────────────────────────────────────────────────
    window_size = args.window_size
    model = build_model(
        window_size = window_size,
        n_sensor    = X1_tr.shape[2],
        n_weather   = X2_tr.shape[2],
        lr          = args.lr,
    )
    model.summary(print_fn=logger.info)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    cbs = [
        keras.callbacks.ModelCheckpoint(
            filepath       = str(models_dir / "best_model.keras"),
            monitor        = "val_loss",
            save_best_only = True,
            verbose        = 1,
        ),
        keras.callbacks.EarlyStopping(
            monitor   = "val_loss",
            patience  = 8,
            restore_best_weights = True,
            verbose   = 1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 4,
            min_lr   = 1e-6,
            verbose  = 1,
        ),
        keras.callbacks.CSVLogger(str(models_dir / "training_log.csv")),
    ]

    # ── Entraînement ──────────────────────────────────────────────────────────
    logger.info("Début entraînement…")
    history = model.fit(
        x = [X1_tr, X2_tr],
        y = make_y_list(y_tr),
        sample_weight   = w_tr,
        validation_data = (
            [X1_va, X2_va],
            make_y_list(y_va),
            w_va,
        ),
        epochs     = args.epochs,
        batch_size = args.batch_size,
        callbacks  = cbs,
        verbose    = 1,
    )

    # ── Sauvegarde ────────────────────────────────────────────────────────────
    final_path = models_dir / "final_model.keras"
    model.save(str(final_path))
    logger.info(f"Modèle final sauvegardé : {final_path}")

    # Résumé entraînement
    best_val_loss  = min(history.history["val_loss"])
    best_epoch     = history.history["val_loss"].index(best_val_loss) + 1
    logger.info(f"Meilleure val_loss : {best_val_loss:.4f} à l'epoch {best_epoch}")

    # Sauvegarde données de test pour evaluate.py
    np.save(str(models_dir / "X1_test.npy"), data["X1_test"])
    np.save(str(models_dir / "X2_test.npy"), data["X2_test"])
    np.save(str(models_dir / "y_test.npy"),  data["y_test"])
    np.save(str(models_dir / "pump_flags_test.npy"), data["pump_flags_test"])
    logger.info("Données de test sauvegardées pour evaluate.py")

    # Affichage final par sortie
    logger.info("\n── Métriques validation (dernière epoch) ──")
    # Keras 3 nomme les métriques par index de sortie (output_0_mae, etc.)
    for i, name in enumerate(OUTPUT_NAMES):
        for key_pattern in [f"val_output_{i}_mae", f"val_{name}_mae",
                             f"val_{i}_mae"]:
            if key_pattern in history.history:
                logger.info(f"  {name:<35} val_MAE = {history.history[key_pattern][-1]:.4f}")
                break


if __name__ == "__main__":
    main()
