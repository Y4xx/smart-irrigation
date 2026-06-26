"""
Client Open-Meteo — données météo historiques + prévisions, sans clé API.
Cache local CSV pour éviter les appels répétés.

Variables récupérées (horaires) :
  precipitation       : précipitations (mm)
  shortwave_radiation : rayonnement solaire (W/m²)  — proxy luminosité
  uv_index            : indice UV                   — proxy lumière secondaire
  temperature_2m      : température (°C)            — validation croisée

Usage :
    from weather_api import OpenMeteoClient
    client = OpenMeteoClient(cache_dir="cache")
    df = client.get_historical(lat=48.85, lon=2.35,
                               start_date="2023-11-27", end_date="2024-03-30")
    df_fcast = client.get_forecast(lat=48.85, lon=2.35, days=7)
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

HOURLY_VARS = "precipitation,shortwave_radiation,uv_index,temperature_2m"


class OpenMeteoClient:
    BASE_HISTORICAL = "https://archive-api.open-meteo.com/v1/archive"
    BASE_FORECAST   = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, cache_dir: str = "cache", timeout: int = 30):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    # ── Cache ────────────────────────────────────────────────────────────────

    def _hist_cache_path(self, lat: float, lon: float,
                         start: str, end: str) -> Path:
        key = f"hist_{lat:.4f}_{lon:.4f}_{start}_{end}.csv"
        return self.cache_dir / key

    def _load_cache(self, path: Path) -> pd.DataFrame | None:
        if path.exists():
            logger.info(f"[WeatherAPI] Cache hit : {path.name}")
            df = pd.read_csv(path, parse_dates=["timestamp"])
            df = df.set_index("timestamp")
            return df
        return None

    def _save_cache(self, df: pd.DataFrame, path: Path) -> None:
        df.reset_index().to_csv(path, index=False)
        logger.info(f"[WeatherAPI] Cache sauvegardé : {path.name}")

    # ── Parsing réponse API ───────────────────────────────────────────────────

    def _parse_response(self, data: dict) -> pd.DataFrame:
        hourly = data.get("hourly", {})
        times  = pd.to_datetime(hourly.get("time", []))
        df = pd.DataFrame({
            "timestamp":           times,
            "rainfall_mm":         hourly.get("precipitation",       [np.nan] * len(times)),
            "shortwave_radiation": hourly.get("shortwave_radiation",  [np.nan] * len(times)),
            "uv_index":            hourly.get("uv_index",            [np.nan] * len(times)),
            "temperature_2m_api":  hourly.get("temperature_2m",      [np.nan] * len(times)),
        })
        df = df.set_index("timestamp")
        # light_proxy = shortwave_radiation normalisée [0–1000 W/m²] en [0–24]
        # Justification : on conserve le signal physique (W/m²) brut ;
        # le scaler MinMax gère la normalisation plus tard.
        df["light_proxy"] = df["shortwave_radiation"]
        return df

    # ── API calls ─────────────────────────────────────────────────────────────

    def _get(self, url: str, params: dict) -> dict | None:
        try:
            resp = requests.get(url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            logger.warning(f"[WeatherAPI] Appel API échoué ({exc}). Utilisation des valeurs par défaut.")
            return None

    def get_historical(self, lat: float, lon: float,
                       start_date: str, end_date: str) -> pd.DataFrame:
        """
        Retourne un DataFrame horaire pour la période [start_date, end_date].
        En cas d'échec API, retourne un DataFrame avec des zéros (fallback documenté).
        """
        cache_path = self._hist_cache_path(lat, lon, start_date, end_date)
        cached = self._load_cache(cache_path)
        if cached is not None:
            return cached

        logger.info(f"[WeatherAPI] Fetch historique : {lat},{lon} {start_date}→{end_date}")
        data = self._get(self.BASE_HISTORICAL, {
            "latitude":   lat,
            "longitude":  lon,
            "start_date": start_date,
            "end_date":   end_date,
            "hourly":     HOURLY_VARS,
            "timezone":   "UTC",
        })

        if data is None:
            return self._fallback_df(start_date, end_date)

        df = self._parse_response(data)
        self._save_cache(df, cache_path)
        return df

    def get_forecast(self, lat: float, lon: float, days: int = 7) -> pd.DataFrame:
        """
        Retourne un DataFrame horaire pour les J prochains jours (prévision).
        Pas de cache (toujours fraîche).
        """
        logger.info(f"[WeatherAPI] Fetch prévision : {lat},{lon} +{days}j")
        data = self._get(self.BASE_FORECAST, {
            "latitude":      lat,
            "longitude":     lon,
            "hourly":        HOURLY_VARS,
            "forecast_days": days,
            "timezone":      "UTC",
        })

        if data is None:
            today = datetime.utcnow().strftime("%Y-%m-%d")
            end   = (datetime.utcnow() + timedelta(days=days)).strftime("%Y-%m-%d")
            return self._fallback_df(today, end)

        return self._parse_response(data)

    # ── Rééchantillonnage ──────────────────────────────────────────────────────

    def resample_to_5min(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Passe des données horaires à un pas de 5 minutes par propagation avant.
        La précipitation est fractionnée uniformément sur les 12 sous-intervalles.
        """
        df_5 = df.resample("5min").ffill()
        # Précipitation : diviser par 12 pour passer de mm/h à mm/5min
        if "rainfall_mm" in df_5.columns:
            df_5["rainfall_mm"] = df_5["rainfall_mm"] / 12.0
        return df_5

    # ── Fallback ──────────────────────────────────────────────────────────────

    def _fallback_df(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        DataFrame de secours (zéros) quand l'API est inaccessible.
        IMPORTANT : les valeurs sont nulles, pas réalistes — signalé dans les logs.
        """
        logger.warning("[WeatherAPI] FALLBACK : zéros météo utilisés (API inaccessible).")
        idx = pd.date_range(start_date, end_date, freq="h")
        df  = pd.DataFrame({
            "rainfall_mm":         0.0,
            "light_proxy":         0.0,
            "shortwave_radiation": 0.0,
            "uv_index":            0.0,
            "temperature_2m_api":  0.0,
        }, index=idx)
        df.index.name = "timestamp"
        return df
