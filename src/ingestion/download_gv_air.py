"""
download_gv_air.py
==================
Descarga las estaciones de tráfico del Gobierno Vasco en Vitoria-Gasteiz y
guarda una serie diaria en `data/processed/gv_daily.csv`.

Estaciones incluidas (Fase 0):
  75 3 DE MARZO   -> NO2, PM10, PM2.5, CO, SO2
  77 LOS HERRAN   -> NO2, PM10, PM2.5
  78 AV. GASTEIZ  -> NO2, PM10, PM2.5, CO

Farmacia (85) se excluye: solo mide O3 y meteorología.

La API es pública, sin autenticación:
  https://api.euskadi.eus/air-quality

Uso:
    python src/ingestion/download_gv_air.py
    python src/ingestion/download_gv_air.py --full
"""

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from loguru import logger

ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
from config import MIN_VALID_HOURS_DAY, TIMEZONE  # noqa: E402

OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "gv_daily.csv"
RAW_PATH = ROOT_DIR / "data" / "raw" / "gv" / "gv_daily.csv"

BASE_URL = "https://api.euskadi.eus/air-quality/measurements/daily/stations"
HOURLY_BASE_URL = "https://api.euskadi.eus/air-quality/measurements/hourly/stations"
STATIONS = {
    75: "3MARZO",
    77: "HERRAN",
    78: "AVGASTEIZ",
}
POLLUTANTS = {
    "NO2": "no2",
    "PM10": "pm10",
    "PM2,5": "pm25",
}
FIRST_YEAR = 2019
MAX_RETRIES = 4


def fetch_year(station_id: int, year: int) -> list:
    url = (
        f"{BASE_URL}/{station_id}/from/{year}-01-01/to/{year}-12-31"
        "?lang=SPANISH"
    )
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, timeout=90)
            if response.status_code == 200:
                return response.json()
            logger.warning(
                f"GV {station_id} {year}: HTTP {response.status_code} "
                f"(intento {attempt}/{MAX_RETRIES})"
            )
        except Exception as exc:
            logger.warning(
                f"GV {station_id} {year}: {exc} "
                f"(intento {attempt}/{MAX_RETRIES})"
            )
        time.sleep(2 * attempt)
    return []


def parse_records(station_id: int, station_name: str, records: list) -> list:
    rows = []
    for record in records:
        stations = record.get("station") or []
        if not stations:
            continue
        measurements = {
            item.get("name"): item.get("value")
            for item in stations[0].get("measurements", [])
        }
        row = {
            "date": record.get("date"),
            "station_id": station_id,
            "station": station_name,
        }
        for api_name, column in POLLUTANTS.items():
            row[column] = measurements.get(api_name)
        rows.append(row)
    return rows


def fetch_recent_hourly(station_id: int, start_date: date, end_date: date) -> list:
    """Descargamos lecturas horarias recientes para cubrir el retraso del endpoint diario."""
    url = (
        f"{HOURLY_BASE_URL}/{station_id}"
        f"/from/{start_date.isoformat()}T00:00/to/{end_date.isoformat()}T23:59"
        "?lang=SPANISH"
    )
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, timeout=90)
            if response.status_code == 200:
                return response.json()
            logger.warning(
                f"GV horario {station_id}: HTTP {response.status_code} "
                f"(intento {attempt}/{MAX_RETRIES})"
            )
        except Exception as exc:
            logger.warning(
                f"GV horario {station_id}: {exc} "
                f"(intento {attempt}/{MAX_RETRIES})"
            )
        time.sleep(2 * attempt)
    return []


def aggregate_hourly_to_daily(
    station_id: int, station_name: str, records: list, min_hours: int = MIN_VALID_HOURS_DAY
) -> list[dict]:
    """Agregamos horas locales del GV a media diaria exigiendo cobertura mínima."""
    if not records:
        return []
    parsed = parse_records(station_id, station_name, records)
    if not parsed:
        return []
    df = pd.DataFrame(parsed)
    ts_utc = pd.to_datetime(df["date"], utc=True, errors="coerce")
    now_utc = pd.Timestamp.now(tz="UTC")
    # Descartamos horas futuras del día en curso (la API puede rellenarlas con ceros).
    df = df.assign(ts_utc=ts_utc, local_date=ts_utc.dt.tz_convert(TIMEZONE).dt.strftime("%Y-%m-%d"))
    df = df.dropna(subset=["ts_utc", "local_date"])
    df = df[df["ts_utc"] <= now_utc]
    rows = []
    for day_str, group in df.groupby("local_date"):
        row = {"date": day_str, "station_id": station_id, "station": station_name}
        has_any = False
        for col in POLLUTANTS.values():
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            if len(vals) >= min_hours:
                row[col] = round(float(vals.mean()), 3)
                has_any = True
            else:
                row[col] = None
        if has_any:
            rows.append(row)
    return rows


def download(full: bool) -> pd.DataFrame:
    existing = pd.DataFrame()
    if OUTPUT_PATH.exists() and not full:
        try:
            existing = pd.read_csv(OUTPUT_PATH, parse_dates=["date"])
            logger.info(f"Histórico GV existente: {len(existing)} filas")
        except Exception as exc:
            logger.warning(f"No se pudo leer {OUTPUT_PATH}: {exc}")

    today = pd.Timestamp.now(tz=TIMEZONE).date()
    # El endpoint diario publica solo días consolidados; el horario cubre los recientes (>= 18h).
    end_date = today - timedelta(days=1)
    rows = []
    hourly_rows = []

    for station_id, station_name in STATIONS.items():
        station_existing = existing[existing["station_id"] == station_id] if not existing.empty else pd.DataFrame()
        if not station_existing.empty:
            max_date = pd.to_datetime(station_existing["date"]).max().date()
            start_year = max(max_date.year, FIRST_YEAR)
            start_date = max(date(start_year, 1, 1), max_date - timedelta(days=7))
        else:
            start_date = date(FIRST_YEAR, 1, 1)

        if start_date <= end_date:
            for year in range(start_date.year, end_date.year + 1):
                records = fetch_year(station_id, year)
                parsed = parse_records(station_id, station_name, records)
                rows.extend(parsed)
                logger.info(f"GV {station_name} {year}: {len(parsed)} días")
                time.sleep(0.3)

        # Rellenamos con el endpoint horario los últimos días aún sin consolidar en diario.
        hourly_start = max(today - timedelta(days=14), start_date if start_date <= today else today - timedelta(days=14))
        raw_hourly = fetch_recent_hourly(station_id, hourly_start, today)
        agg_hourly = aggregate_hourly_to_daily(station_id, station_name, raw_hourly)
        hourly_rows.extend(agg_hourly)
        logger.info(f"GV horario {station_name} ({hourly_start}..{today}): {len(agg_hourly)} días >= {MIN_VALID_HOURS_DAY}h")

    daily_df = pd.DataFrame(rows) if rows else pd.DataFrame()
    if not daily_df.empty:
        daily_df["date"] = pd.to_datetime(daily_df["date"])
    hourly_df = pd.DataFrame(hourly_rows) if hourly_rows else pd.DataFrame()
    if not hourly_df.empty:
        hourly_df["date"] = pd.to_datetime(hourly_df["date"])

    frames = [f for f in (existing, hourly_df, daily_df) if not f.empty]
    if frames:
        # Priorizamos el endpoint diario consolidado sobre la agregación horaria para la misma fecha.
        combined = (
            pd.concat(frames, ignore_index=True)
            .drop_duplicates(subset=["date", "station_id"], keep="last")
            .sort_values(["date", "station_id"])
            .reset_index(drop=True)
        )
        combined = combined[combined["date"].dt.date <= today]
        combined = combined[combined["date"].dt.year >= FIRST_YEAR]
    else:
        combined = existing

    if combined.empty:
        logger.error("No se ha podido descargar ningún dato del GV.")
        return combined

    combined.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d")
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(RAW_PATH, index=False, date_format="%Y-%m-%d")

    max_date = combined["date"].max().date()
    logger.success(
        f"[OK] GV daily: {len(combined)} filas, {combined['station'].nunique()} estaciones, "
        f"hasta {max_date} -> {OUTPUT_PATH}"
    )
    if max_date < end_date - timedelta(days=2):
        logger.warning(f"GV retrasado: último dato {max_date}, esperado {end_date}")
    return combined


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Descarga desde 2019.")
    args = parser.parse_args()
    logger.info("Descargando estaciones del Gobierno Vasco (Vitoria-Gasteiz)...")
    download(full=args.full)


if __name__ == "__main__":
    main()
