"""Reconstruye pronósticos meteorológicos D+1 y D+2 sin fuga temporal.

Usamos Previous Runs de Open-Meteo. ``previous_day1`` y ``previous_day2``
representan lo que se conocía uno y dos días antes del día objetivo.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests


ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
from config import LATITUDE, LONGITUDE, TIMEZONE  # noqa: E402
from features.weather_forecast_features import (  # noqa: E402
    HISTORICAL_FORECAST_VARS as FORECAST_VARS,
    aggregate_forecast_day_features,
)

OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "weather_forecast_history.jsonl"
API_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
HORIZONS = (1, 2)


def aggregate_day(day_data: pd.DataFrame, horizon: int) -> dict:
    """Agregamos las 24 horas del día objetivo igual que en producción."""
    renamed = pd.DataFrame({"local_hour": day_data["local_hour"]})
    for variable in FORECAST_VARS:
        column = f"{variable}_previous_day{horizon}"
        if column in day_data.columns:
            renamed[variable] = day_data[column]
    return aggregate_forecast_day_features(renamed, horizon)


def download_chunk(start_date: date, end_date: date) -> list[dict]:
    """Descargamos un tramo corto para no superar el límite de la API."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(
            f"{name}_previous_day{horizon}"
            for horizon in HORIZONS
            for name in FORECAST_VARS
        ),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "timezone": TIMEZONE,
        "wind_speed_unit": "ms",
    }
    for attempt in range(5):
        try:
            response = requests.get(API_URL, params=params, timeout=90)
            if response.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    else:
        response.raise_for_status()

    hourly = pd.DataFrame(response.json().get("hourly", {}))
    if hourly.empty:
        return []

    ts_local = pd.to_datetime(hourly["time"])
    hourly["target_date"] = ts_local.dt.date
    hourly["local_hour"] = ts_local.dt.hour
    records = []
    for target_date, day_data in hourly.groupby("target_date"):
        for horizon in HORIZONS:
            features = aggregate_day(day_data, horizon)
            if not features:
                continue
            records.append(
                {
                    "generated_at": datetime.combine(
                        target_date - timedelta(days=horizon),
                        datetime.min.time(),
                        tzinfo=timezone.utc,
                    ).isoformat(),
                    "target_date": target_date.isoformat(),
                    "source": "open-meteo-previous-runs",
                    "lead_days": horizon,
                    "features": features,
                }
            )
    return records


def record_key(record: dict) -> str:
    """Identificamos cada emisión por fecha objetivo y horizonte."""
    horizon = int(record.get("lead_days", 1))
    return f"{record['target_date']}|d{horizon}"


def load_live_snapshots() -> dict[str, dict]:
    """Conservamos los snapshots reales creados por el pipeline."""
    snapshots = {}
    if not OUTPUT_PATH.exists():
        return snapshots

    for line in OUTPUT_PATH.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            generated_at = pd.Timestamp(record["generated_at"])
            target_start = pd.Timestamp(
                record["target_date"], tz=TIMEZONE
            ).tz_convert("UTC")
            if (
                record.get("source") != "open-meteo-previous-runs"
                and generated_at <= target_start
            ):
                snapshots[record_key(record)] = record
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return snapshots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default="2024-08-10")
    parser.add_argument("--end-date", default=(date.today() - timedelta(days=1)).isoformat())
    args = parser.parse_args()

    start_date = date.fromisoformat(args.start_date)
    end_date = date.fromisoformat(args.end_date)
    if end_date < start_date:
        raise ValueError("--end-date debe ser igual o posterior a --start-date")

    chunks = []
    chunk_start = start_date
    while chunk_start <= end_date:
        chunk_end = min(chunk_start + timedelta(days=60), end_date)
        chunks.append((chunk_start, chunk_end))
        chunk_start = chunk_end + timedelta(days=1)

    print(f"Descargando {len(chunks)} tramos meteorológicos")
    records = {}
    with ThreadPoolExecutor(max_workers=1) as executor:
        downloads = executor.map(lambda dates: download_chunk(*dates), chunks)
        for chunk_records in downloads:
            for record in chunk_records:
                records[record_key(record)] = record

    # Los snapshots reales tienen prioridad por clave sobre la reconstrucción,
    # conservando las variables nuevas que la captura antigua no incluía.
    for key, live_rec in load_live_snapshots().items():
        if key in records:
            merged_features = {**records[key]["features"], **live_rec["features"]}
            live_rec["features"] = merged_features
        records[key] = live_rec
    ordered = [records[key] for key in sorted(records)]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in ordered),
        encoding="utf-8",
    )
    print(f"Guardados {len(ordered)} pronósticos en {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
