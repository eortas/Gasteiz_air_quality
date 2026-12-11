"""Utilidades compartidas para agregar pronósticos horarios de Open-Meteo."""

from typing import Iterable

import numpy as np
import pandas as pd

from config import HDD_BASE_TEMP

FORECAST_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "boundary_layer_height",
    "sunshine_duration",
    "weather_code",
    "pressure_msl",
    "vapour_pressure_deficit",
    "shortwave_radiation",
]

# Variables disponibles tanto en live best_match como en previous-runs-api desde 2024.
HISTORICAL_FORECAST_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "sunshine_duration",
    "weather_code",
    "pressure_msl",
    "vapour_pressure_deficit",
    "shortwave_radiation",
]

SUM_VARS = {"precipitation", "rain", "snowfall", "sunshine_duration", "shortwave_radiation"}
MORNING_HOURS = (7, 8, 9, 10)
EVENING_HOURS = (19, 20, 21, 22, 23)


def circular_mean_deg(values: Iterable[float]) -> float:
    """Calculamos la media circular de direcciones de viento en grados."""
    arr = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return float("nan")
    radians = np.deg2rad(arr)
    return float(np.degrees(np.arctan2(np.sin(radians).mean(), np.cos(radians).mean())) % 360.0)


def aggregate_forecast_day_features(
    day_df: pd.DataFrame, horizon: int, local_hour_col: str = "local_hour"
) -> dict[str, float]:
    """Agregamos las horas de un día pronosticado con el mismo esquema en train y live."""
    features: dict[str, float] = {}
    suffix = f"d{horizon}"

    for variable in FORECAST_VARS:
        if variable not in day_df.columns:
            continue
        values = pd.to_numeric(day_df[variable], errors="coerce").dropna()
        if values.empty:
            continue
        if variable in SUM_VARS:
            value = float(values.sum())
        elif variable == "wind_direction_10m":
            value = circular_mean_deg(values)
        else:
            value = float(values.mean())
        features[f"fc_{variable}_{suffix}"] = value

    temperature = features.get(f"fc_temperature_2m_{suffix}")
    humidity = features.get(f"fc_relative_humidity_2m_{suffix}")
    wind_speed = features.get(f"fc_wind_speed_10m_{suffix}")
    wind_direction = features.get(f"fc_wind_direction_10m_{suffix}")
    blh = features.get(f"fc_boundary_layer_height_{suffix}")

    if temperature is not None:
        features[f"fc_HDD_{suffix}"] = max(0.0, HDD_BASE_TEMP - temperature)
        temp_series = pd.to_numeric(day_df["temperature_2m"], errors="coerce").dropna()
        if not temp_series.empty:
            features[f"fc_temp_range_{suffix}"] = float(temp_series.max() - temp_series.min())
        if humidity is not None:
            features[f"fc_dew_point_{suffix}"] = temperature - ((100.0 - humidity) / 5.0)

    if wind_speed is not None and wind_direction is not None:
        radians = np.deg2rad(wind_direction)
        features[f"fc_wind_u_{suffix}"] = float(-wind_speed * np.sin(radians))
        features[f"fc_wind_v_{suffix}"] = float(-wind_speed * np.cos(radians))

    if blh is not None and wind_speed is not None:
        features[f"fc_ventilation_index_{suffix}"] = float(blh * wind_speed)

    # Extraemos métricas intradía previstas para horas punta y estancamiento nocturno.
    if "wind_speed_10m" in day_df.columns:
        ws = pd.to_numeric(day_df["wind_speed_10m"], errors="coerce")
        if ws.notna().any():
            features[f"fc_wind_min_{suffix}"] = float(ws.min())
            features[f"fc_wind_max_{suffix}"] = float(ws.max())
            features[f"fc_stagnation_hours_{suffix}"] = float((ws < 1.5).sum())

    if "precipitation" in day_df.columns:
        pr = pd.to_numeric(day_df["precipitation"], errors="coerce")
        if pr.notna().any():
            features[f"fc_wet_hours_{suffix}"] = float((pr >= 0.2).sum())

    if local_hour_col in day_df.columns:
        hours = pd.to_numeric(day_df[local_hour_col], errors="coerce")
        morning = day_df[hours.isin(MORNING_HOURS)]
        evening = day_df[hours.isin(EVENING_HOURS)]

        if not morning.empty:
            if "wind_speed_10m" in morning.columns and morning["wind_speed_10m"].notna().any():
                features[f"fc_wind_morning_{suffix}"] = float(
                    pd.to_numeric(morning["wind_speed_10m"], errors="coerce").mean()
                )
            if "temperature_2m" in morning.columns and morning["temperature_2m"].notna().any():
                features[f"fc_temp_morning_{suffix}"] = float(
                    pd.to_numeric(morning["temperature_2m"], errors="coerce").mean()
                )
            if "boundary_layer_height" in morning.columns and morning["boundary_layer_height"].notna().any():
                features[f"fc_blh_morning_{suffix}"] = float(
                    pd.to_numeric(morning["boundary_layer_height"], errors="coerce").mean()
                )

        if not evening.empty:
            if "wind_speed_10m" in evening.columns and evening["wind_speed_10m"].notna().any():
                features[f"fc_wind_evening_{suffix}"] = float(
                    pd.to_numeric(evening["wind_speed_10m"], errors="coerce").mean()
                )
            if "temperature_2m" in evening.columns and evening["temperature_2m"].notna().any():
                temp_ev = float(pd.to_numeric(evening["temperature_2m"], errors="coerce").mean())
                features[f"fc_temp_evening_{suffix}"] = temp_ev
                features[f"fc_HDD_evening_{suffix}"] = max(0.0, HDD_BASE_TEMP - temp_ev)
            if "boundary_layer_height" in evening.columns and evening["boundary_layer_height"].notna().any():
                features[f"fc_blh_evening_{suffix}"] = float(
                    pd.to_numeric(evening["boundary_layer_height"], errors="coerce").mean()
                )

    return features
