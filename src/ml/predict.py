"""
predict.py
==================
Genera predicciones D+1 y D+2 para los indicadores de calidad del aire.
Prioriza el ensemble forecast v10 y conserva v8 como compatibilidad.

Fuentes de datos para la predicci?n:
  - data/processed/features_daily.parquet  -> ?ltima fila con features conocidas
  - Open-Meteo API (opcional)              -> pron?stico meteorol?gico real d1

Salida:
  - Tabla en consola con predicciones + intervalos de confianza aproximados
  - data/processed/predictions_latest.json -> para consumo por otros m?dulos

Uso:
    python src/ml/predict.py
    python src/ml/predict.py --with-forecast   # usa pron?stico real Open-Meteo
    python src/ml/predict.py --date 2026-01-15 # predice para un d?a hist?rico
    python src/ml/predict.py --json            # solo salida JSON (para pipelines)
"""

import sys
import json
import os
import warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

ROOT_DIR      = Path(__file__).parent.parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR    = ROOT_DIR / "models"

# Cargar variables de entorno
env_path = ROOT_DIR / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if '=' in line and not line.strip().startswith('#'):
            k, v = line.split('=', 1)
            os.environ.setdefault(k.strip(), v.strip())

DATASET_PATH  = PROCESSED_DIR / "features_daily.parquet"
STATION_DAILY_PATH = PROCESSED_DIR / "station_daily.csv"
FORECAST_HISTORY_PATH = PROCESSED_DIR / "weather_forecast_history.jsonl"
PREDICTION_CUTOFF_HOUR = 22

# ??? CONFIG ???????????????????????????????????????????????????????????????????
HORIZONS = (1, 2)
TARGETS = [
    f"{pollutant}_{zone}_d{horizon}"
    for horizon in HORIZONS
    for pollutant in ["NO2", "PM10", "PM2.5"]
    for zone in ["zbe", "out"]
]

# Función para obtener métricas CV v8 dinámicas
def get_cv_rmse() -> dict:
    """Carga el RMSE de CV real. Sin métricas no se inventan intervalos."""
    metrics_path = MODELS_DIR / "forecast_v10_metrics.json"
    if not metrics_path.exists():
        metrics_path = MODELS_DIR / "metrics_v8.json"
    if not metrics_path.exists():
        return {}
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        res = {}
        for k, v in data.items():
            clean_k = k.replace("target_", "")
            rmse_value = v.get("cv_rmse")
            if rmse_value is not None:
                res[clean_k] = rmse_value
        return res
    except Exception:
        return {}

CV_RMSE = get_cv_rmse()


def get_model_metrics() -> dict:
    """Carga la decisión de producción obtenida en el bloque final reservado."""
    metrics_path = MODELS_DIR / "forecast_v10_metrics.json"
    if not metrics_path.exists():
        metrics_path = MODELS_DIR / "metrics_v8.json"
    if not metrics_path.exists():
        return {}
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


MODEL_METRICS = get_model_metrics()

# Unidades y umbrales de alerta (WHO 2021 guidelines, medias diarias).
# Los umbrales se centralizan en config.py para que dashboard y modelo no divergan.
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import ALERT_THRESHOLDS, MIN_VALID_HOURS_DAY, TIMEZONE  # noqa: E402
from features.weather_forecast_features import (  # noqa: E402
    FORECAST_VARS,
    aggregate_forecast_day_features,
)

META = {
    "NO2":   {"unit": "ug/m3", "alert": ALERT_THRESHOLDS["NO2"],   "label": "NO2"},
    "PM10":  {"unit": "ug/m3", "alert": ALERT_THRESHOLDS["PM10"],  "label": "PM10"},
    "PM2.5": {"unit": "ug/m3", "alert": ALERT_THRESHOLDS["PM2.5"], "label": "PM2.5"},
    "ICA":   {"unit": "idx",   "alert": ALERT_THRESHOLDS["ICA"],   "label": "ICA"},
}

LATITUDE  = 42.8467
LONGITUDE = -2.6716

AIR_BASE_COLS = ("NO2_zbe", "NO2_out", "PM10_zbe", "PM10_out", "PM2.5_zbe", "PM2.5_out")
CORE_CONTEXT_COLS = ("traffic_volume", "temperature_2m")


# ??? HELPERS ??????????????????????????????????????????????????????????????????
QUIET = False


def log(msg=""):
    if not QUIET:
        print(msg)

def section(title):
    log(); log("=" * 65); log(f"  {title}"); log("=" * 65)


def target_horizon(target: str) -> int:
    """Obtenemos el horizonte incluido en el nombre del target."""
    return int(target.rsplit("_d", 1)[1])


def current_air_column(target: str) -> str:
    """Convertimos NO2_zbe_d2 en la concentración conocida NO2_zbe."""
    return target.rsplit("_d", 1)[0]


# ??? 1. CARGAR MODELOS Y FEATURES ????????????????????????????????????????????
def load_models() -> dict:
    """Carga forecast v10 y usa v8 solo como compatibilidad."""
    models = {}
    missing = []
    v10_paths = [MODELS_DIR / f"forecast_v10_{target}.joblib" for target in TARGETS]
    use_v10 = all(path.exists() for path in v10_paths)

    for target in TARGETS:
        if use_v10:
            artifact = joblib.load(MODELS_DIR / f"forecast_v10_{target}.joblib")
            metric = MODEL_METRICS.get(f"target_{target}", {})
            models[target] = {
                "model": artifact["lightgbm"],
                "extra_model": artifact["extra_trees"],
                "ridge_model": artifact.get("ridge"),
                "features": artifact["features"],
                "medians": artifact["medians"],
                "seasonal_medians": artifact.get("seasonal_medians", {}),
                "weights": artifact["weights"],
                "persistence_weight": artifact.get("persistence_weight", 1.0),
                "production_method": artifact["production_method"],
                "prediction_mode": artifact["prediction_mode"],
                "interval_method": artifact["interval_method"],
                "interval_half_width_90": artifact["interval_half_width_90"],
                "interval_relative_half_width_90": artifact.get("interval_relative_half_width_90"),
                "interval_lower_relative_90": artifact.get("interval_lower_relative_90"),
                "interval_upper_relative_90": artifact.get("interval_upper_relative_90"),
                "interval_min_abs_90": artifact.get("interval_min_abs_90", 1.0),
                "quality_gate": artifact["quality_gate"],
                "model_version": artifact["model_version"],
                "cv_rmse": metric.get("cv_rmse", 0),
                "cv_skill_vs_persistence": metric.get("cv_skill_vs_persistence", 0),
                "test_persistence_rmse": metric.get("test_persistence_rmse"),
            }
            continue

        model_path = MODELS_DIR / f"lgbm_v8_{target}.pkl"
        feat_path  = MODELS_DIR / f"lgbm_v8_{target}_features.json"

        if not model_path.exists():
            missing.append(str(model_path))
            continue
        if not feat_path.exists():
            missing.append(str(feat_path))
            continue

        model    = joblib.load(model_path)
        features = json.loads(feat_path.read_text(encoding="utf-8"))

        # A1: Cargar medianas globales de features guardadas durante entrenamiento
        median_path = MODELS_DIR / f"lgbm_v8_{target}_medians.json"
        medians = {}
        if median_path.exists():
            medians = json.loads(median_path.read_text(encoding="utf-8"))

        # A2: Cargar medianas ESTACIONALES (por mes) para imputación correcta
        seasonal_path = MODELS_DIR / f"lgbm_v8_{target}_medians_seasonal.json"
        seasonal_medians = {}
        if seasonal_path.exists():
            seasonal_medians = json.loads(seasonal_path.read_text(encoding="utf-8"))

        models[target] = {
            "model": model,
            "features": features,
            "medians": medians,
            "seasonal_medians": seasonal_medians,
            "production_method": MODEL_METRICS.get(
                f"target_{target}", {}
            ).get("production_method", "lightgbm"),
            "prediction_mode": MODEL_METRICS.get(
                f"target_{target}", {}
            ).get("prediction_mode", "level"),
            "residual_scale": MODEL_METRICS.get(
                f"target_{target}", {}
            ).get("residual_scale", 1.0),
            "test_persistence_rmse": MODEL_METRICS.get(
                f"target_{target}", {}
            ).get("test_persistence_rmse"),
            "model_version": "v8",
            "quality_gate": "legacy",
        }

    if missing:
        log(f"\n  ? Archivos no encontrados:")
        for m in missing:
            log(f"     {m}")
        log(f"\n  -> Ejecuta primero: python src/ml/train_model_v8.py")
        sys.exit(1)

    model_label = "forecast v10 (LightGBM + ExtraTrees + Ridge)" if use_v10 else "v8 (compatibilidad)"
    log(f"  [OK] {len(models)} modelos cargados: {model_label}")
    for target, m in models.items():
        medianas_status = "sí" if m.get("medians") else "no"
        seasonal_status = f"{len(m.get('seasonal_medians', {}))} meses" if m.get("seasonal_medians") else "no"
        log(f"     {target:<20} - {len(m['features'])} features, medianas: {medianas_status}, estacionales: {seasonal_status}")

    return models


def get_seasonal_fill_values(features: list, medians: dict, seasonal_medians: dict,
                              pred_month: int) -> dict:
    """
    Devuelve los valores de imputación para features NaN.
    Usa medianas del mes de predicción si están disponibles,
    con fallback a medianas globales.
    
    Esto es CRÍTICO para NO2, que tiene estacionalidad extrema:
    la mediana anual de NO2_zbe es ~10, pero en verano es ~4.
    Usar la mediana anual en verano infla las predicciones.
    """
    month_key = str(pred_month)
    month_medians = seasonal_medians.get(month_key, {})

    fill_values = {}
    for f in features:
        # Prioridad: mediana del mes > mediana global > 0
        if f in month_medians:
            fill_values[f] = month_medians[f]
        elif f in medians:
            fill_values[f] = medians[f]
        else:
            fill_values[f] = 0
    return fill_values


def add_target_calendar_features(
    row: pd.DataFrame, first_prediction_date: pd.Timestamp
) -> pd.DataFrame:
    """Añadimos el calendario y festivos conocidos de D+1 y D+2."""
    import holidays

    result = row.copy()
    first_date = pd.Timestamp(first_prediction_date)
    years = sorted({first_date.year - 1, first_date.year, first_date.year + 1})
    try:
        es_holidays = holidays.Spain(years=years, subdiv="PV")
        for year in years:
            es_holidays[f"{year}-04-28"] = "San Prudencio"
            es_holidays[f"{year}-08-05"] = "Virgen Blanca"
    except Exception:
        es_holidays = set()

    source_is_workday = bool(result["is_workday"].iloc[0]) if "is_workday" in result.columns else True
    source_is_holiday = bool(result["es_festivo"].iloc[0]) if "es_festivo" in result.columns else False
    source_workday_eff = source_is_workday and not source_is_holiday

    for horizon in HORIZONS:
        date = first_date + pd.Timedelta(days=horizon - 1)
        next_date = date + pd.Timedelta(days=1)
        prefix = f"d{horizon}"
        t_holiday = int(date.date() in es_holidays)
        next_holiday = int(next_date.date() in es_holidays)
        t_workday = (date.dayofweek < 5) and (t_holiday == 0)
        next_workday = (next_date.dayofweek < 5) and (next_holiday == 0)

        result[f"{prefix}_day_of_week"] = date.dayofweek
        result[f"{prefix}_month"] = date.month
        result[f"{prefix}_day_of_year"] = date.dayofyear
        result[f"{prefix}_is_weekend"] = int(date.dayofweek >= 5)
        result[f"{prefix}_es_festivo"] = t_holiday
        result[f"{prefix}_es_vispera_festivo"] = int((not next_workday) and t_workday)
        result[f"{prefix}_workday_transition"] = int(t_workday) - int(source_workday_eff)
        result[f"{prefix}_dow_sin"] = np.sin(2 * np.pi * date.dayofweek / 7)
        result[f"{prefix}_dow_cos"] = np.cos(2 * np.pi * date.dayofweek / 7)
        result[f"{prefix}_doy_sin"] = np.sin(2 * np.pi * date.dayofyear / 365.25)
        result[f"{prefix}_doy_cos"] = np.cos(2 * np.pi * date.dayofyear / 365.25)
    return result


def load_gv_daily_on_date(target_date: pd.Timestamp) -> dict[str, float]:
    """Carga las medias regionales del Gobierno Vasco para una fecha concreta si existen."""
    gv_path = PROCESSED_DIR / "gv_daily.csv"
    if not gv_path.exists() or target_date is None:
        return {}
    try:
        gv = pd.read_csv(gv_path, parse_dates=["date"])
        day_str = pd.Timestamp(target_date).date().isoformat()
        sub = gv[gv["date"].dt.strftime("%Y-%m-%d") == day_str]
        if sub.empty:
            return {}
        result = {}
        for col in ("no2", "pm10", "pm25"):
            if col in sub.columns:
                val = pd.to_numeric(sub[col], errors="coerce").mean()
                if pd.notna(val):
                    result[col] = float(val)
        return result
    except Exception:
        return {}


def load_gv_fresh_dates() -> set[str]:
    """Devuelve las fechas donde el GV tiene al menos dos contaminantes válidos."""
    gv_path = PROCESSED_DIR / "gv_daily.csv"
    if not gv_path.exists():
        return set()
    try:
        gv = pd.read_csv(gv_path, parse_dates=["date"])
        cols = [c for c in ("no2", "pm10", "pm25") if c in gv.columns]
        if not cols:
            return set()
        grouped = gv.groupby(gv["date"].dt.strftime("%Y-%m-%d"))[cols].mean()
        valid = grouped.notna().sum(axis=1) >= min(2, len(cols))
        return set(grouped.index[valid])
    except Exception:
        return set()


def select_fresh_prediction_row(
    source: pd.DataFrame,
    latest_allowed: pd.Timestamp,
    allow_stale: bool = False,
    gv_fallback_dates: set[str] | None = None,
) -> pd.DataFrame:
    """Selecciona la fila operativa fresca exigiendo meteo, tráfico y aire (Kunak o respaldo GV)."""
    core_cols = [c for c in CORE_CONTEXT_COLS if c in source.columns]
    valid_core = source.dropna(subset=core_cols) if core_cols else source.copy()
    if "traffic_hours" in valid_core.columns:
        valid_core = valid_core[valid_core["traffic_hours"] >= MIN_VALID_HOURS_DAY]
    if "weather_hours" in valid_core.columns:
        valid_core = valid_core[valid_core["weather_hours"] >= MIN_VALID_HOURS_DAY]

    air_cols = [c for c in AIR_BASE_COLS if c in valid_core.columns]
    valid_frame = valid_core
    if air_cols:
        # Exigimos al menos dos series de aire en Kunak, o respaldo fresco del Gobierno Vasco.
        min_valid_air = min(2, len(air_cols))
        valid_air_count = valid_core[air_cols].notna().sum(axis=1)
        kunak_ok = valid_air_count >= min_valid_air
        if gv_fallback_dates:
            gv_ok = valid_core["date"].dt.strftime("%Y-%m-%d").isin(gv_fallback_dates)
            valid_frame = valid_core[kunak_ok | gv_ok]
        else:
            valid_frame = valid_core[kunak_ok]

    source_target = valid_frame[valid_frame["date"] == latest_allowed]
    if source_target.empty:
        valid_source = valid_frame[valid_frame["date"] <= latest_allowed]
        if valid_source.empty:
            raise RuntimeError(
                f"No hay registros con aire mínimo, tráfico y meteorología completos hasta {latest_allowed.date()}."
            )
        row = valid_source.iloc[[-1]]
        log(
            f"  [WARN] El corte de {latest_allowed.date()} no tiene variables completas. "
            f"Usamos la fila más reciente disponible: {row['date'].iloc[0].date()}"
        )
    else:
        row = source_target.iloc[[-1]]
        missing_air = [c for c in air_cols if pd.isna(row[c].iloc[0])]
        if missing_air:
            if len(missing_air) == len(air_cols):
                log(
                    f"  [WARN] Kunak sin datos en {latest_allowed.date()} (posible token caducado/apagón); "
                    "usamos respaldo fresco de la red del Gobierno Vasco."
                )
            else:
                log(
                    f"  [WARN] Corte {latest_allowed.date()} sin lectura en {', '.join(missing_air)}; "
                    "resolvemos la línea base desde el respaldo causal de inferencia."
                )

    source_date = row["date"].iloc[0]
    if source_date != latest_allowed:
        message = (
            f"El corte {latest_allowed.date()} no tiene datos completos y la fila "
            f"más reciente es {source_date.date()}. Se aborta para no publicar una "
            "predicción antigua como actual. Usa --allow-stale para forzar."
        )
        if not allow_stale:
            raise RuntimeError(message)
        log(f"  [WARN] {message}")

    return row


def resolve_current_air_baseline(
    row_series: pd.Series,
    current_col: str,
    fill_values: pd.Series,
    gv_day_d: dict[str, float] | None = None,
) -> tuple[float | None, str | None]:
    """Resuelve el nivel base causal del día D si la serie objetivo sufrió un apagón temporal."""
    if current_col in row_series.index and pd.notna(row_series[current_col]):
        return float(row_series[current_col]), None

    if "_" in current_col:
        contaminant, zone = current_col.rsplit("_", 1)
        other_zone = "out" if zone == "zbe" else "zbe"
        other_col = f"{contaminant}_{other_zone}"
        if other_col in row_series.index and pd.notna(row_series[other_col]):
            return max(0.0, float(row_series[other_col])), other_col

    if gv_day_d and "_" in current_col:
        contaminant, _ = current_col.rsplit("_", 1)
        gv_pol = {"NO2": "no2", "PM10": "pm10", "PM2.5": "pm25"}.get(contaminant)
        if gv_pol and gv_pol in gv_day_d:
            ratio_col = f"kunak_gv_ratio_{gv_pol}_14d"
            ratio = (
                float(row_series[ratio_col])
                if ratio_col in row_series.index and pd.notna(row_series[ratio_col])
                else 1.0
            )
            return max(0.0, float(gv_day_d[gv_pol]) * ratio), f"gv_daily_{gv_pol}"

    lag_col = f"{current_col}_lag_1d"
    if lag_col in row_series.index and pd.notna(row_series[lag_col]):
        return max(0.0, float(row_series[lag_col])), lag_col

    if "_" in current_col:
        contaminant, _ = current_col.rsplit("_", 1)
        gv_pol = {"NO2": "no2", "PM10": "pm10", "PM2.5": "pm25"}.get(contaminant)
        if gv_pol:
            gv_col = f"gv_regional_{gv_pol}_lag_1d"
            if gv_col in row_series.index and pd.notna(row_series[gv_col]):
                gv_val = float(row_series[gv_col])
                ratio_col = f"kunak_gv_ratio_{gv_pol}_14d"
                ratio = (
                    float(row_series[ratio_col])
                    if ratio_col in row_series.index and pd.notna(row_series[ratio_col])
                    else 1.0
                )
                return max(0.0, gv_val * ratio), gv_col

    for suffix in ("_roll_mean_7d", "_roll_mean_14d", "_roll_mean_30d"):
        candidate = f"{current_col}{suffix}"
        if candidate in row_series.index and pd.notna(row_series[candidate]):
            return max(0.0, float(row_series[candidate])), candidate

    if isinstance(fill_values, pd.Series) and current_col in fill_values.index and pd.notna(fill_values[current_col]):
        return max(0.0, float(fill_values[current_col])), "seasonal_median"

    return None, None


# ??? 2. CARGAR ROW DE PREDICCI?N ?????????????????????????????????????????????
def load_prediction_row(target_date: pd.Timestamp = None) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Carga la fila del parquet correspondiente al d?a de predicci?n.

    El parquet tiene features construidas con datos hasta el d?a D,
    y el target es D+1. Para predecir ma?ana (D+1) usamos la ?ltima fila (D).
    Para un d?a hist?rico (--date), usamos la fila del d?a anterior.
    """
    if not DATASET_PATH.exists():
        log(f"  ? No se encuentra {DATASET_PATH}")
        log(f"  -> Ejecuta primero: python src/features/build_features.py")
        sys.exit(1)

    df = pd.read_parquet(DATASET_PATH)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)

    # ?? Verificar si hay features_latest.parquet m?s reciente ?????????????????
    # build_features_v6.py guarda todo el dataset (con features completas pero
    # sin d2/d3 targets) antes de filtrar. Esto permite predecir ma?ana real.
    pred_row_path = PROCESSED_DIR / "features_latest.parquet"
    source = df
    if pred_row_path.exists():
        source = pd.read_parquet(pred_row_path)
        source["date"] = pd.to_datetime(source["date"], utc=True)
        source = source.sort_values("date").reset_index(drop=True)

    if target_date is None:
        now_local = pd.Timestamp.now(tz="Europe/Madrid")
        # Si ejecutamos a partir de las 22:00, tomamos el corte del día en curso.
        # Si ejecutamos antes de las 22:00 (por ejemplo, reintento o rescate matutino),
        # tomamos como corte el día anterior cerrado completo.
        if now_local.hour >= PREDICTION_CUTOFF_HOUR:
            latest_allowed = now_local.normalize().tz_localize(None).tz_localize("UTC")
        else:
            latest_allowed = (now_local.normalize() - pd.Timedelta(days=1)).tz_localize(None).tz_localize("UTC")
            log(f"  [INFO] Ejecutando antes de las {PREDICTION_CUTOFF_HOUR:02d}:00 locales. "
                f"Tomamos como corte el último día cerrado completo: {latest_allowed.date()}")

        row = select_fresh_prediction_row(
            source,
            latest_allowed=latest_allowed,
            allow_stale="--allow-stale" in sys.argv,
            gv_fallback_dates=load_gv_fresh_dates(),
        )
        pred_date = row["date"].iloc[0] + pd.Timedelta(days=1)
    else:
        # Predecir un d?a hist?rico: buscar la fila del d?a anterior
        target_date = pd.Timestamp(target_date, tz="UTC")
        source_date = target_date - pd.Timedelta(days=1)
        row = source[source["date"] == source_date]
        if row.empty:
            # Intentar con la fila m?s cercana anterior
            row = source[source["date"] <= source_date].iloc[[-1]]
            if row.empty:
                log(f"  ? No hay datos disponibles para predecir el {target_date.date()}")
                sys.exit(1)
            log(f"  [WARN]  Fecha exacta no encontrada - usando fila m?s cercana: {row['date'].iloc[0].date()}")
        pred_date = target_date

    source_date = row["date"].iloc[0]
    log(f"  Fila fuente   : {source_date.date()} (datos conocidos hasta este d?a)")
    log(f"  Predicci?n    : {pred_date.date()} (mañana desde el corte local de las {PREDICTION_CUTOFF_HOUR:02d}:00)")
    log(f"  Features disp.: {len(df.columns)} columnas en parquet")

    return row, pred_date


# 3. PRONÓSTICO OPEN-METEO (OPCIONAL)
def fetch_forecasts(first_target_date: pd.Timestamp) -> dict:
    """Descargamos los pronósticos D+1 y D+2 en una sola llamada con modelo best_match."""
    try:
        import requests
    except ImportError:
        log("  [WARN]  requests no instalado - pip install requests")
        return {}

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(FORECAST_VARS),
        "forecast_days": 4,
        "timezone": TIMEZONE,
        "wind_speed_unit": "ms",
    }

    try:
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        log(f"  [WARN]  Error Open-Meteo: {e} - usando proxy histórico del parquet")
        return {}

    df = pd.DataFrame(data.get("hourly", {}))
    if df.empty or "time" not in df.columns:
        return {}

    df["timestamp"] = pd.to_datetime(df["time"])
    df["date"] = df["timestamp"].dt.date
    df["local_hour"] = df["timestamp"].dt.hour

    forecasts: dict[str, float] = {}
    for horizon in HORIZONS:
        target_day = (pd.Timestamp(first_target_date) + pd.Timedelta(days=horizon - 1)).date()
        day_df = df[df["date"] == target_day]
        if day_df.empty:
            log(f"  [WARN]  Sin datos de {target_day} en Open-Meteo")
            continue
        agg = aggregate_forecast_day_features(day_df, horizon)
        forecasts.update(agg)
        log(f"  [OK] Pronóstico D+{horizon} ({target_day}): {len(agg)} features")

    return forecasts


def apply_forecast_to_row(row: pd.DataFrame, forecast_override: dict) -> pd.DataFrame:
    """Inyectamos el pronóstico live y recalculamos acumulados y deltas frente al día D."""
    if not forecast_override:
        return row
    updated = row.copy()
    for feat, val in forecast_override.items():
        updated[feat] = val

    # Lluvia acumulada prevista consistente para D+1 y D+2.
    try:
        hist_precip: list[float] = []
        if (PROCESSED_DIR / "features_latest.parquet").exists():
            df_hist = pd.read_parquet(PROCESSED_DIR / "features_latest.parquet", columns=["date", "precipitation"])
            df_hist["date"] = pd.to_datetime(df_hist["date"], utc=True)
            src_date = pd.to_datetime(updated["date"].iloc[0], utc=True)
            hist_precip = (
                df_hist[df_hist["date"] <= src_date]
                .sort_values("date")["precipitation"]
                .tail(6)
                .fillna(0.0)
                .tolist()
            )
        elif "precipitation" in updated.columns and pd.notna(updated["precipitation"].iloc[0]):
            hist_precip = [float(updated["precipitation"].iloc[0])]

        p_d = hist_precip[-1] if hist_precip else 0.0
        p_d1_hist = hist_precip[-2] if len(hist_precip) >= 2 else 0.0
        p1 = float(updated["fc_precipitation_d1"].iloc[0]) if "fc_precipitation_d1" in updated.columns and pd.notna(updated["fc_precipitation_d1"].iloc[0]) else 0.0
        updated["fc_precipitation_acum_3d_d1"] = p1 + p_d + p_d1_hist
        updated["fc_precipitation_acum_7d_d1"] = p1 + sum(hist_precip)

        if "fc_precipitation_d2" in updated.columns and pd.notna(updated["fc_precipitation_d2"].iloc[0]):
            p2 = float(updated["fc_precipitation_d2"].iloc[0])
            updated["fc_precipitation_acum_3d_d2"] = p2 + p1 + p_d
            updated["fc_precipitation_acum_7d_d2"] = p2 + p1 + sum(hist_precip[-5:])
    except Exception as exc:
        log(f"  [WARN] Falló cálculo de lluvia acumulada pronosticada: {exc}")

    # Recalculamos los deltas meteorológicos D+h frente al día D observado.
    delta_pairs = [
        ("temperature_2m", "temp_media_dia", "temp_delta"),
        ("HDD", "HDD", "HDD_delta"),
        ("wind_speed_10m", "wind_speed_10m", "wind_delta"),
        ("wind_gusts_10m", "wind_gusts_10m", "wind_gusts_delta"),
        ("relative_humidity_2m", "relative_humidity_2m", "rh_delta"),
        ("pressure_msl", "pressure_msl", "pressure_delta"),
        ("sunshine_duration", "sunshine_duration", "sunshine_delta"),
        ("stagnation_hours", "stagnation_hours", "stagnation_delta"),
    ]
    for h in HORIZONS:
        for fc_base, obs_col, out_name in delta_pairs:
            fc_col = f"fc_{fc_base}_d{h}"
            if fc_col in updated.columns and obs_col in updated.columns:
                fc_val = updated[fc_col].iloc[0]
                obs_val = updated[obs_col].iloc[0]
                if pd.notna(fc_val) and pd.notna(obs_val):
                    updated[f"fc_{out_name}_d{h}"] = float(fc_val) - float(obs_val)

    return updated


def fetch_forecast_d1(target_date: pd.Timestamp) -> dict:
    """Conservamos compatibilidad de firma devolviendo el bloque D+1."""
    all_fc = fetch_forecasts(target_date)
    return {k: v for k, v in all_fc.items() if k.endswith("_d1")}


def save_forecast_snapshots(first_target_date: pd.Timestamp, forecast: dict):
    """Guardamos por separado las emisiones meteorológicas D+1 y D+2."""
    if not forecast:
        return

    generated_at = datetime.now(timezone.utc).isoformat()
    with open(FORECAST_HISTORY_PATH, "a", encoding="utf-8") as file:
        for horizon in HORIZONS:
            suffix = f"_d{horizon}"
            features = {
                key: value for key, value in forecast.items() if key.endswith(suffix)
            }
            if not features:
                continue
            target_date = pd.Timestamp(first_target_date) + pd.Timedelta(days=horizon - 1)
            record = {
                "generated_at": generated_at,
                "target_date": target_date.date().isoformat(),
                "source": "live-open-meteo",
                "lead_days": horizon,
                "features": features,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")



def generate_llm_narrative(target: str, pred_val: float, base_val: float, positive_feats: list, negative_feats: list) -> dict:
    """Generate bilingual narratives using Groq LLM based on SHAP contributions."""
    import os
    import json

    feat_map = {
        "fc_temperature_2m_d1": "temperatura prevista",
        "fc_temp_delta_d1": "cambio de temperatura previsto",
        "fc_HDD_d1": "demanda de calefacción prevista",
        "fc_HDD_delta_d1": "cambio de demanda térmica",
        "fc_wind_speed_10m_d1": "velocidad del viento prevista",
        "fc_wind_delta_d1": "cambio previsto del viento",
        "fc_wind_gusts_10m_d1": "rachas de viento previstas",
        "fc_wind_morning_d1": "viento previsto en hora punta",
        "fc_stagnation_hours_d1": "horas de calma atmosférica previstas",
        "fc_wet_hours_d1": "horas de precipitación previstas",
        "fc_sunshine_duration_d1": "insolación prevista",
        "fc_cloud_cover_d1": "nubosidad prevista",
        "fc_relative_humidity_2m_d1": "humedad relativa prevista",
        "fc_dew_point_d1": "punto de rocío previsto",
        "fc_precipitation_d1": "precipitación prevista",
        "fc_pressure_msl_d1": "presión atmosférica prevista",
        "boundary_layer_height": "altura de mezcla atmosférica",
        "NO2_zbe": "nivel actual de NO2 en ZBE",
        "NO2_out": "nivel actual de NO2 exterior",
        "PM10_zbe": "nivel actual de PM10 en ZBE",
        "PM10_out": "nivel actual de PM10 exterior",
        "PM2.5_zbe": "nivel actual de PM2.5 en ZBE",
        "PM2.5_out": "nivel actual de PM2.5 exterior",
        "NO2_zbe_evening_3h": "NO2 vespertino (19-21h) en ZBE",
        "NO2_out_evening_3h": "NO2 vespertino (19-21h) exterior",
        "NO2_zbe_evening_ratio": "tendencia vespertina (19-21h) de NO2 en ZBE",
        "NO2_out_evening_ratio": "tendencia vespertina (19-21h) de NO2 exterior",
        "PM10_zbe_evening_3h": "PM10 vespertino (19-21h) en ZBE",
        "PM2.5_zbe_evening_3h": "PM2.5 vespertino (19-21h) en ZBE",
        "NO2_zbe_anomaly_7d": "anomalía de NO2 frente a su media 7d",
        "PM10_zbe_anomaly_7d": "anomalía de PM10 frente a su media 7d",
        "traffic_volume": "intensidad de tráfico del día",
        "traffic_vol_per_sensor": "tráfico medio por espira",
        "traffic_volume_lag_1d": "tráfico de ayer",
        "exp_traffic_volume_d1": "tráfico esperado por calendario",
        "exp_traffic_recent_volume_d1": "patrón reciente de tráfico",
        "d1_workday_transition": "transición laboral/fin de semana",
        "d1_is_weekend": "fin de semana",
        "d1_es_festivo": "día festivo",
        "is_weekend": "fin de semana",
        "es_domingo": "domingo",
    }

    def feature_label(name):
        if name in feat_map:
            return feat_map[name]
        base = name.replace("_d2", "_d1")
        if base in feat_map:
            return feat_map[base]
        return name.replace("_", " ")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        top_labels = ", ".join(feature_label(f[0]) for f in positive_feats[:2])
        return {
            "es": f"Predicción de {pred_val:.1f} µg/m³. Factores al alza: {top_labels}.",
            "eu": f"{pred_val:.1f} µg/m³-ko iragarpena. Goranzko faktoreak: {top_labels}."
        }

    pos_str = ", ".join([f"{feature_label(f[0])} ({f[1]:+.2f})" for f in positive_feats[:3]])
    neg_str = ", ".join([f"{feature_label(f[0])} ({f[1]:+.2f})" for f in negative_feats[:3]])

    horizon = target_horizon(target)
    period_es = "mañana" if horizon == 1 else "pasado mañana"
    period_eu = "Bihar" if horizon == 1 else "Etzi"
    prompt = (
        f"Contaminante: {target.split('_')[0]} | Zona: {target.split('_')[1].upper()} | Predicción: {round(pred_val, 1)} µg/m³ | Valor base: {round(base_val, 1)} µg/m³\n"
        f"Factores que AUMENTAN la concentración: {pos_str}\n"
        f"Factores que REDUCEN la concentración: {neg_str}\n\n"
        f"Genera un análisis ambiental directo y fluido para {period_es}, en 2 párrafos breves, explicando la influencia del tráfico, la inercia reciente y la meteorología.\n"
        f"Responde ÚNICAMENTE con un JSON con el formato: {{\"es\": \"texto en castellano\", \"eu\": \"texto en euskera\"}}"
    )

    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    try:
        import requests
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": groq_model,
                "messages": [
                    {"role": "system", "content": "Eres un meteorólogo y analista ambiental de Vitoria-Gasteiz. Tu tarea es generar explicaciones en lenguaje natural claro y conciso sobre la calidad del aire. No incluyas explicaciones de razonamiento ni etiquetas <think>. Devuelve únicamente el objeto JSON bilingüe ('es' y 'eu')."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3,
                "max_tokens": 1200
            },
            timeout=25
        )
        if response.status_code == 200:
            res_text = response.json()["choices"][0]["message"]["content"]
            import re
            cleaned_text = re.sub(r'<think>.*?</think>', '', res_text, flags=re.DOTALL).strip()
            json_match = re.search(r'\{.*\}', cleaned_text, re.DOTALL)
            if json_match:
                cleaned_text = json_match.group(0)
            parsed = json.loads(cleaned_text)
            if "es" in parsed and "eu" in parsed and len(parsed["es"]) > 30:
                return parsed
    except Exception as e:
        log(f"  [INFO] Groq API fallback activado: {e}")

    cont_name = target.split('_')[0]
    zone_name = target.split('_')[1].upper()

    es_text = (
        f"Para {period_es} se estima una concentración de {cont_name} de {round(pred_val, 1)} µg/m³ en la zona {zone_name}, "
        f"partiendo de una referencia de {round(base_val, 1)} µg/m³. "
        f"El repunte o mantenimiento de niveles responde principalmente a factores como {pos_str}.\n\n"
        f"En sentido contrario, elementos como {neg_str} ayudan a contener la acumulación atmosférica en el valle de Vitoria-Gasteiz."
    )

    eu_text = (
        f"{period_eu} {cont_name} kontzentrazioa {round(pred_val, 1)} µg/m³-koa izatea aurreikusten da {zone_name} eremuan, "
        f"{round(base_val, 1)} µg/m³-ko oinarritik abiatuta. "
        f"Joera horretan {pos_str} bezalako faktoreek eragiten dute bereziki.\n\n"
        f"Aldiz, {neg_str} bezalako aldagaiek kutsatzaileen metaketa mugatzen laguntzen dute Gasteizko haranean."
    )

    return {"es": es_text, "eu": eu_text}


def add_deterministic_ica(results: dict, horizon: int = 1):
    """Calcula el ICA con subíndices CAQI europeos normalizados.
    
    Fix auditoría #10: Reemplaza el Ridge entrenado al vuelo (sin validación)
    por un cálculo determinista con umbrales estándar europeos (CAQI).
    """
    # Importar umbrales desde config central
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import compute_ica_subindex
    
    try:
        for zone in ["zbe", "out"]:
            no2_key  = f"NO2_{zone}_d{horizon}"
            pm10_key = f"PM10_{zone}_d{horizon}"
            pm25_key = f"PM2.5_{zone}_d{horizon}"
            
            if no2_key not in results or pm10_key not in results or pm25_key not in results:
                continue
            
            pred_no2  = results[no2_key]["prediction"]
            pred_pm10 = results[pm10_key]["prediction"]
            pred_pm25 = results[pm25_key]["prediction"]
            
            # Calcular subíndices CAQI normalizados
            sub_no2  = compute_ica_subindex("NO2",   pred_no2)
            sub_pm10 = compute_ica_subindex("PM10",  pred_pm10)
            sub_pm25 = compute_ica_subindex("PM2.5", pred_pm25)
            
            # El ICA es el máximo de los subíndices (estándar CAQI)
            pred_ica = max(sub_no2, sub_pm10, sub_pm25)
            
            # También calcular para v1
            pred_no2_v1  = results[no2_key].get("prediction_v1", pred_no2)
            pred_pm10_v1 = results[pm10_key].get("prediction_v1", pred_pm10)
            pred_pm25_v1 = results[pm25_key].get("prediction_v1", pred_pm25)
            
            sub_no2_v1  = compute_ica_subindex("NO2",   pred_no2_v1)
            sub_pm10_v1 = compute_ica_subindex("PM10",  pred_pm10_v1)
            sub_pm25_v1 = compute_ica_subindex("PM2.5", pred_pm25_v1)
            pred_ica_v1 = max(sub_no2_v1, sub_pm10_v1, sub_pm25_v1)
            
            # El RMSE del ICA se deriva de sus intervalos (no de un factor 0.5
            # inventado): la incertidumbre es la del subíndice dominante.
            pollutant_results = [results[no2_key], results[pm10_key], results[pm25_key]]
            if all(r.get("lower") is not None and r.get("upper") is not None for r in pollutant_results):
                lower_ica = max(
                    compute_ica_subindex("NO2", results[no2_key]["lower"]),
                    compute_ica_subindex("PM10", results[pm10_key]["lower"]),
                    compute_ica_subindex("PM2.5", results[pm25_key]["lower"]),
                )
                upper_ica = max(
                    compute_ica_subindex("NO2", results[no2_key]["upper"]),
                    compute_ica_subindex("PM10", results[pm10_key]["upper"]),
                    compute_ica_subindex("PM2.5", results[pm25_key]["upper"]),
                )
                rmse_cv = max(upper_ica - pred_ica, pred_ica - lower_ica) / 1.645
                ica_lower = round(max(0, lower_ica), 2)
                ica_upper = round(upper_ica, 2)
                ica_interval_method = "derived_from_pollutant_intervals"
            else:
                rmse_cv = None
                ica_lower = None
                ica_upper = None
                ica_interval_method = "unavailable"
            
            results[f"ICA_{zone}_d{horizon}"] = {
                "prediction_v1": round(pred_ica_v1, 2),
                "prediction":    round(pred_ica, 2),
                "lower":         ica_lower,
                "upper":         ica_upper,
                "rmse_cv":       round(rmse_cv, 3) if rmse_cv is not None else None,
                "correction":    round(pred_ica - pred_ica_v1, 2),
                "method":        "deterministic_caqi",
                "model_version": results[no2_key].get("model_version", "v8"),
                "quality_gate":  results[no2_key].get("quality_gate", "legacy"),
                "interval_method": ica_interval_method,
                "foresight": {
                    "base_value": round(pred_ica, 2),
                    "positive_top": [],
                    "negative_top": [],
                    "narrative": {
                        "es": f"ICA calculado con subíndices CAQI: NO2={sub_no2:.0f}, PM10={sub_pm10:.0f}, PM2.5={sub_pm25:.0f}. "
                              f"Concentraciones: NO2={pred_no2:.1f}, PM10={pred_pm10:.1f}, PM2.5={pred_pm25:.1f} µg/m³.",
                        "eu": f"ICA CAQI azpi-indizeekin: NO2={sub_no2:.0f}, PM10={sub_pm10:.0f}, PM2.5={sub_pm25:.0f}."
                    }
                }
            }
    except Exception as e:
        log(f"  [WARN] Falló el cálculo del ICA determinista: {e}")


def extra_trees_local_contributions(model, X: pd.DataFrame):
    """Descomponemos la predicción de Extra Trees siguiendo cada árbol."""
    values = X.iloc[0].to_numpy(dtype=float)
    contributions = np.zeros(len(values), dtype=float)
    base_value = 0.0

    for estimator in model.estimators_:
        tree = estimator.tree_
        node = 0
        base_value += float(tree.value[node].reshape(-1)[0])

        while tree.feature[node] >= 0:
            feature_index = int(tree.feature[node])
            if values[feature_index] <= tree.threshold[node]:
                next_node = int(tree.children_left[node])
            else:
                next_node = int(tree.children_right[node])
            parent_value = float(tree.value[node].reshape(-1)[0])
            child_value = float(tree.value[next_node].reshape(-1)[0])
            contributions[feature_index] += child_value - parent_value
            node = next_node

    n_estimators = len(model.estimators_)
    return base_value / n_estimators, contributions / n_estimators


def ridge_local_contributions(model, X: pd.DataFrame):
    """Descomponemos Ridge/RidgeCV después de aplicar el escalado robusto entrenado."""
    scaler = model.named_steps["robustscaler"]
    ridge = model.named_steps.get("ridgecv") or model.named_steps["ridge"]
    scaled_values = scaler.transform(X)[0]
    contributions = scaled_values * np.asarray(ridge.coef_, dtype=float)
    base_value = float(np.asarray(ridge.intercept_).reshape(-1)[0])
    return base_value, contributions


# ??? 4. PREDECIR ??????????????????????????????????????????????????????????????
def predict(models: dict, row: pd.DataFrame, forecast_override: dict = None,
            pred_date: pd.Timestamp = None) -> dict:
    """
    Genera predicciones para los targets usando sus respectivas features.
    Si forecast_override tiene features meteorológicas reales, las sustituye en la fila.
    Usa medianas estacionales (del mes de pred_date) para imputar NaN.
    """
    results = {}

    # Determinar el mes de predicción para medianas estacionales
    pred_month = pred_date.month if pred_date is not None else datetime.now().month
    source_date_val = pd.to_datetime(row["date"].iloc[0], utc=True) if "date" in row.columns else None
    gv_day_d = load_gv_daily_on_date(source_date_val) if source_date_val is not None else {}
    if pred_date is not None:
        row = add_target_calendar_features(row, pred_date)

    # Aplicar pronóstico real y recalcular deltas/acumulados si está disponible
    if forecast_override:
        row = apply_forecast_to_row(row, forecast_override)

    for target, m in models.items():
        model    = m["model"]
        features = m["features"]
        medians  = m.get("medians", {})
        seasonal_medians = m.get("seasonal_medians", {})
        production_method = m.get("production_method", "lightgbm")
        prediction_mode = m.get("prediction_mode", "level")
        residual_scale = m.get("residual_scale", 1.0)
        weights = m.get(
            "weights", {"lightgbm": 1.0, "extra_trees": 0.0, "ridge": 0.0}
        )
        persistence_weight = m.get("persistence_weight", 1.0)
        extra_output = 0.0
        ridge_output = 0.0

        # Construir vector de entrada con las features del modelo
        missing_features = [f for f in features if f not in row.columns]
        if missing_features:
            log(f"  [WARN]  {target}: {len(missing_features)} features no encontradas en parquet")
            log(f"       Primeras: {missing_features[:5]}")

        # A2: Usar medianas ESTACIONALES del mes actual (no anuales)
        # Esto es crítico para NO2 que tiene estacionalidad 2x
        fill_values = get_seasonal_fill_values(features, medians, seasonal_medians, pred_month)

        # Contar features imputadas para diagnóstico
        X_raw = row.reindex(columns=features)
        n_nan = int(X_raw.isna().sum(axis=1).iloc[0])
        X = X_raw.fillna(fill_values).astype(float)
        current_col = current_air_column(target)
        baseline_val, baseline_source = resolve_current_air_baseline(
            row.iloc[0], current_col, fill_values, gv_day_d=gv_day_d
        )
        if baseline_source is not None and current_col in X.columns and pd.isna(X_raw.iloc[0][current_col]):
            # Alineamos la feature del día D con el respaldo usado para reconstruir el residuo.
            X.loc[X.index[0], current_col] = float(baseline_val)
            log(
                f"  [WARN] {target}: {current_col} ausente en el corte; "
                f"usamos baseline {baseline_source}={baseline_val:.2f}"
            )

        if production_method == "persistence":
            if baseline_val is None:
                raise RuntimeError(f"Falta {current_col} para la predicción de persistencia")
            pred = float(baseline_val)
            foresight = {
                "method": "persistence",
                "narrative": "La persistencia superó al modelo en el bloque final reservado.",
            }
        elif production_method == "ensemble":
            if baseline_val is None:
                raise RuntimeError(
                    f"Falta {current_col} para reconstruir la predicción del ensamblado"
                )
            model_output = float(model.predict(X)[0])
            extra_output = float(m["extra_model"].predict(X)[0])
            if m.get("ridge_model") is not None:
                ridge_output = float(m["ridge_model"].predict(X)[0])
            pred = (
                float(baseline_val)
                + weights["lightgbm"] * model_output
                + weights["extra_trees"] * extra_output
                + weights.get("ridge", 0.0) * ridge_output
            )
            if persistence_weight < 1.0:
                base_pred = float(baseline_val)
                pred = base_pred + persistence_weight * (pred - base_pred)
            foresight = None
        else:
            model_output = float(model.predict(X)[0])
            if prediction_mode == "residual":
                if baseline_val is None:
                    raise RuntimeError(
                        f"Falta {current_col} para reconstruir la predicción residual"
                    )
                pred = float(baseline_val) + residual_scale * model_output
            else:
                pred = model_output
            foresight = None
        pred = max(0.0, pred)  # los contaminantes no pueden ser negativos

        if n_nan > 0:
            log(f"  [INFO] {target}: {n_nan}/{len(features)} features imputadas con mediana mes {pred_month}")
        
        # Calcular SHAP / Feature Contributions
        if foresight is None:
            try:
                contribs = model.predict(X, pred_contrib=True)
                base_value = float(contribs[0, -1])
                if production_method == "ensemble":
                    extra_base, extra_contributions = extra_trees_local_contributions(
                        m["extra_model"], X
                    )
                    ridge_base, ridge_contributions = ridge_local_contributions(
                        m["ridge_model"], X
                    )
                    base_value = (
                        float(baseline_val)
                        + weights["lightgbm"] * base_value
                        + weights["extra_trees"] * extra_base
                        + weights.get("ridge", 0.0) * ridge_base
                    )
                    feature_contributions = (
                        weights["lightgbm"] * contribs[0, :-1]
                        + weights["extra_trees"] * extra_contributions
                        + weights.get("ridge", 0.0) * ridge_contributions
                    )
                    if persistence_weight < 1.0:
                        base_pred = float(baseline_val)
                        base_value = base_pred + persistence_weight * (base_value - base_pred)
                        feature_contributions = persistence_weight * feature_contributions
                elif prediction_mode == "residual":
                    base_value = (
                        float(baseline_val) + residual_scale * base_value
                    )
                    feature_contributions = residual_scale * contribs[0, :-1]
                else:
                    feature_contributions = contribs[0, :-1]
                feats_impact = list(zip(features, feature_contributions))
                # Ordenar por magnitud de impacto
                feats_impact.sort(key=lambda x: abs(x[1]), reverse=True)

                # Asegurarnos de tener al menos las top features para el gráfico
                positive_feats = [f for f in feats_impact if f[1] >= 0]
                negative_feats = [f for f in feats_impact if f[1] < 0]

                # Si no hay ninguna negativa, incluimos las más cercanas a cero
                if not negative_feats:
                    negative_feats = [f for f in feats_impact if f[1] <= 0]

                # Generar narrativa para todos los targets
                narrative = generate_llm_narrative(target, pred, base_value, positive_feats, negative_feats)

                foresight = {
                    "base_value": round(float(base_value), 2),
                    "positive_top": [{"feature": str(f[0]), "value": round(float(f[1]), 2)} for f in positive_feats[:5]],
                    "negative_top": [{"feature": str(f[0]), "value": round(float(f[1]), 2)} for f in negative_feats[:5]],
                    "narrative": narrative,
                    "explanation_method": (
                        "weighted_additive_components"
                        if production_method == "ensemble"
                        else "lightgbm_contributions"
                    ),
                }
            except Exception as e:
                foresight = {"error": str(e)}

        rmse_cv = m.get("test_persistence_rmse") if production_method == "persistence" else m.get("cv_rmse")
        if rmse_cv is None:
            rmse_cv = CV_RMSE.get(target)
        lower_rel = m.get("interval_lower_relative_90")
        upper_rel = m.get("interval_upper_relative_90")
        relative_half = m.get("interval_relative_half_width_90")
        min_abs_half = float(m.get("interval_min_abs_90", 1.0))

        if lower_rel is not None and upper_rel is not None:
            scale = max(abs(pred), 2.0)
            lower_half = max(float(lower_rel) * scale, min_abs_half)
            upper_half = max(float(upper_rel) * scale, min_abs_half)
            interval_method = "asymmetric_normalized_conformal_90"
        elif relative_half is not None:
            half = max(float(relative_half) * max(abs(pred), 1.0), min_abs_half)
            lower_half = half
            upper_half = half
            interval_method = "conformal_relative_90"
        elif rmse_cv is not None and rmse_cv > 0:
            half = float(m.get("interval_half_width_90", 1.645 * rmse_cv))
            lower_half = half
            upper_half = half
            interval_method = m.get("interval_method", "normal_rmse_approximation")
        else:
            lower_half = None
            upper_half = None
            interval_method = "unavailable"
        results[target] = {
            "prediction": round(pred, 2),
            "lower":      round(max(0.0, pred - lower_half), 2) if lower_half is not None else None,
            "upper":      round(pred + upper_half, 2) if upper_half is not None else None,
            "rmse_cv":    rmse_cv,
            "method":     production_method,
            "prediction_mode": prediction_mode,
            "model_version": m.get("model_version", "v8"),
            "quality_gate": m.get("quality_gate", "legacy"),
            "skill_vs_persistence": m.get("cv_skill_vs_persistence"),
            "interval_method": interval_method,
            "baseline_imputed": baseline_source is not None,
            "baseline_source": baseline_source or current_col,
            "foresight":  foresight
        }

    # Añadir el ICA calculado de manera determinista en base a los contaminantes base
    for horizon in HORIZONS:
        add_deterministic_ica(results, horizon)

    return results


# ??? 5. MOSTRAR RESULTADOS ????????????????????????????????????????????????????
def print_results(results: dict, pred_date: pd.Timestamp, with_forecast: bool):
    section(f"Predicciones para {pred_date.date()}")

    log(f"  {'Contaminante':<12} {'Zona':<6} {'Pred':>8} {'IC 90%':>18}  {'Alerta'}")
    log(f"  {'-'*12} {'-'*6} {'-'*8} {'-'*18}  {'-'*8}")

    for cont in ["NO2", "PM10", "PM2.5", "ICA"]:
        meta = META[cont]
        log()
        for zone in ["zbe", "out"]:
            key = f"{cont}_{zone}_d1"
            if key not in results:
                continue
            r = results[key]
            pred  = r["prediction"]
            lower = r["lower"]
            upper = r["upper"]
            alert = "[WARN]  ALERTA" if pred >= meta["alert"] else "[OK]  OK"
            zone_label = "ZBE" if zone == "zbe" else "OUT"
            interval_txt = f"[{lower:.1f} - {upper:.1f}]" if lower is not None and upper is not None else "[N/D]"
            log(f"  {meta['label']:<12} {zone_label:<6} {pred:>7.2f} {meta['unit']}  "
                f"{interval_txt}  {alert}")

    log(f"\n  D+2 · {pred_date.date() + pd.Timedelta(days=1)}")
    for cont in ["NO2", "PM10", "PM2.5", "ICA"]:
        meta = META[cont]
        for zone in ["zbe", "out"]:
            key = f"{cont}_{zone}_d2"
            if key not in results:
                continue
            result = results[key]
            alert = "[WARN] ALERTA" if result["prediction"] >= meta["alert"] else "[OK] OK"
            zone_label = "ZBE" if zone == "zbe" else "OUT"
            interval_txt = (
                f"[{result['lower']:.1f} - {result['upper']:.1f}]"
                if result.get("lower") is not None and result.get("upper") is not None
                else "[N/D]"
            )
            log(
                f"  {meta['label']:<12} {zone_label:<6} {result['prediction']:>7.2f} {meta['unit']}  "
                f"{interval_txt}  {alert}"
            )

    log()
    interval_methods = {result.get("interval_method", "aproximación normal") for result in results.values()}
    log(f"  Intervalo 90%: {', '.join(sorted(interval_methods))}")
    methods = {result.get("method", "lightgbm") for result in results.values()}
    method_label = ", ".join(sorted(methods))
    log(f"  Método de producción: {method_label}")
    source = "pron?stico Open-Meteo real" if with_forecast else "proxy hist?rico (parquet)"
    log(f"  Meteorolog?a d1: {source}")
    log("  Selección: prueba temporal reservada + gap de un día")


def _history_entry_priority(item: dict) -> tuple[int, int, str]:
    """Calcula la prioridad de una entrada del historial para deduplicación."""
    pred_date_str = item.get("prediction_date", "")
    avail = item.get("available_at") or item.get("generated_at")
    on_time = False
    valid_source = False
    try:
        pred_ts = pd.Timestamp(pred_date_str)
        pred_utc = pred_ts.tz_localize("UTC") if pred_ts.tzinfo is None else pred_ts.tz_convert("UTC")
        if avail:
            avail_ts = pd.Timestamp(avail)
            avail_utc = avail_ts.tz_localize("UTC") if avail_ts.tzinfo is None else avail_ts.tz_convert("UTC")
            on_time = bool(avail_utc < pred_utc)
        expected_source = (pred_ts - pd.Timedelta(days=1)).date().isoformat()
        valid_source = item.get("source_date") == expected_source
    except Exception:
        on_time = False
        valid_source = False

    return (1 if on_time else 0, 1 if valid_source else 0, str(item.get("generated_at", "")))


def dedupe_prediction_history(history: list[dict], max_days: int = 180) -> list[dict]:
    """Deduplica el historial priorizando emisiones previas a prediction_date 00:00 UTC."""
    deduped = {}
    # Conservamos siempre la emisión previa a medianoche UTC frente a reejecuciones diurnas.
    for item in history:
        if not isinstance(item, dict):
            continue
        key = (item.get("prediction_date", ""), item.get("run_type", "production"))
        previous = deduped.get(key)
        if previous is None or _history_entry_priority(item) > _history_entry_priority(previous):
            deduped[key] = item
    return sorted(
        deduped.values(),
        key=lambda x: (x.get("prediction_date", ""), x.get("generated_at", "")),
    )[-max_days:]


# ??? 6. GUARDAR JSON ??????????????????????????????????????????????????????????
def save_json(results: dict, pred_date: pd.Timestamp, run_type: str = "production",
              source_date: pd.Timestamp = None, weather_source: str = "proxy"):
    out = {
        "prediction_date": pred_date.date().isoformat(),
        "prediction_dates": {
            f"d{horizon}": (pred_date + pd.Timedelta(days=horizon - 1)).date().isoformat()
            for horizon in HORIZONS
        },
        "forecast_horizons_days": list(HORIZONS),
        "generated_at":    datetime.now(timezone.utc).isoformat(),
        "model_version":   "forecast_v10" if any(
            value.get("model_version") == "forecast_v10" for value in results.values()
        ) else "v8",
        "run_type":        run_type,
        "source_date":     source_date.date().isoformat() if source_date is not None else None,
        "weather_source":  weather_source,
        "targets": results,
    }

    if run_type == "backtest":
        backtest_dir = PROCESSED_DIR / "backtests"
        backtest_dir.mkdir(exist_ok=True)
        out_path = backtest_dir / f"prediction_{pred_date.date().isoformat()}.json"
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"\n  [OK] Backtest guardado fuera del histórico operativo: {out_path}")
        return out

    out_path = PROCESSED_DIR / "predictions_latest.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"\n  [OK] JSON guardado: {out_path}")

    # Persistimos el historial evitando que reejecuciones tardías sobrescriban emisiones nocturnas.
    history_path = PROCESSED_DIR / "predictions_history.json"
    try:
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        else:
            history = []

        entry = {
            "prediction_date": pred_date.date().isoformat(),
            "prediction_dates": {
                f"d{horizon}": (pred_date + pd.Timedelta(days=horizon - 1)).date().isoformat()
                for horizon in HORIZONS
            },
            "generated_at": out["generated_at"],
            "source_date": source_date.date().isoformat() if source_date is not None else None,
            "run_type": "production",
            "predictions": {k: round(v["prediction"], 2) for k, v in results.items()}
        }
        history.append(entry)
        history = dedupe_prediction_history(history, max_days=180)

        history_path.write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        log(f"  [OK] Historial actualizado: {history_path} ({len(history)} entradas)")
    except Exception as e:
        log(f"  [WARN] No se pudo actualizar el historial de predicciones: {e}")

    return out


# ??? MAIN ?????????????????????????????????????????????????????????????????????
def main():
    global QUIET
    with_forecast = "--with-forecast" in sys.argv
    json_only     = "--json"          in sys.argv
    QUIET = json_only
    publish_date  = "--publish-date"  in sys.argv
    date_arg      = next((sys.argv[i+1] for i, a in enumerate(sys.argv)
                          if a == "--date" and i+1 < len(sys.argv)), None)

    if not json_only:
        meteo_desc = "Open-Meteo real" if with_forecast else "proxy histórico"
        log("=" * 65)
        log("  PREDICT - Vitoria Air Quality")
        log(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        log("  Modelo: forecast v10 validado · horizontes D+1 y D+2")
        log(f"  Meteorología D+1/D+2: {meteo_desc}")
        log("=" * 65)

    # 1. Cargar modelos
    if not json_only:
        section("1. Cargando modelos operativos")
    models = load_models()

    # 2. Fila de predicción
    target_date = pd.Timestamp(date_arg) if date_arg else None
    if not json_only:
        section("2. Preparando fila de predicción")
    row, pred_date = load_prediction_row(target_date)

    # 3. Pronóstico meteorológico (opcional)
    forecast_override = {}
    if with_forecast:
        if not json_only:
            section("3. Descargando pronóstico Open-Meteo")
        forecast_override = fetch_forecasts(pred_date)
        if not date_arg:
            save_forecast_snapshots(pred_date, forecast_override)

    # 4. Predecir (pasando forecast_override para recalcular acumulados y deltas)
    results = predict(models, row, forecast_override=forecast_override, pred_date=pred_date)

    # El meta-modelo v2 se retiró: fue entrenado con otro modelo base y sus
    # residuos no son compatibles con forecast v10.

    # 5. Mostrar o volcar JSON
    run_type = "production" if publish_date or not date_arg else "backtest"
    source_date = row["date"].iloc[0]
    if not with_forecast:
        weather_source = "proxy"
    elif forecast_override:
        weather_source = "open-meteo"
    else:
        weather_source = "fallback"
    if json_only:
        out = save_json(results, pred_date, run_type, source_date, weather_source)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print_results(results, pred_date, with_forecast=bool(forecast_override))
        save_json(results, pred_date, run_type, source_date, weather_source)

        log()
        log("=" * 65)
        log("  [OK] PREDICCI?N COMPLETADA")
        log("=" * 65)


if __name__ == "__main__":
    main()
