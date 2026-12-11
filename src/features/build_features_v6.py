"""
build_features_v6.py
====================
Construimos el dataset diario de entrenamiento y predicción para Vitoria-Gasteiz.

Incluye el corte operativo local (22:00 Europe/Madrid) para el día D, historia
completa de 24 h para los rezagos y medias móviles (D-1 en adelante), señales
intradía al cierre de las 22:00, control de calidad con fecha de inicio (since),
agregados meteorológicos consistentes en m/s y pronósticos históricos reales.
"""

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (  # noqa: E402
    CONTAMINANTS,
    CUTOFF_HOUR_LOCAL,
    HDD_BASE_TEMP,
    KMH_TO_MS,
    LATITUDE,
    LONGITUDE,
    MIN_VALID_HOURS_DAY,
    OUT_STATIONS,
    TIMEZONE,
    ZBE_DATE,
    ZBE_STATIONS,
    localize_madrid_to_utc,
)
from features.weather_forecast_features import circular_mean_deg  # noqa: E402

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).parent.parent.parent
AIR_DIR = ROOT_DIR / "data" / "raw" / "air"
TRAFFIC_DIR = ROOT_DIR / "data" / "raw" / "traffic"
WEATHER_DIR = ROOT_DIR / "data" / "raw" / "weather"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
AIR_CLEAN_PATH = PROCESSED_DIR / "air_clean_hourly.parquet"
FORECAST_HISTORY_PATH = PROCESSED_DIR / "weather_forecast_history.jsonl"
QC_PATH = ROOT_DIR / "models" / "station_qc.json"
GV_PATH = PROCESSED_DIR / "gv_daily.csv"

MIN_AIR_HOURS = MIN_VALID_HOURS_DAY
CUTOFF_TIMEZONE = TIMEZONE

TARGETS = [f"{c}_{g}" for c in CONTAMINANTS for g in ["zbe", "out"]]
BASE_CONTAMINANTS = ["NO2", "PM10", "PM2.5"]
HORIZON_DAYS = 3
LAG_DAYS = [1, 2, 3, 7, 14, 30]
ROLLING_WINS = [3, 7, 14, 30]

FORECAST_VARS = [
    "temperature_2m", "precipitation", "rain", "snowfall",
    "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
    "cloud_cover", "relative_humidity_2m", "boundary_layer_height",
    "weather_code", "sunshine_duration",
    "pressure_msl", "vapour_pressure_deficit", "shortwave_radiation",
]


def log(msg=""):
    print(msg)


def section(title):
    log()
    log("=" * 65)
    log(f"  {title}")
    log("=" * 65)


def subsection(title):
    log()
    log(f"- {title} " + "-" * max(0, 58 - len(title)))


def load_qc_config() -> tuple[set, dict]:
    """Cargamos pares excluidos y factores de corrección del QC."""
    if not QC_PATH.exists():
        return set(), {}
    try:
        payload = json.loads(QC_PATH.read_text(encoding="utf-8"))
        return set(payload.get("excluded", [])), payload.get("flags", {})
    except Exception as exc:
        log(f"  [WARN] No se pudo leer station_qc.json: {exc}")
        return set(), {}


def load_csvs(directory: Path, pattern: str, ts_col: str, dtype: dict | None = None) -> pd.DataFrame:
    """Leemos y concatenamos CSVs ordenados cronológicamente en UTC."""
    files = sorted(directory.glob(pattern))
    if not files:
        log(f"  [WARN] Sin archivos '{pattern}' en {directory}")
        return pd.DataFrame(columns=[ts_col])
    frames = []
    for file_path in files:
        log(f"  Leyendo {file_path.name} ({file_path.stat().st_size / 1024 / 1024:.1f} MB)...")
        frames.append(pd.read_csv(file_path, dtype=dtype, low_memory=False))
    df = pd.concat(frames, ignore_index=True)

    # Normalizamos filas heredadas sin marca utc_v2 por si se ejecuta sin ingesta previa.
    if "tz_schema" in df.columns:
        legacy_mask = df["tz_schema"].fillna("") != "utc_v2"
    elif ts_col in {"timestamp", "start_date"} and not df.empty:
        legacy_mask = pd.Series(True, index=df.index)
    else:
        legacy_mask = pd.Series(False, index=df.index)

    if legacy_mask.any() and ts_col in df.columns:
        fixed = localize_madrid_to_utc(df.loc[legacy_mask, ts_col], strip_existing_tz=True)
        parsed = pd.to_datetime(df[ts_col], utc=True, format="mixed", errors="coerce")
        parsed.loc[legacy_mask] = fixed
        df[ts_col] = parsed
    else:
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True, format="mixed", errors="coerce")

    return df.dropna(subset=[ts_col]).sort_values(ts_col).reset_index(drop=True)


def apply_local_cutoff(df: pd.DataFrame, ts_col: str, cutoff_hour: int | None) -> pd.DataFrame:
    """Conservamos observaciones anteriores a la hora local de corte y anotamos su fecha civil."""
    local_time = df[ts_col].dt.tz_convert(CUTOFF_TIMEZONE)
    result = df.copy()
    result["date"] = local_time.dt.normalize().dt.tz_localize(None).dt.tz_localize("UTC")
    result["local_hour"] = local_time.dt.hour
    if cutoff_hour is not None:
        result = result[result["local_hour"] < cutoff_hour].copy()
    return result


def _get_spanish_pv_holidays(years: list[int]) -> holidays.HolidayBase | set:
    """Devolvemos el calendario oficial de festivos de Vitoria-Gasteiz."""
    try:
        es_holidays = holidays.Spain(years=years, subdiv="PV")
        for year in years:
            es_holidays[f"{year}-04-28"] = "San Prudencio"
            es_holidays[f"{year}-08-05"] = "Virgen Blanca"
        return es_holidays
    except Exception:
        try:
            return holidays.Spain(years=years)
        except Exception:
            return set()


def _apply_qc_from_since(station_daily: pd.DataFrame) -> pd.DataFrame:
    """Aplicamos la corrección QC solo desde la fecha `since` para no alterar el pasado."""
    qc_excluded, qc_flags = load_qc_config()
    if not qc_excluded:
        return station_daily

    station_daily = station_daily.copy()
    station_daily["_qc_key"] = (
        station_daily["estacion"]
        + "_"
        + station_daily["contaminante"].str.replace("PM2.5", "PM25", regex=False)
    )
    drop_mask = pd.Series(False, index=station_daily.index)
    corrected = 0
    dropped = 0
    for key in qc_excluded:
        info = qc_flags.get(key, {})
        since_str = info.get("since")
        since_ts = pd.Timestamp(since_str, tz="UTC") if since_str else ZBE_DATE
        mask = (station_daily["_qc_key"] == key) & (station_daily["date"] >= since_ts)
        factor = info.get("shift_factor")
        if factor is not None and factor > 0:
            station_daily.loc[mask, "valor"] = station_daily.loc[mask, "valor"] / float(factor)
            corrected += int(mask.sum())
        else:
            drop_mask |= mask
            dropped += int(mask.sum())

    station_daily = station_daily[~drop_mask].drop(columns="_qc_key")
    log(f"  QC estaciones  : {corrected} filas corregidas (desde since), {dropped} descartadas")
    log(f"                   {', '.join(sorted(qc_excluded))}")
    return station_daily


def _compute_intraday_air_features(
    df_hourly: pd.DataFrame, station_daily: pd.DataFrame, cutoff_hour: int
) -> pd.DataFrame:
    """Extraemos señales vespertinas y de pendiente intradía antes del corte de las 22:00."""
    # Aplicamos el mismo QC multiplicativo desde `since` sobre las horas del contaminante.
    qc_excluded, qc_flags = load_qc_config()
    hourly = df_hourly[df_hourly["contaminante"].isin(BASE_CONTAMINANTS)].copy()
    if qc_excluded:
        hourly["_qc_key"] = (
            hourly["estacion"]
            + "_"
            + hourly["contaminante"].str.replace("PM2.5", "PM25", regex=False)
        )
        for key in qc_excluded:
            info = qc_flags.get(key, {})
            since_str = info.get("since")
            since_ts = pd.Timestamp(since_str, tz="UTC") if since_str else ZBE_DATE
            mask = (hourly["_qc_key"] == key) & (hourly["date"] >= since_ts)
            factor = info.get("shift_factor")
            if factor is not None and factor > 0:
                hourly.loc[mask, "valor"] = hourly.loc[mask, "valor"] / float(factor)
            else:
                hourly.loc[mask, "valor"] = np.nan

    # Filtramos pares estación-día sin cobertura diaria mínima.
    valid_pairs = station_daily.loc[
        station_daily["valid_hours"] >= MIN_AIR_HOURS, ["date", "estacion", "contaminante"]
    ]
    hourly = hourly.merge(valid_pairs, on=["date", "estacion", "contaminante"], how="inner")

    zone_map = {s: "zbe" for s in ZBE_STATIONS}
    zone_map.update({s: "out" for s in OUT_STATIONS})
    hourly["zone"] = hourly["estacion"].map(zone_map)
    hourly = hourly.dropna(subset=["zone"])

    evening_mask = hourly["local_hour"].isin([19, 20, 21])
    late_mask = hourly["local_hour"].isin([18, 19, 20, 21])
    midday_mask = hourly["local_hour"].isin([12, 13, 14, 15, 16])

    evening_mean = (
        hourly.loc[evening_mask]
        .groupby(["date", "zone", "contaminante"])["valor"]
        .mean()
        .rename("evening_3h")
    )
    late_mean = (
        hourly.loc[late_mask]
        .groupby(["date", "zone", "contaminante"])["valor"]
        .mean()
    )
    midday_mean = (
        hourly.loc[midday_mask]
        .groupby(["date", "zone", "contaminante"])["valor"]
        .mean()
    )
    slope = (late_mean - midday_mean).rename("intraday_slope")

    combined = pd.concat([evening_mean, slope], axis=1).reset_index()
    combined["prefix"] = combined["contaminante"] + "_" + combined["zone"]

    wide_ev = combined.pivot(index="date", columns="prefix", values="evening_3h")
    wide_ev.columns = [f"{col}_evening_3h" for col in wide_ev.columns]

    wide_sl = combined.pivot(index="date", columns="prefix", values="intraday_slope")
    wide_sl.columns = [f"{col}_intraday_slope" for col in wide_sl.columns]

    out = pd.concat([wide_ev, wide_sl], axis=1).reset_index()
    out["date"] = pd.to_datetime(out["date"], utc=True)
    return out


# -- 1. AIRE ------------------------------------------------------------------
def load_air_daily(cutoff_hour: int | None = None) -> pd.DataFrame:
    section("1. Calidad del aire -> media diaria por grupo ZBE / OUT")

    if not AIR_CLEAN_PATH.exists():
        raise FileNotFoundError(
            f"No existe {AIR_CLEAN_PATH}. Ejecuta src/transformation/prepare_air_clean.py"
        )
    df = pd.read_parquet(AIR_CLEAN_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df = df[df["contaminante"].isin(CONTAMINANTS)].copy()
    log(f"  Filas brutas    : {len(df):,}")
    log(f"  Estaciones      : {sorted(df['estacion'].unique())}")

    df = apply_local_cutoff(df, "timestamp", cutoff_hour)
    if cutoff_hour is not None:
        log(f"  Corte operativo: antes de las {cutoff_hour:02d}:00 locales")
    df["valid_hour"] = df.get("valid_hour", df["valor"].notna()).astype(bool)

    station_daily = (
        df.groupby(["date", "estacion", "contaminante"])
        .agg(valor=("valor", "mean"), valid_hours=("valid_hour", "sum"))
        .reset_index()
    )
    station_daily.loc[station_daily["valid_hours"] < MIN_AIR_HOURS, "valor"] = np.nan
    station_daily = _apply_qc_from_since(station_daily)

    frames = []
    for zone, stations in (("zbe", ZBE_STATIONS), ("out", OUT_STATIONS)):
        df_zone = station_daily[station_daily["estacion"].isin(stations)]
        daily_zone = (
            df_zone.groupby(["date", "contaminante"])["valor"]
            .mean()
            .unstack("contaminante")
            .reset_index()
        )
        daily_zone.columns = ["date"] + [f"{c}_{zone}" for c in daily_zone.columns[1:]]
        frames.append(daily_zone)

    daily = frames[0].merge(frames[1], on="date", how="outer")
    for t in TARGETS:
        if t not in daily.columns:
            log(f"  [WARN]  Target '{t}' no encontrado - rellenando con NaN")
            daily[t] = np.nan

    daily["date"] = pd.to_datetime(daily["date"], utc=True)

    # Contamos estaciones físicas distintas activas (>= 18 h en algún contaminante base).
    valid_stations = station_daily[
        station_daily["contaminante"].isin(BASE_CONTAMINANTS)
        & (station_daily["valid_hours"] >= MIN_AIR_HOURS)
    ]
    for group_name, stations in {"zbe": ZBE_STATIONS, "out": OUT_STATIONS}.items():
        group_coverage = (
            valid_stations[valid_stations["estacion"].isin(stations)]
            .groupby("date")["estacion"]
            .nunique()
            .rename(f"air_stations_valid_{group_name}")
            .reset_index()
        )
        daily = daily.merge(group_coverage, on="date", how="left")
        daily[f"air_stations_valid_{group_name}"] = (
            daily[f"air_stations_valid_{group_name}"].fillna(0).astype(float)
        )

    # Añadimos señales intradía al corte de las 22:00.
    if cutoff_hour is not None:
        intraday = _compute_intraday_air_features(df, station_daily, cutoff_hour)
        daily = daily.merge(intraday, on="date", how="left")
        for base in BASE_CONTAMINANTS:
            for zone in ("zbe", "out"):
                prefix = f"{base}_{zone}"
                ev_col = f"{prefix}_evening_3h"
                if ev_col in daily.columns and prefix in daily.columns:
                    daily[f"{prefix}_evening_ratio"] = daily[ev_col] - daily[prefix]

    subsection("Verificación pre/post ZBE por grupo")
    pre = daily[daily["date"] < ZBE_DATE]
    post = daily[daily["date"] >= ZBE_DATE]
    log(f"  {'Contaminante':<15} {'pre':>10} {'post':>10} {'cambio':>8}")
    log(f"  {'-' * 15} {'-' * 10} {'-' * 10} {'-' * 8}")
    for cont in CONTAMINANTS:
        for grp in ["zbe", "out"]:
            col = f"{cont}_{grp}"
            if col in daily.columns:
                pre_m = pre[col].mean()
                post_m = post[col].mean()
                chg = (post_m - pre_m) / pre_m * 100 if pre_m > 0 else 0
                arrow = "v" if chg < 0 else "^"
                log(f"  {col:<15} {pre_m:>10.2f} {post_m:>10.2f} {chg:>+7.1f}% {arrow}")

    return daily.sort_values("date").reset_index(drop=True)


# -- 2. TRÁFICO ---------------------------------------------------------------
def _load_zbe_traffic_sensors() -> set[str]:
    """Identificamos sensores en torno al anillo central/ZBE a partir de sus coordenadas."""
    sensors_path = TRAFFIC_DIR / "sensors.csv"
    if not sensors_path.exists():
        return set()
    try:
        sensors = pd.read_csv(sensors_path, dtype={"code": str})
        lat = pd.to_numeric(sensors["lat"], errors="coerce")
        lon = pd.to_numeric(sensors["lon"], errors="coerce")
        # Radio aproximado de 1.1 km alrededor del centro de la ZBE (42.8487, -2.6701).
        dlat = (lat - 42.8487) * 111.0
        dlon = (lon - (-2.6701)) * 81.5
        dist_km = np.sqrt(dlat ** 2 + dlon ** 2)
        return set(sensors.loc[dist_km <= 1.1, "code"].astype(str))
    except Exception:
        return set()


def load_traffic_daily(cutoff_hour: int | None = None) -> pd.DataFrame:
    section("2. Tráfico -> agregado diario + cobertura horaria")

    df = load_csvs(TRAFFIC_DIR, "trafico_[0-9]*.csv", "start_date", dtype={"code": str})
    df = apply_local_cutoff(df, "start_date", cutoff_hour)
    df["code"] = df["code"].astype(str)

    # Agregamos primero por hora global para medir la cobertura horaria real del día.
    hourly_totals = (
        df.groupby(["date", "local_hour"], as_index=False)
        .agg(
            hour_volume=("volume", "sum"),
            hour_occupancy=("occupancy", "mean"),
            hour_load=("load", "mean"),
            hour_sensors=("code", "nunique"),
        )
    )
    daily = (
        hourly_totals.groupby("date", as_index=False)
        .agg(
            traffic_volume=("hour_volume", "sum"),
            traffic_occupancy=("hour_occupancy", "mean"),
            traffic_load=("hour_load", "mean"),
            traffic_sensors=("hour_sensors", "mean"),
            traffic_hours=("local_hour", "nunique"),
        )
    )

    # Separamos el flujo medio por sensor y el entorno central ZBE.
    zbe_codes = _load_zbe_traffic_sensors()
    if zbe_codes:
        zbe_df = df[df["code"].isin(zbe_codes)]
        zbe_daily = (
            zbe_df.groupby("date", as_index=False)
            .agg(traffic_zbe_volume=("volume", "sum"), traffic_zbe_sensors=("code", "nunique"))
        )
        daily = daily.merge(zbe_daily, on="date", how="left")
        daily["traffic_zbe_vol_per_sensor"] = (
            daily["traffic_zbe_volume"] / daily["traffic_zbe_sensors"].replace(0, np.nan)
        )
        daily = daily.drop(columns=["traffic_zbe_volume", "traffic_zbe_sensors"])

    daily["traffic_vol_per_sensor"] = (
        daily["traffic_volume"] / daily["traffic_sensors"].replace(0, np.nan)
    )

    # Descartamos días parciales (< 18 h) como la hora residual de medianoche.
    partial_mask = daily["traffic_hours"] < MIN_VALID_HOURS_DAY
    if partial_mask.any():
        log(f"  [QC] Tráfico: {int(partial_mask.sum())} días parciales (<{MIN_VALID_HOURS_DAY}h) anulados a NaN")
        cols_to_null = [
            c for c in daily.columns if c.startswith("traffic_") and c != "traffic_hours"
        ]
        daily.loc[partial_mask, cols_to_null] = np.nan

    daily["date"] = pd.to_datetime(daily["date"], utc=True)
    log(f"  Días con datos de tráfico válidos: {int((~partial_mask).sum()):,}")
    return daily.sort_values("date").reset_index(drop=True)


def add_expected_traffic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculamos el tráfico esperado futuro sobre el calendario continuo (sin huecos en día D)."""
    subsection("Calculando proxy de tráfico futuro (pre-ZBE y ventana móvil 365d + festivos)")

    work = df.sort_values("date").reset_index(drop=True)
    full_dates = pd.date_range(
        work["date"].min(),
        work["date"].max() + pd.Timedelta(days=HORIZON_DAYS),
        freq="D",
        tz="UTC",
    )
    years = sorted({int(d.year) for d in full_dates})
    es_holidays = _get_spanish_pv_holidays(years)
    holiday_dates = {d.date() for d in full_dates if d.date() in es_holidays}

    cal = pd.DataFrame({"date": full_dates})
    cal["dow"] = cal["date"].dt.dayofweek
    cal["is_holiday"] = cal["date"].dt.date.isin(holiday_dates)
    # En días festivos proyectamos con perfil de domingo (dow=6).
    cal["eff_dow"] = np.where(cal["is_holiday"], 6, cal["dow"])
    cal["day_of_year"] = cal["date"].dt.dayofyear
    cal["month"] = cal["date"].dt.month

    traf_cols = ["date", "traffic_volume", "traffic_occupancy", "traffic_vol_per_sensor"]
    traf_cols = [c for c in traf_cols if c in work.columns]
    cal = cal.merge(work[traf_cols], on="date", how="left")

    pre_zbe = cal[(cal["date"] < ZBE_DATE) & cal["traffic_volume"].notna()]
    if pre_zbe.empty:
        pre_zbe = cal[cal["traffic_volume"].notna()]

    traffic_lookup = {}
    for dow in range(7):
        for doy in range(1, 367):
            doy_diff = (pre_zbe["day_of_year"] - doy).abs()
            doy_diff = np.minimum(doy_diff, 365 - doy_diff)
            subset = pre_zbe[(pre_zbe["eff_dow"] == dow) & (doy_diff <= 15)]
            if len(subset) > 0:
                traffic_lookup[(dow, doy)] = {
                    "volume": float(subset["traffic_volume"].mean()),
                    "occupancy": float(subset["traffic_occupancy"].mean()),
                }

    monthly_base = pre_zbe.groupby("month").agg(
        monthly_volume=("traffic_volume", "mean"),
        monthly_occupancy=("traffic_occupancy", "mean"),
    ).reset_index()

    expected_by_date = {}
    for _, row_c in cal.iterrows():
        dt = row_c["date"]
        lookup_val = traffic_lookup.get((int(row_c["eff_dow"]), int(row_c["day_of_year"])), {})
        monthly_val = monthly_base[monthly_base["month"] == int(row_c["month"])]
        vol = lookup_val.get("volume", np.nan)
        occ = lookup_val.get("occupancy", np.nan)
        if not monthly_val.empty:
            m_vol = float(monthly_val["monthly_volume"].iloc[0])
            m_occ = float(monthly_val["monthly_occupancy"].iloc[0])
            if not np.isnan(vol):
                vol = 0.7 * vol + 0.3 * m_vol
                occ = 0.7 * occ + 0.3 * m_occ
            else:
                vol, occ = m_vol, m_occ
        expected_by_date[dt] = (vol, occ)

    for h in range(1, HORIZON_DAYS + 1):
        future_dates = work["date"] + pd.Timedelta(days=h)
        work[f"exp_traffic_volume_d{h}"] = future_dates.map(
            lambda d: expected_by_date.get(d, (np.nan, np.nan))[0]
        )
        work[f"exp_traffic_occupancy_d{h}"] = future_dates.map(
            lambda d: expected_by_date.get(d, (np.nan, np.nan))[1]
        )

    # Variante con ventana móvil de 365 días sin fuga, ajustada por festivos y sensores.
    cal_dates = cal["date"]
    eff_dow_v = cal["eff_dow"].to_numpy()
    doy_v = cal["day_of_year"].to_numpy()
    vol_v = cal["traffic_volume"].to_numpy(dtype=float)
    occ_v = cal["traffic_occupancy"].to_numpy(dtype=float)
    vps_v = (
        cal["traffic_vol_per_sensor"].to_numpy(dtype=float)
        if "traffic_vol_per_sensor" in cal.columns
        else np.full(len(cal), np.nan)
    )
    date_to_idx = {d: i for i, d in enumerate(cal_dates)}

    def recent_expected(source_date: pd.Timestamp, horizon: int) -> tuple[float, float, float]:
        idx = date_to_idx[source_date]
        target_date = source_date + pd.Timedelta(days=horizon)
        t_idx = date_to_idx[target_date]
        target_dow = int(eff_dow_v[t_idx])
        target_doy = int(doy_v[t_idx])
        start = max(0, idx - 364)
        sl = slice(start, idx + 1)
        w_dow = eff_dow_v[sl]
        w_doy = doy_v[sl]
        w_vol = vol_v[sl]
        w_occ = occ_v[sl]
        w_vps = vps_v[sl]
        valid = ~np.isnan(w_vol)
        if not valid.any():
            return float("nan"), float("nan"), float("nan")
        doy_diff = np.abs(w_doy - target_doy)
        doy_diff = np.minimum(doy_diff, 365 - doy_diff)
        mask = valid & (w_dow == target_dow) & (doy_diff <= 15)
        if mask.sum() >= 3:
            return (
                float(np.nanmedian(w_vol[mask])),
                float(np.nanmedian(w_occ[mask])),
                float(np.nanmedian(w_vps[mask])) if np.isfinite(w_vps[mask]).any() else float("nan"),
            )
        mask = valid & (w_dow == target_dow)
        if mask.sum() >= 2:
            return (
                float(np.nanmedian(w_vol[mask])),
                float(np.nanmedian(w_occ[mask])),
                float(np.nanmedian(w_vps[mask])) if np.isfinite(w_vps[mask]).any() else float("nan"),
            )
        return (
            float(np.nanmedian(w_vol[valid])),
            float(np.nanmedian(w_occ[valid])),
            float(np.nanmedian(w_vps[valid])) if np.isfinite(w_vps[valid]).any() else float("nan"),
        )

    for h in range(1, HORIZON_DAYS + 1):
        recent = [recent_expected(d, h) for d in work["date"]]
        work[f"exp_traffic_recent_volume_d{h}"] = [item[0] for item in recent]
        work[f"exp_traffic_recent_occupancy_d{h}"] = [item[1] for item in recent]
        work[f"exp_traffic_recent_vps_d{h}"] = [item[2] for item in recent]

    lookup_serial = {f"{k[0]}_{k[1]}": v for k, v in traffic_lookup.items()}
    (PROCESSED_DIR / "traffic_lookup.json").write_text(
        json.dumps(lookup_serial), encoding="utf-8"
    )
    return work


# -- 3. METEOROLOGÍA ----------------------------------------------------------
def _circular_mean_deg(x):
    return circular_mean_deg(x)


def load_weather_daily(cutoff_hour: int | None = None) -> pd.DataFrame:
    section("3. Meteorología -> agregado diario (m/s) + variables térmicas e intradía")

    df = load_csvs(WEATHER_DIR, "weather_[0-9]*.csv", "timestamp")

    # Garantizamos unidades en m/s incluso si un archivo antiguo aún conservaba km/h.
    if "wind_unit" in df.columns:
        kmh_mask = df["wind_unit"].fillna("") != "ms"
    else:
        kmh_mask = pd.Series(True, index=df.index) if not df.empty else pd.Series(dtype=bool)
    if kmh_mask.any():
        for wcol in ["wind_speed_10m", "wind_gusts_10m"]:
            if wcol in df.columns:
                df.loc[kmh_mask, wcol] = pd.to_numeric(df.loc[kmh_mask, wcol], errors="coerce") * KMH_TO_MS

    df = apply_local_cutoff(df, "timestamp", cutoff_hour)

    agg_dict = {}
    for col in FORECAST_VARS:
        if col in df.columns:
            if col in ["precipitation", "rain", "snowfall", "sunshine_duration", "shortwave_radiation"]:
                agg_dict[col] = "sum"
            elif col == "wind_direction_10m":
                agg_dict[col] = _circular_mean_deg
            else:
                agg_dict[col] = "mean"

    weather = df.groupby("date").agg(agg_dict).reset_index()
    hours_count = df.groupby("date")["local_hour"].nunique().rename("weather_hours").reset_index()
    weather = weather.merge(hours_count, on="date", how="left")

    if cutoff_hour is None and "daily_temperature_2m_max" in df.columns:
        daily_agg = (
            df.groupby("date")[
                ["daily_temperature_2m_mean", "daily_temperature_2m_max", "daily_temperature_2m_min"]
            ]
            .first()
            .reset_index()
            .rename(columns={
                "daily_temperature_2m_mean": "temp_media_dia",
                "daily_temperature_2m_max": "temp_max_dia",
                "daily_temperature_2m_min": "temp_min_dia",
            })
        )
        weather = weather.merge(daily_agg, on="date", how="left")
    else:
        temp_agg = (
            df.groupby("date")["temperature_2m"]
            .agg(temp_media_dia="mean", temp_max_dia="max", temp_min_dia="min")
            .reset_index()
        )
        weather = weather.merge(temp_agg, on="date", how="left")

    # Señales meteorológicas intradía de día D (< cutoff_hour): estancamiento y tarde-noche.
    if "wind_speed_10m" in df.columns:
        stag = (
            df.assign(_stag=(pd.to_numeric(df["wind_speed_10m"], errors="coerce") < 1.5).astype(float))
            .groupby("date")["_stag"]
            .sum()
            .rename("stagnation_hours")
            .reset_index()
        )
        weather = weather.merge(stag, on="date", how="left")

        ev_df = df[df["local_hour"].isin([18, 19, 20, 21])]
        if not ev_df.empty:
            ev_agg = ev_df.groupby("date", as_index=False).agg(
                wind_evening=("wind_speed_10m", "mean"),
                blh_evening=("boundary_layer_height", "mean"),
            )
            weather = weather.merge(ev_agg, on="date", how="left")

    # Descartamos días parciales (< 18 h) para no fabricar temp_range=0 ni sunshine=0.
    partial_mask = weather["weather_hours"] < MIN_VALID_HOURS_DAY
    if partial_mask.any():
        log(f"  [QC] Meteorología: {int(partial_mask.sum())} días parciales (<{MIN_VALID_HOURS_DAY}h) anulados a NaN")
        cols_to_null = [c for c in weather.columns if c not in {"date", "weather_hours"}]
        weather.loc[partial_mask, cols_to_null] = np.nan

    weather["HDD"] = (HDD_BASE_TEMP - weather["temp_media_dia"]).clip(lower=0)
    weather["temp_range"] = weather["temp_max_dia"] - weather["temp_min_dia"]
    weather["dia_muy_frio"] = np.where(weather["HDD"].notna(), (weather["HDD"] > 10).astype(float), np.nan)

    if "relative_humidity_2m" in weather.columns:
        weather["dew_point"] = weather["temp_media_dia"] - ((100.0 - weather["relative_humidity_2m"]) / 5.0)
    else:
        weather["dew_point"] = np.nan

    if "boundary_layer_height" in weather.columns and "wind_speed_10m" in weather.columns:
        weather["ventilation_index"] = weather["boundary_layer_height"] * weather["wind_speed_10m"]
    else:
        weather["ventilation_index"] = np.nan

    if "wind_speed_10m" in weather.columns and "wind_direction_10m" in weather.columns:
        rad = np.deg2rad(weather["wind_direction_10m"])
        weather["wind_u"] = -weather["wind_speed_10m"] * np.sin(rad)
        weather["wind_v"] = -weather["wind_speed_10m"] * np.cos(rad)

    weather["date"] = pd.to_datetime(weather["date"], utc=True)
    weather = weather.sort_values("date").reset_index(drop=True)

    log(f"  Días únicos: {len(weather):,}")
    log(f"  HDD medio global   : {weather['HDD'].mean():.2f}")
    log(f"  Viento medio (m/s) : {weather['wind_speed_10m'].mean():.2f}")

    subsection("Diagnóstico HDD: ¿fue el invierno post-ZBE más frío?")
    pre_hdd = weather[weather["date"] < ZBE_DATE]["HDD"]
    post_hdd = weather[weather["date"] >= ZBE_DATE]["HDD"]
    log(f"  HDD medio PRE-ZBE  : {pre_hdd.mean():.2f}")
    log(f"  HDD medio POST-ZBE : {post_hdd.mean():.2f}")
    return weather


# -- 4. MERGE -----------------------------------------------------------------
def merge_daily(air: pd.DataFrame, traffic: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    section("5. Unificando datasets (calendario continuo)")

    for df_input in [air, traffic, weather]:
        df_input["date"] = pd.to_datetime(df_input["date"], utc=True)

    df = (
        air.merge(traffic, on="date", how="outer")
        .merge(weather, on="date", how="outer")
    )
    df = df.groupby("date", as_index=False).first().sort_values("date").reset_index(drop=True)

    # Reindexamos a calendario diario continuo para que todo lag y rolling sea exacto en días.
    full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D", tz="UTC")
    df = (
        df.set_index("date")
        .reindex(full_range)
        .reset_index()
        .rename(columns={"index": "date"})
    )

    log(f"  Días tras calendario continuo: {len(df):,}")
    log(f"  Rango: {df['date'].min().date()} -> {df['date'].max().date()}")
    return df.sort_values("date").reset_index(drop=True)


# -- 6. FEATURES TEMPORALES Y FESTIVOS ----------------------------------------
def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    section("6. Features temporales y calendario de horizontes")

    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_workday"] = (df["day_of_week"] < 5).astype(int)
    df["season"] = df["month"].map({
        12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4
    })

    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    years = sorted({int(y) for y in df["date"].dt.year.unique()} | {int(df["date"].dt.year.max()) + 1})
    es_holidays = _get_spanish_pv_holidays(years)

    df["is_post_zbe"] = (df["date"] >= ZBE_DATE).astype(int)
    df["days_since_zbe"] = (df["date"] - ZBE_DATE).dt.days.clip(lower=0)
    df["es_invierno_estricto"] = df["month"].isin([11, 12, 1, 2]).astype(int)
    df["es_verano"] = df["month"].isin([6, 7, 8, 9]).astype(int)
    df["es_domingo"] = (df["day_of_week"] == 6).astype(int)
    df["domingo_invierno"] = (df["es_domingo"] & df["es_invierno_estricto"]).astype(int)
    df["es_festivo"] = df["date"].dt.date.map(lambda d: 1 if d in es_holidays else 0)
    df["festivo_invierno"] = (df["es_festivo"] & df["es_invierno_estricto"]).astype(int)

    is_workday_today = (df["is_workday"] == 1) & (df["es_festivo"] == 0)

    # Añadimos el calendario completo conocido de D+1, D+2 y D+3.
    for horizon in range(1, HORIZON_DAYS + 1):
        target_date = df["date"] + pd.Timedelta(days=horizon)
        next_day = target_date + pd.Timedelta(days=1)
        prefix = f"d{horizon}"

        t_dow = target_date.dt.dayofweek
        t_holiday = target_date.dt.date.map(lambda d: 1 if d in es_holidays else 0)
        next_holiday = next_day.dt.date.map(lambda d: 1 if d in es_holidays else 0)
        t_workday = (t_dow < 5) & (t_holiday == 0)
        next_workday = (next_day.dt.dayofweek < 5) & (next_holiday == 0)

        df[f"{prefix}_day_of_week"] = t_dow
        df[f"{prefix}_month"] = target_date.dt.month
        df[f"{prefix}_day_of_year"] = target_date.dt.dayofyear
        df[f"{prefix}_is_weekend"] = (t_dow >= 5).astype(int)
        df[f"{prefix}_es_festivo"] = t_holiday
        df[f"{prefix}_es_vispera_festivo"] = (~next_workday & t_workday).astype(int)
        df[f"{prefix}_workday_transition"] = t_workday.astype(int) - is_workday_today.astype(int)
        df[f"{prefix}_dow_sin"] = np.sin(2 * np.pi * t_dow / 7)
        df[f"{prefix}_dow_cos"] = np.cos(2 * np.pi * t_dow / 7)
        df[f"{prefix}_doy_sin"] = np.sin(2 * np.pi * target_date.dt.dayofyear / 365.25)
        df[f"{prefix}_doy_cos"] = np.cos(2 * np.pi * target_date.dt.dayofyear / 365.25)

    return df


# -- 6b. FEATURES DE LA RED DEL GOBIERNO VASCO --------------------------------
def add_gv_features(df: pd.DataFrame, include_station_details: bool = False) -> pd.DataFrame:
    """Añadimos señales regionales del Gobierno Vasco con rezagos >= 1d (sin fuga al corte)."""
    if not GV_PATH.exists():
        log("  [WARN] gv_daily.csv no encontrado; se omiten features del GV.")
        return df

    gv = pd.read_csv(GV_PATH, parse_dates=["date"])
    gv["date"] = pd.to_datetime(gv["date"], utc=True)
    gv = gv.dropna(subset=["date"])

    # Medias regionales diarias de la red GV (3MARZO, HERRAN, AVGASTEIZ).
    regional = (
        gv.groupby("date")[["no2", "pm10", "pm25"]]
        .mean()
        .sort_index()
        .asfreq("D")
    )
    gv_feats = pd.DataFrame(index=regional.index)
    for pollutant in ["no2", "pm10", "pm25"]:
        series = regional[pollutant]
        gv_feats[f"gv_regional_{pollutant}_lag_1d"] = series.shift(1)
        gv_feats[f"gv_regional_{pollutant}_roll_mean_3d"] = (
            series.shift(1).rolling(3, min_periods=2).mean()
        )
        gv_feats[f"gv_regional_{pollutant}_roll_mean_14d"] = (
            series.shift(1).rolling(14, min_periods=5).mean()
        )

    if include_station_details:
        series_list = []
        for station, group in gv.groupby("station"):
            group = group.set_index("date").sort_index().asfreq("D")
            for pollutant in ["no2", "pm10", "pm25"]:
                if pollutant in group.columns:
                    series_list.append(group[pollutant].rename(f"gv_{station.lower()}_{pollutant}"))
        if series_list:
            wide = pd.concat(series_list, axis=1).sort_index()
            for column in wide.columns:
                values = wide[column]
                for lag in [1, 2, 3, 7]:
                    gv_feats[f"{column}_lag_{lag}d"] = values.shift(lag)
                gv_feats[f"{column}_roll_mean_3d"] = values.shift(1).rolling(3, min_periods=2).mean()
                gv_feats[f"{column}_roll_mean_7d"] = values.shift(1).rolling(7, min_periods=2).mean()
                gv_feats[f"{column}_diff_1d"] = values.shift(1) - values.shift(2)

    gv_feats = gv_feats.reset_index().rename(columns={"index": "date"})
    df = df.merge(gv_feats, on="date", how="left")

    # Ancla de deriva Kunak/GV sobre últimos 14 días cerrados (hasta D-1).
    kunak_map = {"no2": "NO2_out", "pm10": "PM10_out", "pm25": "PM2.5_out"}
    df = df.sort_values("date").reset_index(drop=True)
    for gv_pol, kunak_col in kunak_map.items():
        gv_roll_col = f"gv_regional_{gv_pol}_roll_mean_14d"
        kunak_roll_col = f"{kunak_col}_roll_mean_14d"
        if gv_roll_col in df.columns and kunak_roll_col in df.columns:
            denom = df[gv_roll_col].where(df[gv_roll_col] > 1.0)
            df[f"kunak_gv_ratio_{gv_pol}_14d"] = (df[kunak_roll_col] / denom).clip(0.2, 5.0)

    log(f"  GV features    : {len(gv_feats.columns) - 1} columnas regionales")
    return df


# -- 7. LAGS Y ROLLING (sobre días cerrados de 24 h) --------------------------
def add_lags_and_rolling(
    df: pd.DataFrame,
    full_day_air: pd.DataFrame | None = None,
    full_day_traffic: pd.DataFrame | None = None,
    full_day_weather: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Calculamos rezagos >= 1d y ventanas móviles con días de 24 h completas (sin fuga)."""
    section("7. Lags y rolling stats diarios (días cerrados 24h)")

    df = df.set_index("date").sort_index()
    full_index = df.index

    def _source_series(source_df: pd.DataFrame | None, col: str) -> pd.Series:
        if source_df is not None and col in source_df.columns:
            s = (
                source_df.drop_duplicates("date")
                .set_index("date")[col]
                .sort_index()
                .reindex(full_index)
            )
            return s
        return df[col]

    for target in TARGETS:
        if target not in df.columns:
            continue
        hist = _source_series(full_day_air, target)

        for lag in LAG_DAYS:
            df[f"{target}_lag_{lag}d"] = hist.shift(lag)

        for win in ROLLING_WINS:
            shifted = hist.shift(1)
            df[f"{target}_roll_mean_{win}d"] = shifted.rolling(win, min_periods=2).mean()
            df[f"{target}_roll_std_{win}d"] = shifted.rolling(win, min_periods=2).std().fillna(0)
            df[f"{target}_roll_max_{win}d"] = shifted.rolling(win, min_periods=2).max()

        df[f"{target}_diff_7d"] = hist.shift(1) - hist.shift(8)
        df[f"{target}_diff_30d"] = hist.shift(1) - hist.shift(31)
        log(f"  {target}: {len(LAG_DAYS)} lags + {len(ROLLING_WINS) * 3} rolling + 2 diffs")

    # Rezagos de tráfico sobre días completos de 24 h.
    if "traffic_volume" in df.columns:
        t_vol = _source_series(full_day_traffic, "traffic_volume")
        t_occ = _source_series(full_day_traffic, "traffic_occupancy")
        for lag in [1, 2, 7, 14]:
            df[f"traffic_volume_lag_{lag}d"] = t_vol.shift(lag)
            df[f"traffic_occupancy_lag_{lag}d"] = t_occ.shift(lag)
        if "traffic_vol_per_sensor" in df.columns:
            t_vps = _source_series(full_day_traffic, "traffic_vol_per_sensor")
            for lag in [1, 7]:
                df[f"traffic_vol_per_sensor_lag_{lag}d"] = t_vps.shift(lag)

    # Demanda térmica acumulada y lluvias pasadas hasta D-1 (24 h completas).
    if "HDD" in df.columns:
        hdd_hist = _source_series(full_day_weather, "HDD")
        df["HDD_acum_7d"] = hdd_hist.shift(1).rolling(7, min_periods=2).sum()
        df["HDD_acum_14d"] = hdd_hist.shift(1).rolling(14, min_periods=2).sum()
        df["HDD_lag_1d"] = hdd_hist.shift(1)
        df["HDD_lag_7d"] = hdd_hist.shift(7)
        log("  HDD: rolling acumulado 7d y 14d + lags 1d y 7d")

    if "precipitation" in df.columns:
        pr_hist = _source_series(full_day_weather, "precipitation")
        df["precipitation_acum_3d"] = pr_hist.shift(1).rolling(3, min_periods=1).sum()
        df["precipitation_acum_7d"] = pr_hist.shift(1).rolling(7, min_periods=1).sum()

    return df.reset_index()


# -- 8. TARGETS FUTUROS -------------------------------------------------------
def add_targets(df: pd.DataFrame, full_day_air: pd.DataFrame | None = None) -> pd.DataFrame:
    section("8. Construyendo targets futuros")

    df = df.sort_values("date").copy()
    if full_day_air is not None:
        full_day_air = full_day_air.copy()
        full_day_air["date"] = pd.to_datetime(full_day_air["date"], utc=True)
        full_day_air = full_day_air.drop_duplicates("date").set_index("date").sort_index()

    for target in TARGETS:
        if target not in df.columns:
            continue
        for h in range(1, HORIZON_DAYS + 1):
            target_column = f"target_{target}_d{h}"
            if full_day_air is None or target not in full_day_air.columns:
                df[target_column] = df[target].shift(-h)
            else:
                future_dates = df["date"] + pd.Timedelta(days=h)
                df[target_column] = full_day_air[target].reindex(future_dates).to_numpy()

    target_cols = [c for c in df.columns if c.startswith("target_")]
    log(f"  Targets: {len(target_cols)} columnas")
    return df.reset_index(drop=True)


# -- 9. PRONÓSTICO COMO FEATURES ----------------------------------------------
def add_forecast_features(df: pd.DataFrame) -> pd.DataFrame:
    """Añadimos snapshots históricos de pronóstico emitidos antes de cada fecha objetivo."""
    section("9. Añadiendo snapshots históricos de pronóstico Open-Meteo")
    if not FORECAST_HISTORY_PATH.exists():
        log("  Sin snapshots todavía: se empezarán a guardar en la siguiente predicción")
        return df

    records = []
    for line in FORECAST_HISTORY_PATH.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            target_date = pd.Timestamp(record["target_date"])
            if target_date.tzinfo is None:
                target_date = target_date.tz_localize("UTC")
            else:
                target_date = target_date.tz_convert("UTC")
            horizon = int(record.get("lead_days", 1))
            source_date = target_date - pd.Timedelta(days=horizon)
            generated_at = pd.Timestamp(record.get("generated_at", source_date.isoformat()))
            if generated_at.tzinfo is None:
                generated_at = generated_at.tz_localize("UTC")

            # Rechazamos snapshots emitidos tras el inicio del día D+1 (evita reintentos tardíos).
            first_target_local_start = pd.Timestamp(
                (source_date + pd.Timedelta(days=1)).date().isoformat(), tz=CUTOFF_TIMEZONE
            ).tz_convert("UTC")
            if generated_at > first_target_local_start:
                continue

            is_live = 1 if record.get("source") != "open-meteo-previous-runs" else 0
            records.append({
                "date": source_date,
                "_is_live": is_live,
                "_generated_at": generated_at,
                **record["features"],
            })
        except (ValueError, KeyError, TypeError):
            continue

    if not records:
        log("  No hay snapshots válidos")
        return df

    raw_fc = pd.DataFrame(records).sort_values(["date", "_is_live", "_generated_at"])
    # Combinamos D+1 y D+2 tomando el snapshot más completo/reciente válido para cada variable.
    fc_cols = [c for c in raw_fc.columns if c.startswith("fc_")]
    forecast_df = raw_fc.groupby("date", as_index=False)[fc_cols].last()
    df = df.merge(forecast_df[["date"] + fc_cols], on="date", how="left")
    log(f"  Snapshots disponibles: {len(forecast_df):,} días, {len(fc_cols)} features")
    return df


def add_interaction_and_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construimos deltas explícitos D+h vs D, reversión a la media y gradientes espaciales."""
    subsection("Construyendo deltas D+h vs D, anomalías y lluvia acumulada prevista")
    df = df.sort_values("date").reset_index(drop=True)

    # Lluvia acumulada prevista consistente para D+1 y D+2.
    if "precipitation" in df.columns:
        p_d = pd.to_numeric(df["precipitation"], errors="coerce").fillna(0.0)
        p_d1_hist = p_d.shift(1).fillna(0.0)
        p_sum_5 = p_d.rolling(5, min_periods=1).sum()
        p_sum_6 = p_d.rolling(6, min_periods=1).sum()

        if "fc_precipitation_d1" in df.columns:
            fc_p1 = pd.to_numeric(df["fc_precipitation_d1"], errors="coerce")
            df["fc_precipitation_acum_3d_d1"] = fc_p1 + p_d + p_d1_hist
            df["fc_precipitation_acum_7d_d1"] = fc_p1 + p_sum_6
            if "fc_precipitation_d2" in df.columns:
                fc_p2 = pd.to_numeric(df["fc_precipitation_d2"], errors="coerce")
                df["fc_precipitation_acum_3d_d2"] = fc_p2 + fc_p1 + p_d
                df["fc_precipitation_acum_7d_d2"] = fc_p2 + fc_p1 + p_sum_5

    # Deltas meteorológicos y de tráfico respecto al día D.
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
    for h in (1, 2):
        for fc_base, obs_col, out_name in delta_pairs:
            fc_col = f"fc_{fc_base}_d{h}"
            if fc_col in df.columns and obs_col in df.columns:
                df[f"fc_{out_name}_d{h}"] = df[fc_col] - df[obs_col]

        if f"exp_traffic_recent_vps_d{h}" in df.columns and "traffic_vol_per_sensor" in df.columns:
            df[f"exp_traffic_delta_d{h}"] = (
                df[f"exp_traffic_recent_vps_d{h}"] - df["traffic_vol_per_sensor"]
            )

    # Anomalías respecto a la media reciente y gradientes espaciales ZBE vs OUT.
    for base in BASE_CONTAMINANTS:
        zbe_col = f"{base}_zbe"
        out_col = f"{base}_out"
        if zbe_col in df.columns and out_col in df.columns:
            df[f"{base}_spatial_grad"] = df[zbe_col] - df[out_col]
        for zone in ("zbe", "out"):
            col = f"{base}_{zone}"
            if col in df.columns and f"{col}_roll_mean_7d" in df.columns:
                df[f"{col}_anomaly_7d"] = df[col] - df[f"{col}_roll_mean_7d"]
            if col in df.columns and f"{col}_lag_1d" in df.columns:
                df[f"{col}_momentum_1d"] = df[col] - df[f"{col}_lag_1d"]

    return df


# -- 10. ANÁLISIS PRUEBA DEL DOMINGO ------------------------------------------
def prueba_del_domingo(df: pd.DataFrame) -> None:
    """Comparativa diagnóstica de NO2_zbe los domingos de invierno pre vs post ZBE."""
    section("10b. DIAGNÓSTICO - Prueba del Domingo (calderas vs tráfico)")
    if "NO2_zbe" not in df.columns:
        return
    date_ts = pd.to_datetime(df["date"], utc=True)
    inv_dom = df[date_ts.dt.month.isin([11, 12, 1, 2]) & (date_ts.dt.dayofweek == 6)]
    pre_dom = inv_dom.loc[date_ts.loc[inv_dom.index] < ZBE_DATE, "NO2_zbe"]
    post_dom = inv_dom.loc[date_ts.loc[inv_dom.index] >= ZBE_DATE, "NO2_zbe"]
    if pre_dom.empty or post_dom.empty:
        log("  [WARN]  Datos insuficientes para la Prueba del Domingo")
        return
    delta = post_dom.mean() - pre_dom.mean()
    pct = delta / pre_dom.mean() * 100
    log(f"  Domingos de invierno PRE-ZBE  (n={len(pre_dom)}): NO2_zbe = {pre_dom.mean():.2f} ug/m3")
    log(f"  Domingos de invierno POST-ZBE (n={len(post_dom)}): NO2_zbe = {post_dom.mean():.2f} ug/m3")
    log(f"  Delta = {delta:+.2f} ug/m3  ({pct:+.1f}%)")


# -- 11. LIMPIAR Y GUARDAR ----------------------------------------------------
def clean_and_save(df: pd.DataFrame, save_csv: bool = False) -> pd.DataFrame:
    section("11. Limpieza final y guardado")

    raw_cols = TARGETS
    target_cols = [c for c in df.columns if c.startswith("target_")]
    feature_cols = [
        c for c in df.columns
        if not c.startswith("target_") and c != "date" and c not in raw_cols
    ]

    before = len(df)
    df = df.dropna(subset=target_cols, how="all")
    log(f"  Filas eliminadas (sin targets): {before - len(df):,}")

    lag_cols = [c for c in df.columns if "_lag_" in c]
    before = len(df)
    if lag_cols:
        df = df.dropna(subset=lag_cols[:4], how="any")
    log(f"  Filas eliminadas (sin lags)   : {before - len(df):,}")

    log(f"\n  [OK] Días finales     : {len(df):,}")
    log(f"  Features entrada   : {len(feature_cols)}")
    log(f"  Targets salida     : {len(target_cols)}")
    log(f"  Rango              : {df['date'].min().date()} -> {df['date'].max().date()}")

    out = PROCESSED_DIR / "features_daily.parquet"
    df.to_parquet(out, index=False)
    log(f"\n  [OK] {out}  ({out.stat().st_size / 1024 / 1024:.1f} MB)")

    if save_csv:
        out_csv = PROCESSED_DIR / "features_daily.csv"
        df.to_csv(out_csv, index=False)
        log(f"  [OK] {out_csv}")

    return df


def main():
    save_csv = "--csv" in sys.argv
    days_arg = next((a for a in sys.argv if "--days" in a), None)
    cutoff_arg = next(
        (sys.argv[i + 1] for i, arg in enumerate(sys.argv) if arg == "--cutoff-hour" and i + 1 < len(sys.argv)),
        None,
    )
    cutoff_hour = int(cutoff_arg) if cutoff_arg else None
    if cutoff_hour is not None and not 1 <= cutoff_hour <= 23:
        raise ValueError("--cutoff-hour debe estar entre 1 y 23")

    log("=" * 65)
    log("  BUILD FEATURES v6 - Vitoria Air Quality")
    log(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log("=" * 65)

    air = load_air_daily(cutoff_hour)
    traffic = load_traffic_daily(cutoff_hour)
    weather = load_weather_daily(cutoff_hour)

    if cutoff_hour is not None:
        full_day_air = load_air_daily(None)
        full_day_traffic = load_traffic_daily(None)
        full_day_weather = load_weather_daily(None)
    else:
        full_day_air = air.copy()
        full_day_traffic = traffic.copy()
        full_day_weather = weather.copy()

    if days_arg:
        n_days = int(
            "".join(filter(str.isdigit, days_arg.split("days")[-1]))
            or sys.argv[sys.argv.index(days_arg) + 1]
        )
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=n_days)
        air = air[air["date"] >= cutoff]
        traffic = traffic[traffic["date"] >= cutoff]
        weather = weather[weather["date"] >= cutoff]
        log(f"\n  Modo rápido: últimos {n_days} días")

    df = merge_daily(air, traffic, weather)
    df = add_expected_traffic_features(df)
    df = add_temporal_features(df)
    df = add_lags_and_rolling(
        df,
        full_day_air=full_day_air,
        full_day_traffic=full_day_traffic,
        full_day_weather=full_day_weather,
    )
    df = add_gv_features(df, include_station_details="--gv-features" in sys.argv)
    df = add_targets(df, full_day_air=full_day_air)
    df = add_forecast_features(df)
    df = add_interaction_and_delta_features(df)

    prueba_del_domingo(df)

    pred_feature_cols = [c for c in df.columns if not c.startswith("target_")]
    df_latest = df[pred_feature_cols].copy()
    pred_full_path = PROCESSED_DIR / "features_latest.parquet"
    df_latest.to_parquet(pred_full_path, index=False)
    log(f"  -> features_latest.parquet: {len(df_latest)} filas")

    clean_and_save(df, save_csv=save_csv)

    contract = {
        "cutoff_hour_local": cutoff_hour,
        "timezone": CUTOFF_TIMEZONE,
        "feature_window": "local_day_before_cutoff",
        "target_window": "full_local_day",
        "wind_unit": "ms",
        "min_valid_hours_day": MIN_VALID_HOURS_DAY,
        "schema_version": 2,
    }
    (PROCESSED_DIR / "feature_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
