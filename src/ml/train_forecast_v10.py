"""Entrenamos los modelos operativos D+1 y D+2 con validación temporal estricta."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
from config import CUTOFF_HOUR_LOCAL  # noqa: E402

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DATASET_PATH = PROCESSED_DIR / "features_daily.parquet"
METRICS_PATH = MODELS_DIR / "forecast_v10_metrics.json"
MANIFEST_PATH = MODELS_DIR / "forecast_v10_manifest.json"
REPORT_PATH = MODELS_DIR / "training_report_forecast_v10.txt"

HORIZONS = (1, 2)
TARGETS = [
    f"{pollutant}_{zone}_d{horizon}"
    for horizon in HORIZONS
    for pollutant in ["NO2", "PM10", "PM2.5"]
    for zone in ["zbe", "out"]
]

CURRENT_AIR = {
    "NO2_zbe", "NO2_out", "PM10_zbe", "PM10_out",
    "PM2.5_zbe", "PM2.5_out", "ICA_zbe", "ICA_out",
}
TARGET_CALENDAR = {
    f"d{horizon}_{name}"
    for horizon in HORIZONS
    for name in [
        "day_of_week", "month", "day_of_year", "is_weekend",
        "es_festivo", "es_vispera_festivo", "workday_transition",
        "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    ]
}
WEATHER_TERMS = (
    "temperature", "precipitation", "rain", "snowfall", "wind_",
    "humidity", "cloud", "sunshine", "boundary", "pressure",
    "vapour_pressure", "shortwave_radiation", "dew_point",
    "ventilation", "HDD", "temp_", "stagnation_", "blh_",
)
EXCLUDED_EXACT = {
    "traffic_sensors",
    "traffic_hours",
    "weather_hours",
}

FINAL_TEST_FRACTION = 0.15
MIN_TEST_DAYS = 90
BACKTEST_WINDOWS = 5
BACKTEST_WINDOW_DAYS = 45
MIN_TRAIN_DAYS = 330
MIN_CV_SKILL = 0.03
MIN_TEST_SKILL = 0.00
MIN_TEST_COVERAGE = 0.85
INTERVAL_CALIBRATION_QUANTILE = 0.95
INTERVAL_SIDE_QUANTILE = 0.95
COLLINEARITY_THRESHOLD = 0.985
RANDOM_STATE = 42

FEATURE_LIMIT = 0
USE_SHRINKAGE = True
USE_GV = True
GV_MODE = "regional"
REPORT_LINES: list[str] = []


def log(message=""):
    print(message)
    REPORT_LINES.append(str(message))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rmse(actual, prediction) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(prediction)) ** 2)))


def mae(actual, prediction) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(prediction))))


def r2(actual, prediction) -> float:
    actual = np.asarray(actual)
    prediction = np.asarray(prediction)
    denominator = np.sum((actual - actual.mean()) ** 2)
    return float(1 - np.sum((actual - prediction) ** 2) / denominator) if denominator else 0.0


def mape(actual, prediction) -> float:
    actual = np.asarray(actual)
    prediction = np.asarray(prediction)
    valid = actual > 5.0
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs((actual[valid] - prediction[valid]) / actual[valid])) * 100)


def directional_accuracy(actual, prediction, baseline) -> float:
    actual_change = np.asarray(actual) - np.asarray(baseline)
    predicted_change = np.asarray(prediction) - np.asarray(baseline)
    actual_direction = np.where(actual_change > 0.25, 1, np.where(actual_change < -0.25, -1, 0))
    predicted_direction = np.where(
        predicted_change > 0.25, 1, np.where(predicted_change < -0.25, -1, 0)
    )
    return float(np.mean(actual_direction == predicted_direction))


def target_horizon(target: str) -> int:
    return int(target.rsplit("_d", 1)[1])


def current_air_column(target: str) -> str:
    return target.rsplit("_d", 1)[0]


def add_target_calendars(df: pd.DataFrame) -> pd.DataFrame:
    """Garantizamos las columnas básicas de calendario futuro si faltan."""
    result = df.copy()
    source_date = pd.to_datetime(result["date"], utc=True)
    for horizon in HORIZONS:
        target_date = source_date + pd.Timedelta(days=horizon)
        prefix = f"d{horizon}"
        if f"{prefix}_day_of_week" not in result.columns:
            result[f"{prefix}_day_of_week"] = target_date.dt.dayofweek
        if f"{prefix}_month" not in result.columns:
            result[f"{prefix}_month"] = target_date.dt.month
        if f"{prefix}_day_of_year" not in result.columns:
            result[f"{prefix}_day_of_year"] = target_date.dt.dayofyear
        if f"{prefix}_is_weekend" not in result.columns:
            result[f"{prefix}_is_weekend"] = (target_date.dt.dayofweek >= 5).astype(int)
        if f"{prefix}_dow_sin" not in result.columns:
            result[f"{prefix}_dow_sin"] = np.sin(2 * np.pi * target_date.dt.dayofweek / 7)
        if f"{prefix}_dow_cos" not in result.columns:
            result[f"{prefix}_dow_cos"] = np.cos(2 * np.pi * target_date.dt.dayofweek / 7)
        if f"{prefix}_doy_sin" not in result.columns:
            result[f"{prefix}_doy_sin"] = np.sin(2 * np.pi * target_date.dt.dayofyear / 365.25)
        if f"{prefix}_doy_cos" not in result.columns:
            result[f"{prefix}_doy_cos"] = np.cos(2 * np.pi * target_date.dt.dayofyear / 365.25)
    return result


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"No existe {DATASET_PATH}")

    contract_path = PROCESSED_DIR / "feature_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("cutoff_hour_local") != CUTOFF_HOUR_LOCAL:
        raise ValueError("El modelo operativo exige un dataset construido con corte local 22:00")
    if contract.get("target_window") != "full_local_day":
        raise ValueError("El objetivo debe ser la media del día local completo")

    df = pd.read_parquet(DATASET_PATH)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = add_target_calendars(df.sort_values("date").reset_index(drop=True))
    if df["date"].duplicated().any():
        raise ValueError("El dataset contiene fechas duplicadas")
    if len(df) < MIN_TRAIN_DAYS + MIN_TEST_DAYS:
        raise ValueError("No hay suficiente historia para entrenar y reservar un test final")
    return df, contract


def _prune_collinear(df: pd.DataFrame, features: list[str], threshold: float = COLLINEARITY_THRESHOLD) -> list[str]:
    """Eliminamos únicamente redundancias casi idénticas (|corr| > 0.985) en desarrollo."""
    if len(features) <= 2:
        return features
    numeric_df = df[features].astype(float)
    corr = numeric_df.corr().abs()
    keep: list[str] = []
    # Nunca descartamos las variables ancla directas del propio contaminante o deltas clave.
    protected_suffixes = ("_zbe", "_out", "_delta_d1", "_delta_d2", "_evening_3h", "_anomaly_7d")
    for col in features:
        if col.endswith(protected_suffixes) or col in CURRENT_AIR:
            keep.append(col)
            continue
        is_redundant = any(
            (prev in corr.columns and corr.loc[col, prev] >= threshold)
            for prev in keep
        )
        if not is_redundant:
            keep.append(col)
    return keep


def _rank_features_by_importance(df, target, features, limit):
    if not limit or len(features) <= limit:
        return features
    target_column = f"target_{target}"
    current_column = current_air_column(target)
    data = df.dropna(subset=[target_column, current_column]).copy()
    if data.empty:
        return features[:limit]
    medians = data[features].median().fillna(0)
    X = data[features].fillna(medians).fillna(0).astype(float)
    y = data[target_column] - data[current_column]
    model = LGBMRegressor(
        objective="huber",
        importance_type="gain",
        n_estimators=200,
        learning_rate=0.04,
        num_leaves=15,
        max_depth=5,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.75,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X, y)
    importance = np.asarray(model.feature_importances_, dtype=float)
    order = np.argsort(importance)[::-1][:limit]
    return [features[index] for index in order]


def select_features(df, target, include_target_calendar: bool, include_gv: bool):
    """Seleccionamos variables operativas por contaminante, horizonte y cobertura."""
    pollutant = target.split("_")[0]
    horizon = target_horizon(target)
    target_calendar = {column for column in TARGET_CALENDAR if column.startswith(f"d{horizon}_")}
    selected = []
    for column in df.columns:
        if column == "date" or column.startswith("target_") or column in EXCLUDED_EXACT:
            continue
        if "weather_code" in column:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            continue
        if df[column].notna().mean() <= 0.50:
            continue

        recent_air = (
            column.startswith(f"{pollutant}_")
            and any(
                term in column
                for term in [
                    "_lag_1d", "_lag_2d", "_lag_3d", "_lag_7d",
                    "_roll_", "_evening_", "_intraday_slope",
                    "_anomaly_7d", "_momentum_1d", "_spatial_grad",
                ]
            )
        )
        traffic = (
            column.startswith("traffic_")
            or column in {
                f"exp_traffic_volume_d{horizon}",
                f"exp_traffic_occupancy_d{horizon}",
                f"exp_traffic_delta_d{horizon}",
            }
            or (
                column.startswith("exp_traffic_recent_")
                and column.endswith(f"_d{horizon}")
            )
        )
        forecast_weather = column.startswith("fc_") and column.endswith(f"_d{horizon}")
        observed_weather = not column.startswith("fc_") and any(
            term in column for term in WEATHER_TERMS
        )
        weather = forecast_weather or observed_weather
        calendar = include_target_calendar and (
            column in target_calendar
            or column in {"es_festivo", "es_invierno_estricto", "es_domingo", "domingo_invierno", "dia_muy_frio"}
        )
        coverage = column.startswith("air_stations_valid_")
        gv = False
        if include_gv and (column.startswith("gv_") or column.startswith("kunak_gv_ratio_")):
            if GV_MODE == "regional":
                gv = column.startswith("gv_regional_") or column.startswith("kunak_gv_ratio_")
            elif GV_MODE == "lag1":
                gv = column.endswith("_lag_1d")
            elif GV_MODE == "pm":
                gv = (
                    ("_pm10_" in column or "_pm25_" in column)
                    and (column.endswith("_lag_1d") or column.endswith("_roll_mean_3d"))
                )
            else:
                gv = True

        if column in CURRENT_AIR or recent_air or traffic or weather or calendar or coverage or gv:
            selected.append(column)

    if not include_target_calendar:
        selected = [column for column in selected if column not in target_calendar]
    selected = _prune_collinear(df, selected)
    if FEATURE_LIMIT:
        selected = _rank_features_by_importance(df, target, selected, FEATURE_LIMIT)
    return selected


def make_models():
    """Construimos tres familias complementarias alineadas con error cuadrático/Huber."""
    lightgbm = LGBMRegressor(
        objective="huber",
        alpha=2.5,
        importance_type="gain",
        n_estimators=320,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=0.5,
        reg_lambda=3.0,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    extra_trees = ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=5,
        max_features=0.65,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    ridge = make_pipeline(
        RobustScaler(),
        RidgeCV(alphas=np.logspace(0.5, 3.5, 13)),
    )
    return lightgbm, extra_trees, ridge


def rolling_splits(n_rows: int, gap_days: int):
    """Generamos cinco ventanas móviles separadas por el horizonte temporal."""
    splits = []
    train_end = MIN_TRAIN_DAYS
    while train_end + gap_days + BACKTEST_WINDOW_DAYS <= n_rows:
        train_index = np.arange(train_end)
        validation_index = np.arange(
            train_end + gap_days,
            train_end + gap_days + BACKTEST_WINDOW_DAYS,
        )
        splits.append((train_index, validation_index))
        train_end += BACKTEST_WINDOW_DAYS
    if len(splits) < BACKTEST_WINDOWS:
        raise ValueError("No hay suficientes ventanas para el backtesting")
    return splits[-BACKTEST_WINDOWS:]


def choose_weights(actual_change, lightgbm_delta, extra_delta, ridge_delta):
    """Optimizamos pesos continuos no negativos (suma <= 1) con ligera regularización."""
    preds = np.column_stack([lightgbm_delta, extra_delta, ridge_delta])
    target_vec = np.asarray(actual_change, dtype=float)
    baseline_mse = float(np.mean(target_vec ** 2))

    def loss_fn(w):
        diff = target_vec - preds @ w
        return float(np.mean(diff ** 2) + 1e-3 * np.sum(w ** 2))

    constraints = ({"type": "ineq", "fun": lambda w: 1.0 - np.sum(w)},)
    bounds = [(0.0, 1.0)] * 3
    best_w = np.array([0.0, 0.0, 0.0], dtype=float)
    best_loss = baseline_mse

    for x0 in (
        np.array([1.0 / 3, 1.0 / 3, 1.0 / 3]),
        np.array([0.6, 0.2, 0.2]),
        np.array([0.2, 0.6, 0.2]),
        np.array([0.2, 0.2, 0.6]),
    ):
        res = minimize(loss_fn, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints)
        if res.success:
            cand_w = np.clip(res.x, 0.0, 1.0)
            if cand_w.sum() > 1.0:
                cand_w = cand_w / cand_w.sum()
            cand_mse = float(np.mean((target_vec - preds @ cand_w) ** 2))
            if cand_mse < best_loss:
                best_loss = cand_mse
                best_w = cand_w

    return (float(best_w[0]), float(best_w[1]), float(best_w[2]))


def choose_shrinkage(actual, baseline, prediction) -> float:
    """Factor continuo de contracción hacia persistencia (0.50 - 1.00) para evitar sobreajuste."""
    actual = np.asarray(actual, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    delta = np.asarray(prediction, dtype=float) - baseline
    best_weight = 1.0
    best_rmse = rmse(actual, prediction)
    for weight in np.arange(0.50, 1.0001, 0.025):
        candidate = baseline + weight * delta
        candidate_rmse = rmse(actual, candidate)
        if candidate_rmse < best_rmse:
            best_rmse = candidate_rmse
            best_weight = float(weight)
    return best_weight


def conformal_quantile(errors, level=INTERVAL_CALIBRATION_QUANTILE) -> float:
    errors = np.sort(np.asarray(errors, dtype=float))
    if len(errors) == 0:
        return 1.0
    rank = int(np.ceil((len(errors) + 1) * level)) - 1
    return float(errors[min(max(rank, 0), len(errors) - 1)])


def run_backtest(development: pd.DataFrame, target: str, features: list[str]):
    target_column = f"target_{target}"
    current_column = current_air_column(target)
    horizon = target_horizon(target)
    fold_results = []

    for fold_number, (train_index, validation_index) in enumerate(
        rolling_splits(len(development), horizon), 1
    ):
        train = development.iloc[train_index]
        validation = development.iloc[validation_index]
        medians = train[features].median().fillna(0)
        lightgbm, extra_trees, ridge = make_models()
        train_delta = train[target_column] - train[current_column]
        X_tr = train[features].fillna(medians)
        X_va = validation[features].fillna(medians)
        lightgbm.fit(X_tr, train_delta)
        extra_trees.fit(X_tr, train_delta)
        ridge.fit(X_tr, train_delta)
        fold_results.append({
            "fold": fold_number,
            "actual": validation[target_column].to_numpy(),
            "baseline": validation[current_column].to_numpy(),
            "lightgbm": lightgbm.predict(X_va),
            "extra_trees": extra_trees.predict(X_va),
            "ridge": ridge.predict(X_va),
            "start": validation["date"].iloc[0].date().isoformat(),
            "end": validation["date"].iloc[-1].date().isoformat(),
        })

    # Calibración estrictamente causal walk-forward: cada fold de evaluación [2..4]
    # recibe pesos ajustados solo con los folds anteriores.
    eval_actual_parts = []
    eval_base_parts = []
    eval_pred_parts = []
    eval_fold_rmse = []

    for idx in range(2, len(fold_results)):
        past = fold_results[:idx]
        past_actual = np.concatenate([f["actual"] - f["baseline"] for f in past])
        past_lgb = np.concatenate([f["lightgbm"] for f in past])
        past_et = np.concatenate([f["extra_trees"] for f in past])
        past_ridge = np.concatenate([f["ridge"] for f in past])
        w = choose_weights(past_actual, past_lgb, past_et, past_ridge)

        fold = fold_results[idx]
        pred_f = (
            fold["baseline"]
            + w[0] * fold["lightgbm"]
            + w[1] * fold["extra_trees"]
            + w[2] * fold["ridge"]
        )
        eval_actual_parts.append(fold["actual"])
        eval_base_parts.append(fold["baseline"])
        eval_pred_parts.append(pred_f)
        eval_fold_rmse.append(rmse(fold["actual"], pred_f))

    evaluation_actual = np.concatenate(eval_actual_parts)
    evaluation_baseline = np.concatenate(eval_base_parts)
    evaluation_prediction = np.concatenate(eval_pred_parts)

    # Calibramos el shrinkage usando folds 2..3 y medimos en 4, o usamos fold 2 para 3..4;
    # cuando USE_SHRINKAGE está activo, ajustamos sobre folds 0..2 y evaluamos en 3..4.
    if USE_SHRINKAGE:
        cal_actual = np.concatenate([f["actual"] for f in fold_results[:3]])
        cal_base = np.concatenate([f["baseline"] for f in fold_results[:3]])
        w01 = choose_weights(
            np.concatenate([f["actual"] - f["baseline"] for f in fold_results[:2]]),
            np.concatenate([f["lightgbm"] for f in fold_results[:2]]),
            np.concatenate([f["extra_trees"] for f in fold_results[:2]]),
            np.concatenate([f["ridge"] for f in fold_results[:2]]),
        )
        cal_pred = (
            cal_base
            + w01[0] * np.concatenate([f["lightgbm"] for f in fold_results[:3]])
            + w01[1] * np.concatenate([f["extra_trees"] for f in fold_results[:3]])
            + w01[2] * np.concatenate([f["ridge"] for f in fold_results[:3]])
        )
        persistence_weight = choose_shrinkage(cal_actual, cal_base, cal_pred)
    else:
        persistence_weight = 1.0

    evaluation_prediction_prod = (
        evaluation_baseline
        + persistence_weight * (evaluation_prediction - evaluation_baseline)
    )

    all_actual = np.concatenate([fold["actual"] for fold in fold_results])
    all_baseline = np.concatenate([fold["baseline"] for fold in fold_results])
    all_lightgbm = np.concatenate([fold["lightgbm"] for fold in fold_results])
    all_extra = np.concatenate([fold["extra_trees"] for fold in fold_results])
    all_ridge = np.concatenate([fold["ridge"] for fold in fold_results])
    production_weights = choose_weights(
        all_actual - all_baseline, all_lightgbm, all_extra, all_ridge
    )

    residuals = evaluation_actual - evaluation_prediction_prod
    scale = np.maximum(np.abs(evaluation_prediction_prod), 2.0)
    interval_half_width = conformal_quantile(np.abs(residuals))
    interval_relative = conformal_quantile(np.abs(residuals) / scale)
    interval_lower_rel = conformal_quantile(
        np.maximum(-residuals / scale, 0.0), level=INTERVAL_SIDE_QUANTILE
    )
    interval_upper_rel = conformal_quantile(
        np.maximum(residuals / scale, 0.0), level=INTERVAL_SIDE_QUANTILE
    )

    return {
        "weights": production_weights,
        "persistence_weight": persistence_weight,
        "actual": evaluation_actual,
        "baseline": evaluation_baseline,
        "prediction": evaluation_prediction_prod,
        "all_actual": all_actual,
        "all_prediction": (
            all_baseline
            + persistence_weight
            * (
                production_weights[0] * all_lightgbm
                + production_weights[1] * all_extra
                + production_weights[2] * all_ridge
            )
        ),
        "interval_half_width_90": interval_half_width,
        "interval_relative_half_width_90": interval_relative,
        "interval_lower_relative_90": interval_lower_rel,
        "interval_upper_relative_90": interval_upper_rel,
        "interval_min_abs_90": 1.0,
        "fold_rmse": eval_fold_rmse,
        "fold_ranges": [
            {"fold": fold["fold"], "start": fold["start"], "end": fold["end"]}
            for fold in fold_results
        ],
    }


def feature_importance(lightgbm, extra_trees, ridge, features, weights):
    lightgbm_importance = np.asarray(lightgbm.feature_importances_, dtype=float)
    extra_importance = np.asarray(extra_trees.feature_importances_, dtype=float)
    if lightgbm_importance.sum():
        lightgbm_importance /= lightgbm_importance.sum()
    if extra_importance.sum():
        extra_importance /= extra_importance.sum()
    ridge_step = ridge.named_steps.get("ridgecv") or ridge.named_steps.get("ridge")
    ridge_importance = np.abs(np.asarray(ridge_step.coef_, dtype=float))
    if ridge_importance.sum():
        ridge_importance /= ridge_importance.sum()
    combined = (
        weights[0] * lightgbm_importance
        + weights[1] * extra_importance
        + weights[2] * ridge_importance
    )
    ranking = np.argsort(combined)[::-1][:20]
    return [
        {"feature": features[index], "importance": round(float(combined[index]), 6)}
        for index in ranking
    ]


def train_target(df: pd.DataFrame, target: str) -> dict:
    target_column = f"target_{target}"
    current_column = current_air_column(target)
    horizon = target_horizon(target)
    valid = df[target_column].notna() & df[current_column].notna()
    data = df.loc[valid].reset_index(drop=True)

    # Respetamos un embargo de `horizon` días entre desarrollo y el bloque de test final.
    test_size = max(MIN_TEST_DAYS, int(len(data) * FINAL_TEST_FRACTION))
    dev_end = len(data) - test_size - horizon
    if dev_end < MIN_TRAIN_DAYS + BACKTEST_WINDOWS * BACKTEST_WINDOW_DAYS:
        dev_end = len(data) - test_size
    development = data.iloc[:dev_end].copy()
    test = data.iloc[-test_size:].copy()

    gv_options = [False, True] if USE_GV else [False]
    variants = []
    for include_calendar in [False, True]:
        for include_gv in gv_options:
            features = select_features(development, target, include_calendar, include_gv)
            backtest = run_backtest(development, target, features)
            backtest_rmse = rmse(backtest["actual"], backtest["prediction"])
            persistence_rmse = rmse(backtest["actual"], backtest["baseline"])
            variants.append({
                "include_target_calendar": include_calendar,
                "include_gv": include_gv,
                "features": features,
                "backtest": backtest,
                "cv_rmse": backtest_rmse,
                "cv_persistence_rmse": persistence_rmse,
                "selection_score": backtest_rmse + 0.10 * float(np.std(backtest["fold_rmse"])),
            })

    selected = min(variants, key=lambda variant: variant["selection_score"])
    features = selected["features"]
    backtest = selected["backtest"]
    weights = backtest["weights"]
    shrinkage = backtest.get("persistence_weight", 1.0)

    development_medians = development[features].median().fillna(0)
    lightgbm_test, extra_test, ridge_test = make_models()
    development_delta = development[target_column] - development[current_column]
    X_dev = development[features].fillna(development_medians)
    X_test = test[features].fillna(development_medians)
    lightgbm_test.fit(X_dev, development_delta)
    extra_test.fit(X_dev, development_delta)
    ridge_test.fit(X_dev, development_delta)

    test_baseline = test[current_column].to_numpy()
    raw_test_delta = (
        weights[0] * lightgbm_test.predict(X_test)
        + weights[1] * extra_test.predict(X_test)
        + weights[2] * ridge_test.predict(X_test)
    )
    test_prediction = np.maximum(0.0, test_baseline + shrinkage * raw_test_delta)
    test_actual = test[target_column].to_numpy()

    cv_rmse = selected["cv_rmse"]
    cv_persistence_rmse = selected["cv_persistence_rmse"]
    test_rmse = rmse(test_actual, test_prediction)
    test_persistence_rmse = rmse(test_actual, test_baseline)
    cv_skill = 1 - cv_rmse / cv_persistence_rmse
    test_skill = 1 - test_rmse / test_persistence_rmse

    # Evaluamos la cobertura exacta con los intervalos asimétricos normalizados de producción.
    scale_test = np.maximum(np.abs(test_prediction), 2.0)
    lower_half = np.maximum(backtest["interval_lower_relative_90"] * scale_test, backtest["interval_min_abs_90"])
    upper_half = np.maximum(backtest["interval_upper_relative_90"] * scale_test, backtest["interval_min_abs_90"])
    test_low = np.maximum(0.0, test_prediction - lower_half)
    test_high = test_prediction + upper_half
    test_coverage = float(np.mean((test_actual >= test_low) & (test_actual <= test_high)))

    p85_threshold = float(np.quantile(test_actual, 0.85))
    episode_mask = test_actual >= p85_threshold
    test_episode_rmse = rmse(test_actual[episode_mask], test_prediction[episode_mask]) if episode_mask.any() else test_rmse

    quality_passed = (
        cv_skill >= MIN_CV_SKILL
        and test_skill >= MIN_TEST_SKILL
        and test_coverage >= MIN_TEST_COVERAGE
    )
    production_method = "ensemble" if quality_passed else "persistence"

    final_medians = data[features].median().fillna(0)
    final_lightgbm, final_extra, final_ridge = make_models()
    full_delta = data[target_column] - data[current_column]
    X_full = data[features].fillna(final_medians)
    final_lightgbm.fit(X_full, full_delta)
    final_extra.fit(X_full, full_delta)
    final_ridge.fit(X_full, full_delta)

    seasonal_medians = {}
    for month, month_data in data.groupby(data["date"].dt.month):
        month_medians = month_data[features].median().fillna(final_medians)
        seasonal_medians[str(int(month))] = {
            column: float(month_medians[column]) for column in features
        }

    artifact = {
        "model_version": "forecast_v10",
        "pipeline_revision": "v11",
        "target": target,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "trained_until": data["date"].iloc[-1].date().isoformat(),
        "features": features,
        "medians": {column: float(final_medians[column]) for column in features},
        "seasonal_medians": seasonal_medians,
        "lightgbm": final_lightgbm,
        "extra_trees": final_extra,
        "ridge": final_ridge,
        "weights": {
            "lightgbm": weights[0],
            "extra_trees": weights[1],
            "ridge": weights[2],
        },
        "persistence_weight": shrinkage,
        "production_method": production_method,
        "prediction_mode": "residual_ensemble",
        "interval_method": "asymmetric_normalized_conformal_90",
        "interval_half_width_90": backtest["interval_half_width_90"],
        "interval_relative_half_width_90": backtest["interval_relative_half_width_90"],
        "interval_lower_relative_90": backtest["interval_lower_relative_90"],
        "interval_upper_relative_90": backtest["interval_upper_relative_90"],
        "interval_min_abs_90": backtest["interval_min_abs_90"],
        "quality_gate": "passed" if quality_passed else "fallback_persistence",
    }
    artifact_path = MODELS_DIR / f"forecast_v10_{target}.joblib"
    joblib.dump(artifact, artifact_path)

    cv_prediction = backtest["prediction"]
    cv_actual = backtest["actual"]
    cv_baseline = backtest["baseline"]
    scale_cv = np.maximum(np.abs(cv_prediction), 2.0)
    cv_low = np.maximum(0.0, cv_prediction - np.maximum(backtest["interval_lower_relative_90"] * scale_cv, backtest["interval_min_abs_90"]))
    cv_high = cv_prediction + np.maximum(backtest["interval_upper_relative_90"] * scale_cv, backtest["interval_min_abs_90"])
    cv_coverage = float(np.mean((cv_actual >= cv_low) & (cv_actual <= cv_high)))

    metrics = {
        "model_version": "forecast_v10",
        "pipeline_revision": "v11",
        "production_method": production_method,
        "quality_gate": artifact["quality_gate"],
        "prediction_mode": "residual_ensemble",
        "forecast_horizon_days": horizon,
        "feature_variant": "with_target_calendar" if selected["include_target_calendar"] else "without_target_calendar",
        "uses_gv_features": bool(selected["include_gv"]),
        "n_features": len(features),
        "weights": artifact["weights"],
        "persistence_weight": round(shrinkage, 4),
        "cv_rmse": round(cv_rmse, 4),
        "cv_mae": round(mae(cv_actual, cv_prediction), 4),
        "cv_r2": round(r2(cv_actual, cv_prediction), 4),
        "cv_mape": round(mape(cv_actual, cv_prediction), 2),
        "cv_persistence_rmse": round(cv_persistence_rmse, 4),
        "cv_skill_vs_persistence": round(cv_skill, 4),
        "cv_directional_accuracy": round(
            directional_accuracy(cv_actual, cv_prediction, cv_baseline), 4
        ),
        "cv_fold_rmse": [round(value, 4) for value in backtest["fold_rmse"]],
        "cv_fold_rmse_std": round(float(np.std(backtest["fold_rmse"])), 4),
        "test_rmse": round(test_rmse, 4),
        "test_mae": round(mae(test_actual, test_prediction), 4),
        "test_r2": round(r2(test_actual, test_prediction), 4),
        "test_bias": round(float(np.mean(test_prediction - test_actual)), 4),
        "test_episode_p85_rmse": round(test_episode_rmse, 4),
        "test_persistence_rmse": round(test_persistence_rmse, 4),
        "test_skill_vs_persistence": round(test_skill, 4),
        "test_directional_accuracy": round(
            directional_accuracy(test_actual, test_prediction, test_baseline), 4
        ),
        "interval_method": "asymmetric_normalized_conformal_90",
        "interval_half_width_90": round(backtest["interval_half_width_90"], 4),
        "interval_relative_half_width_90": round(backtest["interval_relative_half_width_90"], 4),
        "interval_lower_relative_90": round(backtest["interval_lower_relative_90"], 4),
        "interval_upper_relative_90": round(backtest["interval_upper_relative_90"], 4),
        "interval_min_abs_90": round(backtest["interval_min_abs_90"], 4),
        "interval_calibration_quantile": INTERVAL_CALIBRATION_QUANTILE,
        "cv_interval_coverage_90": round(cv_coverage, 4),
        "test_interval_coverage_90": round(test_coverage, 4),
        "n_test": len(test),
        "test_start": test["date"].iloc[0].date().isoformat(),
        "test_end": test["date"].iloc[-1].date().isoformat(),
        "backtest_windows": backtest["fold_ranges"],
        "top_features": feature_importance(
            final_lightgbm, final_extra, final_ridge, features, weights
        ),
    }
    log(
        f"  {target:<18} CV={cv_rmse:.3f} ({cv_skill:+.1%})  "
        f"TEST={test_rmse:.3f} ({test_skill:+.1%})  "
        f"DIR={metrics['test_directional_accuracy']:.1%}  "
        f"IC90={test_coverage:.1%}  gv={selected['include_gv']}  "
        f"{artifact['quality_gate']}"
    )
    return metrics


def main():
    global REPORT_LINES, MODELS_DIR, METRICS_PATH, MANIFEST_PATH, REPORT_PATH
    global FEATURE_LIMIT, USE_SHRINKAGE, USE_GV, GV_MODE

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--feature-limit", type=int, default=0)
    parser.add_argument("--no-shrinkage", action="store_true")
    parser.add_argument("--persistence-shrinkage", action="store_true")
    parser.add_argument("--no-gv", action="store_true")
    parser.add_argument(
        "--gv-mode",
        default="regional",
        choices=["regional", "all", "lag1", "pm", "off"],
    )
    parser.add_argument("--tag", default="production")
    args = parser.parse_args()

    if args.output_dir:
        MODELS_DIR = Path(args.output_dir).resolve()
        METRICS_PATH = MODELS_DIR / "forecast_v10_metrics.json"
        MANIFEST_PATH = MODELS_DIR / "forecast_v10_manifest.json"
        REPORT_PATH = MODELS_DIR / "training_report_forecast_v10.txt"
    FEATURE_LIMIT = max(0, args.feature_limit)
    USE_SHRINKAGE = not args.no_shrinkage
    GV_MODE = args.gv_mode
    USE_GV = not args.no_gv and GV_MODE != "off"

    REPORT_LINES = []
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df, contract = load_dataset()
    log("=" * 78)
    log("FORECAST V10/v11 - modelos operativos D+1 y D+2")
    log(f"Dataset: {len(df)} días | {df['date'].min().date()} -> {df['date'].max().date()}")
    log(f"Contrato: corte {contract['cutoff_hour_local']:02d}:00 {contract['timezone']}")
    log(f"Experimento: {args.tag} | shrinkage={USE_SHRINKAGE} | gv={GV_MODE}")
    log("=" * 78)

    metrics = {}
    for target in TARGETS:
        metrics[f"target_{target}"] = train_target(df, target)

    passed = sum(value["quality_gate"] == "passed" for value in metrics.values())
    fallback_targets = [
        target for target in TARGETS
        if metrics[f"target_{target}"]["quality_gate"] == "fallback_persistence"
    ]
    ready = passed + len(fallback_targets) == len(TARGETS) and passed > 0
    artifacts = {}
    for target in TARGETS:
        artifact_path = MODELS_DIR / f"forecast_v10_{target}.joblib"
        artifacts[target] = {
            "file": artifact_path.name,
            "sha256": file_sha256(artifact_path),
        }
    manifest = {
        "model_version": "forecast_v10",
        "pipeline_revision": "v11",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_tag": args.tag,
        "feature_limit": FEATURE_LIMIT,
        "persistence_shrinkage": USE_SHRINKAGE,
        "data_start": df["date"].min().date().isoformat(),
        "data_end": df["date"].max().date().isoformat(),
        "cutoff_hour_local": contract["cutoff_hour_local"],
        "timezone": contract["timezone"],
        "feature_window": contract["feature_window"],
        "target_window": contract["target_window"],
        "targets_passed": passed,
        "targets_fallback": len(fallback_targets),
        "fallback_targets": fallback_targets,
        "targets_total": len(TARGETS),
        "forecast_horizons_days": list(HORIZONS),
        "ready_for_production": ready,
        "readiness_scope": "technical_model_gate",
        "recommended_deployment": "controlled_institutional_pilot",
        "external_validation_completed": False,
        "monitoring_required": True,
        "dataset_sha256": file_sha256(DATASET_PATH),
        "artifacts": artifacts,
        "acceptance_rules": {
            "minimum_cv_skill_vs_persistence": MIN_CV_SKILL,
            "minimum_test_skill_vs_persistence": MIN_TEST_SKILL,
            "minimum_test_interval_coverage_90": MIN_TEST_COVERAGE,
            "interval_calibration_quantile": INTERVAL_CALIBRATION_QUANTILE,
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log("=" * 78)
    log(f"Control de calidad: {passed}/{len(TARGETS)} objetivos aprobados")
    REPORT_PATH.write_text("\n".join(REPORT_LINES), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}")
        sys.exit(1)
