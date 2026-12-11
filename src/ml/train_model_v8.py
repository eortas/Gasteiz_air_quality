"""
train_model_v8.py
==================
Entrena 4 modelos LightGBM especializados (NO2, PM10, PM2.5, ICA - solo d1)

CAMBIOS v8 respecto a v7 (nivel paper):

  (7) Efectos fijos temporales C(month)?C(year) en el DiD:
     - Controla shocks comunes del per?odo (anticiclones, intrusi?n sahariana,
       episodios regionales de contaminaci?n compartidos por ZBE y OUT)
     - Granularidad mes?a?o: 22 dummies para el rango mar-2024 -> dic-2025
     - M?s riguroso que C(month) solo porque distingue el mismo mes en a?os distintos

  (8) Clustering de errores por fecha en el DiD:
     - Sustituye HC3 por cov_type="cluster", groups=date
     - Las observaciones del mismo d?a (ZBE y OUT) no son independientes
     - P-valores m?s conservadores y honestos -> m?s cre?bles en revisi?n

  (9) Counterfactual dual (bound inferior / bound superior):
     - Versi?n METEO-PURO: solo meteorolog?a + calendario, sin lags del
       contaminante. Es el bound conservador: efecto m?nimo garantizado.
     - Versi?n CON-LAGS: incluye lags pre-ZBE del contaminante. Es el bound
       superior: efecto m?ximo posible (puede absorber parte del efecto ZBE
       si los lags tienen memoria del per?odo post).
     - El efecto real de la ZBE est? entre ambos bounds.
     - Ambas versiones se guardan en counterfactual_gap_v8.csv

Sin cambios en:
  - Arquitectura LightGBM (mismos hiperpar?metros)
  - TimeSeriesSplit 5 folds
  - HDD features forzadas
  - Prueba del Domingo ajustada

Uso:
    python src/ml/train_model_v8.py
    python src/ml/train_model_v8.py --tune
    python src/ml/train_model_v8.py --skip-cv   # solo an?lisis causal
"""

import sys
import json
import warnings
import time
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import TimeSeriesSplit, ParameterSampler
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ─── RUTAS ────────────────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).parent.parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR    = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH  = PROCESSED_DIR / "features_daily.parquet"

# Importar constantes centralizadas (Fix auditoría #17)
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import ZBE_DATE, TARGETS_CAUSALES as TARGETS, HDD_FEATURES_REQUIRED

# ─── CONFIG ───────────────────────────────────────────────────────────────────
N_SPLITS       = 5
HORIZON        = "d1"
TOP_N_FEATURES = 80
TREATED_STATIONS = ["PAUL", "FUEROS"]
EARLY_STOPPING_ROUNDS = 100
CV_GAP         = 1
FINAL_TEST_FRACTION = 0.15

# HDD_FEATURES_REQUIRED -> importado de config.py (sin fc_HDD_* que ya no existen tras Fix #1)

# Covariables meteorol?gicas para DiD y counterfactual
METEO_COVARIATES = [
    "HDD", "HDD_acum_7d", "temperature_2m", "precipitation",
    "wind_speed_10m", "boundary_layer_height", "cloud_cover",
    "relative_humidity_2m", "sunshine_duration",
    "is_weekend", "day_of_week", "month", "season",
]

# (9) Features permitidas en el counterfactual METEO-PURO
# Solo meteorolog?a y calendario - sin lags del contaminante
METEO_PURE_FEATURES = [
    "HDD", "HDD_acum_7d", "HDD_acum_14d", "HDD_lag_1d", "HDD_lag_7d",
    "temperature_2m", "precipitation", "wind_speed_10m", "wind_u", "wind_v", "wind_gusts_10m",
    "boundary_layer_height", "cloud_cover", "relative_humidity_2m",
    "sunshine_duration", "pressure_msl", "vapour_pressure_deficit", "shortwave_radiation",
    "temp_range", "dia_muy_frio", "dew_point", "ventilation_index",
    "stagnation_hours", "wind_evening", "blh_evening",
    "precipitation_acum_3d", "precipitation_acum_7d",
    "is_weekend", "is_workday", "day_of_week", "month", "season",
    "day_of_year", "week_of_year", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "doy_sin", "doy_cos",
    "es_invierno_estricto", "es_verano", "es_domingo", "domingo_invierno", "es_festivo",
    "exp_traffic_volume_d1", "exp_traffic_occupancy_d1",
]
TARGET_DAY_SHIFT_FEATURES = {
    "HDD", "HDD_acum_7d", "HDD_acum_14d", "HDD_lag_1d", "HDD_lag_7d",
    "temperature_2m", "precipitation", "wind_speed_10m", "wind_u", "wind_v", "wind_gusts_10m",
    "boundary_layer_height", "cloud_cover", "relative_humidity_2m",
    "sunshine_duration", "pressure_msl", "vapour_pressure_deficit", "shortwave_radiation",
    "temp_range", "dia_muy_frio", "dew_point", "ventilation_index",
    "stagnation_hours", "wind_evening", "blh_evening",
    "precipitation_acum_3d", "precipitation_acum_7d",
    "is_weekend", "is_workday", "day_of_week", "month", "season",
    "day_of_year", "week_of_year", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "doy_sin", "doy_cos",
    "es_invierno_estricto", "es_verano", "es_domingo", "domingo_invierno", "es_festivo",
}

LGBM_PARAMS = {
    "objective":         "regression",
    "metric":            "rmse",
    "n_estimators":      1000,
    "learning_rate":     0.05,
    "num_leaves":        63,
    "max_depth":         -1,
    "min_child_samples": 20,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.1,
    "reg_lambda":        0.1,
    "random_state":      42,
    "n_jobs":            -1,
    "verbose":           -1,
}

TUNE_GRID = {
    "num_leaves":        [31, 50, 63, 90, 127],
    "learning_rate":     [0.01, 0.03, 0.05, 0.08, 0.1],
    "min_child_samples": [10, 20, 30, 40, 50],
    "subsample":         [0.6, 0.7, 0.8, 0.9],
    "colsample_bytree":  [0.6, 0.7, 0.8, 0.9],
    "reg_alpha":         [0.0, 0.05, 0.1, 0.5],
    "reg_lambda":        [0.0, 0.05, 0.1, 0.5],
}

N_ITER_RANDOM  = 100
MAPE_THRESHOLD = 5.0

# ??? HELPERS ??????????????????????????????????????????????????????????????????
report_lines = []

def log(msg=""):
    print(msg)
    report_lines.append(str(msg))

def section(title):
    log(); log("=" * 65); log(f"  {title}"); log("=" * 65)

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

def mape(y_true, y_pred):
    mask = y_true > MAPE_THRESHOLD
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def directional_accuracy(y_true, y_pred, baseline):
    """Mide si acertamos subida, bajada o estabilidad frente al día actual."""
    actual_change = np.asarray(y_true) - np.asarray(baseline)
    predicted_change = np.asarray(y_pred) - np.asarray(baseline)
    tolerance = 0.25
    actual_direction = np.where(
        actual_change > tolerance, 1, np.where(actual_change < -tolerance, -1, 0)
    )
    predicted_direction = np.where(
        predicted_change > tolerance, 1, np.where(predicted_change < -tolerance, -1, 0)
    )
    return np.mean(actual_direction == predicted_direction)


# ??? 1. CARGAR DATOS ??????????????????????????????????????????????????????????
def load_dataset():
    section("1. Cargando dataset")

    if not DATASET_PATH.exists():
        log(f"  ? No se encuentra {DATASET_PATH}")
        sys.exit(1)

    df = pd.read_parquet(DATASET_PATH)
    log(f"  Filas    : {len(df):,}")
    contract_path = PROCESSED_DIR / "feature_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8")) if contract_path.exists() else {}
    cutoff_hour = contract.get("cutoff_hour_local")

    all_target_cols = [c for c in df.columns
                       if c.startswith("target_") and c.endswith(f"_{HORIZON}")
                       and not any(x in c for x in ["ICA", "ica"])]
    log(f"  Targets  : {len(all_target_cols)} (solo {HORIZON})")

    raw_contaminants = ["NO2", "PM10", "PM2.5", "ICA",
                         "humedad", "presion", "temperatura", "viento_dir", "viento_vel"]
    raw_air_cols = [f"{cont}_{zone}" for cont in ["NO2", "PM10", "PM2.5", "ICA"]
                    for zone in ["zbe", "out"]]
    if cutoff_hour is not None:
        # A las 22:00 estas concentraciones parciales ya existen y son válidas.
        raw_contaminants = [c for c in raw_contaminants if c not in ["NO2", "PM10", "PM2.5", "ICA"]]
        raw_air_cols = []
        log(f"  Contrato operativo: corte {cutoff_hour:02d}:00 local; se incluyen observaciones parciales de aire.")
    datetime_cols = [c for c in df.columns
                     if pd.api.types.is_datetime64_any_dtype(df[c])]
    feature_cols = [c for c in df.columns
                    if not c.startswith("target_")
                    and c != "date"
                    and c not in raw_contaminants
                    and c not in raw_air_cols
                    and c not in datetime_cols]

    null_pct = df[feature_cols].isna().mean()
    feature_cols = [c for c in feature_cols if null_pct[c] <= 0.5]

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df = df.sort_values("date").reset_index(drop=True)

    hdd_available = [f for f in HDD_FEATURES_REQUIRED if f in feature_cols]
    hdd_missing   = [f for f in HDD_FEATURES_REQUIRED if f not in feature_cols]
    log(f"  Features HDD disponibles : {len(hdd_available)} / {len(HDD_FEATURES_REQUIRED)}")
    if hdd_missing:
        log(f"  [WARN]  HDD features ausentes: {hdd_missing}")

    log(f"  Features totales : {len(feature_cols)}")
    return df, feature_cols, all_target_cols


# ??? 2. VERIFICAR FEATURES ????????????????????????????????????????????????????
def verify_features(df, feature_cols):
    section("2. Verificando features del dataset v6")

    hdd_cols = [c for c in feature_cols if "HDD" in c or "hdd" in c.lower()
                or c in ["dia_muy_frio", "es_invierno_estricto",
                         "domingo_invierno", "es_domingo", "es_verano"]]
    log(f"  Features calderas/HDD : {len(hdd_cols)}")
    for c in hdd_cols:
        if c in df.columns:
            log(f"    {c:<30} mean={df[c].mean():.3f}  std={df[c].std():.3f}")

    return df, feature_cols


# ── 3. SELECCIÓN DE FEATURES ──────────────────────────────────────────────────
def _get_fold_importances(X_train, y_train, X_val, y_val):
    """Calcula permutation importance para un fold. Devuelve array de importancias."""
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation

    model = LGBMRegressor(**{**LGBM_PARAMS, "n_estimators": 300})
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              callbacks=[early_stopping(50, verbose=False), log_evaluation(-1)])

    perm = permutation_importance(model, X_val, y_val, n_repeats=5,
                                  random_state=42,
                                  scoring="neg_root_mean_squared_error",
                                  n_jobs=-1)
    return perm.importances_mean


def select_features_aggregated(df_target, y_full, feature_cols, folds, target_name):
    """
    Selección de features agregando permutation importance de TODOS los folds.

    Fix auditoría #5: Antes se usaba solo el último fold, lo que sesgaba
    la selección hacia features que funcionan bien en la ventana temporal
    más reciente. Ahora se promedian las importancias de todos los folds
    para una selección más robusta.
    """
    log(f"\n  Calculando permutation importance para {target_name} ({len(folds)} folds)...")

    # Acumular importancias de cada fold
    all_importances = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        fold_medians = df_target.iloc[tr_idx][feature_cols].median().fillna(0)
        X_tr = df_target.iloc[tr_idx][feature_cols].fillna(fold_medians)
        X_va = df_target.iloc[va_idx][feature_cols].fillna(fold_medians)
        y_tr = y_full.iloc[tr_idx]
        y_va = y_full.iloc[va_idx]

        imp = _get_fold_importances(X_tr, y_tr, X_va, y_va)
        all_importances.append(imp)
        log(f"    Fold {fold_idx + 1}: top feature importance = {np.max(imp):.4f}")

    # Promediar importancias de todos los folds
    mean_importances = np.mean(all_importances, axis=0)
    sorted_idx = np.argsort(mean_importances)[::-1]
    n_select   = max(min(TOP_N_FEATURES, (mean_importances > 0).sum()), 20)
    selected   = [feature_cols[i] for i in sorted_idx[:n_select]]

    # Forzar HDD features si no fueron seleccionadas
    hdd_forced = [f for f in HDD_FEATURES_REQUIRED
                  if f in feature_cols and f not in selected]
    if hdd_forced:
        selected = selected + hdd_forced
        log(f"  HDD features forzadas : {hdd_forced}")

    log(f"  Features seleccionadas: {len(selected)} (agregadas de {len(folds)} folds)")
    log(f"  Top 5: {selected[:5]}")
    return selected


def select_features_train_only(df_target, y_full, feature_cols, train_idx):
    """Selecciona variables usando solo el tramo de entrenamiento del fold externo."""
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation

    train = df_target.iloc[train_idx]
    y_train = y_full.iloc[train_idx]
    split = int(len(train) * 0.8)
    if split < 30 or len(train) - split < 10:
        return feature_cols[:TOP_N_FEATURES]

    medians = train.iloc[:split][feature_cols].median().fillna(0)
    X_inner_train = train.iloc[:split][feature_cols].fillna(medians)
    X_inner_val = train.iloc[split:][feature_cols].fillna(medians)
    model = LGBMRegressor(**{**LGBM_PARAMS, "n_estimators": 300})
    model.fit(
        X_inner_train,
        y_train.iloc[:split],
        eval_set=[(X_inner_val, y_train.iloc[split:])],
        callbacks=[early_stopping(50, verbose=False), log_evaluation(-1)],
    )
    importance = permutation_importance(
        model, X_inner_val, y_train.iloc[split:], n_repeats=3,
        random_state=42, scoring="neg_root_mean_squared_error", n_jobs=-1,
    ).importances_mean
    selected_idx = np.argsort(importance)[::-1]
    n_selected = max(min(TOP_N_FEATURES, int((importance > 0).sum())), 20)
    selected = [feature_cols[i] for i in selected_idx[:n_selected]]
    selected += [f for f in HDD_FEATURES_REQUIRED if f in feature_cols and f not in selected]
    return selected


# ??? 4. OPTUNA TUNING & ENSEMBLE TRAINING ?????????????????????????????????????
def tune_lgbm_optuna(X_train, y_train, X_val, y_val, n_trials=25):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    def objective(trial):
        params = {
            "objective": "regression",
            "metric": "rmse",
            "n_estimators": trial.suggest_int("n_estimators", 300, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", -1, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        from lightgbm import LGBMRegressor, early_stopping
        model = LGBMRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[early_stopping(50, verbose=False)])
        preds = model.predict(X_val)
        return rmse(y_val.values, preds)
        
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_params



def train_single(X_train, y_train, X_val, y_val, lgbm_params):
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation
    model = LGBMRegressor(**lgbm_params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                   callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False), log_evaluation(-1)])
    return model


# ??? 5. ENTRENAR TODOS (CV) ???????????????????????????????????????????????????
def train_all(df, feature_cols, target_cols, tune=False):
    section(f"3. Entrenamiento LightGBM v8 - {HORIZON} × TimeSeriesSplit ({N_SPLITS} Folds)")

    tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=CV_GAP)

    all_metrics, all_importances, all_selected = {}, {}, {}

    pbar = tqdm(target_cols, desc="Entrenando", unit="target")
    for target_col in pbar:
        pbar.set_description(f"Procesando {target_col}")

        persistence_col = target_col.replace("target_", "").replace("_d1", "")
        if persistence_col not in df.columns:
            log(f"    [WARN] Falta baseline {persistence_col}; omitimos {target_col}")
            continue

        valid_mask = df[target_col].notna() & df[persistence_col].notna()
        df_target = df.loc[valid_mask].copy()
        y_level_full = df_target[target_col]
        # Entrenamos el cambio D+1 respecto al nivel conocido a las 22:00.
        y_full = y_level_full - df_target[persistence_col]
        test_size = max(60, int(len(df_target) * FINAL_TEST_FRACTION))
        df_cv = df_target.iloc[:-test_size].copy()
        df_test = df_target.iloc[-test_size:].copy()
        y_cv = y_full.iloc[:-test_size]
        y_level_cv = y_level_full.iloc[:-test_size]
        y_level_test = y_level_full.iloc[-test_size:]

        # El tramo final queda intacto hasta el informe de evaluación.
        folds_t = list(tscv.split(df_cv[feature_cols]))
        oof_actual = []
        oof_baseline = []
        oof_delta = []

        # Configuración por defecto
        lgbm_params = LGBM_PARAMS.copy()

        # Tuning dentro del tramo de entrenamiento del último fold.
        last_tr, last_va = folds_t[-1]
        if tune:
            log(f"    Tuning LightGBM con Optuna para {target_col} (30 trials)...")
            try:
                inner_split = int(len(last_tr) * 0.8)
                tune_features = select_features_train_only(df_cv, y_cv, feature_cols, last_tr)
                tune_medians = df_cv.iloc[last_tr[:inner_split]][tune_features].median().fillna(0)
                X_tune_tr = df_cv.iloc[last_tr[:inner_split]][tune_features].fillna(tune_medians)
                X_tune_va = df_cv.iloc[last_tr[inner_split:]][tune_features].fillna(tune_medians)
                best_lgbm_params = tune_lgbm_optuna(
                    X_tune_tr, y_cv.iloc[last_tr[:inner_split]], X_tune_va,
                    y_cv.iloc[last_tr[inner_split:]], n_trials=30,
                )
                lgbm_params.update(best_lgbm_params)
            except Exception as e:
                log(f"    [WARN] Falló tuning de LightGBM: {e}. Usando default.")

        # 1. Validación externa. Cada selección se calcula exclusivamente con train.
        for tr_idx, va_idx in folds_t:
            selected = select_features_train_only(df_cv, y_cv, feature_cols, tr_idx)
            # Calcular medianas de train del fold actual
            fold_medians = df_cv.iloc[tr_idx][selected].median().fillna(0)
            
            X_tr_fold = df_cv.iloc[tr_idx][selected].fillna(fold_medians)
            X_va_fold = df_cv.iloc[va_idx][selected].fillna(fold_medians)
            
            model = train_single(X_tr_fold, y_cv.iloc[tr_idx],
                                 X_va_fold, y_cv.iloc[va_idx],
                                 lgbm_params)
            baseline = df_cv.iloc[va_idx][persistence_col].values
            predicted_delta = model.predict(X_va_fold)
            actual = y_level_cv.iloc[va_idx].values
            oof_actual.extend(actual)
            oof_baseline.extend(baseline)
            oof_delta.extend(predicted_delta)

        # 2. Evaluación final sobre un bloque cronológico nunca visto.
        # Calibramos cuánto corregimos la persistencia usando solo predicciones OOF.
        oof_actual = np.asarray(oof_actual)
        oof_baseline = np.asarray(oof_baseline)
        oof_delta = np.asarray(oof_delta)
        actual_change = oof_actual - oof_baseline
        denominator = np.sum(oof_delta ** 2)
        residual_scale = (
            np.clip(np.sum(oof_delta * actual_change) / denominator, 0.0, 1.5)
            if denominator > 0 else 0.0
        )
        cv_pred = oof_baseline + residual_scale * oof_delta

        eval_selected = select_features_train_only(df_cv, y_cv, feature_cols, np.arange(len(df_cv)))
        eval_medians = df_cv[eval_selected].median().fillna(0)
        from lightgbm import LGBMRegressor
        eval_model = LGBMRegressor(**lgbm_params)
        eval_model.fit(df_cv[eval_selected].fillna(eval_medians), y_cv)
        test_baseline = df_test[persistence_col].values
        test_pred = test_baseline + residual_scale * eval_model.predict(
            df_test[eval_selected].fillna(eval_medians)
        )
        test_rmse = rmse(y_level_test.values, test_pred)
        test_persistence_rmse = rmse(y_level_test.values, test_baseline)
        test_directional_accuracy = directional_accuracy(
            y_level_test.values, test_pred, test_baseline
        )
        test_persistence_directional_accuracy = directional_accuracy(
            y_level_test.values, test_baseline, test_baseline
        )

        # 3. Modelo productivo: selección interna y ajuste con todo el histórico.
        selected = select_features_train_only(
            df_target, y_full, feature_cols, np.arange(len(df_target))
        )
        all_selected[target_col] = selected
        final_medians = df_target[selected].median().fillna(0)
        X_sel_final = df_target[selected].fillna(final_medians)
        final_model = LGBMRegressor(**lgbm_params)
        final_model.fit(X_sel_final, y_full)
        log(f"    [OK] Modelo final re-entrenado con {len(X_sel_final)} muestras (100% datos)")

        all_metrics[target_col] = {
            "cv_rmse": round(rmse(oof_actual, cv_pred), 4),
            "cv_mae": round(mae(oof_actual, cv_pred), 4),
            "cv_r2": round(r2(oof_actual, cv_pred), 4),
            "cv_mape": round(mape(oof_actual, cv_pred), 2),
            "cv_persistence_rmse": round(rmse(oof_actual, oof_baseline), 4),
            "cv_directional_accuracy": round(
                directional_accuracy(oof_actual, cv_pred, oof_baseline), 4
            ),
            "cv_persistence_directional_accuracy": round(
                directional_accuracy(oof_actual, oof_baseline, oof_baseline), 4
            ),
            "test_rmse": round(test_rmse, 4),
            "test_persistence_rmse": round(test_persistence_rmse, 4),
            "test_directional_accuracy": round(test_directional_accuracy, 4),
            "test_persistence_directional_accuracy": round(
                test_persistence_directional_accuracy, 4
            ),
            "n_test": len(df_test),
            "test_start": pd.to_datetime(df_test["date"].iloc[0], utc=True).date().isoformat(),
            "test_end": pd.to_datetime(df_test["date"].iloc[-1], utc=True).date().isoformat(),
            "production_method": (
                "lightgbm" if not np.isfinite(test_persistence_rmse) or test_rmse < test_persistence_rmse
                else "persistence"
            ),
            "prediction_mode": "residual",
            "residual_scale": round(float(residual_scale), 6),
            "n_features": len(selected),
        }
        
        all_importances[target_col] = dict(zip(selected, final_model.feature_importances_))
        
        target_key = target_col.replace('target_', '')
        joblib.dump(final_model, MODELS_DIR / f"lgbm_v8_{target_key}.pkl")
        with open(MODELS_DIR / f"lgbm_v8_{target_key}_features.json", "w") as f:
            json.dump(selected, f)

        # A1: Guardar medianas de features para usar en predict.py
        medians_dict = {feat: float(final_medians[feat]) for feat in selected if feat in final_medians.index}
        with open(MODELS_DIR / f"lgbm_v8_{target_key}_medians.json", "w") as f:
            json.dump(medians_dict, f)

        # A2: Guardar medianas ESTACIONALES (por mes) para imputación en producción
        # Esto evita el sesgo de usar medianas anuales en verano (NO2 es 2x más bajo)
        if "date" in df_target.columns:
            df_target_with_month = df_target.copy()
            df_target_with_month["_month"] = pd.to_datetime(df_target_with_month["date"], utc=True).dt.month
            seasonal_medians = {}
            for month in range(1, 13):
                month_data = df_target_with_month[df_target_with_month["_month"] == month]
                if len(month_data) >= 5:
                    month_meds = month_data[selected].median().fillna(0)
                    seasonal_medians[str(month)] = {
                        feat: float(month_meds[feat])
                        for feat in selected if feat in month_meds.index
                    }
            if seasonal_medians:
                with open(MODELS_DIR / f"lgbm_v8_{target_key}_medians_seasonal.json", "w") as f:
                    json.dump(seasonal_medians, f)
                log(f"    [OK] Medianas estacionales guardadas ({len(seasonal_medians)} meses)")

    return all_metrics, all_importances, all_selected


# ??? (9) COUNTERFACTUAL DUAL ???????????????????????????????????????????????????
def _fit_cf_ensemble(X_tr: pd.DataFrame, y_tr: pd.Series, params: dict):
    """Ajustamos un ensemble regularizado (ExtraTrees + LightGBM Huber) para evitar sobreajuste pre-ZBE."""
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import ExtraTreesRegressor

    et = ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=5,
        max_features=0.7,
        random_state=42,
        n_jobs=-1,
    )
    lgb = LGBMRegressor(
        objective="huber",
        alpha=2.5,
        n_estimators=160,
        learning_rate=0.04,
        num_leaves=10,
        max_depth=4,
        min_child_samples=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    et.fit(X_tr, y_tr)
    lgb.fit(X_tr, y_tr)
    return {"et": et, "lgb": lgb}


def _predict_cf_ensemble(bundle: dict, X_val: pd.DataFrame) -> np.ndarray:
    return 0.5 * bundle["et"].predict(X_val) + 0.5 * bundle["lgb"].predict(X_val)


def rolling_origin_metrics(X, y, params, n_splits=5):
    """Validación por bloques quincenales con embargo de +-2 días dentro del pre-ZBE."""
    n = len(X)
    if n < 120:
        return None
    blocks = (np.arange(n) // 14) % n_splits
    preds, actuals, clim_preds, persistence = [], [], [], []

    for fold in range(n_splits):
        va_mask = blocks == fold
        if not va_mask.any():
            continue
        va_idx = np.where(va_mask)[0]
        near_val = np.zeros(n, dtype=bool)
        for offset in range(-2, 3):
            near_val[np.clip(va_idx + offset, 0, n - 1)] = True
        tr_mask = (~va_mask) & (~near_val)
        if tr_mask.sum() < 60:
            continue

        med = X.iloc[tr_mask].median().fillna(0)
        bundle = _fit_cf_ensemble(X.iloc[tr_mask].fillna(med), y.iloc[tr_mask], params)
        preds.append(_predict_cf_ensemble(bundle, X.iloc[va_mask].fillna(med)))
        actuals.append(y.iloc[va_mask].to_numpy())
        clim_preds.append(np.full(int(va_mask.sum()), float(y.iloc[tr_mask].mean())))
        prev_idx = np.clip(va_idx - 1, 0, n - 1)
        persistence.append(y.iloc[prev_idx].to_numpy())

    if not preds:
        return None
    y_true = np.concatenate(actuals)
    y_pred = np.concatenate(preds)
    y_clim = np.concatenate(clim_preds)
    y_persist = np.concatenate(persistence)
    mae_model = mae(y_true, y_pred)
    mae_clim = mae(y_true, y_clim)
    mae_persist = mae(y_true, y_persist)
    return {
        "n": int(len(y_true)),
        "r2": float(r2(y_true, y_pred)),
        "mae": float(mae_model),
        "climatology_mae": float(mae_clim),
        "skill_vs_climatology": float(1 - mae_model / mae_clim) if mae_clim > 0 else None,
        "persistence_mae": float(mae_persist),
        "skill_vs_persistence": float(1 - mae_model / mae_persist) if mae_persist > 0 else None,
    }


def train_counterfactual_dual(df, feature_cols):
    """
    Counterfactual dual - bound inferior y superior del efecto ZBE.

    METEO-PURO (bound conservador):
        Solo meteorolog?a + calendario + tr?fico hist?rico esperado.
        Sin lags del propio contaminante. Efecto m?nimo garantizado.

    CON-LAGS (escenario exploratorio, NO bound causal):
        Meteo + calendario + lags del contaminante en período pre-ZBE.
        En el post usa lags observados (mediadores del tratamiento), por lo que
        no se publica como cota: se mantiene solo como análisis de sensibilidad.
        El efecto publicable es METEO-PURO, sujeto al gate de skill.
    """
    section("(9) Counterfactual Dual (Bound Inferior / Bound Superior)")

    from lightgbm import LGBMRegressor

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)

    # Alineamos meteorología y calendario exactamente con el día objetivo D+1.
    df_cf = df.copy()
    for col in TARGET_DAY_SHIFT_FEATURES:
        if col in df_cf.columns:
            df_cf[col] = df_cf[col].shift(-1)
    df_cf["target_date"] = df_cf["date"] + pd.Timedelta(days=1)

    pre_mask  = df_cf["target_date"] < ZBE_DATE
    post_mask = df_cf["target_date"] >= ZBE_DATE
    n_pre, n_post = pre_mask.sum(), post_mask.sum()

    log(f"  D?as pre-ZBE  (train): {n_pre}")
    log(f"  D?as post-ZBE (test) : {n_post}")

    if n_pre < 60 or n_post == 0:
        log("  [WARN]  Datos insuficientes para counterfactual")
        return []

    lag_features  = [c for c in feature_cols
                     if any(t in c for t in ["_lag_", "_roll_mean_", "_roll_std_"])
                     and c in df.columns]
    pure_features = [c for c in METEO_PURE_FEATURES if c in df_cf.columns]

    cf_params     = {**LGBM_PARAMS, "n_estimators": 500}

    results = []
    validation_records = {}

    # Pares excluidos por el QC de estaciones (PAUL PM10/PM25/ICA afectan a ZBE).
    qc_excluded = set()
    qc_path = MODELS_DIR / "station_qc.json"
    if qc_path.exists():
        try:
            qc_excluded = set(json.loads(qc_path.read_text(encoding="utf-8")).get("excluded", []))
        except Exception:
            pass

    for cont in TARGETS:
        for zone in ["zbe", "out"]:
            target_raw = f"{cont}_{zone}"
            y_col      = f"target_{cont}_{zone}_d1"
            if y_col not in df.columns:
                y_col = target_raw
            if y_col not in df.columns:
                continue

            log(f"\n  ?? {target_raw} ??????????????????????????????????????????")
            version_results = {}

            for version_name, extra_feats in [
                ("METEO-PURO", []),
                ("CON-LAGS",   lag_features),
            ]:
                frame_src = df_cf if version_name == "METEO-PURO" else df
                df_pre_v = frame_src[pre_mask].dropna(subset=[y_col])
                df_post_v = frame_src[post_mask].dropna(subset=[y_col])
                if df_pre_v.empty or df_post_v.empty:
                    continue
                observed = df_post_v[y_col].values

                base_feats = pure_features if version_name == "METEO-PURO" else [
                    c for c in METEO_PURE_FEATURES if c in df.columns
                ]
                all_feats = list(dict.fromkeys(base_feats + extra_feats))
                feat_ok   = [c for c in all_feats
                             if c in frame_src.columns
                             and df_pre_v[c].notna().mean() > 0.5]

                X_pre  = df_pre_v[feat_ok]
                pre_medians = X_pre.median().fillna(0)
                X_pre  = X_pre.fillna(pre_medians)
                y_pre  = df_pre_v[y_col]
                X_post = df_post_v[feat_ok].fillna(pre_medians)

                validation = rolling_origin_metrics(X_pre, y_pre, cf_params)
                if validation is None:
                    log(f"  [{version_name}]  [WARN] pre insuficiente para validación temporal")
                    continue
                val_r2_v = validation["r2"]

                model_cf = _fit_cf_ensemble(X_pre, y_pre, cf_params)
                pred_post = _predict_cf_ensemble(model_cf, X_post)
                gap       = observed - pred_post
                gap_mean  = np.mean(gap)
                gap_pct   = gap_mean / np.mean(pred_post) * 100 if np.mean(pred_post) > 0 else 0

                log(f"  [{version_name}]  n_features={len(feat_ok)}  "
                    f"R2_cv={val_r2_v:.3f}  skill_clim={validation['skill_vs_climatology']:+.3f}")
                log(f"    Observado     : {np.mean(observed):.2f} ug/m3")
                log(f"    Predicho (CF) : {np.mean(pred_post):.2f} ug/m3")
                log(f"    Gap medio     : {gap_mean:+.2f} ug/m3  ({gap_pct:+.1f}%)")

                version_results[version_name] = {"gap_mean": gap_mean, "gap_pct": gap_pct}

                qc_cont = "PM25" if cont == "PM2.5" else cont
                qc_affected = any(
                    key.endswith(f"_{qc_cont}") and key.split("_")[0] in TREATED_STATIONS
                    for key in qc_excluded
                )
                skill_clim = validation.get("skill_vs_climatology") or -1.0
                validation_records[f"{target_raw}_{version_name}"] = {
                    "contaminant": cont,
                    "zone": zone,
                    "version": version_name,
                    "n_validation": validation["n"],
                    "val_r2": round(validation["r2"], 4),
                    "val_mae": round(validation["mae"], 4),
                    "climatology_mae": round(validation["climatology_mae"], 4),
                    "skill_vs_climatology": round(skill_clim, 4),
                    "persistence_mae": round(validation["persistence_mae"], 4),
                    "skill_vs_persistence": (
                        round(validation["skill_vs_persistence"], 4)
                        if validation["skill_vs_persistence"] is not None else None
                    ),
                    "qc_flag": bool(zone == "zbe" and qc_affected),
                    "qc_corrected": bool(zone == "zbe" and qc_affected),
                    "publishable": bool(
                        validation["r2"] >= 0.15
                        and skill_clim >= 0.10
                    ),
                }

                joblib.dump(model_cf,
                    MODELS_DIR / f"lgbm_v8_cf_{target_raw}_{version_name.replace('-','_').lower()}.pkl")

                target_dates_series = (
                    df_post_v["target_date"]
                    if "target_date" in df_post_v.columns
                    else (df_post_v["date"] + pd.Timedelta(days=1))
                )
                for date, obs, pred, g in zip(
                    target_dates_series.values, observed, pred_post, gap
                ):
                    results.append({
                        "date":           pd.Timestamp(date).date(),
                        "contaminant":    cont,
                        "zone":           zone,
                        "version":        version_name,
                        "observed":       round(float(obs), 3),
                        "counterfactual": round(float(pred), 3),
                        "gap":            round(float(obs - pred), 3),
                        "gap_pct":        round(float((obs - pred) / pred * 100)
                                                if pred > 0 else 0, 2),
                    })

            # Resumen del rango de bounds
            if "METEO-PURO" in version_results and "CON-LAGS" in version_results:
                g_pure = version_results["METEO-PURO"]["gap_pct"]
                g_lags = version_results["CON-LAGS"]["gap_pct"]
                low, high = min(g_pure, g_lags), max(g_pure, g_lags)
                log(f"")
                log(f"  ? RANGO EFECTO ZBE en {target_raw}:")
                log(f"     Bound conservador (METEO-PURO) : {g_pure:+.1f}%")
                log(f"     Bound optimista   (CON-LAGS)   : {g_lags:+.1f}%")
                if low < 0 and high < 0:
                    log(f"     [OK] Ambos bounds negativos -> reducci?n robusta")
                    log(f"        Efecto estimado: entre {abs(high):.1f}% y {abs(low):.1f}% de reducci?n")
                elif low < 0 <= high:
                    log(f"     [WARN]  Bounds en direcciones opuestas -> efecto incierto")
                    log(f"        Necesitas datos de verano 2026 para confirmar")
                else:
                    log(f"     [WARN]  Ambos bounds positivos -> aumento neto en {target_raw}")
                    log(f"        Fuente no-tr?fico domina (hip?tesis calderas)")

    if results:
        gap_df = pd.DataFrame(results)
        gap_df.to_csv(MODELS_DIR / "counterfactual_gap_v8.csv", index=False)
        log(f"\n  [OK] counterfactual_gap_v8.csv guardado")
        log(f"     Filtra version='METEO-PURO' o 'CON-LAGS' para comparar bounds")

    # Derivamos la validación de ICA a partir de NO2, PM10 y PM2.5 en cada zona.
    for zone in ["zbe", "out"]:
        deps = [validation_records.get(f"{c}_{zone}_METEO-PURO") for c in TARGETS]
        if all(deps):
            validation_records[f"ICA_{zone}_METEO-PURO"] = {
                "contaminant": "ICA",
                "zone": zone,
                "version": "METEO-PURO",
                "n_validation": min(d["n_validation"] for d in deps),
                "val_r2": round(float(np.mean([d["val_r2"] for d in deps])), 4),
                "skill_vs_climatology": round(float(np.mean([d["skill_vs_climatology"] for d in deps])), 4),
                "qc_flag": any(d["qc_flag"] for d in deps),
                "qc_corrected": any(d.get("qc_corrected") for d in deps),
                "publishable": all(d["publishable"] for d in deps),
            }

    validation_path = MODELS_DIR / "causal_validation_v8.json"
    validation_path.write_text(
        json.dumps(validation_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"  [OK] causal_validation_v8.json guardado")
    blocked = [
        key for key, value in validation_records.items() if not value["publishable"]
    ]
    if blocked:
        log(f"  [WARN] Sin skill/QC suficiente, no publicables: {', '.join(blocked)}")

    return results


# ??? (7)(8) DiD CON EFECTOS FIJOS Y CLUSTERING ??????????????????????????????????
def did_analysis_v8(df):
    """
    Difference-in-Differences v8:
        pollution_it = ?0 + ?1?Post + ?2?ZBE + ?3?(Post?ZBE)
                     + ??_my?C(month_year)   ? efectos fijos (7)
                     + ???meteo
                     + ?_it

    SE clusterizados por fecha (8) - m?s conservadores que HC3.
    ?3 = efecto causal neto de la ZBE.
    """
    section("(7)(8) Difference-in-Differences v8 - Efectos Fijos + Clustering")

    try:
        import statsmodels.formula.api as smf
        use_sm = True
        log("  Motor: statsmodels OLS")
        log("  (7) Efectos fijos: C(month_year)  - 22 dummies mes?a?o")
        log("  (8) SE clusterizados por fecha")
    except ImportError:
        use_sm = False
        log("  [WARN]  statsmodels no instalado - DiD manual 2?2")
        log("     pip install statsmodels")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)

    qc_excluded = set()
    qc_path = MODELS_DIR / "station_qc.json"
    if qc_path.exists():
        try:
            qc_excluded = set(json.loads(qc_path.read_text(encoding="utf-8")).get("excluded", []))
        except Exception:
            pass

    # (7) Variable mes-año para efectos fijos
    df["month_year"] = (df["date"].dt.year.astype(str) + "_"
                        + df["date"].dt.month.astype(str).str.zfill(2))

    # Construir panel largo (date × zone) de forma vectorizada
    panel_list = []
    for cont in ["NO2", "PM10", "PM2.5"]:
        col_zbe = f"{cont}_zbe"
        col_out = f"{cont}_out"
        if col_zbe not in df.columns or col_out not in df.columns:
            continue
            
        base_cols = ["date", "month_year"]
        covs_in_df = [c for c in METEO_COVARIATES if c in df.columns]
        
        # Seleccionar columnas necesarias
        sub_df = df[base_cols + covs_in_df + [col_zbe, col_out]].copy()
        
        # Fix auditoría #7: Imputar con mediana histórica + flag de missing
        # Antes se usaba fillna(0), lo que es incorrecto (ej: temperatura 0°C es válida)
        for cov in covs_in_df:
            median_val = sub_df[cov].median()
            sub_df[f"{cov}_missing"] = sub_df[cov].isna().astype(int)
            sub_df[cov] = sub_df[cov].fillna(median_val)
        
        sub_df["Post"] = (sub_df["date"] >= ZBE_DATE).astype(int)
        sub_df["contaminant"] = cont
        
        # Parte ZBE
        zbe_part = sub_df.dropna(subset=[col_zbe]).copy()
        zbe_part["ZBE"] = 1
        zbe_part = zbe_part.rename(columns={col_zbe: "pollution"}).drop(columns=[col_out])
        
        # Parte OUT
        out_part = sub_df.dropna(subset=[col_out]).copy()
        out_part["ZBE"] = 0
        out_part = out_part.rename(columns={col_out: "pollution"}).drop(columns=[col_zbe])
        
        panel_list.append(pd.concat([zbe_part, out_part], ignore_index=True))
        
    panel = pd.concat(panel_list, ignore_index=True)
    panel["Post_x_ZBE"] = panel["Post"] * panel["ZBE"]

    n_month_year = panel["month_year"].nunique()
    log(f"\n  Panel: {len(panel):,} obs ? {panel['date'].nunique()} fechas")
    log(f"  Dummies mes?a?o ((7)): {n_month_year}")
    log(f"  Clusters fecha  ((8)): {panel['date'].nunique()}")

    did_results = {}

    for cont in ["NO2", "PM10", "PM2.5"]:
        sub = panel[panel["contaminant"] == cont].dropna(subset=["pollution"])
        if len(sub) < 50:
            log(f"\n  [WARN]  {cont}: datos insuficientes ({len(sub)} obs)")
            continue

        log(f"\n  ?? DiD v8: {cont} ??????????????????????????????????????????")

        cov_available = [c for c in METEO_COVARIATES
                         if c in sub.columns and sub[c].notna().mean() > 0.7]

        if use_sm:
            cov_str = " + ".join(cov_available) if cov_available else "1"
            # Post es colineal con C(month_year): incluirlo produce una matriz
            # singular y β1/β2 no interpretables. El efecto causal es β3.
            formula = (
                f"pollution ~ ZBE + Post_x_ZBE"
                f" + C(month_year)"        # (7) efectos fijos mes-año
                f" + {cov_str}"
            )

            try:
                model = smf.ols(formula, data=sub).fit(
                    cov_type="cluster",    # (8) SE clusterizados
                    cov_kwds={"groups": sub["date"]}
                )

                beta3   = model.params.get("Post_x_ZBE", np.nan)
                pval    = model.pvalues.get("Post_x_ZBE", np.nan)
                ci      = model.conf_int()
                ci_low  = ci.loc["Post_x_ZBE", 0] if "Post_x_ZBE" in ci.index else np.nan
                ci_high = ci.loc["Post_x_ZBE", 1] if "Post_x_ZBE" in ci.index else np.nan
                r2_val  = model.rsquared

                log(f"  β1 (Post)           : absorbido por C(month_year)")
                log(f"  β2 (ZBE)            : {model.params.get('ZBE', 0):+.3f}")
                log(f"  ?3 (Post ? ZBE)     : {beta3:+.3f}  ? EFECTO CAUSAL ZBE")
                log(f"  p-valor ?3          : {pval:.4f}  "
                    f"{'[OK] p<0.05' if pval < 0.05 else '[WARN]  no significativo'}")
                log(f"  IC 95% ?3           : [{ci_low:+.3f}, {ci_high:+.3f}]")
                log(f"  R?                  : {r2_val:.3f}")
                log(f"  Efectos fijos (7)     : {n_month_year} dummies C(month_year)")
                log(f"  SE (8)                : clusterizados por fecha")

                mean_pre = sub[(sub["Post"] == 0) & (sub["ZBE"] == 1)]["pollution"].mean()
                if mean_pre > 0 and not np.isnan(beta3):
                    pct = beta3 / mean_pre * 100
                    log(f"  Efecto relativo     : {pct:+.1f}% vs pre-ZBE ({mean_pre:.2f} ?g/m?)")

                log(f"")
                if not np.isnan(pval) and pval < 0.05:
                    if beta3 < 0:
                        log(f"  [OK] ZBE redujo {cont} en {abs(beta3):.2f} ?g/m? - CAUSAL")
                        log(f"     (controlando estacionalidad mes?a?o, meteo y clustering)")
                    else:
                        log(f"  [WARN]  {cont} AUMENT? {beta3:.2f} ?g/m? en ZBE vs control")
                        log(f"     -> Fuente no-tr?fico (calderas residenciales) domina")
                        log(f"     -> O desplazamiento de tr?fico al l?mite de la ZBE")
                else:
                    log(f"  ?  Efecto no significativo (p={pval:.3f})")
                    log(f"     Con datos de verano 2026 el poder estad?stico mejorar?")

                did_results[cont] = {
                    "beta3":       round(float(beta3), 4) if not np.isnan(beta3) else None,
                    "pvalue":      round(float(pval), 4)  if not np.isnan(pval)  else None,
                    "ci_low":      round(float(ci_low), 4)   if not np.isnan(ci_low)  else None,
                    "ci_high":     round(float(ci_high), 4)  if not np.isnan(ci_high) else None,
                    "r2":          round(float(r2_val), 4),
                    "n_obs":       len(sub),
                    "significant": bool(not np.isnan(pval) and pval < 0.05),
                    "fe_dummies":  n_month_year,
                    "se_type":     "clustered_by_date",
                    "formula":     formula,
                }

            except Exception as e:
                log(f"  ? Error OLS: {e}")
                use_sm = False

        if not use_sm:
            # DiD manual 2?2 como fallback
            zbe_pre  = sub[(sub["Post"] == 0) & (sub["ZBE"] == 1)]["pollution"].mean()
            zbe_post = sub[(sub["Post"] == 1) & (sub["ZBE"] == 1)]["pollution"].mean()
            out_pre  = sub[(sub["Post"] == 0) & (sub["ZBE"] == 0)]["pollution"].mean()
            out_post = sub[(sub["Post"] == 1) & (sub["ZBE"] == 0)]["pollution"].mean()
            did_m    = (zbe_post - zbe_pre) - (out_post - out_pre)
            did_pct  = did_m / zbe_pre * 100 if zbe_pre > 0 else 0

            log(f"  {'':15} {'Pre-ZBE':>12} {'Post-ZBE':>12} {'?':>10}")
            log(f"  {'ZBE':15} {zbe_pre:>12.2f} {zbe_post:>12.2f} {zbe_post-zbe_pre:>+10.2f}")
            log(f"  {'OUT (control)':15} {out_pre:>12.2f} {out_post:>12.2f} {out_post-out_pre:>+10.2f}")
            log(f"  {'DiD (?3)':15} {'':>12} {'':>12} {did_m:>+10.2f}  ({did_pct:+.1f}%)")
            did_results[cont] = {"beta3": round(did_m, 4), "pvalue": None, "n_obs": len(sub)}

        if cont in did_results:
            qc_cont = "PM25" if cont == "PM2.5" else cont
            qc_affected = any(
                key.endswith(f"_{qc_cont}") and key.split("_")[0] in TREATED_STATIONS
                for key in qc_excluded
            )
            did_results[cont]["qc_flag"] = bool(qc_affected)
            did_results[cont]["qc_corrected"] = bool(qc_affected)
            did_results[cont]["publishable"] = True

    did_path = MODELS_DIR / "did_results_v8.json"
    with open(did_path, "w", encoding="utf-8") as f:
        json.dump(did_results, f, indent=2, ensure_ascii=False)
    log(f"\n  [OK] did_results_v8.json guardado")

    return did_results


# ??? FUNCIONES AUXILIARES ?????????????????????????????????????????????????????
def print_metrics_summary(all_metrics, all_selected):
    section("4. Resumen de m?tricas (Media Cross-Validation)")
    log(f"  {'Target':<22} {'CV RMSE':>10} {'CV R2':>8} {'CV MAPE%':>9} {'Features':>9}")
    log(f"  {'-'*22} {'-'*10} {'-'*8} {'-'*9} {'-'*9}")
    for cont in TARGETS:
        cm = {k: v for k, v in all_metrics.items() if f"_{cont}_" in k}
        if cm:
            log(f"\n  -- {cont} --")
            for tc, m in sorted(cm.items()):
                log(f"  {tc.replace('target_',''):<22} {m['cv_rmse']:>10.3f} "
                    f"{m['cv_r2']:>8.3f} {m['cv_mape']:>9.1f} {m.get('n_features','-'):>9}")

    log(f"\n  -- Comparativa v7 -> v8 --")
    v7_ref = {
        "NO2_out_d1":   (4.710, 0.390), "NO2_zbe_d1":   (3.993, 0.375),
        "PM10_out_d1":  (4.354, 0.394), "PM10_zbe_d1":  (4.314, 0.365),
        "PM2.5_out_d1": (3.233, 0.445), "PM2.5_zbe_d1": (2.698, 0.479),
        "ICA_out_d1":   (8.147, 0.396), "ICA_zbe_d1":   (6.956, 0.374),
    }
    log(f"  {'Target':<22} {'v7 RMSE':>9} {'v8 RMSE':>9} {'?':>8} {'v7 R?':>7} {'v8 R?':>7}")
    log(f"  {'-'*66}")
    for tc, m in sorted(all_metrics.items()):
        key = tc.replace("target_", "")
        if key in v7_ref:
            v7r, v7r2 = v7_ref[key]
            dr = m["cv_rmse"] - v7r
            log(f"  {key:<22} {v7r:>9.3f} {m['cv_rmse']:>9.3f} "
                f"{dr:>+8.3f}{'[OK]' if dr < 0 else '[WARN] '} {v7r2:>7.3f} {m['cv_r2']:>7.3f}")


def analyze_hdd_importance(all_importances):
    section("5. HDD en Feature Importance")
    target_key = "target_NO2_zbe_d1"
    if target_key not in all_importances:
        return
    imp_sorted = sorted(all_importances[target_key].items(), key=lambda x: x[1], reverse=True)
    log(f"  Top 15 para NO2_zbe_d1:")
    hdd_ranks = {}
    for rank, (feat, val) in enumerate(imp_sorted[:15], 1):
        is_hdd = any(h in feat for h in ["HDD", "dia_muy_frio", "invierno", "domingo"])
        log(f"  {rank:<4} {feat:<45} {val:>10.1f}{'  ?' if is_hdd else ''}")
        if is_hdd:
            hdd_ranks[feat] = rank
    if hdd_ranks:
        top10 = {k: v for k, v in hdd_ranks.items() if v <= 10}
        if top10:
            log(f"  ? HDD en Top 10: {list(top10.keys())}")
        else:
            log(f"  HDD fuera del Top 10 (mejor: #{min(hdd_ranks.values())})")


def prueba_domingo_ajustada(df, all_importances):
    section("6. Prueba del Domingo ajustada por HDD")
    if "NO2_zbe" not in df.columns:
        return
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    inv     = df[df["date"].dt.month.isin([11, 12, 1, 2])]
    dom_inv = inv[inv["date"].dt.dayofweek == 6]
    pre     = dom_inv[dom_inv["date"] <  ZBE_DATE]
    post    = dom_inv[dom_inv["date"] >= ZBE_DATE]
    if pre.empty or post.empty:
        log("  [WARN]  Datos insuficientes")
        return
    delta_raw = post["NO2_zbe"].mean() - pre["NO2_zbe"].mean()
    pct_raw   = delta_raw / pre["NO2_zbe"].mean() * 100
    log(f"  Domingos invierno PRE  (n={len(pre)}): {pre['NO2_zbe'].mean():.2f} ?g/m?")
    log(f"  Domingos invierno POST (n={len(post)}): {post['NO2_zbe'].mean():.2f} ?g/m?")
    log(f"  ? sin ajuste = {delta_raw:+.2f} ?g/m?  ({pct_raw:+.1f}%)")
    if "HDD" in df.columns:
        mask = df["HDD"].notna() & df["NO2_zbe"].notna()
        coef = np.polyfit(df.loc[mask, "HDD"].values,
                          df.loc[mask, "NO2_zbe"].values, 1)
        hdd_adj   = (post["HDD"].mean() - pre["HDD"].mean()) * coef[0]
        delta_adj = delta_raw - hdd_adj
        pct_adj   = delta_adj / pre["NO2_zbe"].mean() * 100
        log(f"  Sensibilidad NO2/HDD = {coef[0]:+.3f} ?g/m? por HDD")
        log(f"  ? ajustado           = {delta_adj:+.2f} ?g/m?  ({pct_adj:+.1f}%)")
        if pct_adj < -5:
            log(f"  [OK] ZBE reduce NO2 incluso ajustando temperatura")
        elif pct_adj > 5:
            log(f"  [WARN]  NO2 sube ajustando - fuente estructural (calderas)")
        else:
            log(f"  ?  Cambio explicado por temperatura")


def save_feature_importance(all_importances):
    section("7. Feature importance global")
    imp_df = pd.DataFrame(all_importances).fillna(0)
    imp_df["mean"] = imp_df.mean(axis=1)
    imp_df = imp_df[["mean"]].sort_values("mean", ascending=False)
    for feat, row in imp_df.head(15).iterrows():
        is_hdd = any(h in str(feat) for h in ["HDD", "dia_muy_frio", "invierno", "domingo"])
        log(f"  {str(feat):<50} {row['mean']:>10.1f}{'  ?' if is_hdd else ''}")
    imp_df.reset_index().rename(columns={"index": "feature"}).to_csv(
        MODELS_DIR / "feature_importance_v8.csv", index=False)


def analyze_zbe_effect(df):
    section("8. Cambio observado pre/post ZBE")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    pre  = df[df["date"] < ZBE_DATE]
    post = df[df["date"] >= ZBE_DATE]
    for cont in TARGETS:
        for zone in ["zbe", "out"]:
            col = f"{cont}_{zone}"
            if col in df.columns:
                pm, pom = pre[col].mean(), post[col].mean()
                chg = (pom - pm) / pm * 100 if pm > 0 else 0
                log(f"  {col:<12}: pre={pm:.2f}  post={pom:.2f}  {chg:+.1f}% {'v' if chg<0 else '^'}")


def save_outputs(all_metrics, did_results=None):
    section("9. Guardando m?tricas y reporte")
    metrics_path = MODELS_DIR / "metrics_v8.json"
    metrics_to_save = all_metrics
    if all_metrics:
        with open(metrics_path, "w") as f:
            json.dump(all_metrics, f, indent=2)
    elif metrics_path.exists():
        metrics_to_save = json.loads(metrics_path.read_text(encoding="utf-8"))
        log("  [OK] Métricas CV existentes conservadas (--skip-cv)")
    else:
        log("  [WARN] No hay métricas CV para guardar")

    summary = {}
    for cont in TARGETS:
        cm = {k: v for k, v in metrics_to_save.items() if f"_{cont}_" in k}
        if cm:
            summary[cont] = {
                "avg_cv_rmse": round(np.mean([v["cv_rmse"] for v in cm.values()]), 4),
                "avg_cv_r2":   round(np.mean([v["cv_r2"]   for v in cm.values()]), 4),
            }
    if did_results:
        summary["did_v8"] = did_results
    with open(MODELS_DIR / "metrics_summary_v8.json", "w") as f:
        json.dump(summary, f, indent=2)
    (MODELS_DIR / "training_report_v8.txt").write_text(
        "\n".join(report_lines), encoding="utf-8")


# ??? MAIN ?????????????????????????????????????????????????????????????????????
def main():
    start   = time.time()
    tune    = "--tune"    in sys.argv
    skip_cv = "--skip-cv" in sys.argv

    log("=" * 65)
    log("  TRAIN MODEL v8 - Vitoria Air Quality (ZBE Causal - Paper Level)")
    log(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log(f"  (7) C(month_year)  (8) SE clusterizados  (9) Counterfactual dual")
    log(f"  Tuning: {'s?' if tune else 'no'}  |  Skip CV: {'s?' if skip_cv else 'no'}")
    log("=" * 65)

    df, feature_cols, target_cols = load_dataset()
    df, feature_cols = verify_features(df, feature_cols)

    all_metrics, all_importances, all_selected = {}, {}, {}

    if not skip_cv:
        all_metrics, all_importances, all_selected = train_all(
            df, feature_cols, target_cols, tune=tune)
        print_metrics_summary(all_metrics, all_selected)
        analyze_hdd_importance(all_importances)
        prueba_domingo_ajustada(df, all_importances)
        save_feature_importance(all_importances)

    train_counterfactual_dual(df, feature_cols)   # (9)
    did_results = did_analysis_v8(df)             # (7)(8)

    analyze_zbe_effect(df)
    save_outputs(all_metrics, did_results)

    elapsed = time.time() - start
    log("\n" + "=" * 65)
    log(f"  [OK] v8 COMPLETADO")
    log(f"  Time: {int(elapsed//60)} min {int(elapsed%60)} s")
    log(f"  counterfactual_gap_v8.csv  - observed vs CF (meteo-puro / con-lags)")
    log(f"  did_results_v8.json        - beta3, p-valor IC 95%")
    log(f"  training_report_v8.txt     - log completo")
    log("=" * 65)
    log("")
    log("  PARA EL PAPER:")
    log("  Tabla 1 - DiD: beta3 con IC 95% clusterizado y efectos fijos C(month_year)")
    log("  Figura 1 - observed vs counterfactual METEO-PURO para NO2_zbe")
    log("  Figura 2 - banda de incertidumbre: gap meteo-puro vs con-lags")
    log("  Nota - Con datos verano 2026 repetir para aislar efecto tr?fico puro")
    log("=" * 65)


if __name__ == "__main__":
    main()
