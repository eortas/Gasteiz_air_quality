"""Tests de integridad temporal, QC, features, inferencia y drift."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from config import ZBE_DATE, compute_ica_subindex, local_date_from_utc, localize_madrid_to_utc  # noqa: E402
from features.build_features_v6 import _apply_qc_from_since, apply_local_cutoff  # noqa: E402
from features.weather_forecast_features import aggregate_forecast_day_features  # noqa: E402
from ml import check_drift, predict as predict_mod, train_forecast_v10  # noqa: E402
from transformation.prepare_air_clean import clean as clean_air  # noqa: E402


def test_localize_madrid_to_utc_handles_dst():
    """Verificamos conversión a UTC en cambio de hora de primavera y otoño."""
    series = pd.Series([
        "2026-01-15T12:00:00",
        "2026-07-15T12:00:00Z",  # sufijo UTC erróneo en descarga legacy
        "2026-03-29T02:30:00",   # hora inexistente en salto de primavera
        "2026-10-25T02:30:00",   # hora ambigua en retorno de otoño
    ])
    utc_ts = localize_madrid_to_utc(series, strip_existing_tz=True)
    assert utc_ts.notna().all()
    assert utc_ts.iloc[0] == pd.Timestamp("2026-01-15T11:00:00Z")
    assert utc_ts.iloc[1] == pd.Timestamp("2026-07-15T10:00:00Z")


def test_apply_local_cutoff_excludes_hours_after_22():
    """Verificamos que el corte de las 22:00 locales excluya 22:00 y 23:00 del día D."""
    ts = pd.date_range("2026-12-10T00:00:00+01:00", periods=24, freq="h").tz_convert("UTC")
    df = pd.DataFrame({"timestamp": ts, "val": np.arange(24)})
    cut = apply_local_cutoff(df, "timestamp", cutoff_hour=22)
    assert len(cut) == 22
    assert cut["local_hour"].max() == 21
    assert (local_date_from_utc(cut["timestamp"]) == pd.Timestamp("2026-12-10", tz="UTC")).all()


def test_qc_only_applies_from_since_date(monkeypatch, tmp_path):
    """Comprobamos que el reescalado QC no altere observaciones anteriores a `since`."""
    qc_file = tmp_path / "station_qc.json"
    qc_file.write_text(
        json.dumps({
            "excluded": ["PAUL_PM10", "PAUL_ICA"],
            "flags": {
                "PAUL_PM10": {"shift_factor": 2.0, "since": "2025-12-01"},
                "PAUL_ICA": {"since": "2025-12-01"},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr("features.build_features_v6.QC_PATH", qc_file)

    df = pd.DataFrame({
        "date": pd.to_datetime(["2025-11-30", "2025-12-01", "2025-11-30", "2025-12-01"], utc=True),
        "estacion": ["PAUL", "PAUL", "PAUL", "PAUL"],
        "contaminante": ["PM10", "PM10", "ICA", "ICA"],
        "valor": [20.0, 20.0, 10.0, 10.0],
        "valid_hours": [22, 22, 22, 22],
    })
    out = _apply_qc_from_since(df)
    pm_pre = out[(out["contaminante"] == "PM10") & (out["date"] == pd.Timestamp("2025-11-30", tz="UTC"))]["valor"].iloc[0]
    pm_post = out[(out["contaminante"] == "PM10") & (out["date"] == pd.Timestamp("2025-12-01", tz="UTC"))]["valor"].iloc[0]
    assert pm_pre == pytest.approx(20.0)
    assert pm_post == pytest.approx(10.0)
    # PAUL_ICA anterior a since se conserva y posterior se descarta.
    assert len(out[out["contaminante"] == "ICA"]) == 1
    assert out[out["contaminante"] == "ICA"]["date"].iloc[0] == pd.Timestamp("2025-11-30", tz="UTC")


def test_prepare_air_clean_respects_physical_bounds_and_real_time_gaps():
    """Verificamos rechazo de picos imposibles y que no se interpolen huecos largos."""
    rows = []
    t0 = pd.Timestamp("2026-01-10T00:00:00Z")
    for h in range(24):
        val = 10.0
        if h == 5:
            val = -5.0  # imposible -> NaN e interpolado (1h interior)
        if h == 6:
            val = 1500.0  # imposible -> NaN
        rows.append({"timestamp": t0 + pd.Timedelta(hours=h), "estacion": "FUEROS", "contaminante": "NO2", "valor": val})
    # Hueco real sin marcas horarias de 6 horas -> no debe interpolarse.
    for h in range(30, 36):
        val = np.nan if h in (31, 32, 33, 34) else 12.0
        rows.append({"timestamp": t0 + pd.Timedelta(hours=h), "estacion": "FUEROS", "contaminante": "NO2", "valor": val})

    cleaned = clean_air(pd.DataFrame(rows))
    h5 = cleaned.loc[cleaned["timestamp"] == t0 + pd.Timedelta(hours=5), "valor"].iloc[0]
    assert np.isfinite(h5) and h5 == pytest.approx(10.0)
    h32 = cleaned.loc[cleaned["timestamp"] == t0 + pd.Timedelta(hours=32), "valor"].iloc[0]
    assert pd.isna(h32)


def test_forecast_aggregation_subwindows_and_units():
    """Validamos subventanas horarias, horas de calma y agregados circulares."""
    day_df = pd.DataFrame({
        "local_hour": list(range(24)),
        "temperature_2m": [5.0] * 12 + [10.0] * 12,
        "relative_humidity_2m": [80.0] * 24,
        "precipitation": [0.5] * 4 + [0.0] * 20,
        "wind_speed_10m": [1.0] * 10 + [4.0] * 14,
        "wind_direction_10m": [180.0] * 24,
        "wind_gusts_10m": [5.0] * 24,
        "cloud_cover": [50.0] * 24,
        "boundary_layer_height": [200.0] * 12 + [600.0] * 12,
    })
    feats = aggregate_forecast_day_features(day_df, horizon=1)
    assert feats["fc_stagnation_hours_d1"] == pytest.approx(10.0)
    assert feats["fc_wet_hours_d1"] == pytest.approx(4.0)
    assert feats["fc_wind_morning_d1"] == pytest.approx(1.75)
    assert feats["fc_temp_range_d1"] == pytest.approx(5.0)
    assert feats["fc_blh_morning_d1"] == pytest.approx(200.0)
    assert feats["fc_HDD_d1"] == pytest.approx(7.5)


def test_check_drift_handles_pm25_and_caqi_ica(monkeypatch, tmp_path):
    """Comprobamos que check_drift cruce PM2.5 y use escala CAQI en ICA."""
    station_csv = tmp_path / "station_daily.csv"
    dates = pd.date_range("2026-11-01", periods=15, freq="D")
    df_st = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "PAUL_NO2": [20.0] * 15,
        "FUEROS_NO2": [20.0] * 15,
        "PAUL_PM10": [15.0] * 15,
        "FUEROS_PM10": [15.0] * 15,
        "PAUL_PM25": [10.0] * 15,
        "FUEROS_PM25": [10.0] * 15,
        "PAUL_ICA": [99.0] * 15,  # valor Kunak crudo distinto de CAQI
        "FUEROS_ICA": [99.0] * 15,
    })
    df_st.to_csv(station_csv, index=False)
    qc_file = tmp_path / "station_qc.json"
    qc_file.write_text(json.dumps({"excluded": [], "flags": {}}), encoding="utf-8")

    monkeypatch.setattr(check_drift, "STATION_PATH", station_csv)
    monkeypatch.setattr(check_drift, "QC_PATH", qc_file)

    obs = check_drift.load_observed()
    assert "PM2.5_zbe" in obs.columns
    expected_caqi = max(
        compute_ica_subindex("NO2", 20.0),
        compute_ica_subindex("PM10", 15.0),
        compute_ica_subindex("PM2.5", 10.0),
    )
    assert obs["ICA_zbe"].iloc[0] == pytest.approx(expected_caqi)


def test_predict_asymmetric_intervals_and_ridgecv_shap():
    """Verificamos intervalos conformales asimétricos y SHAP con RidgeCV."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"NO2_zbe": rng.uniform(5, 25, 80), "fc_HDD_d1": rng.uniform(0, 12, 80)})
    y = 0.2 * X["fc_HDD_d1"] - 0.1 * X["NO2_zbe"] + rng.normal(0, 0.5, 80)

    lgb = LGBMRegressor(n_estimators=20, random_state=42, verbose=-1).fit(X, y)
    et = ExtraTreesRegressor(n_estimators=20, random_state=42).fit(X, y)
    ridge = make_pipeline(RobustScaler(), RidgeCV(alphas=[1.0, 10.0])).fit(X, y)

    models = {
        "NO2_zbe_d1": {
            "model": lgb,
            "extra_model": et,
            "ridge_model": ridge,
            "features": ["NO2_zbe", "fc_HDD_d1"],
            "medians": {"NO2_zbe": 10.0, "fc_HDD_d1": 5.0},
            "seasonal_medians": {},
            "weights": {"lightgbm": 0.4, "extra_trees": 0.3, "ridge": 0.3},
            "persistence_weight": 1.0,
            "production_method": "ensemble",
            "prediction_mode": "residual_ensemble",
            "interval_method": "asymmetric_normalized_conformal_90",
            "interval_half_width_90": 4.0,
            "interval_lower_relative_90": 0.2,
            "interval_upper_relative_90": 0.4,
            "interval_min_abs_90": 1.0,
            "quality_gate": "passed",
            "model_version": "forecast_v10",
            "cv_rmse": 1.5,
            "cv_skill_vs_persistence": 0.15,
        }
    }
    row = pd.DataFrame({
        "date": [pd.Timestamp("2026-12-10", tz="UTC")],
        "NO2_zbe": [12.0],
        "fc_HDD_d1": [8.0],
    })
    out = predict_mod.predict(models, row, pred_date=pd.Timestamp("2026-12-11"))
    res = out["NO2_zbe_d1"]
    assert res["interval_method"] == "asymmetric_normalized_conformal_90"
    assert 0.0 <= res["lower"] <= res["prediction"] <= res["upper"]
    # La banda superior (0.4) debe ser mayor que la inferior (0.2).
    assert (res["upper"] - res["prediction"]) >= (res["prediction"] - res["lower"])
    assert "positive_top" in res["foresight"]


def test_train_rolling_splits_and_choose_weights_constraints():
    """Comprobamos separación temporal en folds y restricciones convexas de pesos."""
    splits = train_forecast_v10.rolling_splits(n_rows=600, gap_days=2)
    assert len(splits) == 5
    for tr, va in splits:
        assert va[0] - tr[-1] == 3  # gap_days=2 => separación de 2 días completos

    rng = np.random.default_rng(7)
    d1 = rng.normal(0, 1, 100)
    d2 = rng.normal(0, 1, 100)
    d3 = rng.normal(0, 1, 100)
    y = 0.5 * d1 + 0.3 * d2 + rng.normal(0, 0.2, 100)
    w = train_forecast_v10.choose_weights(y, d1, d2, d3)
    assert all(x >= 0.0 for x in w)
    assert sum(w) <= 1.000001
    assert w[0] > w[2] and w[1] > w[2]


def test_dedupe_prediction_history_preserves_on_time_over_daytime_rerun():
    """Verificamos que reejecuciones diurnas no sobrescriben la emisión nocturna previa."""
    on_time = {
        "prediction_date": "2026-12-12",
        "source_date": "2026-12-11",
        "generated_at": "2026-12-11T21:10:09+00:00",
        "run_type": "production",
        "predictions": {"NO2_zbe_d1": 18.4},
    }
    late_rerun = {
        "prediction_date": "2026-12-12",
        "source_date": "2026-12-11",
        "generated_at": "2026-12-12T11:20:35+00:00",
        "run_type": "production",
        "predictions": {"NO2_zbe_d1": 19.1},
    }
    newer_on_time = {
        "prediction_date": "2026-12-12",
        "source_date": "2026-12-11",
        "generated_at": "2026-12-11T22:05:00+00:00",
        "run_type": "production",
        "predictions": {"NO2_zbe_d1": 18.6},
    }

    deduped = predict_mod.dedupe_prediction_history([on_time, late_rerun])
    assert len(deduped) == 1
    assert deduped[0]["generated_at"] == on_time["generated_at"]
    assert deduped[0]["predictions"]["NO2_zbe_d1"] == 18.4

    # Entre dos emisiones válidas previas a medianoche UTC, prevalece la más reciente.
    deduped_newer = predict_mod.dedupe_prediction_history([late_rerun, on_time, newer_on_time])
    assert len(deduped_newer) == 1
    assert deduped_newer[0]["generated_at"] == newer_on_time["generated_at"]
    assert deduped_newer[0]["predictions"]["NO2_zbe_d1"] == 18.6


def test_select_fresh_row_tolerates_partial_zone_outage_and_predict_fallback():
    """Verificamos tolerancia ante caída parcial de PM en ZBE y rechazo si falta aire global."""
    frame = pd.DataFrame({
        "date": [
            pd.Timestamp("2026-12-13", tz="UTC"),
            pd.Timestamp("2026-12-14", tz="UTC"),
        ],
        "NO2_zbe": [8.7, 9.1],
        "NO2_out": [7.9, 8.4],
        "PM10_zbe": [5.5, np.nan],
        "PM10_out": [5.8, 6.4],
        "PM2.5_zbe": [3.9, np.nan],
        "PM2.5_out": [4.7, 4.9],
        "traffic_volume": [514305.0, 910200.0],
        "traffic_hours": [22, 22],
        "temperature_2m": [9.0, 7.2],
        "weather_hours": [22, 22],
    })
    cutoff = pd.Timestamp("2026-12-14", tz="UTC")
    selected = predict_mod.select_fresh_prediction_row(frame, latest_allowed=cutoff)
    assert selected["date"].iloc[0] == cutoff

    # Incluso si cae PM10 y PM2.5 en toda la ciudad (solo NO2 en ambas zonas), el corte es válido.
    pm_city_out = frame.copy()
    pm_city_out.loc[1, ["PM10_out", "PM2.5_out"]] = np.nan
    selected_no2 = predict_mod.select_fresh_prediction_row(pm_city_out, latest_allowed=cutoff)
    assert selected_no2["date"].iloc[0] == cutoff

    # Si caen casi todas las series de aire en el corte (<= 1/6) y no hay respaldo GV, el gate aborta.
    empty_air = frame.copy()
    empty_air.loc[1, ["NO2_out", "PM10_out", "PM2.5_out"]] = np.nan
    with pytest.raises(RuntimeError):
        predict_mod.select_fresh_prediction_row(empty_air, latest_allowed=cutoff, allow_stale=False)

    # Si Kunak está caído (token 403), pero la red GV tiene datos frescos ese día, se acepta el corte.
    all_kunak_down = frame.copy()
    all_kunak_down.loc[1, ["NO2_zbe", "NO2_out", "PM10_zbe", "PM10_out", "PM2.5_zbe", "PM2.5_out"]] = np.nan
    selected_gv = predict_mod.select_fresh_prediction_row(
        all_kunak_down,
        latest_allowed=cutoff,
        gv_fallback_dates={"2026-12-14"},
    )
    assert selected_gv["date"].iloc[0] == cutoff

    # Comprobamos respaldo directo gv_day_d cuando falta Kunak ese día.
    val_gv, src_gv = predict_mod.resolve_current_air_baseline(
        pd.Series({"NO2_zbe": np.nan, "kunak_gv_ratio_no2_14d": 0.5}),
        "NO2_zbe",
        pd.Series({"NO2_zbe": 10.0}),
        gv_day_d={"no2": 20.0},
    )
    assert val_gv == pytest.approx(10.0)
    assert src_gv == "gv_daily_no2"

    # Comprobamos resolución causal en cadena para baseline ausente.
    fill = pd.Series({"PM10_zbe": 11.0, "fc_HDD_d1": 5.0})
    s1 = pd.Series({"PM10_zbe": np.nan, "PM10_out": 6.4, "PM10_zbe_lag_1d": 5.5, "PM10_zbe_roll_mean_7d": 7.0})
    val, src = predict_mod.resolve_current_air_baseline(s1, "PM10_zbe", fill)
    assert val == pytest.approx(6.4)
    assert src == "PM10_out"

    s2 = pd.Series({"PM10_zbe": np.nan, "PM10_out": np.nan, "PM10_zbe_lag_1d": 5.5, "PM10_zbe_roll_mean_7d": 7.0})
    val2, src2 = predict_mod.resolve_current_air_baseline(s2, "PM10_zbe", fill)
    assert val2 == pytest.approx(5.5)
    assert src2 == "PM10_zbe_lag_1d"

    s3 = pd.Series({
        "PM10_zbe": np.nan,
        "PM10_out": np.nan,
        "PM10_zbe_lag_1d": np.nan,
        "gv_regional_pm10_lag_1d": 10.0,
        "kunak_gv_ratio_pm10_14d": 0.75,
        "PM10_zbe_roll_mean_7d": 7.0,
    })
    val3, src3 = predict_mod.resolve_current_air_baseline(s3, "PM10_zbe", fill)
    assert val3 == pytest.approx(7.5)
    assert src3 == "gv_regional_pm10_lag_1d"

    s4 = pd.Series({"PM10_zbe": np.nan, "PM10_out": np.nan, "PM10_zbe_lag_1d": np.nan, "PM10_zbe_roll_mean_7d": 7.0})
    val4, src4 = predict_mod.resolve_current_air_baseline(s4, "PM10_zbe", fill)
    assert val4 == pytest.approx(7.0)
    assert src4 == "PM10_zbe_roll_mean_7d"

    # Y verificamos que predict() reconstruye sin fallar cuando falta PM10_zbe en D.
    rng = np.random.default_rng(19)
    X = pd.DataFrame({"PM10_zbe": rng.uniform(4, 20, 60), "fc_HDD_d1": rng.uniform(0, 12, 60)})
    y = rng.normal(0.0, 1.0, 60)
    models = {
        "PM10_zbe_d1": {
            "model": LGBMRegressor(n_estimators=15, random_state=42, verbose=-1).fit(X, y),
            "extra_model": ExtraTreesRegressor(n_estimators=15, random_state=42).fit(X, y),
            "ridge_model": make_pipeline(RobustScaler(), RidgeCV(alphas=[1.0, 10.0])).fit(X, y),
            "features": ["PM10_zbe", "fc_HDD_d1"],
            "medians": {"PM10_zbe": 11.0, "fc_HDD_d1": 5.0},
            "seasonal_medians": {},
            "weights": {"lightgbm": 0.4, "extra_trees": 0.3, "ridge": 0.3},
            "persistence_weight": 1.0,
            "production_method": "ensemble",
            "prediction_mode": "residual_ensemble",
            "interval_method": "asymmetric_normalized_conformal_90",
            "interval_half_width_90": 3.0,
            "interval_lower_relative_90": 0.2,
            "interval_upper_relative_90": 0.3,
            "interval_min_abs_90": 1.0,
            "quality_gate": "passed",
            "model_version": "forecast_v10",
            "cv_rmse": 2.0,
        }
    }
    row = pd.DataFrame({
        "date": [cutoff],
        "PM10_zbe": [np.nan],
        "PM10_out": [6.4],
        "fc_HDD_d1": [7.5],
    })
    out = predict_mod.predict(models, row, pred_date=pd.Timestamp("2026-12-15"))
    res = out["PM10_zbe_d1"]
    assert res["baseline_imputed"] is True
    assert res["baseline_source"] == "PM10_out"
    assert res["prediction"] >= 0.0
    assert "positive_top" in res["foresight"]


