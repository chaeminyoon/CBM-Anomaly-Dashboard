"""Offline unit tests for CBM synthetic vibration benchmark and threshold calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import config
from evaluation.synthetic_data_generator import FAULT_TYPES, generate_benchmark, generate_voyage
from utils.threshold_utils import describe, fit_threshold_rule, is_extrapolated, threshold_for


def test_generate_voyage_healthy_and_fault_labels():
    healthy_df, healthy_labels, healthy_sev = generate_voyage(40, seed=1)
    assert len(healthy_df) == 40
    assert int(healthy_labels.sum()) == 0
    assert float(healthy_sev.max()) == 0.0
    assert config.CONDITION_COLUMN in healthy_df.columns

    fault_df, fault_labels, fault_sev = generate_voyage(
        60, fault="unbalance", fault_start=20, fault_len=20, seed=2
    )
    assert int(fault_labels.sum()) == 20
    assert np.isclose(fault_sev[20], 0.15)
    assert np.isclose(fault_sev[39], 1.0)
    assert len(fault_df) == 60


def test_generate_benchmark_contains_all_fault_types():
    train_df, test_df = generate_benchmark(
        seed=7, n_train=60, n_test_normal=30, n_fault_voyages=1, fault_voyage_len=30, fault_len=15
    )

    assert len(train_df) == 60
    assert "label" not in train_df.columns
    assert set(FAULT_TYPES).issubset(set(test_df["fault_type"].unique()))
    assert int(test_df["label"].sum()) == len(FAULT_TYPES) * 15


def _fitted_detector(n_windows: int = 600):
    train_df, _, _ = generate_voyage(n_windows, seed=42)
    feature_cols = [c for c in train_df.columns if c != "timestamp"]
    scaler = StandardScaler().fit(train_df[feature_cols])
    model = IsolationForest(n_estimators=20, random_state=42).fit(scaler.transform(train_df[feature_cols]))
    return model, scaler, feature_cols, train_df


def test_threshold_rules_static_pot_and_conditional_behave_consistently():
    model, scaler, feature_cols, train_df = _fitted_detector(600)

    static_rule = fit_threshold_rule(model, scaler, feature_cols, train_df, mode="static")
    assert static_rule["mode"] == "static"
    assert static_rule["fallback_reason"] is None
    assert isinstance(threshold_for(static_rule, train_df), float)
    assert "static quantile" in describe(static_rule)

    pot_rule = fit_threshold_rule(model, scaler, feature_cols, train_df, mode="pot")
    assert pot_rule["mode"] == "pot"
    assert isinstance(threshold_for(pot_rule, train_df), float)
    assert "POT / EVT" in describe(pot_rule)

    cond_rule = fit_threshold_rule(model, scaler, feature_cols, train_df, mode="conditional")
    assert cond_rule["mode"] == "conditional"
    thresholds = threshold_for(cond_rule, train_df)
    assert isinstance(thresholds, np.ndarray)
    assert len(thresholds) == len(train_df)
    assert "conditional on" in describe(cond_rule)

    lo, hi = cond_rule["trained_range"]
    extrap = is_extrapolated(cond_rule, [lo - 50.0, (lo + hi) / 2.0, hi + 50.0])
    assert extrap.tolist() == [True, False, True]


def test_conditional_threshold_falls_back_to_static_when_data_insufficient():
    model, scaler, feature_cols, train_df = _fitted_detector(60)
    rule = fit_threshold_rule(model, scaler, feature_cols, train_df, mode="conditional")

    assert rule["mode"] == "static"
    assert "too few calibration windows" in rule["fallback_reason"]
    assert not is_extrapolated(rule, [100.0, 200.0]).any()
