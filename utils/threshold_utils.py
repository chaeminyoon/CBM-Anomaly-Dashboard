"""
Anomaly threshold rules: static, operating-condition-conditional, and POT/EVT.

Why this module exists
----------------------
A single global threshold delivers its nominal false-alarm rate only *on
average*. Shaft vibration amplitude scales with RPM^2, so the anomaly score of
a perfectly healthy shaft depends on the throttle setting. On the labeled
synthetic benchmark the static 95th-percentile rule produces false-alarm rates
of 0.0%-27.8% depending on the RPM quartile, and windows whose RPM falls
outside the trained range are flagged 97.6% of the time -- unfamiliar operating
conditions outrank real faults, so at a tight alarm budget the static rule
surfaces no faults at all.

Conditioning the threshold on RPM restores the intended meaning ("5% of healthy
windows at *this* operating point"). See evaluation/dynamic_threshold_eval.py
for the measurements behind these claims.

Sign convention
---------------
The dashboard works in scikit-learn's `score_samples` convention, where a
*lower* score is more anomalous. Thresholds returned here follow the same
convention: flag a sample when `score < threshold`.
"""
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

import config

# Neighbourhood size (in training samples) for the local conditional quantile.
KNN_RPM = 250
# Anchor quantile for the generalized-Pareto tail fit used by the POT rule.
POT_ANCHOR_Q = 90


def _percentile_for_mode(scores_anom: np.ndarray) -> float:
    """Threshold on the 'higher = more anomalous' scale for the configured rate."""
    return float(np.percentile(scores_anom, 100 * (1 - config.FALSE_ALARM_RATE)))


def _pot_threshold(scores_anom: np.ndarray, q: float) -> float:
    """Peaks-over-threshold (GPD tail fit) cutoff for exceedance probability q."""
    from scipy.stats import genpareto

    u = float(np.percentile(scores_anom, POT_ANCHOR_Q))
    exc = scores_anom[scores_anom > u] - u
    if len(exc) < 10:                      # too few tail points to fit
        return _percentile_for_mode(scores_anom)
    gamma, _, sigma = genpareto.fit(exc, floc=0)
    r = q * len(scores_anom) / len(exc)
    if abs(gamma) < 1e-6:
        return float(u - sigma * np.log(r))
    return float(u + (sigma / gamma) * (r ** (-gamma) - 1))


def fit_threshold_rule(model, scaler, feature_cols, df_train,
                       mode: Optional[str] = None) -> Dict:
    """Calibrate a threshold rule on healthy training data.

    Args:
        model, scaler, feature_cols: the fitted detector and its preprocessing
        df_train: healthy training windows (the calibration set)
        mode: "static" | "conditional" | "pot"; defaults to config.THRESHOLD_MODE

    Returns:
        A rule dict consumable by `threshold_for()`. Falls back to "static"
        (recording the reason) when conditional calibration is not possible.
    """
    mode = mode or config.THRESHOLD_MODE
    scores_anom = -model.score_samples(scaler.transform(df_train[feature_cols]))
    static_thr = _percentile_for_mode(scores_anom)

    def static_rule(reason=None):
        return dict(mode='static', threshold=-static_thr, fallback_reason=reason,
                    n_calibration=len(scores_anom))

    if mode == 'static':
        return static_rule()

    if mode == 'pot':
        thr = _pot_threshold(scores_anom, config.FALSE_ALARM_RATE)
        return dict(mode='pot', threshold=-thr, fallback_reason=None,
                    n_calibration=len(scores_anom))

    if mode != 'conditional':
        return static_rule(f"unknown THRESHOLD_MODE '{mode}'")

    cond_col = config.CONDITION_COLUMN
    if cond_col not in df_train.columns:
        return static_rule(f"condition column '{cond_col}' not in training data")
    cond = df_train[cond_col].to_numpy(dtype=float)
    if len(cond) < 2 * KNN_RPM:
        return static_rule(f"too few calibration windows ({len(cond)}) for "
                           f"a local quantile over '{cond_col}'")

    # Local quantile: slide a KNN_RPM-wide neighbourhood along sorted RPM and
    # take the threshold inside each. Interpolating between the resulting knots
    # gives a smooth threshold curve; np.interp clamps outside the trained
    # range, where no healthy calibration data exists.
    order = np.argsort(cond)
    cond_sorted, scores_sorted = cond[order], scores_anom[order]
    half = KNN_RPM // 2
    knot_idx = np.arange(half, len(cond_sorted) - half, max(1, KNN_RPM // 25))
    knots_x = cond_sorted[knot_idx]
    knots_y = np.array([_percentile_for_mode(scores_sorted[i - half:i + half])
                        for i in knot_idx])
    return dict(mode='conditional', condition_column=cond_col,
                knots_x=knots_x, knots_y=knots_y,
                threshold=-static_thr,          # used when the condition is missing
                trained_range=(float(cond.min()), float(cond.max())),
                fallback_reason=None, n_calibration=len(scores_anom))


def threshold_for(rule: Dict,
                  data: Optional[Union[pd.DataFrame, np.ndarray, float]] = None
                  ) -> Union[float, np.ndarray]:
    """Threshold(s) for the given samples, in `score_samples` convention.

    Flag a sample when its score is BELOW the returned threshold. Returns a
    scalar for non-conditional rules, otherwise one threshold per row.
    """
    if rule['mode'] != 'conditional':
        return rule['threshold']

    col = rule['condition_column']
    if isinstance(data, pd.DataFrame):
        if col not in data.columns:
            return rule['threshold']
        cond = data[col].to_numpy(dtype=float)
    elif data is None:
        return rule['threshold']
    else:
        cond = np.atleast_1d(np.asarray(data, dtype=float))

    thr = np.interp(cond, rule['knots_x'], rule['knots_y'])
    return -thr if len(thr) > 1 else float(-thr[0])


def is_extrapolated(rule: Dict, values) -> np.ndarray:
    """Which samples sit outside the calibrated operating range.

    Conditional thresholds are clamped there, so alarms in that region reflect
    an unfamiliar operating point as much as machine health -- worth flagging
    to the operator rather than hiding.
    """
    if rule['mode'] != 'conditional':
        return np.zeros(np.size(values), dtype=bool)
    lo, hi = rule['trained_range']
    v = np.atleast_1d(np.asarray(values, dtype=float))
    return (v < lo) | (v > hi)


def describe(rule: Dict) -> str:
    """One-line human-readable summary for the dashboard."""
    if rule['mode'] == 'conditional':
        lo, hi = rule['trained_range']
        return (f"conditional on {rule['condition_column']} "
                f"({rule['knots_y'].min():.3f}-{rule['knots_y'].max():.3f} across "
                f"{lo:.0f}-{hi:.0f}, target {config.FALSE_ALARM_RATE:.0%} false alarms)")
    label = {'static': 'static quantile', 'pot': 'POT / EVT tail fit'}[rule['mode']]
    text = f"{label} at {rule['threshold']:.3f} (target {config.FALSE_ALARM_RATE:.0%})"
    if rule.get('fallback_reason'):
        text += f" - fell back from '{config.THRESHOLD_MODE}': {rule['fallback_reason']}"
    return text
