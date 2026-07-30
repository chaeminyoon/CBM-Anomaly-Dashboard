"""
Label-free audit of threshold calibration on unlabeled field data.

Why a separate script
---------------------
evaluation/dynamic_threshold_eval.py answers "does the conditional threshold
detect faults better?" — which needs labels, and therefore the synthetic
benchmark. Real shaft data has no labels, so that question cannot be asked of
it at all.

But the *diagnosis* that motivated the conditional rule needs no labels:

  * does the flag rate match its nominal target overall?
  * does it stay near that target across operating points, or does the average
    hide a wide spread?
  * does the audit set visit operating points the calibration set never saw,
    and does flagging explode there?

Those are properties of healthy-baseline data plus a condition channel (RPM),
so they can be measured on real sensor data directly. This script does exactly
that and nothing more — it deliberately reports no precision/recall/F1,
because without labels any such number would be fiction.

Interpreting the output
-----------------------
The audit assumes the calibration set is predominantly healthy (the same
assumption the production pipeline already makes when it calibrates on
training data). A high flag rate is then evidence of *miscalibration or
unfamiliar operating conditions*, not proof of machine faults — which is the
point: it separates "the threshold is wrong here" from "the machine is sick".

Usage
-----
    # audit the shipped synthetic data (demonstration)
    python evaluation/threshold_field_audit.py

    # audit real field data (same schema: RPM channel + vibration features)
    python evaluation/threshold_field_audit.py \
        --calibration data/field_healthy.parquet \
        --audit data/field_recent.parquet

    # a different condition channel or target rate
    python evaluation/threshold_field_audit.py --condition-col LOAD_PCT --rate 0.01
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config                                    # noqa: E402
from utils import threshold_utils                # noqa: E402


def load_table(path):
    if path.lower().endswith(('.parquet', '.pq')):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def feature_columns(df, condition_col):
    cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for drop in ('timestamp', 'label', 'fault_type'):
        if drop in cols:
            cols.remove(drop)
    if condition_col not in cols:
        raise SystemExit(
            f"condition column '{condition_col}' is not a numeric column of the data; "
            f"pass --condition-col with one of: {cols[:8]}...")
    return cols


def resolve_model(df_cal, feature_cols, scaler, prefer_mlflow):
    """The deployed MLflow model when available, else a fresh Isolation Forest.

    Auditing the deployed model is the point; fitting a fresh one keeps the
    script usable on a machine with no MLflow store (and is reported as such).
    """
    if prefer_mlflow:
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            client = MlflowClient()
            exp = client.get_experiment_by_name(config.MLFLOW_EXPERIMENT_NAME)
            if exp is not None:
                runs = client.search_runs(
                    [exp.experiment_id],
                    filter_string="params.model_type = 'IsolationForest'",
                    order_by=["start_time DESC"], max_results=1)
                if runs:
                    run_id = runs[0].info.run_id
                    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
                    return model, f"MLflow run {run_id[:12]} (deployed model)"
        except Exception as e:
            print(f"  note: could not load the MLflow model ({e}); "
                  "falling back to a freshly fitted Isolation Forest")
    from sklearn.ensemble import IsolationForest
    model = IsolationForest(contamination=config.CONTAMINATION_RATE,
                            n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(scaler.transform(df_cal[feature_cols]))
    return model, "freshly fitted Isolation Forest (no MLflow model used)"


def audit(rule_mode, model, scaler, feature_cols, df_cal, df_audit,
          condition_col, n_bins, cal_range):
    rule = threshold_utils.fit_threshold_rule(
        model, scaler, feature_cols, df_cal, mode=rule_mode)
    scores = model.score_samples(scaler.transform(df_audit[feature_cols]))
    thr = np.broadcast_to(
        np.asarray(threshold_utils.threshold_for(rule, df_audit), dtype=float),
        scores.shape)
    flagged = scores < thr

    cond = df_audit[condition_col].to_numpy(dtype=float)
    # qcut on an ndarray yields a Categorical (no .cat accessor)
    bins = pd.qcut(cond, n_bins, duplicates='drop')
    by_bin = []
    for b in bins.categories:
        m = np.asarray(bins == b)
        by_bin.append((f"{b.left:.0f}-{b.right:.0f}", int(m.sum()),
                       float(flagged[m].mean())))
    rates = [r for _, _, r in by_bin]

    # Coverage is a property of the data, not of the rule: compare against the
    # calibration range directly so every mode reports it (is_extrapolated is
    # rule-specific and returns all-False for non-conditional rules).
    lo, hi = cal_range
    ext = (cond < lo) | (cond > hi)
    return dict(rule=rule, flagged=flagged, thr=thr, scores=scores,
                by_bin=by_bin, spread=(max(rates) - min(rates)) if rates else 0.0,
                overall=float(flagged.mean()),
                ext=ext,
                ext_rate=float(flagged[ext].mean()) if ext.any() else None,
                in_rate=float(flagged[~ext].mean()) if (~ext).any() else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calibration', default=config.DATA_PATH,
                    help='healthy baseline used to calibrate the threshold')
    ap.add_argument('--audit', default=None,
                    help='data to audit (default: the calibration set itself)')
    ap.add_argument('--condition-col', default=config.CONDITION_COLUMN,
                    help='operating-point channel to condition on / bin by')
    ap.add_argument('--rate', type=float, default=None,
                    help=f'target false-alarm rate (default {config.FALSE_ALARM_RATE})')
    ap.add_argument('--bins', type=int, default=4,
                    help='number of operating-point bins for the breakdown')
    ap.add_argument('--modes', default='static,conditional',
                    help='comma-separated threshold rules to compare')
    ap.add_argument('--no-mlflow', action='store_true',
                    help='skip the MLflow model and fit a fresh detector')
    ap.add_argument('--figure', default=None,
                    help='optional path to write a flag-rate-by-regime figure')
    args = ap.parse_args()

    if args.rate is not None:
        config.FALSE_ALARM_RATE = args.rate
    config.CONDITION_COLUMN = args.condition_col

    from sklearn.preprocessing import StandardScaler

    df_cal = load_table(args.calibration)
    df_audit = load_table(args.audit) if args.audit else df_cal
    same = args.audit is None
    feature_cols = feature_columns(df_cal, args.condition_col)
    missing = [c for c in feature_cols if c not in df_audit.columns]
    if missing:
        raise SystemExit(f"audit data is missing calibration features: {missing[:6]}")

    scaler = StandardScaler().fit(df_cal[feature_cols])
    model, model_desc = resolve_model(df_cal, feature_cols, scaler, not args.no_mlflow)

    cal_cond = df_cal[args.condition_col].to_numpy(dtype=float)
    aud_cond = df_audit[args.condition_col].to_numpy(dtype=float)

    print("=" * 78)
    print("Threshold field audit (label-free)")
    print("=" * 78)
    print(f"model        : {model_desc}")
    print(f"calibration  : {args.calibration}  ({len(df_cal)} windows, "
          f"{args.condition_col} {cal_cond.min():.0f}-{cal_cond.max():.0f})")
    print(f"audit        : {'same as calibration' if same else args.audit}"
          f"  ({len(df_audit)} windows, "
          f"{args.condition_col} {aud_cond.min():.0f}-{aud_cond.max():.0f})")
    print(f"target rate  : {config.FALSE_ALARM_RATE:.1%}")
    outside = ((aud_cond < cal_cond.min()) | (aud_cond > cal_cond.max())).mean()
    print(f"coverage     : {outside:.1%} of audit windows sit outside the "
          f"calibrated {args.condition_col} range")
    if same:
        print("\nNOTE: auditing the calibration set itself only checks self-consistency.")
        print("      Point --audit at held-out or recent data for a meaningful result.")

    results = {}
    for mode in [m.strip() for m in args.modes.split(',') if m.strip()]:
        r = audit(mode, model, scaler, feature_cols, df_cal, df_audit,
                  args.condition_col, args.bins,
                  (float(cal_cond.min()), float(cal_cond.max())))
        results[mode] = r
        print(f"\n--- rule: {mode} ---")
        print(f"  {threshold_utils.describe(r['rule'])}")
        print(f"  overall flag rate : {r['overall']:.1%} "
              f"(target {config.FALSE_ALARM_RATE:.1%})")
        print(f"  by {args.condition_col} bin:")
        for label, n, rate in r['by_bin']:
            bar = '#' * int(round(rate * 60))
            print(f"    {label:>12} (n={n:>5}) {rate:>6.1%} {bar}")
        print(f"  spread across bins: {r['spread']:.1%}")
        if r['ext_rate'] is not None:
            print(f"  outside calibrated range: {r['ext_rate']:.1%} flagged "
                  f"({int(r['ext'].sum())} windows) vs {r['in_rate']:.1%} inside")

    print("\n" + "=" * 78)
    print("Reading")
    print("=" * 78)
    base = results.get('static')
    cond = results.get('conditional')
    if base:
        if base['spread'] > 3 * config.FALSE_ALARM_RATE:
            print(f"! The static rule's flag rate varies by {base['spread']:.1%} across "
                  f"{args.condition_col} bins against a {config.FALSE_ALARM_RATE:.0%} target.")
            print("  One global cutoff is not delivering one false-alarm rate here.")
        else:
            print(f"  The static rule looks reasonably uniform across {args.condition_col} "
                  f"(spread {base['spread']:.1%}); conditioning may not be needed.")
        if base['ext_rate'] is not None and base['in_rate'] is not None \
                and base['ext_rate'] > 3 * max(base['in_rate'], 1e-9):
            print(f"! Windows outside the calibrated {args.condition_col} range are flagged "
                  f"{base['ext_rate'] / max(base['in_rate'], 1e-9):.0f}x more often than "
                  "inside it — alarms there reflect unfamiliar operating conditions.")
    if base and cond:
        delta = base['spread'] - cond['spread']
        verb = 'narrows' if delta > 0 else 'widens'
        print(f"  Conditioning on {args.condition_col} {verb} the spread "
              f"{base['spread']:.1%} -> {cond['spread']:.1%}.")
        if delta <= 0:
            print("  A conditional threshold does not help here: the score may already "
                  "account for the operating point (e.g. it is an input feature).")
    print("\nThis audit says nothing about detection quality — that needs labels.")
    print("Run evaluation/dynamic_threshold_eval.py for the labeled comparison.")

    if args.figure:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        modes = list(results)
        labels = [b[0] for b in results[modes[0]]['by_bin']]
        x = np.arange(len(labels))
        w = 0.8 / len(modes)
        colors = ['#9AA3AE', '#0F4C81', '#2F7D5C', '#C4762E']
        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=110)
        for i, m in enumerate(modes):
            ax.bar(x + (i - (len(modes) - 1) / 2) * w,
                   [b[2] for b in results[m]['by_bin']], w, color=colors[i % 4],
                   label=f"{m} (spread {results[m]['spread']:.1%})")
        ax.axhline(config.FALSE_ALARM_RATE, color='#C4453C', ls='--', lw=1.2)
        ax.text(x[-1] + 0.45, config.FALSE_ALARM_RATE * 1.06,
                f'target {config.FALSE_ALARM_RATE:.0%}', fontsize=8,
                color='#C4453C', ha='right')
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_xlabel(f'{args.condition_col} bin')
        ax.set_ylabel('flag rate on audited windows')
        ax.set_title('Threshold field audit — flag rate by operating point')
        ax.legend(fontsize=8.5); ax.grid(alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(args.figure, bbox_inches='tight', facecolor='white')
        print(f"\nfigure: {args.figure}")
    print("FIELD_AUDIT_OK")


if __name__ == '__main__':
    main()
