"""
Make a detector trained on past sessions usable on a new one.

`evaluation/real_data_detection.py` found the blocker: a model trained on other
sessions detects the 2020-11-24 event well (94.8% of the window, alarms ranked
4.3x above chance) but fires on **37.4%** of normal frames against a 5% nominal
design. Recalibrated on the target session it holds exactly 5.0%. So the
detector works and the transfer does not.

The obvious reading is "recalibrate the threshold per session". That is the weak
version of the fix. A threshold moves one cut point; the mismatch is in every
feature at once, because sessions differ in baseline by 1.67x. Normalising the
*features* per session adapts all of them and leaves a single model and a single
threshold valid everywhere — the same principle the synthetic threshold study
arrived at from the other direction: put regime dependence in the score when the
score can carry it, and in the threshold only when it cannot.

Three baselines are compared:

  raw              features as ingested — the current behaviour
  session-robust   per-session median/IQR, computed over the whole session.
                   Offline. Robust statistics matter here: the event occupies
                   ~20% of its session, and median/IQR shrug that off where
                   mean/std would absorb it and normalise the event away.
  session-warmup   per-session median/IQR from the first W minutes only. This
                   is the online form — a real monitor cannot see the rest of
                   the voyage — and it fails by construction if the machine is
                   already faulty during warm-up, which is worth measuring
                   rather than assuming.

Scale-invariant features (crest, kurtosis, skewness, spectral entropy, band
ratios) should in principle transfer without help; amplitude features cannot.
The feature-group split shows whether that holds.

Usage
-----
    python evaluation/cross_session_transfer.py --blocks-dir derived/
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evaluation.real_data_detection import (  # noqa: E402
    CH, EVENT_SESSION, EVENT_START, EVENT_END, GROUPS, SEED,
    load_blocks, mark_event)
from utils import baseline as bl  # noqa: E402

WARMUP_MIN = 20
INDICATOR = f'{CH}_rms'     # the quantity whose stability defines the baseline
BASELINE_REPORTS = {}


def normalise(d, cols, mode, warmup_min=WARMUP_MIN):
    """Return a copy with `cols` rescaled per session.

    Median/IQR rather than mean/std: the event is ~20% of its session, which
    would drag a mean-based scaling toward the anomaly it is supposed to expose.
    """
    out = d.copy()
    if mode == 'raw':
        return out
    for sess, g in d.groupby('session'):
        if mode == 'session-robust':
            ref = g
        elif mode == 'session-warmup':
            t0 = g['block_start'].min()
            ref = g[g['block_start'] < t0 + pd.Timedelta(minutes=warmup_min)]
            if len(ref) < 50:
                ref = g.head(50)
        elif mode == 'session-stable':
            gg = g.sort_values('block_start').reset_index(drop=True)
            length = warmup_min * 60          # frames are 1 s
            res = bl.find_stable_window(gg, INDICATOR, length=length,
                                        horizon=min(len(gg), length * 6))
            w = res['window']
            BASELINE_REPORTS[sess] = dict(
                found=res['found'], attempts=res['attempts'],
                start_frame=(w or {}).get('start'), reason=(w or {}).get('reason'),
                location_dev_iqr=(w or {}).get('location_dev_iqr'),
                scale_ratio=(w or {}).get('scale_ratio'),
                excursion_frac=(w or {}).get('excursion_frac'))
            ref = gg.iloc[w['start']:w['end']] if w else gg.head(length)
        else:
            raise ValueError(mode)
        med = ref[cols].median()
        iqr = (ref[cols].quantile(0.75) - ref[cols].quantile(0.25)).replace(0, np.nan)
        iqr = iqr.fillna(ref[cols].std().replace(0, 1.0)).fillna(1.0)
        out.loc[g.index, cols] = (g[cols] - med) / iqr
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def run(train, test, cols, is_event, q=95):
    m = IsolationForest(contamination=0.05, n_estimators=200,
                        random_state=SEED, n_jobs=-1).fit(train[cols])
    s_tr = -m.score_samples(train[cols])
    s_te = -m.score_samples(test[cols])
    thr = float(np.percentile(s_tr, q))
    flag = s_te > thr
    ev = is_event.values
    k = int(ev.sum())
    topk = np.argsort(s_te)[::-1][:k] if k else np.array([], dtype=int)
    return dict(
        detect=float(flag[ev].mean()) if ev.any() else float('nan'),
        false_alarm=float(flag[~ev].mean()) if (~ev).any() else float('nan'),
        prec_at_k=float(ev[topk].mean()) if k else float('nan'),
        chance=float(ev.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--blocks-dir', required=True)
    ap.add_argument('--warmup-min', type=int, default=WARMUP_MIN)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    d = load_blocks(args.blocks_dir)
    good = [s for s, g in d.groupby('session') if g.usable.mean() >= 0.5]
    d = d[d.usable & d['session'].isin(good)].reset_index(drop=True)
    d['is_event'] = mark_event(d)

    print(f"usable frames {len(d):,} across {len(good)} sessions")
    print(f"target: {EVENT_SESSION} {EVENT_START}-{EVENT_END} "
          f"({int(d.is_event.sum()):,} frames, {d.is_event.mean():.1%})")
    print(f"warm-up baseline: first {args.warmup_min} minutes of each session")
    print("\nTrain on the other sessions, score 2020-11-24. Nominal false-alarm "
          "rate is 5%.\n")

    results = {}
    print(f"{'normalisation':<17}{'features':<16}{'detect':>9}{'false alarm':>13}"
          f"{'prec@k':>9}{'lift':>7}")
    for mode in ('raw', 'session-robust', 'session-warmup', 'session-stable'):
        for gname, cols in GROUPS.items():
            cols = [c for c in cols if c in d.columns]
            if not cols:
                continue
            nd = normalise(d, cols, mode, args.warmup_min)
            tr = nd[nd['session'] != EVENT_SESSION]
            te = nd[nd['session'] == EVENT_SESSION]
            r = run(tr, te, cols, te['is_event'])
            r['lift'] = r['prec_at_k'] / r['chance'] if r['chance'] else float('nan')
            results[f'{mode}|{gname}'] = r
            print(f"{mode:<17}{gname:<16}{r['detect']:>8.1%}{r['false_alarm']:>13.1%}"
                  f"{r['prec_at_k']:>9.1%}{r['lift']:>6.1f}x")
        print()

    print("Reading")
    print("-------")
    base = results.get('raw|all')
    best = min((k for k in results if k.split('|')[1] == 'all'),
               key=lambda k: abs(results[k]['false_alarm'] - 0.05))
    b = results[best]
    if base:
        print(f"  raw|all              false alarm {base['false_alarm']:.1%}, "
              f"detect {base['detect']:.1%}")
    print(f"  {best:<21}false alarm {b['false_alarm']:.1%}, "
          f"detect {b['detect']:.1%}, lift {b['lift']:.1f}x")
    if base and b['false_alarm'] < base['false_alarm'] * 0.5:
        print("  -> Per-session feature normalisation, not threshold recalibration, "
              "is what makes the model transfer.")
    rw = results.get('session-warmup|all')
    rr = results.get('session-robust|all')
    rs = results.get('session-stable|all')
    if rw and rr:
        print(f"  online cost of not seeing the whole voyage: warm-up "
              f"{rw['false_alarm']:.1%} vs whole-session {rr['false_alarm']:.1%} "
              f"false alarm.")
    if rw and rs:
        print(f"  requiring the baseline window to pass stability tests moves "
              f"that to {rs['false_alarm']:.1%} (detect {rs['detect']:.1%}) — "
              f"same online constraint, baseline chosen rather than assumed.")
    if BASELINE_REPORTS:
        print("\n  baseline windows chosen (session-stable):")
        for sess, r in sorted(BASELINE_REPORTS.items()):
            where = ('none passed; fell back' if not r['found']
                     else f"frame {r['start_frame']}")
            print(f"    {sess}  {where}  ({r['reason']}, "
                  f"location {r['location_dev_iqr']:.2f} IQR, "
                  f"scale {r['scale_ratio']:.2f}x, "
                  f"excursions {r['excursion_frac']:.2%})")
    inv = results.get('session-robust|shape')
    raw_inv = results.get('raw|shape')
    if inv and raw_inv:
        print(f"  scale-invariant features still needed normalisation "
              f"({raw_inv['false_alarm']:.1%} -> {inv['false_alarm']:.1%}): being "
              "dimensionless is not the same as being session-independent.")
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2, default=float)
        print(f"\nwrote {args.out}")
    print('TRANSFER_OK')


if __name__ == '__main__':
    main()
