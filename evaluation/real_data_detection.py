"""
Run the detectors on the real export and see whether they find the real event.

Every performance number this repository reports so far comes from the
synthetic benchmark; the models have never scored a measurement. This closes
that gap using the feature table from `ingest/ingest_real_export.py`.

The reference region
--------------------
The 2020-11-24 session contains a one-hour window (10:20-11:20) where the
vibration background triples and 130 seconds carry impulses reaching 60x the
session standard deviation. It has a clear start and end and nothing comparable
occurs in the other 4.5 sessions, so it is the closest thing to a labelled
event this unlabelled corpus offers.

**It is not a label, and one comparison here would be circular.** The window was
found *by looking at amplitude*, so scoring an amplitude-based detector against
it partly measures the definition rather than the detector. Three things can be
measured without that problem, and they are the point of this script:

  * **False alarms elsewhere.** Independent of how the window was chosen, and
    the number that decides whether the thing is deployable.
  * **Transfer across sessions.** Train on other sessions, score 2020-11-24.
    Sessions differ by 1.67x in baseline, so this asks whether a model trained
    on history survives contact with a new one — which is the deployment
    question.
  * **Whether non-amplitude features carry the event.** Spectral and
    distribution-shape features were not used to define the window, so if they
    separate it on their own, that is evidence the event is visible in
    something other than "it got louder".

Calibration always excludes the window, otherwise the models learn the event as
normal.

Usage
-----
    python evaluation/real_data_detection.py --blocks-dir derived/
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CH = 'SH_LD_EBY_VIBRAT'
EVENT_SESSION = '2020-11-24'
EVENT_START, EVENT_END = '10:20:00', '11:20:00'
SEED = 42

# Feature groups. The split matters: the reference window was chosen on
# amplitude, so only the shape and spectral groups give a non-circular read.
GROUPS = {
    'amplitude': [f'{CH}_std', f'{CH}_rms', f'{CH}_p2p', f'{CH}_abs_max'],
    'shape': [f'{CH}_kurtosis', f'{CH}_skewness', f'{CH}_crest'],
    'spectral': [f'{CH}_dominant_freq', f'{CH}_spectral_centroid',
                 f'{CH}_spectral_rolloff85', f'{CH}_spectral_entropy',
                 f'{CH}_band1_energy', f'{CH}_band2_energy',
                 f'{CH}_band3_energy', f'{CH}_band4_energy'],
}
GROUPS['shape+spectral'] = GROUPS['shape'] + GROUPS['spectral']
GROUPS['all'] = GROUPS['amplitude'] + GROUPS['shape'] + GROUPS['spectral']


def load_blocks(blocks_dir):
    frames = []
    for f in sorted(os.listdir(blocks_dir)):
        if f.startswith('blocks_') and f.endswith('.parquet'):
            d = pd.read_parquet(os.path.join(blocks_dir, f))
            d['session'] = f[len('blocks_'):-len('.parquet')]
            frames.append(d)
    if not frames:
        raise SystemExit(f'no blocks_*.parquet in {blocks_dir}')
    d = pd.concat(frames, ignore_index=True)
    d['block_start'] = pd.to_datetime(d['block_start'])
    return d.sort_values(['session', 'block_start']).reset_index(drop=True)


def mark_event(d):
    t = d['block_start'].dt.strftime('%H:%M:%S')
    return (d['session'] == EVENT_SESSION) & (t >= EVENT_START) & (t < EVENT_END)


def score_isolation_forest(train, test, cols):
    sc = StandardScaler().fit(train[cols])
    m = IsolationForest(contamination=0.05, n_estimators=200,
                        random_state=SEED, n_jobs=-1).fit(sc.transform(train[cols]))
    return -m.score_samples(sc.transform(test[cols])), -m.score_samples(sc.transform(train[cols]))


def score_autoencoder(train, test, cols):
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Dense
    from tensorflow.keras.callbacks import EarlyStopping
    tf.keras.utils.set_random_seed(SEED)
    sc = StandardScaler().fit(train[cols])
    Xtr, Xte = sc.transform(train[cols]), sc.transform(test[cols])
    inp = Input(shape=(Xtr.shape[1],))
    e = Dense(min(32, max(4, Xtr.shape[1])), activation='relu')(inp)
    e = Dense(max(2, Xtr.shape[1] // 3), activation='relu')(e)
    dec = Dense(min(32, max(4, Xtr.shape[1])), activation='relu')(e)
    dec = Dense(Xtr.shape[1], activation='linear')(dec)
    ae = Model(inp, dec)
    ae.compile(optimizer='adam', loss='mse')
    ae.fit(Xtr, Xtr, epochs=60, batch_size=128, validation_split=0.1, verbose=0,
           callbacks=[EarlyStopping(monitor='val_loss', patience=6,
                                    restore_best_weights=True)])
    err = lambda X: np.mean((X - ae.predict(X, verbose=0)) ** 2, axis=1)
    return err(Xte), err(Xtr)


def evaluate(scores_test, scores_train, is_event, q=95):
    """Alarm behaviour at a threshold calibrated on the training baseline."""
    thr = float(np.percentile(scores_train, q))
    flag = scores_test > thr
    ev, bg = is_event.values, ~is_event.values
    detect = float(flag[ev].mean()) if ev.any() else float('nan')
    false_alarm = float(flag[bg].mean()) if bg.any() else float('nan')
    # Ranking quality that does not depend on the threshold: of the alarms the
    # detector ranks highest, how many land in the window? Chance is the
    # window's share of the data.
    k = int(ev.sum())
    topk = np.argsort(scores_test)[::-1][:k] if k else np.array([], dtype=int)
    prec_at_k = float(is_event.values[topk].mean()) if k else float('nan')
    return dict(threshold=thr, detect_rate=detect, false_alarm_rate=false_alarm,
                precision_at_k=prec_at_k, chance=float(ev.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--blocks-dir', required=True)
    ap.add_argument('--out', default=None, help='optional JSON summary path')
    ap.add_argument('--skip-ae', action='store_true')
    args = ap.parse_args()

    d = load_blocks(args.blocks_dir)
    usable_sessions = [s for s, g in d.groupby('session') if g.usable.mean() >= 0.5]
    d = d[d.usable & d['session'].isin(usable_sessions)].reset_index(drop=True)
    d['is_event'] = mark_event(d)

    print(f"usable frames {len(d):,} across {d['session'].nunique()} sessions "
          f"({', '.join(usable_sessions)})")
    print(f"reference window {EVENT_SESSION} {EVENT_START}-{EVENT_END}: "
          f"{int(d.is_event.sum()):,} frames ({d.is_event.mean():.1%} of data)")
    print("\nNOTE: the window was found from amplitude, so the 'amplitude' rows below "
          "are partly circular.\n      The shape/spectral rows are not.\n")

    # Two deployment postures.
    setups = {
        'cross-session (train on other sessions)': (
            d[d['session'] != EVENT_SESSION],
            d[d['session'] == EVENT_SESSION]),
        'same-session (train on this session outside the window)': (
            d[(d['session'] == EVENT_SESSION) & ~d.is_event],
            d[d['session'] == EVENT_SESSION]),
    }

    models = [('IsolationForest', score_isolation_forest)]
    if not args.skip_ae:
        models.append(('DenseAE', score_autoencoder))

    results = {}
    for setup, (train, test) in setups.items():
        print("=" * 92)
        print(f"{setup}   train {len(train):,} / score {len(test):,}")
        print("=" * 92)
        print(f"{'model':<16}{'features':<16}{'detect':>9}{'false alarm':>13}"
              f"{'prec@k':>9}{'chance':>9}{'lift':>7}")
        for mname, fn in models:
            for gname, cols in GROUPS.items():
                cols = [c for c in cols if c in test.columns]
                if not cols:
                    continue
                st, str_ = fn(train, test, cols)
                r = evaluate(st, str_, test['is_event'])
                lift = r['precision_at_k'] / r['chance'] if r['chance'] else float('nan')
                results[f'{setup}|{mname}|{gname}'] = r
                print(f"{mname:<16}{gname:<16}{r['detect_rate']:>8.1%}"
                      f"{r['false_alarm_rate']:>13.1%}{r['precision_at_k']:>9.1%}"
                      f"{r['chance']:>9.1%}{lift:>7.1f}x")
        print()

    print("Reading")
    print("-------")
    key = 'cross-session (train on other sessions)|IsolationForest|shape+spectral'
    amp = 'cross-session (train on other sessions)|IsolationForest|amplitude'
    if key in results and amp in results:
        r, a = results[key], results[amp]
        print(f"  Non-circular read: shape+spectral features alone rank the window "
              f"{r['precision_at_k']/r['chance']:.1f}x above chance "
              f"(amplitude, partly circular: {a['precision_at_k']/a['chance']:.1f}x).")
        if r['precision_at_k'] / max(r['chance'], 1e-9) > 2:
            print("  The event is visible in signal shape and spectrum, not only in "
                  "how loud it got.")
        else:
            print("  Shape and spectrum add little beyond amplitude on this event.")
    fa = [v['false_alarm_rate'] for k, v in results.items() if 'cross-session' in k]
    if fa:
        print(f"  Cross-session false-alarm rate spans {min(fa):.1%}-{max(fa):.1%} "
              f"against a 5% nominal design — the cost of training on sessions whose "
              f"baseline differs by 1.67x.")
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2, default=float)
        print(f"\nwrote {args.out}")
    print('REAL_DETECT_OK')


if __name__ == '__main__':
    main()
