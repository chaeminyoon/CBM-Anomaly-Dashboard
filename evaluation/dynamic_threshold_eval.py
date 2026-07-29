"""
Dynamic vs. static anomaly thresholds on the labeled synthetic fault benchmark.

Motivation (measured, not assumed): the production rule -- one global threshold
at the 95th percentile of training scores -- is calibrated for a 5% false-alarm
rate *on average*, but the shaft's anomaly score depends on the operating point.
Vibration amplitude scales with RPM^2, and the healthy test voyages visit RPMs
the training voyage never saw (train 105-150, test 90-140). Splitting the
healthy test windows by RPM quartile shows the static threshold's false-alarm
rate ranging from 0.0% to 21.4% -- a 5% nominal design that is 4x too loose in
one regime and 4x too tight in another.

Four dynamic alternatives are compared against it:

  conditional (RPM)   threshold = local q95 of training scores in an RPM
                      neighbourhood -- makes the false-alarm rate a property of
                      the machine, not of the throttle setting
  rolling             streaming q95 over the last W windows (naive: every window
                      updates the calibration set)
  rolling (guarded)   same, but windows already flagged as anomalous are excluded
                      from the calibration set (SPOT-style), so a slowly ramping
                      fault cannot recalibrate the alarm away
  POT / EVT           generalized-Pareto fit to the tail of the training scores;
                      threshold is an analytic function of the target false-alarm
                      rate q (Siffer et al., KDD 2017)

Every threshold rule is equivalent to a *score normalization* s' = s - thr, so
all methods are also compared by threshold-free PR-AUC and at matched false-alarm
budgets. That guards against the trap where a "better" F1 is only a looser
operating point. (Same discipline as Vehicle-Anomaly-Algorithm experiments 14-15.)

Run:  python evaluation/dynamic_threshold_eval.py
Outputs docs/analysis/dynamic_threshold_eval.png + printed metric tables.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import genpareto
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from synthetic_data_generator import generate_benchmark, FAULT_TYPES

SEED = 42
RPM_COL = 'RTTN_SPDMTR'
TARGET_Q = 95          # nominal false-alarm rate = 5%
ROLL_W = 300           # streaming calibration window (windows = seconds)
KNN_RPM = 250          # neighbours used for the RPM-conditional quantile
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'docs', 'analysis')
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- data + models ----------
print('Generating synthetic benchmark...')
train_df, test_df = generate_benchmark(seed=SEED)
feature_cols = [c for c in train_df.columns if c != 'timestamp']
scaler = StandardScaler()
X_train = scaler.fit_transform(train_df[feature_cols])
X_test = scaler.transform(test_df[feature_cols])
y = test_df['label'].values
fault_type = test_df['fault_type'].values
rpm_train = train_df[RPM_COL].values
rpm_test = test_df[RPM_COL].values
# voyage boundaries: timestamp restarts at 0 for each voyage
voyage_start = np.concatenate([[0], np.where(np.diff(test_df['timestamp'].values) < 0)[0] + 1])
print(f'  train {X_train.shape}, test {X_test.shape}, faults {int(y.sum())}, '
      f'voyages {len(voyage_start)}')

print('Training Isolation Forest...')
iso = IsolationForest(contamination=0.05, n_estimators=100, random_state=SEED, n_jobs=-1)
iso.fit(X_train)
s_train_if = -iso.score_samples(X_train)     # higher = more anomalous
s_test_if = -iso.score_samples(X_test)

print('Training Dense Autoencoder...')
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping
tf.keras.utils.set_random_seed(SEED)
inp = Input(shape=(X_train.shape[1],))
enc = Dense(32, activation='relu')(inp)
enc = Dense(16, activation='relu')(enc)
dec = Dense(32, activation='relu')(enc)
dec = Dense(X_train.shape[1], activation='linear')(dec)
ae = Model(inp, dec)
ae.compile(optimizer='adam', loss='mse')
ae.fit(X_train, X_train, epochs=50, batch_size=64, validation_split=0.1,
       callbacks=[EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)],
       verbose=0)
s_train_ae = np.mean((X_train - ae.predict(X_train, verbose=0)) ** 2, axis=1)
s_test_ae = np.mean((X_test - ae.predict(X_test, verbose=0)) ** 2, axis=1)


# ---------- threshold rules: each returns a per-test-window threshold array ----------
def thr_static(s_train, s_test):
    return np.full(len(s_test), np.percentile(s_train, TARGET_Q))


def thr_conditional(s_train, s_test):
    """Local q95 of training scores among the KNN_RPM nearest RPMs.

    Outside the training RPM range the nearest neighbourhood is reused
    (clamping), which is an honest limitation: no healthy calibration data
    exists there.
    """
    order = np.argsort(rpm_train)
    rpm_sorted, s_sorted = rpm_train[order], s_train[order]
    half = KNN_RPM // 2
    grid_idx = np.arange(half, len(rpm_sorted) - half, 10)
    grid_rpm = rpm_sorted[grid_idx]
    grid_thr = np.array([np.percentile(s_sorted[i - half:i + half], TARGET_Q)
                         for i in grid_idx])
    return np.interp(s_test * 0 + rpm_test, grid_rpm, grid_thr)   # clamped by np.interp


def thr_rolling(s_train, s_test, guarded=False):
    """Streaming q95 over the last ROLL_W scores, warm-started from training.

    guarded=True drops windows that were themselves flagged from the
    calibration buffer (SPOT-style), so a ramping fault cannot drag the
    threshold up behind it.
    """
    from collections import deque
    buf = deque(s_train[-ROLL_W:], maxlen=ROLL_W)
    out = np.empty(len(s_test))
    boundaries = set(voyage_start.tolist())
    for i, s in enumerate(s_test):
        if i in boundaries and i > 0:
            buf = deque(s_train[-ROLL_W:], maxlen=ROLL_W)   # new voyage: re-warm
        thr = np.percentile(buf, TARGET_Q)
        out[i] = thr
        if not guarded or s <= thr:
            buf.append(s)
    return out


def pot_fit(scores, anchor_q=90):
    u = np.percentile(scores, anchor_q)
    exc = scores[scores > u] - u
    gamma, _, sigma = genpareto.fit(exc, floc=0)
    return dict(u=u, gamma=gamma, sigma=sigma, n=len(scores), Nu=len(exc))


def pot_threshold(fit, q):
    u, g, s, n, Nu = fit['u'], fit['gamma'], fit['sigma'], fit['n'], fit['Nu']
    r = q * n / Nu
    if abs(g) < 1e-6:
        return u - s * np.log(r)
    return u + (s / g) * (r ** (-g) - 1)


def thr_pot(s_train, s_test, q=0.05):
    return np.full(len(s_test), pot_threshold(pot_fit(s_train), q))


def thr_cond_pot(s_train, s_test, q=0.05):
    """RPM-conditional POT: GPD fit inside each RPM neighbourhood."""
    order = np.argsort(rpm_train)
    rpm_sorted, s_sorted = rpm_train[order], s_train[order]
    half = KNN_RPM // 2
    grid_idx = np.arange(half, len(rpm_sorted) - half, 25)
    grid_rpm = rpm_sorted[grid_idx]
    grid_thr = np.array([pot_threshold(pot_fit(s_sorted[i - half:i + half]), q)
                         for i in grid_idx])
    return np.interp(rpm_test, grid_rpm, grid_thr)


METHODS = {
    'static q95 (current)': thr_static,
    'conditional (RPM)': thr_conditional,
    'rolling q95': lambda a, b: thr_rolling(a, b, guarded=False),
    'rolling q95 (guarded)': lambda a, b: thr_rolling(a, b, guarded=True),
    'POT / EVT (q=0.05)': thr_pot,
    'conditional + POT': thr_cond_pot,
}

# ---------- metrics ----------
rpm_bins = pd.qcut(rpm_test, 4, labels=['Q1 low', 'Q2', 'Q3', 'Q4 high'])


def metrics(s_test, thr, y_true):
    pred = s_test > thr
    norm = s_test - thr                       # threshold rule == score normalization
    tp = int(np.sum(pred & (y_true == 1))); fp = int(np.sum(pred & (y_true == 0)))
    fn = int(np.sum(~pred & (y_true == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    healthy = y_true == 0
    fp_by_rpm = {str(b): float(np.mean(pred[healthy & np.asarray(rpm_bins == b)]))
                 for b in rpm_bins.categories}
    return dict(ap=average_precision_score(y_true, norm), prec=prec, rec=rec, f1=f1,
                fp=fp, fp_rate=float(np.mean(pred[healthy])),
                fp_by_rpm=fp_by_rpm,
                fp_spread=max(fp_by_rpm.values()) - min(fp_by_rpm.values()),
                per_fault={ft: float(np.mean(pred[fault_type == ft])) for ft in FAULT_TYPES},
                norm=norm, thr=thr, pred=pred)


def matched_fp_f1(s_test, thr, y_true, target_fp):
    """F1 after shifting the whole threshold rule to hit target_fp false positives.

    Comparing rules at equal false-alarm budget is the only way to tell a real
    improvement from a quietly looser threshold.
    """
    norm = s_test - thr
    healthy_sorted = np.sort(norm[y_true == 0])[::-1]
    delta = healthy_sorted[min(target_fp, len(healthy_sorted) - 1)]
    pred = norm > delta
    tp = int(np.sum(pred & (y_true == 1))); fp = int(np.sum(pred & (y_true == 0)))
    fn = int(np.sum(~pred & (y_true == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return (2 * prec * rec / (prec + rec) if prec + rec else 0.0), fp, rec


FP_BUDGETS = [10, 20, 30, 50, 75, 106, 150, 200]

# ---------- diagnosis: where do the false alarms actually come from? ----------
healthy_mask = y == 0
ood = rpm_test[healthy_mask] < rpm_train.min()
thr0 = np.percentile(s_train_if, TARGET_Q)
print(f'\nRoot cause: training RPM covers {rpm_train.min():.0f}-{rpm_train.max():.0f}; '
      f'{ood.mean():.1%} of healthy test windows ({ood.sum()}) fall below it.')
print(f'  false-alarm rate on those out-of-range windows: '
      f'{(s_test_if[healthy_mask][ood] > thr0).mean():.1%}')
print(f'  false-alarm rate inside the trained RPM range : '
      f'{(s_test_if[healthy_mask][~ood] > thr0).mean():.1%}')
print('  -> the static rule spends its alarm budget on unfamiliar throttle '
      'settings, not on machine health.')


MODELS = {'IsolationForest': (s_train_if, s_test_if),
          'Dense Autoencoder': (s_train_ae, s_test_ae)}
all_res = {}
for mname, (s_tr, s_te) in MODELS.items():
    print(f'\n=== {mname} ===')
    print(f"{'threshold rule':<24} {'PR-AUC':>7} {'P':>5} {'R':>5} {'F1':>5} {'FP%':>6} "
          f"{'FP spread':>9}   " + '  '.join(f'{b:>7}' for b in rpm_bins.categories))
    res = {}
    for name, fn in METHODS.items():
        thr = fn(s_tr, s_te)
        m = metrics(s_te, thr, y)
        res[name] = m
        print(f'{name:<24} {m["ap"]:>7.3f} {m["prec"]:>5.2f} {m["rec"]:>5.2f} {m["f1"]:>5.2f} '
              f'{m["fp_rate"]:>6.1%} {m["fp_spread"]:>9.1%}   ' +
              '  '.join(f'{v:>7.1%}' for v in m['fp_by_rpm'].values()))
    print(f'\nmatched-FP sweep (F1 at an equal alarm budget):')
    print(f"{'threshold rule':<24}" + ''.join(f'{b:>7}' for b in FP_BUDGETS))
    for name in METHODS:
        sweep = [matched_fp_f1(s_te, res[name]['thr'], y, b)[0] for b in FP_BUDGETS]
        res[name]['fp_sweep'] = sweep
        print(f'{name:<24}' + ''.join(f'{v:>7.3f}' for v in sweep))
    all_res[mname] = res

# ---------- figure ----------
fig, axs = plt.subplots(1, 3, figsize=(19, 5.4))
res_if = all_res['IsolationForest']
# Panel 1 contrasts the *calibration* rules; the rolling variants get panel 3,
# where their failure mode (adapting to the fault) is visible.
SHOW = ['static q95 (current)', 'POT / EVT (q=0.05)', 'conditional (RPM)', 'conditional + POT']
colors = ['#9AA3AE', '#C4762E', '#1E3A5F', '#2F7D5C']

# (1) false-alarm rate by RPM regime -- the problem and the fix
x = np.arange(len(rpm_bins.categories)); w = 0.2
for i, name in enumerate(SHOW):
    axs[0].bar(x + (i - 1.5) * w, list(res_if[name]['fp_by_rpm'].values()), w,
               color=colors[i], label=f"{name} (spread {res_if[name]['fp_spread']:.0%})")
axs[0].axhline(0.05, color='crimson', ls='--', lw=1.2)
axs[0].text(x[-1] + 0.42, 0.055, 'nominal 5%', fontsize=8.5, color='crimson', ha='right')
axs[0].set_xticks(x); axs[0].set_xticklabels(rpm_bins.categories)
axs[0].set_ylabel('false-alarm rate on healthy windows')
axs[0].set_xlabel('operating regime (RPM quartile of the test voyages)')
axs[0].set_title('The problem: one global threshold means one\nfalse-alarm rate only on average (Isolation Forest)')
axs[0].legend(fontsize=8)
axs[0].grid(alpha=0.3, axis='y')

# (2) matched-FP sweep -- the decisive evidence, immune to operating-point illusions
SWEEP_SHOW = [('static q95 (current)', '#9AA3AE', '-'),
              ('conditional (RPM)', '#1E3A5F', '-'),
              ('conditional + POT', '#2F7D5C', '--'),
              ('rolling q95', '#C0392B', '-')]
for name, c, ls in SWEEP_SHOW:
    axs[1].plot(FP_BUDGETS, res_if[name]['fp_sweep'], ls, marker='o', ms=4, color=c,
                label=f"{name}  (PR-AUC {res_if[name]['ap']:.3f})")
axs[1].axvline(res_if['static q95 (current)']['fp'], color='gray', ls=':', lw=1)
axs[1].text(res_if['static q95 (current)']['fp'] * 1.06, 0.05,
            'current operating point', fontsize=8, color='gray', rotation=90)
axs[1].annotate('at a 10-alarm budget the static rule finds\nno fault at all - every one of its top alarms\nis an unfamiliar-RPM window, not a fault',
                xy=(10.4, 0.03), xytext=(13, 0.42), fontsize=8, color='#C0392B',
                arrowprops=dict(arrowstyle='->', color='#C0392B', lw=0.9))
axs[1].set_xscale('log')
axs[1].set_xticks(FP_BUDGETS); axs[1].set_xticklabels(FP_BUDGETS)
axs[1].set_xlabel(f'false-alarm budget (alarms allowed on {int((y == 0).sum())} healthy windows)')
axs[1].set_ylabel('F1 at that budget')
axs[1].set_ylim(0, 0.95)
axs[1].set_title('Matched-budget comparison: conditioning on RPM wins\nexactly where alarms are scarce (Isolation Forest)')
axs[1].legend(fontsize=8, loc='lower right')
axs[1].grid(alpha=0.3)

# (3) threshold traces over a fault voyage -- does an adaptive rule mask the fault?
first_fault = np.where(fault_type == 'bearing_wear')[0]
vi = np.searchsorted(voyage_start, first_fault[0])
v0 = voyage_start[vi - 1]
v1 = voyage_start[vi] if vi < len(voyage_start) else len(y)
seg = slice(v0, v1)
xs = np.arange(v1 - v0)
axs[2].plot(xs, s_test_if[seg], color='#4C7FA8', lw=0.9, label='anomaly score')
fs = np.where(y[seg] == 1)[0]
if len(fs):
    axs[2].axvspan(fs[0], fs[-1], color='crimson', alpha=0.12, label='fault segment (severity ramps 0->1)')
for name, c in [('static q95 (current)', '#9AA3AE'), ('rolling q95', '#C0392B'),
                ('conditional (RPM)', '#1E3A5F')]:
    axs[2].plot(xs, res_if[name]['thr'][seg], lw=1.6, color=c, ls='--', label=name)
axs[2].set_xlabel('window index within the bearing-wear voyage')
axs[2].set_ylabel('Isolation Forest score')
axs[2].set_title('Why naive adaptation fails: a rolling threshold\nclimbs with the very fault it should be catching')
axs[2].legend(fontsize=7.5, loc='upper left')
axs[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'dynamic_threshold_eval.png'), dpi=120, bbox_inches='tight')
plt.close()
print('\nsaved: docs/analysis/dynamic_threshold_eval.png')
print('DYNAMIC_THRESHOLD_OK')
