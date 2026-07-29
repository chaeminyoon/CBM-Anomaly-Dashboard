"""
Renders the method figure for the threshold study (docs/analysis/threshold_method.png).

It documents *how* the conclusion in README "Threshold calibration" was reached:
diagnose before fixing, then put every candidate rule through two guards that a
headline F1 cannot pass on its own. All numbers shown are produced by
evaluation/dynamic_threshold_eval.py; nothing here is recomputed.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

DEEP = '#0F4C81'      # dashboard heading blue
STEEL = '#2E6F9E'     # dashboard "normal"
RED = '#C4453C'       # dashboard "anomaly"
GREEN = '#2F7D5C'
AMBER = '#B8860B'
GRAY = '#64748B'
BG = '#F8FAFC'
EDGE = '#E2E8F0'

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'docs', 'analysis')
os.makedirs(OUT_DIR, exist_ok=True)

fig, ax = plt.subplots(figsize=(13.6, 8.3), dpi=100)
fig.patch.set_facecolor('white')
ax.set_xlim(0, 13.6); ax.set_ylim(-1.15, 7.2); ax.axis('off')


def box(x, y, w, h, title, lines, ec, tc=None, fc=BG, tfs=10, lfs=8, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.06,rounding_size=0.09',
                                facecolor=fc, edgecolor=ec, linewidth=lw))
    cy = y + h - 0.33
    ax.text(x + w / 2, cy, title, ha='center', va='center',
            fontsize=tfs, color=tc or ec, fontweight='bold')
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, cy - 0.31 - i * 0.235, ln, ha='center', va='center',
                fontsize=lfs, color=GRAY)


def arrow(x1, y1, x2, y2, color=GRAY, lw=1.5):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=14, color=color, linewidth=lw,
                                 shrinkA=3, shrinkB=3))


ax.text(6.8, 6.95, 'How the threshold rule was chosen', ha='center',
        fontsize=13, color=DEEP, fontweight='bold')
ax.text(6.8, 6.62, 'diagnose before fixing, then make every candidate survive two guards',
        ha='center', fontsize=9.5, color=GRAY, style='italic')

# ---- row 1: diagnosis ----
ax.text(0.35, 6.20, '1  DIAGNOSE', fontsize=9, color=DEEP, fontweight='bold')
box(0.35, 4.60, 4.0, 1.45, 'Suspect the calibration',
    ['"95th percentile of training scores"', 'targets 5% false alarms —', 'but 5% averaged over what?'], EDGE, DEEP)
box(4.8, 4.60, 4.0, 1.45, 'Measure the problem itself',
    ['split healthy windows by RPM quartile:', 'false alarms 0.0% / 0.2% / 5.9% / 27.8%', 'the average hid a 28-point spread'], STEEL)
box(9.25, 4.60, 4.0, 1.45, 'Localize the cause',
    ['2.8% of healthy windows sit below', 'any RPM seen in training —', '97.6% of them are flagged (4.7% in-range)'], RED)
arrow(4.35, 5.32, 4.8, 5.32)
arrow(8.8, 5.32, 9.25, 5.32)

# ---- row 2: candidates ----
ax.text(0.35, 4.28, '2  ENUMERATE CANDIDATES', fontsize=9, color=DEEP, fontweight='bold')
cand = [('static q95', 'the incumbent'), ('conditional on RPM', 'local quantile per operating point'),
        ('POT / EVT', 'generalized-Pareto tail fit'), ('rolling q95', 'streaming recalibration')]
for i, (name, sub) in enumerate(cand):
    x = 0.35 + i * 3.30
    box(x, 3.38, 2.95, 0.78, name, [sub], EDGE, DEEP, tfs=9.5, lfs=7.5, lw=1.0)
    arrow(x + 1.47, 3.38, x + 1.47, 3.02)

# ---- row 3: the two guards ----
ax.text(0.35, 2.74, '3  TWO GUARDS  (a headline F1 passes neither on its own)',
        fontsize=9, color=DEEP, fontweight='bold')
box(0.35, 1.36, 6.35, 1.30, 'Guard A — threshold-free',
    ['a threshold rule is just a score normalization  s - threshold,',
     'so score it with PR-AUC: did the ranking improve,',
     'or did the cutoff merely get looser?'], AMBER, '#7A5A10')
box(7.25, 1.36, 6.0, 1.30, 'Guard B — matched alarm budget',
    ['compare rules at an equal number of false alarms',
     '(10 / 20 / 50 / 106 / 200), because maintenance acts on',
     'a few alarms per voyage, not on an average rate'], AMBER, '#7A5A10')

# ---- row 4: verdicts ----
ax.text(0.35, 1.08, '4  VERDICT', fontsize=9, color=DEEP, fontweight='bold')
verdicts = [
    (0.35, 4.25, 'ADOPTED — conditional on RPM', GREEN,
     ['PR-AUC 0.845 -> 0.905; F1 at a 10-alarm', 'budget 0.00 -> 0.45. Costs 0.02 F1 at the', 'loose default, and halves (not removes) the spread']),
    (4.85, 4.25, 'NEUTRAL — POT / EVT', AMBER,
     ['PR-AUC unchanged (0.845): still one global', 'number. Useful to express the cutoff as a', 'target false-alarm rate, not a fix for regimes']),
    (9.35, 3.9, 'REJECTED — rolling quantile', RED,
     ['adapts to the ramping fault it should catch', '(PR-AUC 0.792); guarded variant avoids', 'masking but sends false alarms to 26.4%']),
]
for x, w, title, color, lines in verdicts:
    box(x, -0.30, w, 1.28, title, lines, color, tfs=9.5, lfs=7.3)

ax.text(6.8, -0.85,
        'Deeper lesson: the Dense Autoencoder barely benefits (0.975 -> 0.977) because RPM is one of its inputs — it already self-conditions.\n'
        'Regime dependence belongs in the score when the model can carry it, and in the threshold only when it cannot.',
        ha='center', fontsize=8.3, color=DEEP, style='italic')

plt.savefig(os.path.join(OUT_DIR, 'threshold_method.png'), dpi=120,
            bbox_inches='tight', facecolor='white')
plt.close()
print('saved: docs/analysis/threshold_method.png')
print('METHOD_FIG_OK')
