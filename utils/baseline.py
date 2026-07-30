"""
Pick a baseline window the way condition-monitoring practice defines one.

ISO 13373 / ISO 20816 do not treat "the baseline" as whatever data happens to
arrive first. Baseline data are those measured when the machine is *known to be
operating acceptably and stably* — after commissioning, after maintenance, or as
a statistical average over a stable operating period — and everything later is
evaluated as a change against them. (The framework is in ISO 20816-1, which
evaluates both vibration magnitude and change of vibration; the numeric zone
boundaries live in the machine-specific parts.)

The first attempt at an online baseline here ignored that and simply took the
first 20 minutes of each session, which cost 24% false alarms against 12% for a
whole-session baseline. This module implements the missing half: a candidate
window is only accepted as a baseline once it has been *shown* to be stable.

Stability is tested three ways on a chosen indicator, all of them robust so a
short excursion cannot pass by inflating a mean:

  location   the window's thirds must agree on their median, within a fraction
             of the window's own IQR — a drifting machine fails this
  scale      the thirds' IQRs must agree within a ratio — a machine whose
             variability is growing fails this
  quiet      the window must be nearly free of excursions, because a baseline
             containing the event teaches the detector that the event is normal

If no window passes, that is a finding rather than an error: the caller is told,
and can widen the search, fall back to a previous voyage's baseline, or run with
a deliberately conservative threshold until the machine settles.

What this cannot do
-------------------
ISO sets alarms from the *lower* of a relative criterion (baseline x multiplier)
and an absolute one (zone boundary). Only the relative half is available here:
the dataset definition states no units for the vibration channels, so no
absolute limit can be applied. Obtaining the units is what would unlock it.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Defaults are judgement, not standard-derived: the standards say the baseline
# must be stable, not how stable. They are deliberately loose enough to accept
# an ordinary running machine and tight enough to reject a drifting one.
LOCATION_TOL_IQR = 0.5      # thirds' medians within this multiple of window IQR
SCALE_TOL_RATIO = 2.0       # max/min of thirds' IQRs
EXCURSION_K = 5.0           # a frame beyond median +/- K*IQR counts as excursion
MAX_EXCURSION_FRAC = 0.01


def _robust(v: np.ndarray) -> Tuple[float, float]:
    med = float(np.median(v))
    iqr = float(np.percentile(v, 75) - np.percentile(v, 25))
    if iqr <= 0:
        iqr = float(np.std(v)) or 1.0
    return med, iqr


def stability_report(v: np.ndarray,
                     location_tol: float = LOCATION_TOL_IQR,
                     scale_tol: float = SCALE_TOL_RATIO,
                     excursion_k: float = EXCURSION_K,
                     max_excursion: float = MAX_EXCURSION_FRAC) -> Dict:
    """Test whether one indicator series is stable enough to be a baseline."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 30:
        return dict(passed=False, reason='too few frames', n=len(v))
    med, iqr = _robust(v)
    thirds = np.array_split(v, 3)
    med_dev = max(abs(float(np.median(t)) - med) for t in thirds) / iqr
    iqrs = [max(_robust(t)[1], 1e-12) for t in thirds]
    scale_ratio = max(iqrs) / min(iqrs)
    exc = float(np.mean(np.abs(v - med) > excursion_k * iqr))
    checks = {
        'location': (med_dev <= location_tol, med_dev),
        'scale': (scale_ratio <= scale_tol, scale_ratio),
        'quiet': (exc <= max_excursion, exc),
    }
    failed = [k for k, (ok, _) in checks.items() if not ok]
    return dict(passed=not failed, reason=','.join(failed) or 'stable',
                n=len(v), median=med, iqr=iqr,
                location_dev_iqr=med_dev, scale_ratio=scale_ratio,
                excursion_frac=exc)


def find_stable_window(df: pd.DataFrame,
                       indicator: str,
                       length: int,
                       horizon: Optional[int] = None,
                       step: Optional[int] = None,
                       **tol) -> Dict:
    """First window of `length` frames that passes the stability tests.

    Searches forward from the start of `df` (assumed time-ordered), which is
    what an online monitor can do: it may wait for the machine to settle, but it
    cannot look ahead to the end of the voyage.
    """
    n = len(df)
    length = min(length, n)
    horizon = min(horizon or n, n)
    step = step or max(1, length // 4)
    v = df[indicator].to_numpy(dtype=float)
    attempts, best = [], None
    for start in range(0, max(1, horizon - length + 1), step):
        rep = stability_report(v[start:start + length], **tol)
        rep['start'], rep['end'] = start, start + length
        attempts.append(rep)
        if rep['passed']:
            return dict(found=True, window=rep, attempts=len(attempts))
        score = (rep.get('location_dev_iqr', np.inf) / max(tol.get('location_tol', LOCATION_TOL_IQR), 1e-9)
                 + rep.get('scale_ratio', np.inf) / max(tol.get('scale_tol', SCALE_TOL_RATIO), 1e-9))
        if best is None or score < best[0]:
            best = (score, rep)
    return dict(found=False, window=best[1] if best else None,
                attempts=len(attempts))


def baseline_params(df: pd.DataFrame, cols: Sequence[str],
                    window: Optional[Dict] = None) -> Tuple[pd.Series, pd.Series]:
    """Median and IQR for `cols`, over `window` if given else all of `df`."""
    ref = df.iloc[window['start']:window['end']] if window else df
    med = ref[cols].median()
    iqr = (ref[cols].quantile(0.75) - ref[cols].quantile(0.25)).replace(0, np.nan)
    iqr = iqr.fillna(ref[cols].std().replace(0, 1.0)).fillna(1.0)
    return med, iqr


def normalise_to_baseline(df: pd.DataFrame, cols: Sequence[str],
                          med: pd.Series, iqr: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out[cols] = (df[cols] - med) / iqr
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
