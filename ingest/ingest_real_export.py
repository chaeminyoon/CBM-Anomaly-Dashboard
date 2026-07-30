"""
Frame the raw HBD shaft export into per-session feature blocks.

This is the real-data counterpart to `evaluation/synthetic_data_generator.py`:
it turns the proprietary JSON export into the same *kind* of table the models
consume, so the pipeline can run on measurements instead of a simulation.

It replaces the original `cbm_preprocessing.py` (kept on the `archive/original-2025`
branch), which was sound in its streaming design but had four properties that do
not survive contact with the full export:

  1. `main()` capped the load at a development-time sample, so the shipped
     parquet covered ~0.04% of the records.
  2. Chunks were concatenated and then rolled over as one series. The export
     interleaves five measurement sessions whose vibration baselines differ by
     up to 19x, so a rolling window could straddle two sessions and average
     unrelated machine states together.
  3. FFT features were computed on 100-sample rolling windows — too short for
     meaningful frequency resolution.
  4. Features were z-scored during preprocessing, which destroyed the physical
     scale of the tachometer channel (shaft speed became -5.9..0.2). Scaling
     belongs to model fitting, not to ingestion.

Design here
-----------
* **Framing, not rolling.** The signal is cut into non-overlapping blocks of
  `--block` samples (default 2048, roughly 0.8 s at the observed rate). Each
  block yields one row of time-domain and frequency-domain features. This is
  the standard framing for vibration diagnostics and gives the FFT enough
  samples to resolve anything.
* **Session-scoped.** Blocks that straddle a date boundary are dropped rather
  than averaged across sessions, and output is written per session.
* **Raw units preserved.** No scaling, no normalisation.
* **Parallel byte-range scan.** ijson would take hours on 73 GB; the export's
  fixed field order lets a regex reader do it in under a minute across workers.
  The only cost is one dropped block per worker boundary (~0.02%).

Frequency caveat
----------------
The dataset definition gives no units and the timestamps carry only 1-second
resolution, so the true sampling rate is unverified. Spectral features are
therefore emitted in **cycles per sample** (normalised frequency), together with
a per-session `fs_estimate_hz` derived from records-per-second. Multiply by that
estimate to get Hz, and treat the result as provisional until the provider
confirms the rate.

Usage
-----
    python ingest/ingest_real_export.py --input data_recovered.json \\
        --out-dir derived/ --workers 24
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

CHANNELS = ['SH_LD_EBY_VIBRAT', 'SH_TD_EBY_VIBRAT', 'VD_EBY_VIBRAT', 'HD_EBY_VIBRAT']
RPM_COL = 'RTTN_SPDMTR'

REC_RE = re.compile(
    rb'"MSRM_DTM"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"RTTN_SPDMTR"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"SH_LD_EBY_VIBRAT"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"SH_TD_EBY_VIBRAT"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"VD_EBY_VIBRAT"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"HD_EBY_VIBRAT"\s*:\s*"([^"]*)"'
)

CHUNK = 64 << 20
OVERLAP = 8192
CRUISE_MIN = 3.0        # shaft speed is bimodal: cruise ~5.8, idle ~0.1


def spectral_features(x, prefix):
    """Frequency-domain features in cycles/sample (see module docstring)."""
    n = len(x)
    mag = np.abs(np.fft.rfft(x - x.mean()))
    freq = np.fft.rfftfreq(n, d=1.0)          # cycles per sample
    mag[0] = 0.0                               # DC already removed; guard anyway
    total = mag.sum()
    out = {}
    if total <= 0:
        return {f'{prefix}_dominant_freq': 0.0, f'{prefix}_spectral_centroid': 0.0,
                f'{prefix}_spectral_rolloff85': 0.0, f'{prefix}_spectral_entropy': 0.0,
                f'{prefix}_band1_energy': 0.0, f'{prefix}_band2_energy': 0.0,
                f'{prefix}_band3_energy': 0.0, f'{prefix}_band4_energy': 0.0}
    p = mag / total
    out[f'{prefix}_dominant_freq'] = float(freq[int(np.argmax(mag))])
    out[f'{prefix}_spectral_centroid'] = float((freq * p).sum())
    cum = np.cumsum(p)
    out[f'{prefix}_spectral_rolloff85'] = float(freq[int(np.searchsorted(cum, 0.85))])
    nz = p[p > 0]
    out[f'{prefix}_spectral_entropy'] = float(-(nz * np.log(nz)).sum() / np.log(len(p)))
    # Four equal bands of the usable spectrum: a crude but label-free way to see
    # energy migrate upward, which is what bearing defects do.
    for b, part in enumerate(np.array_split(mag, 4), start=1):
        out[f'{prefix}_band{b}_energy'] = float((part ** 2).sum() / (mag ** 2).sum())
    return out


def block_features(ts, rpm, chans, channels_identical):
    """One feature row for one framed block."""
    row = {
        'block_start': ts[0],
        'block_end': ts[-1],
        'n_samples': len(rpm),
        f'{RPM_COL}_mean': float(rpm.mean()),
        f'{RPM_COL}_std': float(rpm.std()),
        f'{RPM_COL}_min': float(rpm.min()),
        f'{RPM_COL}_max': float(rpm.max()),
        'regime': 'cruise' if rpm.mean() > CRUISE_MIN else 'idle',
        'rpm_transition': bool(rpm.min() <= CRUISE_MIN < rpm.max()),
        'channels_identical': channels_identical,
    }
    # When the delivered channels are byte-identical there is one real signal;
    # featurising all four would just add perfectly collinear columns, which
    # hurts both Isolation Forest splits and autoencoder reconstruction.
    use = CHANNELS[:1] if channels_identical else CHANNELS
    for name in use:
        x = chans[name]
        m, sd = float(x.mean()), float(x.std())
        row[f'{name}_mean'] = m
        row[f'{name}_std'] = sd
        row[f'{name}_rms'] = float(np.sqrt((x ** 2).mean()))
        row[f'{name}_p2p'] = float(x.max() - x.min())
        row[f'{name}_abs_max'] = float(np.abs(x).max())
        if sd > 0:
            z = (x - m) / sd
            row[f'{name}_kurtosis'] = float((z ** 4).mean() - 3.0)
            row[f'{name}_skewness'] = float((z ** 3).mean())
            row[f'{name}_crest'] = float(np.abs(x).max() / (np.sqrt((x ** 2).mean()) + 1e-12))
        else:
            row[f'{name}_kurtosis'] = row[f'{name}_skewness'] = row[f'{name}_crest'] = 0.0
        row.update(spectral_features(x, name))
    return row


def scan_range(job):
    """Frame [start, end) into blocks; return (rows, per-date sample counters)."""
    path, start, end, block = job
    rows = []
    persec = defaultdict(Counter)      # date -> Counter of timestamp -> count
    buf_ts, buf_rpm = [], []
    buf_ch = {c: [] for c in CHANNELS}

    def flush():
        if len(buf_rpm) < block:
            return
        dates = {t[:10] for t in buf_ts}
        if len(dates) == 1:            # never average across sessions
            rpm = np.asarray(buf_rpm, dtype=np.float64)
            chans = {c: np.asarray(buf_ch[c], dtype=np.float64) for c in CHANNELS}
            ident = all(np.array_equal(chans[CHANNELS[0]], chans[c]) for c in CHANNELS[1:])
            row = block_features(buf_ts, rpm, chans, bool(ident))
            row['session'] = buf_ts[0][:10]
            rows.append(row)
        buf_ts.clear(); buf_rpm.clear()
        for c in CHANNELS:
            buf_ch[c].clear()

    with open(path, 'rb') as f:
        f.seek(start)
        carry, pos = b'', start
        while pos < end:
            raw = f.read(min(CHUNK, end - pos + OVERLAP))
            if not raw:
                break
            data = carry + raw
            limit = len(data) - max(0, (pos + len(raw)) - end)
            last = 0
            for m in REC_RE.finditer(data):
                if m.start() >= limit:
                    break
                last = m.end()
                g = m.groups()
                ts = g[0].decode('ascii', 'replace')[:19]
                if len(ts) < 19 or ts[4] != '-':
                    continue
                try:
                    vals = [float(v) for v in g[1:]]
                except ValueError:
                    continue
                buf_ts.append(ts)
                buf_rpm.append(vals[0])
                for c, v in zip(CHANNELS, vals[1:]):
                    buf_ch[c].append(v)
                persec[ts[:10]][ts] += 1
                if len(buf_rpm) >= block:
                    flush()
            carry = data[last:] if last else data[-OVERLAP:]
            pos += len(raw)
    return rows, {d: dict(c) for d, c in persec.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--block', type=int, default=2048,
                    help='samples per non-overlapping feature block')
    ap.add_argument('--workers', type=int, default=max(2, (os.cpu_count() or 8) // 3))
    ap.add_argument('--max-bytes', type=float, default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    size = os.path.getsize(args.input)
    if args.max_bytes:
        size = min(size, int(args.max_bytes))
    step = size // args.workers
    jobs = [(args.input, i * step, (i + 1) * step if i < args.workers - 1 else size,
             args.block) for i in range(args.workers)]
    print(f"framing {size/1e9:.1f} GB into {args.block}-sample blocks "
          f"({args.workers} workers)", flush=True)

    all_rows, persec = [], defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (rows, ps) in enumerate(pool.map(scan_range, jobs), 1):
            all_rows.extend(rows)
            for d, c in ps.items():
                persec[d].update(c)
            print(f"  worker {k}/{args.workers}: +{len(rows):,} blocks", flush=True)

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise SystemExit("no blocks produced — check --input and --block")
    df['block_start'] = pd.to_datetime(df['block_start'])
    df['block_end'] = pd.to_datetime(df['block_end'])
    df = df.sort_values(['session', 'block_start']).reset_index(drop=True)

    # Sampling-rate estimate per session: median records sharing one timestamp.
    fs_est = {d: float(np.median(list(c.values()))) for d, c in persec.items()}

    print(f"\nblocks: {len(df):,}   sessions: {df['session'].nunique()}")
    print(f"{'session':<12}{'blocks':>9}{'cruise':>8}{'idle':>7}{'transit':>9}"
          f"{'fs est (Hz)':>13}{'vib std':>10}{'vib |max|':>11}")
    ch = CHANNELS[0]
    summary = {}
    for s, g in df.groupby('session'):
        std = g[f'{ch}_std'].median()
        amax = g[f'{ch}_abs_max'].max()
        summary[s] = dict(blocks=len(g), fs_estimate_hz=fs_est.get(s),
                          cruise=int((g.regime == 'cruise').sum()),
                          idle=int((g.regime == 'idle').sum()),
                          transitions=int(g.rpm_transition.sum()),
                          vib_std_median=float(std), vib_abs_max=float(amax),
                          channels_identical_all=bool(g.channels_identical.all()))
        print(f"{s:<12}{len(g):>9,}{(g.regime=='cruise').sum():>8,}"
              f"{(g.regime=='idle').sum():>7,}{g.rpm_transition.sum():>9,}"
              f"{fs_est.get(s, float('nan')):>13,.0f}{std:>10.5f}{amax:>11.4f}")

    for s, g in df.groupby('session'):
        p = os.path.join(args.out_dir, f'blocks_{s}.parquet')
        g.drop(columns=['session']).to_parquet(p, compression='snappy', index=False)
    meta = os.path.join(args.out_dir, 'ingest_metadata.json')
    with open(meta, 'w') as f:
        json.dump(dict(input=os.path.basename(args.input), block=args.block,
                       bytes_scanned=size, blocks=len(df),
                       feature_columns=[c for c in df.columns if c != 'session'],
                       sessions=summary,
                       notes=dict(
                           frequency_units='cycles/sample; multiply by fs_estimate_hz for Hz',
                           fs_source='median records sharing one 1-second timestamp',
                           scaling='none — raw units preserved')),
                  f, indent=2, default=float)
    print(f"\nwrote {df['session'].nunique()} parquet files to {args.out_dir}")
    print(f"wrote {meta}")
    print('INGEST_OK')


if __name__ == '__main__':
    main()
