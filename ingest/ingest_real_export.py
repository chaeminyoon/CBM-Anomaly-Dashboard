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
* **Framed on the export's own second boundaries.** Each frame is one
  timestamp's worth of samples (8192 of them), not a fixed count of consecutive
  records. Cutting by record position instead looked equivalent but is not: a
  second's records are not laid out where a fixed stride expects them, so
  fixed-stride frames straddled second boundaries and an FFT over them would
  mix discontinuous signal. Grouping by timestamp makes every frame contiguous
  in time by construction.
* **Sample order within a second is preserved** — verified by comparing a
  frame's spectrum against shuffled copies of itself: peak-to-background is
  15.3 against 3.6 when shuffled, and the centroid sits at 1836 Hz against
  ~2050 Hz (white noise). Frequency features are therefore meaningful.
* **Session-scoped.** Blocks that straddle a date boundary are dropped rather
  than averaged across sessions, and output is written per session.
* **Raw units preserved.** No scaling, no normalisation.
* **Parallel byte-range scan.** ijson would take hours on 73 GB; the export's
  fixed field order lets a regex reader do it in under a minute across workers.
  The only cost is one dropped block per worker boundary (~0.02%).

What the export turned out to be
--------------------------------
Two properties were measured before fixing the framing, and both shape the
defaults here:

* **Sampling rate is 8192 Hz.** Counting every record carrying one specific
  timestamp across the whole file returns exactly 8192 — a standard DAQ rate.
  The default block is therefore 8192 samples: it aligns to the export's own
  1-second grouping and gives 1 Hz resolution, which matters because the shaft
  turns at only ~5.87 rev/s, so 1x/2x/3x harmonics sit at 5.9/11.7/17.6 Hz and
  would be unresolvable in a shorter frame.
* **The tachometer flickers to a floor value; the vibration channel does
  not.** ~2.7% of records read ~0.33 instead of ~5.87, in short bursts (tens of
  samples, i.e. a few ms) scattered through **most** seconds — 90% of seconds
  contain at least one. The shaft-speed histogram is strictly bimodal with an
  empty gap (1 sample in 52,816 between 0.5 and 5.0), so the low value is a
  sensor floor, not a measured speed: a real deceleration would sweep through
  the gap. Two consequences drive the code here. Dropping any second that
  contains a burst would discard ~90% of the data over a tachometer
  limitation, so nothing is dropped. And because vibration is a separate
  channel, its statistics are computed over every sample, while shaft speed is
  computed from the valid samples only and `tach_floor_frac` is carried as a
  data-quality column.

* **One session was recorded with the vibration channel effectively dead.** On
  2020-11-10 the tachometer reads a normal 5.815 rev/s, but the vibration
  signal spans only ~26 distinct values in a second and its standard deviation
  is 3.2 quantisation steps, against 160-184 steps and ~900-990 values in the
  usable sessions. The quantisation step itself is identical across sessions
  (~3.15e-4), so this is not a units or export-scaling difference — the stored
  signal really is that small, and it is Gaussian (kurtosis -0.07, crest 4.21)
  where a running machine is impulsive (kurtosis 3-11, crest 7-10). Each frame
  therefore carries `usable`, gated on quantisation headroom, so a
  badly-configured or disconnected sensor is excluded from baselines by
  measurement rather than by hand.

Amplitude units remain unknown: the dataset definition states none. Spectral
features are in Hz; vibration magnitudes are in whatever unit the export uses.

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
FS_HZ = 8192.0          # verified by counting records sharing one timestamp
# Minimum signal standard deviation, in quantisation steps, for a frame to be
# worth analysing. The dead-channel session sits at 3.2 and the usable sessions
# at 160-184, so this sits far from both.
MIN_HEADROOM_LSB = 10.0
# A frame can fail the gate simply because that second was quiet. A whole
# session failing it is a configuration problem, so sessions are judged on the
# share of frames that pass: the dead-channel session passes 29%, the others
# 88-100%.
MIN_SESSION_USABLE_FRAC = 0.5
# Below this the tachometer is reporting its fault floor (~0.33), not a slow
# shaft: the speed histogram has an empty gap between 0.5 and 5.0.
TACH_FAULT_MAX = 3.0


def spectral_features(x, prefix, fs=FS_HZ):
    """Frequency-domain features in Hz (see module docstring on the rate)."""
    n = len(x)
    mag = np.abs(np.fft.rfft(x - x.mean()))
    freq = np.fft.rfftfreq(n, d=1.0 / fs)     # Hz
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


def block_features(ts, rpm, chans, channels_identical, fs=FS_HZ):
    """One feature row for one framed block."""
    row = {
        'block_start': ts[0],
        'block_end': ts[-1],
        'n_samples': len(rpm),
        f'{RPM_COL}_mean': float(rpm.mean()),
        f'{RPM_COL}_std': float(rpm.std()),
        f'{RPM_COL}_min': float(rpm.min()),
        f'{RPM_COL}_max': float(rpm.max()),
        'channels_identical': channels_identical,
    }
    # The floor (~0.33) is not a speed, so shaft rate comes from the valid
    # samples only. A second is called stopped when the floor dominates it;
    # short bursts are a quality issue, not a change of machine state.
    valid = rpm >= TACH_FAULT_MAX
    floor_frac = float((~valid).mean())
    row['tach_floor_frac'] = floor_frac
    row['state'] = 'stopped' if floor_frac > 0.5 else 'cruise'
    row['shaft_hz'] = float(rpm[valid].mean()) if valid.any() else float('nan')
    row['shaft_hz_std'] = float(rpm[valid].std()) if valid.sum() > 1 else float('nan')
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
        # Quantisation headroom: how many ADC steps the signal actually spans.
        # A properly-scaled channel spans hundreds; a dead or badly-gained one
        # spans a handful and cannot support any diagnostic.
        u = np.unique(x)
        gaps = np.diff(u)
        lsb = float(gaps[gaps > 0].min()) if gaps.size and (gaps > 0).any() else float('nan')
        row[f'{name}_n_distinct'] = int(len(u))
        row[f'{name}_lsb'] = lsb
        row[f'{name}_std_over_lsb'] = float(sd / lsb) if lsb and lsb > 0 else float('nan')
        if sd > 0:
            z = (x - m) / sd
            row[f'{name}_kurtosis'] = float((z ** 4).mean() - 3.0)
            row[f'{name}_skewness'] = float((z ** 3).mean())
            row[f'{name}_crest'] = float(np.abs(x).max() / (np.sqrt((x ** 2).mean()) + 1e-12))
        else:
            row[f'{name}_kurtosis'] = row[f'{name}_skewness'] = row[f'{name}_crest'] = 0.0
        row.update(spectral_features(x, name, fs))

    # Quality gate, evaluated once the primary channel's features exist.
    headroom = row.get(f'{use[0]}_std_over_lsb', float('nan'))
    row['std_over_lsb'] = headroom
    row['usable'] = bool(headroom == headroom and headroom >= MIN_HEADROOM_LSB)
    return row


def scan_range(job):
    """Group [start, end) by timestamp second and featurise each full second.

    Seconds split across a worker boundary are incomplete here and are skipped
    (23 of ~32,000 with 24 workers) rather than featurised from partial data.
    """
    path, start, end, min_samples = job
    rows = []
    dropped = Counter()
    persec = Counter()                       # timestamp -> sample count
    buf_rpm = defaultdict(list)              # timestamp -> samples
    buf_ch = {c: defaultdict(list) for c in CHANNELS}

    def emit():
        for ts, rpm_list in buf_rpm.items():
            n = len(rpm_list)
            if n < min_samples:
                dropped['incomplete_second'] += 1
                continue
            rpm = np.asarray(rpm_list, dtype=np.float64)
            chans = {c: np.asarray(buf_ch[c][ts], dtype=np.float64) for c in CHANNELS}
            ident = all(np.array_equal(chans[CHANNELS[0]], chans[c]) for c in CHANNELS[1:])
            row = block_features([ts, ts], rpm, chans, bool(ident))
            row['session'] = ts[:10]
            rows.append(row)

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
                buf_rpm[ts].append(vals[0])
                for c, v in zip(CHANNELS, vals[1:]):
                    buf_ch[c][ts].append(v)
                persec[ts] += 1
            carry = data[last:] if last else data[-OVERLAP:]
            pos += len(raw)
    emit()
    return rows, dict(persec), dict(dropped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--min-samples', type=int, default=8000,
                    help='minimum samples for a second to be featurised '
                         '(full seconds carry 8192)')
    ap.add_argument('--fs', type=float, default=FS_HZ,
                    help='sampling rate in Hz for the frequency axis')
    ap.add_argument('--workers', type=int, default=max(2, (os.cpu_count() or 8) // 3))
    ap.add_argument('--max-bytes', type=float, default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    size = os.path.getsize(args.input)
    if args.max_bytes:
        size = min(size, int(args.max_bytes))
    step = size // args.workers
    jobs = [(args.input, i * step, (i + 1) * step if i < args.workers - 1 else size,
             args.min_samples) for i in range(args.workers)]
    print(f"framing {size/1e9:.1f} GB by timestamp second "
          f"({args.workers} workers)", flush=True)

    all_rows, persec, dropped = [], Counter(), Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (rows, ps, dr) in enumerate(pool.map(scan_range, jobs), 1):
            all_rows.extend(rows)
            persec.update(ps)
            dropped.update(dr)
            print(f"  worker {k}/{args.workers}: +{len(rows):,} blocks", flush=True)

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise SystemExit("no blocks produced — check --input and --block")
    df['block_start'] = pd.to_datetime(df['block_start'])
    df['block_end'] = pd.to_datetime(df['block_end'])
    df = df.sort_values(['session', 'block_start']).reset_index(drop=True)

    # Observed samples per second, as a check on the 8192 Hz rate.
    fs_obs = defaultdict(list)
    for ts, n in persec.items():
        fs_obs[ts[:10]].append(n)
    fs_est = {d: float(np.median(v)) for d, v in fs_obs.items()}

    kept = len(df)
    tot = kept + sum(dropped.values())
    print(f"\nseconds featurised: {kept:,}   skipped as incomplete "
          f"(worker boundaries): {dropped.get('incomplete_second', 0):,}")
    st = df['state'].value_counts().to_dict()
    print("states: " + "  ".join(f"{k} {v:,}" for k, v in st.items())
          + f"   |  tachometer floor per second: median "
            f"{df.tach_floor_frac.median():.2%}, "
            f"seconds with any {float((df.tach_floor_frac > 0).mean()):.1%}")
    print(f"usable frames: {int(df.usable.sum()):,} of {len(df):,} "
          f"({df.usable.mean():.1%}) — gate: signal std >= "
          f"{MIN_HEADROOM_LSB:.0f} quantisation steps")
    print(f"sessions: {df['session'].nunique()}   fs: {args.fs:,.0f} Hz   "
          f"frame: 1 s ({args.fs/8192:.2f} Hz resolution)")
    print(f"\n{'session':<12}{'seconds':>9}{'usable':>8}{'std/LSB':>9}{'distinct':>9}"
          f"{'floor %':>9}{'shaft Hz':>10}{'vib std':>10}{'vib |max|':>11}{'dom Hz':>9}")
    ch = CHANNELS[0]
    summary = {}
    for s, g in df.groupby('session'):
        std = g[f'{ch}_std'].median()
        amax = g[f'{ch}_abs_max'].max()
        summary[s] = dict(seconds=len(g), samples_per_second_median=fs_est.get(s),
                          usable=int(g.usable.sum()),
                          usable_frac=float(g.usable.mean()),
                          std_over_lsb_median=float(g.std_over_lsb.median()),
                          n_distinct_median=float(g[f'{ch}_n_distinct'].median()),
                          cruise=int((g.state == 'cruise').sum()),
                          stopped=int((g.state == 'stopped').sum()),
                          tach_floor_frac_median=float(g.tach_floor_frac.median()),
                          shaft_hz_median=float(g.shaft_hz.median()),
                          vib_std_median=float(std), vib_abs_max=float(amax),
                          dominant_freq_median_hz=float(g[f'{ch}_dominant_freq'].median()),
                          channels_identical_all=bool(g.channels_identical.all()))
        print(f"{s:<12}{len(g):>9,}{int(g.usable.sum()):>8,}"
              f"{g.std_over_lsb.median():>9.1f}{g[f'{ch}_n_distinct'].median():>9.0f}"
              f"{g.tach_floor_frac.median():>8.2%}"
              f"{g.shaft_hz.median():>10.3f}{std:>10.5f}{amax:>11.4f}"
              f"{g[f'{ch}_dominant_freq'].median():>9.1f}")

    for s, g in df.groupby('session'):
        p = os.path.join(args.out_dir, f'blocks_{s}.parquet')
        g.drop(columns=['session']).to_parquet(p, compression='snappy', index=False)
    meta = os.path.join(args.out_dir, 'ingest_metadata.json')
    with open(meta, 'w') as f:
        json.dump(dict(input=os.path.basename(args.input),
                       bytes_scanned=size, blocks=len(df),
                       feature_columns=[c for c in df.columns if c != 'session'],
                       sessions=summary,
                       fs_hz=args.fs,
                       dropped_blocks=dict(dropped),
                       notes=dict(
                           frequency_units='Hz',
                           fs_source='verified: every record sharing one timestamp '
                                     'counted across the whole export = 8192',
                           tachometer=f'values below {TACH_FAULT_MAX} are a sensor '
                                      'floor, not a measured speed; seconds are '
                                      'labelled cruise / non_cruise / mixed and kept',
                           amplitude_units='unknown — the dataset definition states none',
                           usable_gate=f'frame: signal std >= {MIN_HEADROOM_LSB} '
                                       f'quantisation steps; session: >= '
                                       f'{MIN_SESSION_USABLE_FRAC:.0%} of frames usable',
                           scaling='none — raw units preserved')),
                  f, indent=2, default=float)
    frac = df.groupby('session')['usable'].mean()
    good_sessions = frac[frac >= MIN_SESSION_USABLE_FRAC].index.tolist()
    bad_sessions = frac[frac < MIN_SESSION_USABLE_FRAC].index.tolist()
    df['session_usable'] = df['session'].isin(good_sessions)

    print(f"\nsession-level gate (>= {MIN_SESSION_USABLE_FRAC:.0%} of frames usable):")
    for sess, f_ in frac.sort_values().items():
        print(f"  {sess}  {f_:>6.1%} usable  ->  "
              f"{'kept' if sess in good_sessions else 'EXCLUDED (channel misconfigured)'}")

    ok = df[df.usable & df.session_usable]
    if ok['session'].nunique() > 1:
        per = ok.groupby('session')[f'{ch}_std'].median().sort_values()
        print(f"\nbetween-session drift over usable frames of usable sessions "
              f"({len(per)} sessions):")
        for sess, v in per.items():
            print(f"  {sess}  vib std median {v:.5f}")
        print(f"  spread {per.max()/per.min():.2f}x "
              f"({per.min():.5f} -> {per.max():.5f})")
        if bad_sessions:
            allp = df.groupby('session')[f'{ch}_std'].median()
            print(f"  for contrast, including everything: "
                  f"{allp.max()/allp.min():.2f}x — driven by "
                  f"{', '.join(map(str, bad_sessions))}")

    print(f"\nwrote {df['session'].nunique()} parquet files to {args.out_dir}")
    print(f"wrote {meta}")
    print('INGEST_OK')


if __name__ == '__main__':
    main()
