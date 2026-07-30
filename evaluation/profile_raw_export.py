"""
Profile the raw HBD propulsion-shaft JSON export (full-coverage, parallel).

Why
---
The real export is a single pretty-printed JSON array of a few hundred million
records — too large to load, and its records are not time-ordered. Every
question that decides what a real-time detector can do is a distributional one:

  * how many measurement sessions are in here, and how long is each?
  * does the shaft speed actually vary, or does the vessel cruise at one point?
    (this decides whether operating-point-conditional thresholds are worth
    anything on real data -- see evaluation/dynamic_threshold_eval.py)
  * are the four accelerometer channels really distinct, as the dataset
    definition says, or duplicated?
  * how heavy are the vibration tails -- is there anything for a detector to
    find?

This script answers those over 100% of the records instead of a sample, by
scanning disjoint byte ranges in parallel and reducing into histograms. Nothing
is loaded whole and no record-level data is written out: the outputs are
per-session aggregates plus a decimated series for plotting.

Usage
-----
    python evaluation/profile_raw_export.py --input data_recovered.json \\
        --out-dir derived/ --workers 24

    # quick trial on the first 4 GB
    python evaluation/profile_raw_export.py --input data_recovered.json \\
        --out-dir derived/ --max-bytes 4e9
"""
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# Records are pretty-printed with a fixed field order, so one regex per record
# is far cheaper than a JSON parser and needs no record framing.
REC_RE = re.compile(
    rb'"MSRM_DTM"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"RTTN_SPDMTR"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"SH_LD_EBY_VIBRAT"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"SH_TD_EBY_VIBRAT"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"VD_EBY_VIBRAT"\s*:\s*"([^"]*)"\s*,\s*'
    rb'"HD_EBY_VIBRAT"\s*:\s*"([^"]*)"'
)

# Fixed bins keep the reduction O(1) in memory regardless of record count.
RPM_LO, RPM_HI, RPM_BINS = 0.0, 12.0, 1200
VIB_LO, VIB_HI, VIB_BINS = -6.0, 6.0, 2400
DECIMATE = 5000          # keep every Nth record for the plotting series
# Shaft speed is bimodal on this vessel (cruise ~5.8, idle ~0.1), so vibration
# statistics are also accumulated per regime: a between-session difference that
# survives inside cruise is baseline drift, whereas one that only shows up in
# the pooled numbers is start/stop transients leaking in.
CRUISE_MIN = 3.0
CHUNK = 64 << 20         # 64 MiB read granularity
OVERLAP = 4096           # bytes re-read past a range end so edge records survive


def _blank():
    return dict(n=0, ident=0, rpm_hist=np.zeros(RPM_BINS, np.int64),
                vib_hist=np.zeros(VIB_BINS, np.int64),
                rpm_min=np.inf, rpm_max=-np.inf, rpm_sum=0.0, rpm_sq=0.0,
                vib_min=np.inf, vib_max=-np.inf, vib_sum=0.0, vib_sq=0.0,
                cr_n=0, cr_sum=0.0, cr_sq=0.0, cr_max=-np.inf,
                id_n=0, id_sum=0.0, id_sq=0.0, id_max=-np.inf,
                t_min=None, t_max=None)


def _merge(a, b):
    for k in ('n', 'ident', 'rpm_sum', 'rpm_sq', 'vib_sum', 'vib_sq',
              'cr_n', 'cr_sum', 'cr_sq', 'id_n', 'id_sum', 'id_sq'):
        a[k] += b[k]
    a['rpm_hist'] += b['rpm_hist']
    a['vib_hist'] += b['vib_hist']
    a['rpm_min'] = min(a['rpm_min'], b['rpm_min'])
    a['rpm_max'] = max(a['rpm_max'], b['rpm_max'])
    a['vib_min'] = min(a['vib_min'], b['vib_min'])
    a['vib_max'] = max(a['vib_max'], b['vib_max'])
    a['cr_max'] = max(a['cr_max'], b['cr_max'])
    a['id_max'] = max(a['id_max'], b['id_max'])
    for k, better in (('t_min', min), ('t_max', max)):
        if b[k] is not None:
            a[k] = b[k] if a[k] is None else better(a[k], b[k])
    return a


def scan_range(args):
    """Scan [start, end) of the file and reduce to per-date aggregates."""
    path, start, end, worker = args
    by_date, series, seen = {}, [], 0
    with open(path, 'rb') as f:
        f.seek(start)
        carry, pos = b'', start
        while pos < end:
            buf = f.read(min(CHUNK, end - pos + OVERLAP))
            if not buf:
                break
            data = carry + buf
            # Only count records that begin inside our own range, so the
            # overlap cannot double-count another worker's records.
            limit = len(data) - (max(0, (pos + len(buf)) - end))
            last = 0
            for m in REC_RE.finditer(data):
                if m.start() >= limit:
                    break
                last = m.end()
                dtm, rpm_s, v1, v2, v3, v4 = m.groups()
                date = dtm[:10].decode('ascii', 'replace')
                if len(date) != 10 or date[4:5] != '-':
                    continue                      # boundary garbage
                try:
                    rpm = float(rpm_s)
                    vib = float(v1)
                except ValueError:
                    continue
                d = by_date.get(date)
                if d is None:
                    d = by_date[date] = _blank()
                d['n'] += 1
                if v1 == v2 == v3 == v4:
                    d['ident'] += 1
                i = int((rpm - RPM_LO) / (RPM_HI - RPM_LO) * RPM_BINS)
                if 0 <= i < RPM_BINS:
                    d['rpm_hist'][i] += 1
                j = int((vib - VIB_LO) / (VIB_HI - VIB_LO) * VIB_BINS)
                if 0 <= j < VIB_BINS:
                    d['vib_hist'][j] += 1
                d['rpm_min'] = min(d['rpm_min'], rpm); d['rpm_max'] = max(d['rpm_max'], rpm)
                d['vib_min'] = min(d['vib_min'], vib); d['vib_max'] = max(d['vib_max'], vib)
                d['rpm_sum'] += rpm; d['rpm_sq'] += rpm * rpm
                d['vib_sum'] += vib; d['vib_sq'] += vib * vib
                if rpm > CRUISE_MIN:
                    d['cr_n'] += 1; d['cr_sum'] += vib; d['cr_sq'] += vib * vib
                    d['cr_max'] = max(d['cr_max'], abs(vib))
                else:
                    d['id_n'] += 1; d['id_sum'] += vib; d['id_sq'] += vib * vib
                    d['id_max'] = max(d['id_max'], abs(vib))
                ts = dtm.decode('ascii', 'replace')[:19]
                d['t_min'] = ts if d['t_min'] is None else min(d['t_min'], ts)
                d['t_max'] = ts if d['t_max'] is None else max(d['t_max'], ts)
                seen += 1
                if seen % DECIMATE == 0:
                    series.append((ts, rpm, vib))
            carry = data[last:] if last else data[-OVERLAP:]
            pos += len(buf)
    return by_date, series


def approx_pct(hist, lo, hi, bins, qs):
    total = hist.sum()
    if total == 0:
        return [float('nan')] * len(qs)
    cum = np.cumsum(hist)
    edges = lo + (np.arange(bins) + 0.5) * (hi - lo) / bins
    return [float(edges[int(np.searchsorted(cum, total * q / 100.0))])
            if q > 0 else float(edges[int(np.argmax(hist > 0))]) for q in qs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--workers', type=int, default=max(2, (os.cpu_count() or 8) // 3))
    ap.add_argument('--max-bytes', type=float, default=None,
                    help='scan only the first N bytes (trial runs)')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    size = os.path.getsize(args.input)
    if args.max_bytes:
        size = min(size, int(args.max_bytes))
    step = size // args.workers
    ranges = [(args.input, i * step, (i + 1) * step if i < args.workers - 1 else size, i)
              for i in range(args.workers)]
    print(f"scanning {size/1e9:.1f} GB with {args.workers} workers "
          f"({step/1e9:.2f} GB each)", flush=True)

    merged, series = {}, []
    done_bytes = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (by_date, ser) in enumerate(pool.map(scan_range, ranges), 1):
            for date, d in by_date.items():
                merged[date] = _merge(merged[date], d) if date in merged else d
            series.extend(ser)
            done_bytes += step
            print(f"  worker {k}/{args.workers} merged "
                  f"({min(done_bytes, size)/1e9:.1f}/{size/1e9:.1f} GB)", flush=True)

    total = sum(d['n'] for d in merged.values())
    print(f"\nrecords: {total:,}  sessions(dates): {len(merged)}")
    print(f"\n{'date':<12}{'records':>14}{'id4ch':>7}"
          f"{'rpm p5':>8}{'rpm p50':>8}{'idle %':>8}"
          f"{'CRUISE std':>11}{'CRUISE |max|':>13}{'IDLE std':>10}{'IDLE |max|':>11}")
    report = {}
    for date in sorted(merged):
        d = merged[date]
        n = d['n']
        rp = approx_pct(d['rpm_hist'], RPM_LO, RPM_HI, RPM_BINS, [5, 50, 95])
        rmean = d['rpm_sum'] / n
        vmean = d['vib_sum'] / n
        vstd = max(0.0, d['vib_sq'] / n - vmean ** 2) ** 0.5
        cr_std = (max(0.0, d['cr_sq']/d['cr_n'] - (d['cr_sum']/d['cr_n'])**2)**0.5) if d['cr_n'] else float('nan')
        id_std = (max(0.0, d['id_sq']/d['id_n'] - (d['id_sum']/d['id_n'])**2)**0.5) if d['id_n'] else float('nan')
        report[date] = dict(
            cruise=dict(n=d['cr_n'], std=cr_std, abs_max=d['cr_max'] if d['cr_n'] else None),
            idle=dict(n=d['id_n'], std=id_std, abs_max=d['id_max'] if d['id_n'] else None),
            records=n, identical_4ch=d['ident'] / n,
            t_min=d['t_min'], t_max=d['t_max'],
            rpm=dict(min=d['rpm_min'], max=d['rpm_max'], mean=rmean,
                     p5=rp[0], p50=rp[1], p95=rp[2],
                     std=max(0.0, d['rpm_sq'] / n - rmean ** 2) ** 0.5),
            vib=dict(min=d['vib_min'], max=d['vib_max'], mean=vmean, std=vstd),
        )
        print(f"{date:<12}{n:>14,}{d['ident']/n:>6.1%}"
              f"{rp[0]:>8.3f}{rp[1]:>8.3f}{d['id_n']/n:>7.2%}"
              f"{cr_std:>11.5f}{(d['cr_max'] if d['cr_n'] else float('nan')):>13.4f}"
              f"{id_std:>10.5f}{(d['id_max'] if d['id_n'] else float('nan')):>11.4f}")

    out = os.path.join(args.out_dir, 'raw_export_profile.json')
    with open(out, 'w') as f:
        json.dump(dict(input=os.path.basename(args.input), bytes_scanned=size,
                       records=total, sessions=report), f, indent=2, default=float)
    ser_out = os.path.join(args.out_dir, 'raw_export_series.csv')
    with open(ser_out, 'w') as f:
        f.write('timestamp,rpm,vibration\n')
        for ts, rpm, vib in series:
            f.write(f'{ts},{rpm},{vib}\n')
    print(f"\nwrote {out}")
    print(f"wrote {ser_out}  ({len(series):,} decimated points, every {DECIMATE}th record)")
    print('PROFILE_OK')


if __name__ == '__main__':
    main()
