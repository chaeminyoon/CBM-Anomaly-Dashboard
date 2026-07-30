"""
Is the impacting shaft-synchronous? Envelope-spectrum test on the real export.

Context
-------
`ingest/ingest_real_export.py` surfaced a one-hour window in the 2020-11-24
session (10:20-11:20) where the vibration background triples and 130 seconds
carry impulses reaching 60x the session standard deviation, with crest factors
of 30-34 against a session median near 10. The waveform around a peak is a
damped ring over ~3 ms, not a single-sample jump, so it is a mechanical impact
rather than electrical interference.

What that does not settle is the *source*. In rotating-machinery diagnostics the
discriminator is the repetition rate of the impacts relative to shaft speed:

  * a peak at 1x shaft rate points at something turning with the shaft
    (unbalance-driven rub, a coupling, a bent shaft, looseness once per rev)
  * a peak at a non-integer order — classically 3-12x — points at a bearing
    defect frequency, which is set by geometry and is not an integer multiple
  * no coherent peak points away from the rotor: flow, external impacts, or
    structure-borne noise from elsewhere

Method
------
The standard envelope (demodulation) analysis. Impacts excite a structural
resonance, so the carrier is high-frequency but the *information* is in how
often the ringing repeats. So: band-pass around the resonance the impacts
actually excite, take the analytic envelope, and spectrum-analyse the envelope.
Peaks in the envelope spectrum are impact repetition rates.

Sub-second timestamps are not available in this export (all fractional parts are
.0), so absolute phase cannot be tracked across seconds. The envelope spectrum
does not need it: it measures repetition rate within each second.

Usage
-----
    python evaluation/impact_synchronicity.py \\
        --export data_recovered.json --blocks derived/blocks_2020-11-24.parquet
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FS = 8192.0
CH = 'SH_LD_EBY_VIBRAT'
DTM_RE = re.compile(rb'"MSRM_DTM"\s*:\s*"([^"]*)"')
VIB_RE = re.compile(rb'"SH_LD_EBY_VIBRAT"\s*:\s*"([-0-9.eE]+)"')


def extract_seconds(export_path, wanted):
    """One pass over the export, pulling the waveform for each wanted second.

    Grepping per second would mean one full scan each; the export is 73 GB, so
    everything is collected in a single sequential read instead.
    """
    want = set(wanted)
    out = {t: [] for t in wanted}
    pat = re.compile(
        b'|'.join(re.escape(t.encode()) for t in sorted(want)))
    cur = None
    size = os.path.getsize(export_path)
    with open(export_path, 'rb') as f:
        carry = b''
        read = 0
        while True:
            buf = f.read(64 << 20)
            if not buf:
                break
            read += len(buf)
            data = carry + buf
            # Walk records in order so each vibration value is attributed to the
            # timestamp that preceded it.
            pos = 0
            while True:
                md = DTM_RE.search(data, pos)
                if md is None:
                    break
                ts = md.group(1)[:19]
                vm = VIB_RE.search(data, md.end())
                if vm is None:
                    break
                cur = ts.decode('ascii', 'replace') if pat.search(ts) else None
                if cur is not None and cur in out:
                    try:
                        out[cur].append(float(vm.group(1)))
                    except ValueError:
                        pass
                pos = vm.end()
            carry = data[max(0, pos - 512):]
            print(f"\r  scanning {read/size:.0%}", end='', file=sys.stderr, flush=True)
    print('', file=sys.stderr)
    return {t: np.asarray(v, dtype=np.float64) for t, v in out.items() if len(v) > 1000}


def envelope_spectrum(x, fs, band):
    """Band-pass, analytic envelope, then spectrum of the envelope."""
    lo, hi = band
    sos = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype='bandpass', output='sos')
    env = np.abs(hilbert(sosfiltfilt(sos, x - x.mean())))
    env = env - env.mean()
    mag = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    freq = np.fft.rfftfreq(len(env), 1.0 / fs)
    return freq, mag


def report_peaks(freq, mag, shaft_hz, fmax=80.0, top=6):
    """Envelope peaks below fmax, expressed as shaft orders."""
    keep = (freq > 1.0) & (freq <= fmax)
    f, m = freq[keep], mag[keep]
    if not len(f):
        return []
    idx, _ = find_peaks(m, height=np.median(m) * 4)
    if not len(idx):
        idx = np.array([int(np.argmax(m))])
    order = np.argsort(m[idx])[::-1][:top]
    return [(float(f[idx[i]]), float(f[idx[i]] / shaft_hz),
             float(m[idx[i]] / np.median(m))) for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', required=True)
    ap.add_argument('--blocks', required=True,
                    help='per-session parquet from ingest_real_export.py')
    ap.add_argument('--n-impact', type=int, default=6)
    ap.add_argument('--n-quiet', type=int, default=3)
    ap.add_argument('--band', default='300,600',
                    help='resonance band in Hz for demodulation')
    args = ap.parse_args()
    band = tuple(float(v) for v in args.band.split(','))

    d = pd.read_parquet(args.blocks)
    d = d[d.usable].sort_values(f'{CH}_abs_max')
    impact = d.tail(args.n_impact)
    quiet = d.iloc[(len(d) // 2):(len(d) // 2 + args.n_quiet)]
    shaft = float(d.shaft_hz.median())
    picks = ([(str(r.block_start)[:19], 'impact') for _, r in impact.iterrows()]
             + [(str(r.block_start)[:19], 'quiet') for _, r in quiet.iterrows()])
    print(f"shaft rate {shaft:.3f} Hz  ->  1 rev = {FS/shaft:.0f} samples")
    print(f"demodulation band {band[0]:.0f}-{band[1]:.0f} Hz")
    print(f"extracting {len(picks)} seconds in one pass over "
          f"{os.path.getsize(args.export)/1e9:.1f} GB...")

    waves = extract_seconds(args.export, [t for t, _ in picks])

    print(f"\n{'second':<21}{'kind':>8}{'n':>7}{'crest':>7}"
          f"{'envelope peaks (Hz / shaft order / prominence)':>52}")
    rows = []
    for ts, kind in picks:
        x = waves.get(ts)
        if x is None:
            print(f"{ts:<21}{kind:>8}{'-':>7}  not found in export")
            continue
        crest = float(np.abs(x).max() / np.sqrt((x ** 2).mean()))
        f, m = envelope_spectrum(x, FS, band)
        pk = report_peaks(f, m, shaft)
        txt = '  '.join(f"{p[0]:.1f}/{p[1]:.2f}x/{p[2]:.0f}" for p in pk[:3]) or '(none)'
        print(f"{ts:<21}{kind:>8}{len(x):>7}{crest:>7.1f}   {txt}")
        rows.append(dict(second=ts, kind=kind, crest=crest,
                         peaks=[dict(hz=p[0], order=p[1], prominence=p[2]) for p in pk]))

    print("\nReading")
    print("-------")
    imp = [r for r in rows if r['kind'] == 'impact' and r['peaks']]
    if imp:
        orders = np.array([r['peaks'][0]['order'] for r in imp])
        near1 = np.abs(orders - 1.0) < 0.15
        integer = np.abs(orders - np.round(orders)) < 0.15
        print(f"  strongest envelope order per impact second: "
              f"{np.round(orders, 2).tolist()}")
        if near1.mean() >= 0.5:
            print("  -> clusters at 1x shaft rate: the impacting turns with the shaft.")
        elif integer.mean() >= 0.5:
            print("  -> clusters at integer shaft orders: rotor-locked, e.g. blade or "
                  "coupling passing, or looseness struck once per element.")
        elif orders.std() / max(orders.mean(), 1e-9) < 0.2:
            print("  -> repeatable non-integer order: the signature of a bearing "
                  "defect frequency, which geometry fixes off the integers.")
        else:
            print("  -> no consistent shaft order: the source is most likely not "
                  "rotor-locked (flow, external impact, or structure-borne).")
    print("  Sub-second timestamps are absent from the export, so this measures "
          "repetition rate within each second, not absolute phase.")
    print('SYNC_OK')


if __name__ == '__main__':
    main()
