"""Day 2: build the per-channel window dataset from the TEXBAT 41-tap correlations.

One sample = one GPS channel over W consecutive 10-ms accumulations (default W = 10,
i.e. 100 ms). Per accumulation the prompt-normalised complex correlation is used,
so the detector sees the *shape* of the correlation function, plus a causal power
feature: log10 of prompt power relative to the median prompt power of the same
channel over the preceding 30 s (a running reference that uses no label information).

Labels follow texbat_io.label_time (PROVENANCE.md section 2). Windows labelled -1
(transition intervals) are kept in the file with label -1 and are never used for
training or for the ROC; they are used only for detection-delay analysis.

Output: results/03_dataset_<scenario>.npz with
  X      float32 [n, W, 2*41 + 1]  (I/|p|, Q/|p| per tap, rel. log power)
  y      int8    [n]               (0 clean, 1 spoofed, -1 excluded)
  t_end  float64 [n]               (RRT of the last accumulation in the window)
  txid   int16   [n]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import texbat_io as tb

W = 10            # accumulations per window (10 x 10 ms = 100 ms)
STRIDE = 5        # windows every 50 ms
REF_S = 30.0      # running power reference length [s]
REF_N = int(REF_S / 0.01)


def channel_features(I, Q):
    """Prompt-normalised complex taps rotated so the prompt is real and positive."""
    c = I.shape[1] // 2
    z = I + 1j * Q
    p = z[:, c]
    rot = np.conj(p) / np.abs(p)          # rotate so prompt phase = 0
    zn = z * rot[:, None] / np.abs(p)[:, None]
    pw = np.abs(p) ** 2
    return zn.real.astype(np.float32), zn.imag.astype(np.float32), pw


def running_ref(pw):
    """Median of the preceding REF_N prompt powers (causal); NaN until enough history."""
    ref = np.full(pw.shape, np.nan)
    # evaluate the median once per second (100 accumulations) for speed, hold in between
    for i in range(REF_N, len(pw), 100):
        ref[i:i + 100] = np.median(pw[i - REF_N:i])
    return ref


def build(sc):
    d = tb.load_iqtaps(sc)
    gps = d['sigtype'] == tb.GPS_L1_CA
    Xs, ys, ts, txs = [], [], [], []
    for tx in np.unique(d['txid'][gps]):
        m = gps & (d['txid'] == tx)
        t = d['t'][m]
        order = np.argsort(t)
        t = t[order]
        In, Qn, pw = channel_features(d['I'][m][order], d['Q'][m][order])
        ref = running_ref(pw)
        relp = np.log10(pw / ref).astype(np.float32)
        feat = np.concatenate([In, Qn, relp[:, None]], axis=1)
        lab = tb.label_time(sc, t)
        for e in range(W - 1, len(t), STRIDE):
            s = e - W + 1
            if np.isnan(relp[s:e + 1]).any():
                continue
            if np.max(np.diff(t[s:e + 1])) > 0.0105:   # require contiguous 10-ms accumulations
                continue
            Xs.append(feat[s:e + 1])
            ys.append(lab[e])
            ts.append(t[e])
            txs.append(tx)
    X = np.stack(Xs).astype(np.float32)
    y = np.array(ys, dtype=np.int8)
    out = tb.ROOT / 'results' / f'03_dataset_{sc}.npz'
    np.savez_compressed(out, X=X, y=y, t_end=np.array(ts), txid=np.array(txs, dtype=np.int16))
    print(f'{sc:12s} windows {len(y):7d}  clean {int((y == 0).sum()):7d}  spoofed {int((y == 1).sum()):7d}  '
          f'excluded {int((y == -1).sum()):6d}  X {X.shape}  -> {out.name}')


if __name__ == '__main__':
    for sc in (sys.argv[1:] or ['cleanStatic', 'ds2', 'ds3', 'ds7']):
        build(sc)
