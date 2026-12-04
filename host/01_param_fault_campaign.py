"""Exhaustive single-bit fault campaign over the on-chip parameter storage of the custom HLS kernel.

Model of the hardware (hls/gnss_monitor/gnss_monitor_v5b.cpp, ACT_BITS=16):
  weights   q8      = ap_int<8>   (DDR word is int32; the kernel keeps the low 8 bits)
  biases    acc_t   = ap_int<32>
  shifts    ap_uint<6>            (sh0 sh1 sh2 al_h al_r sh3)
  conv accumulators acc_t (wrap mod 2^32), FC accumulators wacc_t = ap_int<48> (wrap mod 2^48),
  relu_shift(acc, sh) exactly as in the kernel, logit = acc_t(out) (wrap mod 2^32).
Every bit of every stored parameter is inverted once (one fault at a time, persistent for the whole
evaluation stream). For each fault the faulty logits of all test windows are compared with the fault-free
logits and with the fault-free thresholds (calibrated on training clean windows for FPR 1e-3 and 1e-2).

Speed: a fault in layer L changes only one output channel (conv) or one neuron (FC) of that layer; the
downstream layers are recomputed only for the windows whose activations actually changed.

usage: python 01_param_fault_campaign.py <fold> <seed> [--limit N] [--layers w0,b0,...]
writes: ../experiments/host_param/<model>_<fold>_seed<seed>/faults_<param>.npz and summary.json
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

import os
GNSS = Path(os.environ.get('GNSS_ROOT', Path(__file__).resolve().parents[1]))   # holds results/ of the monitor pipeline
MON = Path(__file__).resolve().parents[1] / 'monitor'
OUT_ROOT = Path(__file__).resolve().parents[1] / 'experiments' / 'host_param'
sys.path.insert(0, str(MON))
import os
os.environ['ACT_BITS'] = '16'


def _mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, MON / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


q8m = _mod('q8m', '06_int8.py')
te = q8m.te
from common_eval import threshold_at_fpr  # noqa: E402

ACT_BITS = 16
AMAX = (1 << (ACT_BITS - 1)) - 1
M32, M48 = (1 << 32) - 1, (1 << 48) - 1


def s32(v):
    v = np.asarray(v, np.int64) & M32
    return np.where(v >= (1 << 31), v - (1 << 32), v)


def s48(v):
    v = np.asarray(v, np.int64) & M48
    return np.where(v >= (1 << 47), v - (1 << 48), v)


def relu_shift(acc, sh):
    """kernel relu_shift on wacc_t (48-bit) values; sh in 0..63."""
    a = np.maximum(s48(acc), 0)
    sh = int(sh)
    if sh > 0:
        add = s48(np.int64(1) << (sh - 1)) if sh - 1 < 48 else np.int64(0)
        a = (a + add) >> min(sh, 63)     # the kernel adds in 49 bits (no wrap), shifts, then keeps 48 bits
    return np.where(a > AMAX, AMAX, a & ((1 << ACT_BITS) - 1)).astype(np.int64)


def shl48(v, s):
    s = int(s)
    if s >= 48:
        return np.zeros_like(v)
    u = (np.asarray(v, np.int64) & M48).astype(np.uint64)
    return s48(((u << np.uint64(s)) & np.uint64(M48)).astype(np.int64))


def flip(value, bit, width, signed):
    u = int(value) & ((1 << width) - 1)
    u ^= (1 << bit)
    if signed and u >= (1 << (width - 1)):
        u -= (1 << width)
    return u


def im2col(a, stride, Lo):
    """a [n, C, L] -> patches [n, Lo, C*5] with zero padding 2."""
    ap = np.pad(a, ((0, 0), (0, 0), (2, 2)))
    cols = [ap[:, :, k:k + stride * (Lo - 1) + 1:stride] for k in range(5)]  # each [n, C, Lo]
    return np.stack(cols, axis=3).transpose(0, 2, 1, 3).reshape(a.shape[0], Lo, -1)  # [n, Lo, C*5]


def conv_acc(a, w, b, stride, Lo):
    """exact integer convolution via float64 BLAS (all partial sums < 2^53), then wrap to 32 bits."""
    P = im2col(a, stride, Lo).astype(np.float64)
    Wm = w.reshape(w.shape[0], -1).T.astype(np.float64)            # [C*5, Cout]
    acc = np.rint(P @ Wm).astype(np.int64).transpose(0, 2, 1)      # [n, Cout, Lo]
    return s32(acc + b[None, :, None])


class HW:
    def __init__(self, p):
        self.p = {k: (np.asarray(v, np.int64) if np.ndim(v) else int(v)) for k, v in p.items()}

    def head(self, a3, relp, p=None):
        p = p or self.p
        n = a3.shape[0]
        h = a3.reshape(n, -1)
        acch = s48(np.rint(h.astype(np.float64) @ p['w3h'].T.astype(np.float64)).astype(np.int64))
        accr = s48(relp @ p['w3r'].T)
        z = s48(shl48(acch, p['al_h']) + shl48(accr, p['al_r']) + p['b3'][None, :])
        a4 = np.stack([relu_shift(z[:, j], p['sh3']) for j in range(z.shape[1])], 1)
        out = s48(a4 @ p['w4'].T[:, 0] + p['b4'][0])
        return acch, accr, z, a4, s32(out)

    def forward_all(self, x, relp, p=None):
        p = p or self.p
        acc0 = conv_acc(x, p['w0'], p['b0'], 1, 41)
        a1 = relu_shift(acc0, p['sh0'])
        acc1 = conv_acc(a1, p['w1'], p['b1'], 2, 21)
        a2 = relu_shift(acc1, p['sh1'])
        acc2 = conv_acc(a2, p['w2'], p['b2'], 2, 11)
        a3 = relu_shift(acc2, p['sh2'])
        acch, accr, z, a4, logit = self.head(a3, relp, p)
        return dict(acc0=acc0, a1=a1, acc1=acc1, a2=a2, acc2=acc2, a3=a3, acch=acch, accr=accr, z=z, a4=a4, logit=logit)

    def from_a1(self, a1, relp):
        p = self.p
        a2 = relu_shift(conv_acc(a1, p['w1'], p['b1'], 2, 21), p['sh1'])
        return self.from_a2(a2, relp)

    def from_a2(self, a2, relp):
        p = self.p
        a3 = relu_shift(conv_acc(a2, p['w2'], p['b2'], 2, 11), p['sh2'])
        return self.head(a3, relp)[4]


def load_split(fold):
    parts = {sc: te.load(sc) for sc in ['cleanStatic'] + te.SPOOF_SC}
    intX = {sc: np.load(GNSS / 'results' / f'06_int_features_{sc}.npz')['Xq'] for sc in parts}
    tr_sc = ['cleanStatic'] + [s for s in te.SPOOF_SC if s != fold]
    trm = {s: te.train_mask(s, parts[s][1], parts[s][4]) for s in tr_sc}
    Xqtr = np.concatenate([intX[s][trm[s]] for s in tr_sc])
    ytr = np.concatenate([parts[s][1][trm[s]] for s in tr_sc])
    mc = parts['cleanStatic'][2] >= te.T_SPLIT
    ys = parts[fold][1]
    Xqte = np.concatenate([intX['cleanStatic'][mc], intX[fold][ys == 1]])
    yte = np.concatenate([np.zeros(mc.sum(), int), np.ones((ys == 1).sum(), int)])
    return Xqtr[ytr == 0], Xqte, yte


def split_x(Xq):
    n = Xq.shape[0]
    x = Xq[:, :, :82].astype(np.int64).reshape(n, 20, 41)
    relp = Xq[:, :, 82].astype(np.int64)
    return x, relp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('fold'); ap.add_argument('seed', type=int)
    ap.add_argument('--tag', default='w8a16ptq')
    ap.add_argument('--limit', type=int, default=0, help='faults per parameter tensor (0 = all)')
    ap.add_argument('--layers', default='w0,b0,w1,b1,w2,b2,w3h,w3r,b3,w4,b4,shifts')
    ap.add_argument('--subset', default='', help='int32 file of test-window indices (the evaluation subset of the DPU)')
    a = ap.parse_args()
    pz = np.load(GNSS / 'models' / f'{a.tag}_{a.fold}_seed{a.seed}.npz')
    p = {k: (pz[k] if pz[k].ndim else int(pz[k])) for k in pz.files}
    hw = HW(p)
    out = OUT_ROOT / (f'{a.tag}_{a.fold}_seed{a.seed}' + ('_subset' if a.subset else ''))
    out.mkdir(parents=True, exist_ok=True)

    Xtrc, Xte, yte = load_split(a.fold)
    if a.subset:
        sel = np.fromfile(a.subset, dtype=np.int32)
        Xte, yte = Xte[sel], yte[sel]
    xtr, rtr = split_x(Xtrc)
    x, relp = split_x(Xte)
    t0 = time.time()
    st = hw.forward_all(x, relp)
    golden_te = q8m.QNet(p).forward(Xte)
    s_trc = hw.forward_all(xtr, rtr)['logit']
    golden_trc = q8m.QNet(p).forward(Xtrc)
    mism_te = int(np.sum(st['logit'] != golden_te)); mism_tr = int(np.sum(s_trc != golden_trc))
    print(f'fault-free check vs golden QNet: test {mism_te}/{len(golden_te)} mismatches, train-clean {mism_tr}/{len(golden_trc)}  ({time.time()-t0:.1f}s)', flush=True)
    if mism_te or mism_tr:
        raise SystemExit('hardware model does not reproduce the golden model -- stop')
    thr = {f: threshold_at_fpr(s_trc.astype(np.float64), f) for f in (1e-3, 1e-2)}
    L0 = st['logit']
    clean, att = yte == 0, yte == 1
    dec0 = {f: L0 > thr[f] for f in thr}
    meta = dict(model=f'{a.tag}_{a.fold}_seed{a.seed}', n_test=int(len(yte)), n_clean=int(clean.sum()), n_attack=int(att.sum()),
                n_train_clean=int(len(s_trc)), thresholds={str(k): float(v) for k, v in thr.items()},
                fault_free={str(f): dict(fpr=float(dec0[f][clean].mean()), tpr=float(dec0[f][att].mean())) for f in thr},
                golden_mismatch_test=mism_te, golden_mismatch_trainclean=mism_tr)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)

    def record(logits):
        ch = logits != L0
        r = [int(ch.sum())]
        for f in (1e-3, 1e-2):
            d = logits > thr[f]
            r += [int((d & ~dec0[f] & clean).sum()), int((~d & dec0[f] & clean).sum()),
                  int((~d & dec0[f] & att).sum()), int((d & ~dec0[f] & att).sum())]
        return r
    cols = ['n_changed', 'cl_up_1e3', 'cl_down_1e3', 'at_down_1e3', 'at_up_1e3', 'cl_up_1e2', 'cl_down_1e2', 'at_down_1e2', 'at_up_1e2']

    xp0 = np.pad(x, ((0, 0), (0, 0), (2, 2)))
    a1p = np.pad(st['a1'], ((0, 0), (0, 0), (2, 2)))
    a2p = np.pad(st['a2'], ((0, 0), (0, 0), (2, 2)))
    h = st['a3'].reshape(len(yte), -1)
    w4 = hw.p['w4'][0]

    def conv_fault(layer, o, delta_acc):
        """delta_acc [n, Lo] added to the accumulator of channel o of conv layer `layer`."""
        if layer == 0:
            acc, act, shn = st['acc0'], st['a1'], 'sh0'
        elif layer == 1:
            acc, act, shn = st['acc1'], st['a2'], 'sh1'
        else:
            acc, act, shn = st['acc2'], st['a3'], 'sh2'
        new_o = relu_shift(s32(acc[:, o, :] + delta_acc), hw.p[shn])
        idx = np.nonzero(np.any(new_o != act[:, o, :], axis=1))[0]
        logits = L0.copy()
        if len(idx):
            A = act[idx].copy(); A[:, o, :] = new_o[idx]
            if layer == 0:
                logits[idx] = hw.from_a1(A, relp[idx])
            elif layer == 1:
                logits[idx] = hw.from_a2(A, relp[idx])
            else:
                logits[idx] = hw.head(A, relp[idx])[4]
        return logits

    def fc_fault(j, dz):
        """dz [n] added to z of neuron j (already in the 48-bit domain)."""
        newz = s48(st['z'][:, j] + dz)
        new_a = relu_shift(newz, hw.p['sh3'])
        return s32(s48(st['logit'] + (new_a - st['a4'][:, j]) * w4[j]))

    jobs = []
    for name in a.layers.split(','):
        if name == 'shifts':
            for sname in ['sh0', 'sh1', 'sh2', 'al_h', 'al_r', 'sh3']:
                jobs += [(sname, (), b, 6, False) for b in range(6)]
            continue
        arr = hw.p[name]
        width, signed = (8, True) if name.startswith('w') else (32, True)
        for ix in np.ndindex(arr.shape):
            jobs += [(name, ix, b, width, signed) for b in range(width)]
    if a.limit:
        rng = np.random.default_rng(0)
        by = {}
        for j in jobs: by.setdefault(j[0] if j[0] in hw.p and np.ndim(hw.p[j[0]]) else 'shifts', []).append(j)
        jobs = [v[i] for v in by.values() for i in sorted(rng.choice(len(v), min(a.limit, len(v)), replace=False))]
    print(f'{len(jobs)} faults', flush=True)

    res = {}
    t1 = time.time()
    for k, (name, ix, bit, width, signed) in enumerate(jobs):
        old = int(hw.p[name][ix]) if ix != () else int(hw.p[name])
        new = flip(old, bit, width, signed)
        d = new - old
        if name in ('w0', 'w1', 'w2'):
            o, c, kk = ix
            L = {'w0': 0, 'w1': 1, 'w2': 2}[name]
            src, stride, Lo = (xp0, 1, 41) if L == 0 else ((a1p, 2, 21) if L == 1 else (a2p, 2, 11))
            col = src[:, c, kk:kk + stride * (Lo - 1) + 1:stride]
            logits = conv_fault(L, o, d * col)
        elif name in ('b0', 'b1', 'b2'):
            L = int(name[1]); (o,) = ix
            logits = conv_fault(L, o, np.int64(d))
        elif name == 'w3h':
            j, m = ix
            logits = fc_fault(j, shl48(s48(st['acch'][:, j] + d * h[:, m]), hw.p['al_h']) - shl48(st['acch'][:, j], hw.p['al_h']))
        elif name == 'w3r':
            j, m = ix
            logits = fc_fault(j, shl48(s48(st['accr'][:, j] + d * relp[:, m]), hw.p['al_r']) - shl48(st['accr'][:, j], hw.p['al_r']))
        elif name == 'b3':
            (j,) = ix
            logits = fc_fault(j, np.int64(d))
        elif name == 'w4':
            j = ix[-1]          # w4 is stored as [1, 32]
            logits = s32(s48(st['logit'] + d * st['a4'][:, j]))
        elif name == 'b4':
            logits = s32(s48(st['logit'] + d))
        else:  # shift fault: full recompute with exact semantics
            pf = dict(hw.p); pf[name] = new
            logits = hw.forward_all(x, relp, pf)['logit']
        key = name
        res.setdefault(key, []).append([str(ix), bit, old, new] + record(logits))
        if (k + 1) % 500 == 0 or k + 1 == len(jobs):
            el = time.time() - t1
            print(f'  {k+1}/{len(jobs)} faults, {el/60:.1f} min, ETA {el/(k+1)*(len(jobs)-k-1)/60:.1f} min', flush=True)
            for kk2, rows in res.items():
                np.save(out / f'faults_{kk2}.npy', np.array(rows, dtype=object), allow_pickle=True)
    (out / 'columns.json').write_text(json.dumps(['index', 'bit', 'old', 'new'] + cols))
    summ = {}
    for kk2, rows in res.items():
        R = np.array([r[4:] for r in rows], np.int64)
        summ[kk2] = dict(n=len(rows), masked=int((R[:, 0] == 0).sum()),
                         decision_change_1e3=int(((R[:, 1:5].sum(1)) > 0).sum()),
                         false_alarm_1e3=int((R[:, 1] > 0).sum()), missed_1e3=int((R[:, 3] > 0).sum()))
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == '__main__':
    main()
