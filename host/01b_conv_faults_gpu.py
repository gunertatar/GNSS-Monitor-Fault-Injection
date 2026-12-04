"""Exhaustive single-bit faults of the convolution parameters (w0 b0 w1 b1 w2 b2) on the GPU.

Same hardware model, fault list, output format and columns as 01_param_fault_campaign.py; only the
propagation of a fault through the downstream layers runs on the GPU, incrementally:
  a fault changes one output channel o of conv layer L. The change of that channel's activation is
  propagated to the next layer as a convolution of the activation *difference* with the weights of
  input channel o; from there on the difference of all channels is propagated, down to the logit.
Exactness: all integer products are evaluated in float32 with the 16-bit activation differences split
into a high and a low byte, so that every partial sum stays below 2^24 and is exact; the wrap-arounds
(32-bit conv accumulators, 48-bit FC accumulators), the rounding shifts and the saturation are applied
in int64 exactly as in the numpy model. Since the conv accumulators are stored wrapped mod 2^32 and the
FC accumulators mod 2^48, adding a difference and wrapping again gives the same result as a full
recompute.
Check: --verify N recomputes the first N stored rows of every tensor already present in the output
directory (computed earlier with the numpy model) and requires identical rows.
Resume: rows already stored (index, bit) are skipped; results are saved every 500 faults.
usage: python 01b_conv_faults_gpu.py <fold> <seed> [--layers w0,b0,w1,b1,w2,b2] [--verify N]
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('camp', HERE / '01_param_fault_campaign.py')
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

dev = torch.device('cuda')
M32, M48 = (1 << 32) - 1, (1 << 48) - 1
AMAX = C.AMAX


def s32(v):
    v = v & M32
    return torch.where(v >= (1 << 31), v - (1 << 32), v)


def s48(v):
    v = v & M48
    return torch.where(v >= (1 << 47), v - (1 << 48), v)


def relu_shift(acc, sh):
    a = torch.clamp(s48(acc), min=0)
    sh = int(sh)
    if sh > 0:
        add = (1 << (sh - 1)) if sh - 1 < 48 else 0
        a = (a + add) >> min(sh, 63)
    return torch.where(a > AMAX, torch.full_like(a, AMAX), a & ((1 << C.ACT_BITS) - 1))


def shl48(v, s):
    s = int(s)
    if s >= 48:
        return torch.zeros_like(v)
    return s48((v & M48) << s)


def exact_conv(d, w, stride):
    """d int64 [m, Cin, L] (|d| < 2^17), w float32 [Cout, Cin, 5] -> exact int64 conv, padding 2"""
    lo = (d & 255).float()
    hi = (d >> 8).float()
    return (torch.round(F.conv1d(hi, w, stride=stride, padding=2)).long() << 8) + \
        torch.round(F.conv1d(lo, w, stride=stride, padding=2)).long()


def exact_mm(d, wT):
    """d int64 [m, K], wT float32 [K, N] -> exact int64 d @ wT"""
    lo = (d & 255).float()
    hi = (d >> 8).float()
    return (torch.round(hi @ wT).long() << 8) + torch.round(lo @ wT).long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('fold'); ap.add_argument('seed', type=int)
    ap.add_argument('--tag', default='w8a16ptq')
    ap.add_argument('--layers', default='w0,b0,w1,b1,w2,b2')
    ap.add_argument('--verify', type=int, default=0)
    ap.add_argument('--check', type=int, default=2, help='faults per tensor also checked by a full numpy recompute')
    ap.add_argument('--batch', type=int, default=32768)
    ap.add_argument('--subset', default='', help='int32 file of test-window indices')
    a = ap.parse_args()
    pz = np.load(C.GNSS / 'models' / f'{a.tag}_{a.fold}_seed{a.seed}.npz')
    p = {k: (pz[k] if pz[k].ndim else int(pz[k])) for k in pz.files}
    hw = C.HW(p)
    out = C.OUT_ROOT / (f'{a.tag}_{a.fold}_seed{a.seed}' + ('_subset' if a.subset else ''))
    meta = json.loads((out / 'meta.json').read_text())
    thr = {0.001: meta['thresholds']['0.001'], 0.01: meta['thresholds']['0.01']}

    _, Xte, yte = C.load_split(a.fold)
    if a.subset:
        sel = np.fromfile(a.subset, dtype=np.int32)
        Xte, yte = Xte[sel], yte[sel]
    x, relp = C.split_x(Xte)
    del Xte
    st = hw.forward_all(x, relp)
    L0 = st['logit']
    clean, att = yte == 0, yte == 1
    dec0 = {f: L0 > thr[f] for f in thr}
    assert np.mean(dec0[0.001][clean]) == meta['fault_free']['0.001']['fpr']
    n = len(yte)

    def record(logits):
        ch = logits != L0
        r = [int(ch.sum())]
        for f in (0.001, 0.01):
            d = logits > thr[f]
            r += [int((d & ~dec0[f] & clean).sum()), int((~d & dec0[f] & clean).sum()),
                  int((~d & dec0[f] & att).sum()), int((d & ~dec0[f] & att).sum())]
        return r

    g = lambda v, dt=torch.int32: torch.as_tensor(np.ascontiguousarray(v), dtype=dt, device=dev)
    T = dict(xp0=g(np.pad(x, ((0, 0), (0, 0), (2, 2)))),
             a1p=g(np.pad(st['a1'], ((0, 0), (0, 0), (2, 2)))),
             a2p=g(np.pad(st['a2'], ((0, 0), (0, 0), (2, 2)))),
             acc0=g(st['acc0']), acc1=g(st['acc1']), acc2=g(st['acc2']),
             a1=g(st['a1']), a2=g(st['a2']), a3=g(st['a3']),
             acch=g(st['acch'], torch.int64), accr=g(st['accr'], torch.int64), logit=g(L0, torch.int64))
    P = hw.p
    W = {k: torch.as_tensor(P[k], dtype=torch.float32, device=dev) for k in ('w1', 'w2')}
    w3hT = torch.as_tensor(P['w3h'].T, dtype=torch.float32, device=dev)
    b3 = torch.as_tensor(P['b3'], dtype=torch.int64, device=dev)
    w4 = torch.as_tensor(P['w4'][0], dtype=torch.int64, device=dev)
    b4 = int(P['b4'][0])
    del st
    print(f'GPU state ready, {torch.cuda.memory_allocated() / 2**30:.2f} GB', flush=True)

    def head_delta(idx, da3):
        """da3 int64 [m, 16, 11] change of a3 for windows idx -> logits of those windows"""
        acch = s48(T['acch'][idx] + exact_mm(da3.reshape(len(idx), -1), w3hT))
        z = s48(shl48(acch, P['al_h']) + shl48(T['accr'][idx], P['al_r']) + b3[None, :])
        a4 = relu_shift(z, P['sh3'])
        return s32(s48((a4 * w4[None, :]).sum(1) + b4))

    def from_da2(idx, da2):
        acc2 = s32(T['acc2'][idx].long() + exact_conv(da2, W['w2'], 2))
        a3 = relu_shift(acc2, P['sh2'])
        return head_delta(idx, a3 - T['a3'][idx].long())

    def from_da1(idx, da1_o, o):
        """da1_o [m, 41]: change of channel o of a1"""
        acc1 = s32(T['acc1'][idx].long() + exact_conv(da1_o[:, None, :], W['w1'][:, o:o + 1, :], 2))
        a2 = relu_shift(acc1, P['sh1'])
        return from_da2(idx, a2 - T['a2'][idx].long())

    def conv_fault(L, o, delta_fn):
        """delta_fn(sl, m) -> int64 [m, Lo] added to accumulator channel o for windows sl"""
        acc, act, shn = (('acc0', 'a1', 'sh0'), ('acc1', 'a2', 'sh1'), ('acc2', 'a3', 'sh2'))[L]
        logits = T['logit'].clone()
        for s in range(0, n, a.batch):
            e = min(n, s + a.batch)
            sl = slice(s, e)
            new_o = relu_shift(s32(T[acc][sl, o, :].long() + delta_fn(sl, e - s)), P[shn])
            dact = new_o - T[act][sl, o, :].long()
            chg = torch.nonzero(dact.ne(0).any(1)).flatten()
            if len(chg) == 0:
                continue
            idx, d = chg + s, dact[chg]
            if L == 0:
                logits[idx] = from_da1(idx, d, o)
            elif L == 1:
                da2 = torch.zeros((len(idx), 16, 21), dtype=torch.int64, device=dev)
                da2[:, o, :] = d
                logits[idx] = from_da2(idx, da2)
            else:
                da3 = torch.zeros((len(idx), 16, 11), dtype=torch.int64, device=dev)
                da3[:, o, :] = d
                logits[idx] = head_delta(idx, da3)
        return logits.cpu().numpy()

    def fault(name, ix, d):
        L = int(name[1])
        if name[0] == 'w':
            o, c, kk = ix
            stride, Lo = ((1, 41), (2, 21), (2, 11))[L]
            src = ('xp0', 'a1p', 'a2p')[L]
            return conv_fault(L, o, lambda sl, m: d * T[src][sl, c, kk:kk + stride * (Lo - 1) + 1:stride].long())
        (o,) = ix
        return conv_fault(L, o, lambda sl, m: torch.full((m, 1), d, dtype=torch.int64, device=dev))

    for name in a.layers.split(','):
        arr = P[name]
        width = 8 if name.startswith('w') else 32
        jobs = [(ix, b) for ix in np.ndindex(arr.shape) for b in range(width)]
        fn = out / f'faults_{name}.npy'
        rows = list(np.load(fn, allow_pickle=True)) if fn.exists() else []
        if a.verify and rows:
            t0 = time.time()
            bad = 0
            for r in rows[:a.verify]:
                ix = tuple(int(v) for v in r[0].strip('()').split(',') if v.strip())
                new = C.flip(int(r[2]), int(r[1]), width, True)
                assert new == int(r[3])
                got = record(fault(name, ix, new - int(r[2])))
                bad += got != [int(v) for v in r[4:]]
            print(f'verify {name}: {min(a.verify, len(rows))} stored rows recomputed, {bad} differ ({time.time() - t0:.1f} s)', flush=True)
            if bad:
                raise SystemExit('GPU propagation differs from the numpy model -- stop')
        done = {(r[0], int(r[1])) for r in rows}
        todo = [(ix, b) for ix, b in jobs if (str(ix), b) not in done]
        print(f'{name}: {len(jobs)} faults, {len(rows)} stored, {len(todo)} to do', flush=True)
        t1 = time.time()
        rng = np.random.default_rng(1)
        chk = set(rng.choice(len(todo), min(a.check, len(todo)), replace=False).tolist()) if todo else set()
        for k, (ix, b) in enumerate(todo):
            old = int(arr[ix])
            new = C.flip(old, b, width, True)
            lg = fault(name, ix, new - old)
            if k in chk:
                pf = dict(P); pf[name] = P[name].copy(); pf[name][ix] = new
                full = hw.forward_all(x, relp, pf)['logit']
                nd = int(np.sum(full != lg))
                print(f'  full recompute {name}{ix} bit {b}: {nd} logits differ, {int(np.sum(lg != L0))} changed by the fault', flush=True)
                if nd:
                    raise SystemExit('GPU propagation differs from a full recompute -- stop')
            rows.append([str(ix), b, old, new] + record(lg))
            if (k + 1) % 500 == 0 or k + 1 == len(todo):
                np.save(fn, np.array(rows, dtype=object), allow_pickle=True)
                el = time.time() - t1
                print(f'  {name} {k + 1}/{len(todo)}, {el / 60:.1f} min, ETA {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
