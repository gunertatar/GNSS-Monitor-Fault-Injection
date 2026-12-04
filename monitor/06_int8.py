"""Day 2: integer-only (INT8) detector -- exact integer feature path, power-of-two quantisation,
quantisation-aware fine-tuning, and the bit-exact golden model used by the HLS IP and the ARM code.

Integer feature path (per 10-ms accumulation, per channel), from the raw integer correlator taps:
    re_k + j im_k = z_k * conj(p)                    (p = prompt tap, |re|, |im| < 2^40)
    den = |p|^2,  e = bitlen(den) - 32                normalise den to [2^31, 2^32)
    den_n = den >> e, re_n = re >> e, im_n = im >> e  (left shift if e < 0; arithmetic shifts)
    r = floor(2^48 / den_n)                           one division per accumulation, r in (2^16, 2^17]
    q_k = sat8((re_n * r + 2^41) >> 42)               = round(Re(z_k / p) * 2^6), same for im
so the feature is the complex ratio z_k / p (exactly what 03_build_dataset.py computes in floating
point) with 6 fractional bits. The relative-power input is computed on the processor side (30-s
running median, log10) and quantised as sat8(floor(relp * 2^5 + 0.5)).

Network: the nested-selected configuration (width 16, relative power input). Weights int8 with a
per-layer power-of-two scale, biases int32, activations int8 after ReLU with power-of-two scales,
requantisation = round-half-up arithmetic shift + saturation; the output is the int32 logit.
A float "fake-quant" model computes exactly the same numbers (all intermediate values are dyadic
rationals below 2^24, hence exact in float32); this is verified numerically below.

Outputs: results/06_int8_eval_<fold>.json, results/06_int8_scores_<fold>.npz,
         models/int8_<fold>_seed<k>.npz (integer weights, biases and shifts),
         results/06_int_features_<sc>.npz (int8 windows, identical window order to 03_dataset_<sc>.npz)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


te = _mod('te', '04_train_eval.py')
ns = _mod('ns', '04b_nested_select.py')
bd = _mod('bd', '03_build_dataset.py')
tb = te.tb
from common_eval import roc_auc, threshold_at_fpr, rates

FX, FR = 6, 5                     # fractional bits of the tap features and of the relative power
import os
ACT_BITS = int(os.environ.get('ACT_BITS', '8'))   # activation width after each ReLU (8 or 16)
AMAX = 2 ** (ACT_BITS - 1) - 1
TAG = 'int8' if ACT_BITS == 8 else f'w8a{ACT_BITS}'
MODEL = os.environ.get('MODEL', 'sel')          # 'sel' = nested-selected real-attack CNN, 'syn' = synthetic-trained CNN
DO_QAT = os.environ.get('QAT', '1') == '1'
if MODEL == 'syn':
    TAG = TAG + 'syn'
QAT_EPOCHS, QAT_LR = 4, 2e-4


# ----------------------------------------------------------------------------- integer features
def bitlen(v):
    """bit length of positive integers < 2^53 (exact via frexp)."""
    return np.frexp(v.astype(np.float64))[1].astype(np.int64)


def int_features(I, Q):
    """Raw integer taps [n, 41] -> int8 features [n, 82] (Re then Im of z_k/p, 6 fractional bits)."""
    I = I.astype(np.int64)
    Q = Q.astype(np.int64)
    c = I.shape[1] // 2
    Ip, Qp = I[:, c:c + 1], Q[:, c:c + 1]
    re = I * Ip + Q * Qp
    im = Q * Ip - I * Qp
    den = (Ip * Ip + Qp * Qp)[:, 0]
    e = bitlen(den) - 32
    out = []
    for v in (re, im):
        vn = np.where(e[:, None] >= 0, v >> np.maximum(e, 0)[:, None], v << np.maximum(-e, 0)[:, None])
        out.append(vn)
    # values beyond +-2^34 saturate in any case (|q| >= 256); the clamp mirrors the HLS kernel
    out = [np.clip(vn, -(np.int64(1) << 34), np.int64(1) << 34) for vn in out]
    den_n = np.where(e >= 0, den >> np.maximum(e, 0), den << np.maximum(-e, 0))
    assert den_n.min() >= (1 << 31) and den_n.max() < (1 << 32)
    r = (np.int64(1) << 48) // den_n
    q = [np.clip((vn * r[:, None] + (np.int64(1) << 41)) >> 42, -128, 127) for vn in out]
    return np.concatenate(q, axis=1).astype(np.int8)


def quant_relp(relp):
    return np.clip(np.floor(relp * (1 << FR) + 0.5), -128, 127).astype(np.int8)


def build_int_windows(sc):
    """Same windows, same order as 03_build_dataset.build(sc), but integer features."""
    d = tb.load_iqtaps(sc)
    gps = d['sigtype'] == tb.GPS_L1_CA
    Xs, ts, txs = [], [], []
    for tx in np.unique(d['txid'][gps]):
        m = gps & (d['txid'] == tx)
        t = d['t'][m]
        order = np.argsort(t)
        t = t[order]
        Iraw, Qraw = d['I'][m][order], d['Q'][m][order]
        assert np.all(Iraw == np.round(Iraw)) and np.all(Qraw == np.round(Qraw))
        _, _, pw = bd.channel_features(Iraw, Qraw)
        relp = np.log10(pw / bd.running_ref(pw)).astype(np.float32)
        feat = np.concatenate([int_features(Iraw, Qraw), quant_relp(np.nan_to_num(relp, nan=0.0))[:, None]], axis=1)
        for e in range(bd.W - 1, len(t), bd.STRIDE):
            s = e - bd.W + 1
            if np.isnan(relp[s:e + 1]).any():
                continue
            if np.max(np.diff(t[s:e + 1])) > 0.0105:
                continue
            Xs.append(feat[s:e + 1])
            ts.append(t[e])
            txs.append(tx)
    Xq = np.stack(Xs).astype(np.int8)
    ref = np.load(tb.ROOT / 'results' / f'03_dataset_{sc}.npz')
    assert np.array_equal(np.array(txs, dtype=np.int16), ref['txid']) and np.allclose(np.array(ts), ref['t_end'])
    # integer features vs. float features of 03 (same windows): difference must be <= half an LSB
    # wherever the float value is inside the int8 range (saturation elsewhere)
    Xf = ref['X'][:, :, :82] * (1 << FX)
    inside = np.abs(Xf) < 127
    dev = np.abs(Xq[:, :, :82].astype(np.float64) - Xf)[inside]
    print(f'{sc:12s} int windows {len(Xq)}; |q - x*2^6| max {dev.max():.4f} (inside range), '
          f'saturated {(~inside).mean():.2e}', flush=True)
    np.savez_compressed(tb.ROOT / 'results' / f'06_int_features_{sc}.npz', Xq=Xq)
    return Xq


# ----------------------------------------------------------------------------- quantised network
def rnd_shift(acc, s):
    """round-half-up arithmetic right shift (s >= 0) of int64 arrays."""
    return (acc + (np.int64(1) << (s - 1))) >> s if s > 0 else acc


class QNet:
    """Integer parameters + shifts of the CNN; forward() is the bit-exact golden model."""

    def __init__(self, p):
        self.p = p

    @staticmethod
    def conv1d(x, w, b, stride):
        """x int64 [n, Cin, L]; w int64 [Cout, Cin, 5]; zero padding 2."""
        n, cin, L = x.shape
        xp = np.pad(x, ((0, 0), (0, 0), (2, 2)))
        Lo = (L + 4 - 5) // stride + 1
        acc = np.zeros((n, w.shape[0], Lo), np.int64)
        for k in range(5):
            xs = xp[:, :, k:k + stride * (Lo - 1) + 1:stride]          # [n, Cin, Lo]
            acc += np.einsum('nil,oi->nol', xs, w[:, :, k])
        return acc + b[None, :, None]

    def forward(self, Xq):
        p = self.p
        n, W, F = Xq.shape
        x = Xq[:, :, :82].astype(np.int64).reshape(n, 2 * W, 41)
        relp = Xq[:, :, 82].astype(np.int64)
        a = x
        for l in range(3):
            acc = self.conv1d(a, p[f'w{l}'], p[f'b{l}'], 1 if l == 0 else 2)
            a = np.clip(rnd_shift(np.maximum(acc, 0), p[f'sh{l}']), 0, AMAX)
        h = a.reshape(n, -1)
        acc_h = h @ p['w3h'].T
        acc_r = relp @ p['w3r'].T
        acc = (acc_h << p['al_h']) + (acc_r << p['al_r']) + p['b3'][None, :]
        a4 = np.clip(rnd_shift(np.maximum(acc, 0), p['sh3']), 0, AMAX)
        return (a4 @ p['w4'].T)[:, 0] + p['b4'][0]


def pow2_frac(maxabs, lim=127.0):
    """largest f with maxabs * 2^f <= lim."""
    return int(np.floor(np.log2(lim / maxabs)))


class FakeQuant(nn.Module):
    """Float model that reproduces QNet exactly (forward) and trains with straight-through rounding."""

    def __init__(self, fp, fa):
        super().__init__()
        self.net = fp
        self.fa = fa                         # activation fractional bits after conv0..2 and fc1

    @staticmethod
    def q(x, f, lo, hi):
        s = float(2 ** f)
        y = torch.clamp(torch.floor(x * s + 0.5), lo, hi) / s
        return x + (y - x).detach()

    def wq(self, w):
        f = pow2_frac(float(w.detach().abs().max()))
        return self.q(w, f, -127, 127), f

    def forward(self, x):
        b, W, _ = x.shape
        iq = self.q(x[:, :, :82], FX, -128, 127).reshape(b, 2 * W, 41)
        relp = self.q(x[:, :, 82], FR, -128, 127)
        convs = [m for m in self.net.conv if isinstance(m, nn.Conv1d)]
        fa_in = FX
        a = iq
        for l, cv in enumerate(convs):
            w, fw = self.wq(cv.weight)
            bq = self.q(cv.bias, fa_in + fw, -2 ** 31, 2 ** 31 - 1)
            a = nn.functional.conv1d(a, w, bq, stride=cv.stride, padding=2)
            a = self.q(torch.relu(a), self.fa[l], 0, AMAX)
            fa_in = self.fa[l]
        lins = [m for m in self.net.fc if isinstance(m, nn.Linear)]
        h = a.reshape(b, -1)
        w1, fw1 = self.wq(lins[0].weight)
        fin = max(fa_in, FR)
        b1 = self.q(lins[0].bias, fin + fw1, -2 ** 31, 2 ** 31 - 1)
        z = h @ w1[:, :h.shape[1]].T + relp @ w1[:, h.shape[1]:].T + b1
        a4 = self.q(torch.relu(z), self.fa[3], 0, AMAX)
        w2, fw2 = self.wq(lins[1].weight)
        b2 = self.q(lins[1].bias, self.fa[3] + fw2, -2 ** 31, 2 ** 31 - 1)
        return (a4 @ w2.T + b2).squeeze(1)

    def export(self):
        """Integer parameters for QNet (must be called after training)."""
        p = {}
        convs = [m for m in self.net.conv if isinstance(m, nn.Conv1d)]
        fa_in = FX
        for l, cv in enumerate(convs):
            fw = pow2_frac(float(cv.weight.abs().max()))
            p[f'w{l}'] = np.clip(np.floor(cv.weight.detach().cpu().double().numpy() * 2 ** fw + 0.5), -127, 127).astype(np.int64)
            p[f'b{l}'] = np.clip(np.floor(cv.bias.detach().cpu().double().numpy() * 2 ** (fa_in + fw) + 0.5), -2 ** 31, 2 ** 31 - 1).astype(np.int64)
            p[f'sh{l}'] = fa_in + fw - self.fa[l]
            p[f'fw{l}'] = fw
            fa_in = self.fa[l]
        lins = [m for m in self.net.fc if isinstance(m, nn.Linear)]
        fw1 = pow2_frac(float(lins[0].weight.abs().max()))
        w1 = np.clip(np.floor(lins[0].weight.detach().cpu().double().numpy() * 2 ** fw1 + 0.5), -127, 127).astype(np.int64)
        nh = w1.shape[1] - 10
        fin = max(fa_in, FR)
        p['w3h'], p['w3r'] = w1[:, :nh], w1[:, nh:]
        p['al_h'], p['al_r'] = fin - fa_in, fin - FR
        p['b3'] = np.clip(np.floor(lins[0].bias.detach().cpu().double().numpy() * 2 ** (fin + fw1) + 0.5), -2 ** 31, 2 ** 31 - 1).astype(np.int64)
        p['sh3'] = fin + fw1 - self.fa[3]
        fw2 = pow2_frac(float(lins[1].weight.abs().max()))
        p['w4'] = np.clip(np.floor(lins[1].weight.detach().cpu().double().numpy() * 2 ** fw2 + 0.5), -127, 127).astype(np.int64)
        p['b4'] = np.clip(np.floor(lins[1].bias.detach().cpu().double().numpy() * 2 ** (self.fa[3] + fw2) + 0.5), -2 ** 31, 2 ** 31 - 1).astype(np.int64)
        p['fw3'], p['fw4'], p['fa'] = fw1, fw2, np.array(self.fa)
        for k in p:
            if isinstance(p[k], int):
                assert p[k] >= 0, (k, p[k])
        return p


@torch.no_grad()
def calibrate_fa(fp, X, n=20000, seed=0):
    """Activation fractional bits from the FP32 model's maximum activation on training windows."""
    rng = np.random.default_rng(seed)
    xb = torch.from_numpy(X[rng.choice(len(X), min(n, len(X)), replace=False)]).cuda()
    acts = []
    b, W, _ = xb.shape
    a = xb[:, :, :82].reshape(b, 2 * W, 41)
    for m in fp.conv:
        a = m(a)
        if isinstance(m, nn.ReLU):
            acts.append(float(a.max()))
    h = torch.cat([a.reshape(b, -1), xb[:, :, 82]], 1)
    lins = [m for m in fp.fc if isinstance(m, nn.Linear)]
    acts.append(float(torch.relu(lins[0](h)).max()))
    return [pow2_frac(v, AMAX) for v in acts]


def qat(fp, Xtr, ytr, seed):
    fa = calibrate_fa(fp, Xtr)
    fq = FakeQuant(fp, fa).cuda()
    torch.manual_seed(seed)
    pos = float((ytr == 1).mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6), device='cuda'))
    opt = torch.optim.AdamW(fq.parameters(), lr=QAT_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=QAT_EPOCHS)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    for ep in range(QAT_EPOCHS):
        fq.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 1024):
            idx = perm[i:i + 1024]
            loss = lossf(fq(Xt[idx].cuda()), yt[idx].cuda())
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    fq.eval()
    return fq, fa


def run_fold(fold, intX, seeds=te.SEEDS):
    sel = json.loads((tb.ROOT / 'results' / '04b_nested_select.json').read_text())['outer'][fold]['selected']
    cfg = ns.CONFIGS[sel] if MODEL == 'sel' else dict(width=16, dropout=0.0, relp=True)
    parts = {sc: te.load(sc) for sc in ['cleanStatic'] + te.SPOOF_SC}
    tr_sc = ['cleanStatic'] + [s for s in te.SPOOF_SC if s != fold]
    trm = {s: te.train_mask(s, parts[s][1], parts[s][4]) for s in tr_sc}
    if MODEL == 'syn':     # synthetic-trained models saw clean windows only (04e_synthetic.py)
        trm = {s: m & (parts[s][1] == 0) for s, m in trm.items()}
        trm = {s: m for s, m in trm.items() if m.any()}
        tr_sc = list(trm)
    Xtr = np.concatenate([parts[s][0][trm[s]] for s in tr_sc])
    ytr = np.concatenate([parts[s][1][trm[s]] for s in tr_sc])
    Xqtr = np.concatenate([intX[s][trm[s]] for s in tr_sc])
    mc = parts['cleanStatic'][2] >= te.T_SPLIT
    ys = parts[fold][1]
    Xqte = np.concatenate([intX['cleanStatic'][mc], intX[fold][ys == 1]])
    Xte = np.concatenate([parts['cleanStatic'][0][mc], parts[fold][0][ys == 1]])
    yte = np.concatenate([np.zeros(mc.sum(), int), np.ones((ys == 1).sum(), int)])
    trc = ytr == 0
    res = {'fold': fold, 'selected': sel}
    sc_out = {'y': yte}
    print(f'=== held-out {fold} ({sel if MODEL == "sel" else "synthetic"}, {TAG}) ===', flush=True)
    for seed in seeds:
        if MODEL == 'sel':
            fp = ns.CNNv(width=cfg['width'], dropout=cfg['dropout'], relp=cfg['relp']).cuda()
            fp.load_state_dict(torch.load(tb.ROOT / 'models' / f'cnnsel_{fold}_seed{seed}.pt'))
            Xcal = Xtr
        else:
            fp = te.CNN().cuda()
            fp.load_state_dict(torch.load(tb.ROOT / 'models' / f'cnnsyn_{fold}_seed{seed}.pt'))
            sy = _mod('sy', '04e_synthetic.py')
            g = torch.Generator(device='cuda')
            g.manual_seed(7 + seed)
            syn = sy.Synth(np.load(tb.ROOT / 'models' / f'cnnsyn_{fold}_profile.npy'))
            idx = np.random.default_rng(seed).choice(len(Xtr), 20000, replace=False)
            with torch.no_grad():
                Xs_cal = syn(torch.from_numpy(Xtr[idx]).cuda(), g).cpu().numpy()
            Xcal = np.concatenate([Xtr, Xs_cal])   # activation ranges cover clean and synthetic inputs
        fp.eval()
        # FP32 reference on the same windows
        te.evaluate(f'FP32 seed{seed}', te.score_cnn(fp, Xtr[trc]), te.score_cnn(fp, Xte), yte, res)
        # PTQ: power-of-two quantisation of the FP32 weights, no fine-tuning
        fa = calibrate_fa(fp, Xcal)
        fq_ptq = FakeQuant(fp, fa)
        p_ptq = fq_ptq.export()
        ptq = QNet(p_ptq)
        s_tr_p, s_te_p = ptq.forward(Xqtr[trc]), ptq.forward(Xqte)
        te.evaluate(f'INT8 PTQ seed{seed}', s_tr_p, s_te_p, yte, res)
        sc_out[f'INT8 PTQ seed{seed}'], sc_out[f'INT8 PTQ seed{seed} trainclean'] = s_te_p, s_tr_p
        np.savez(tb.ROOT / 'models' / f'{TAG}ptq_{fold}_seed{seed}.npz', **{k: np.asarray(v) for k, v in p_ptq.items()})
        # fidelity to the FP32 model on TRAINING windows only (used to choose the deployed scheme)
        s_fp_tr = te.score_cnn(fp, Xtr)
        s_q_tr = ptq.forward(Xqtr).astype(np.float64)
        rk = lambda v: np.argsort(np.argsort(v))
        res[f'INT8 PTQ seed{seed}']['train_spearman_vs_fp32'] = float(np.corrcoef(rk(s_fp_tr), rk(s_q_tr))[0, 1])
        if not DO_QAT:
            continue
        # QAT
        fq, fa = qat(fp, Xtr, ytr, seed)
        p = fq.export()
        qn = QNet(p)
        s_tr, s_te = qn.forward(Xqtr[trc]), qn.forward(Xqte)
        te.evaluate(f'INT8 QAT seed{seed}', s_tr, s_te, yte, res)
        # exactness check: fake-quant float model on the integer inputs == golden integer model
        with torch.no_grad():
            xin = torch.from_numpy(np.concatenate([Xqte[:4096, :, :82].astype(np.float32) / 2 ** FX,
                                                   Xqte[:4096, :, 82:].astype(np.float32) / 2 ** FR], axis=2)).cuda()
            ffq = fq(xin).double().cpu().numpy() * 2 ** (int(p['fa'][3]) + int(p['fw4']))
        mism = int(np.sum(np.round(ffq).astype(np.int64) != s_te[:4096]))
        res[f'INT8 QAT seed{seed}']['fakequant_vs_golden_mismatches_first4096'] = mism
        print(f'  fake-quant vs golden integer model: {mism} mismatches in 4096 windows', flush=True)
        np.savez(tb.ROOT / 'models' / f'{TAG}_{fold}_seed{seed}.npz', **{k: np.asarray(v) for k, v in p.items()})
        sc_out[f'INT8 QAT seed{seed}'] = s_te
        sc_out[f'INT8 QAT seed{seed} trainclean'] = s_tr
        torch.save(fq.state_dict(), tb.ROOT / 'models' / f'qat_{TAG}_{fold}_seed{seed}.pt')
    (tb.ROOT / 'results' / f'06_{TAG}_eval_{fold}.json').write_text(json.dumps(res, indent=1, default=int))
    np.savez_compressed(tb.ROOT / 'results' / f'06_{TAG}_scores_{fold}.npz', **sc_out)


def main():
    intX = {}
    for sc in ['cleanStatic'] + te.SPOOF_SC:
        f = tb.ROOT / 'results' / f'06_int_features_{sc}.npz'
        intX[sc] = np.load(f)['Xq'] if f.exists() else build_int_windows(sc)
    for fold in [a for a in sys.argv[1:]] or te.SPOOF_SC:
        run_fold(fold, intX)


if __name__ == '__main__':
    main()
