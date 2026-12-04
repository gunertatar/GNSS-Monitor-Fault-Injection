"""Day 2: baselines and the proposed 1D-CNN detector, leakage-free splits.

Protocol (PROVENANCE.md section 5):
  * Times are compared on a common GPS-aligned axis (cleanStatic RRT of the same GPS instant).
  * Training windows: labelled windows with aligned time < T_SPLIT - GUARD (230 - 5 s). ds7 clean windows are dropped
    because they are bit-identical copies of cleanStatic windows (verified).
  * Clean test windows: cleanStatic with t_end >= T_SPLIT, i.e. disjoint in time (and therefore in
    noise realisation) from every training window.
  * fold 'time'   : all spoofing scenarios seen in training; spoofed test = their windows, aligned t >= T_SPLIT.
  * fold '<sc>'   : leave-one-scenario-out; <sc> is never seen in training; spoofed test = all its
                    spoofed windows (any time).
  * Thresholds are calibrated on training clean windows only (target FPR 1e-2 / 1e-3); the test FPR
    actually obtained is reported next to every TPR.

Detectors:
  B1-B4  single SQM metrics (window means), two-sided around the clean training median:
         delta, ratio, asymmetry, relative log power
  B5     logistic regression on 8 SQM window statistics
  CNN    proposed 1D CNN over taps (FP32, 3 seeds; INT8 in the next script)
  B6     C/N0 monitor (receiver-reported C/N0 vs. per-channel training-clean median)
  B7     in-band power monitor (2-MHz total power vs. the file's start-up reference)
  F      parameter-free min-p fusions (see fuse()): SQM; power+distortion (PD); PD + C/N0;
         SQM + CNN (correlator only); all monitors + CNN
Outputs: results/04_eval_<fold>.json, results/04_scores_<fold>.npz (test windows),
         results/04_full_<fold>.npz (full scenario timelines), models/cnn_<fold>_seed<k>.pt
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import texbat_io as tb
from common_eval import roc_auc, threshold_at_fpr, rates

T_SPLIT = 230.0   # test windows: clean-equivalent time >= T_SPLIT
GUARD = 5.0       # training windows: clean-equivalent time < T_SPLIT - GUARD
SPOOF_SC = ['ds2', 'ds3', 'ds7']
FPRS = [1e-2, 1e-3]
SEEDS = [0, 1, 2]
K = 10  # SQM offset in taps (~0.5 chip, PROVENANCE.md)


def load(sc):
    """Returns X, y, t_end (scenario RRT, used for labels), txid, t_eq (cleanStatic RRT of the same
    GPS instant, used for the train/test time split; scenarios start 0-3 s apart, PROVENANCE.md)."""
    d = np.load(tb.ROOT / 'results' / f'03_dataset_{sc}.npz')
    t = d['t_end']
    return d['X'], d['y'].astype(int), t, d['txid'], tb.clean_equivalent_time(sc, t)


def load_aux(sc):
    """Per-window C/N0, in-band power and the file's start-up power reference (03b_aux_features.py)."""
    a = np.load(tb.ROOT / 'results' / f'03b_aux_{sc}.npz')
    return {'cn0': a['cn0'], 'pwr': a['pwr'], 'pref': float(a['pref'])}


def sqm_features(X):
    """Window-level SQM metrics from prompt-normalised taps (feature layout of 03_build_dataset)."""
    n_taps = (X.shape[2] - 1) // 2
    I, Q, relp = X[:, :, :n_taps], X[:, :, n_taps:2 * n_taps], X[:, :, -1]
    mag = np.sqrt(I ** 2 + Q ** 2)          # prompt-normalised magnitude (prompt = 1)
    c = n_taps // 2
    delta = mag[:, :, c - K] - mag[:, :, c + K]
    ratio = mag[:, :, c - K] + mag[:, :, c + K]
    asym = (mag[:, :, :c][:, :, ::-1] - mag[:, :, c + 1:]).sum(2) / mag.sum(2)
    f = np.stack([delta.mean(1), ratio.mean(1), asym.mean(1), relp.mean(1),
                  delta.std(1), ratio.std(1), asym.std(1), relp.std(1)], axis=1)
    return f


class CNN(nn.Module):
    """Small 1D CNN over the tap axis; only conv, ReLU and linear layers (INT8/HLS friendly)."""

    def __init__(self, w=10, n_taps=41):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2 * w, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(16, 16, 5, stride=2, padding=2), nn.ReLU(),
        )
        n_out = 16 * 11
        self.fc = nn.Sequential(nn.Linear(n_out + w, 32), nn.ReLU(), nn.Linear(32, 1))
        self.w, self.n_taps = w, n_taps

    def forward(self, x):                         # x: [B, W, 2*41+1]
        b = x.shape[0]
        iq = x[:, :, :2 * self.n_taps].reshape(b, self.w, 2, self.n_taps)
        iq = iq.reshape(b, 2 * self.w, self.n_taps)  # channels = (epoch, I/Q)
        relp = x[:, :, -1]
        h = self.conv(iq).reshape(b, -1)
        return self.fc(torch.cat([h, relp], 1)).squeeze(1)


torch.backends.cudnn.deterministic = True   # bit-reproducible CNN training (PROVENANCE.md)
torch.backends.cudnn.benchmark = False


def ecdf(train_clean, s):
    """Empirical CDF of the training clean scores evaluated at s (fraction of clean scores < s)."""
    ref = np.sort(np.asarray(train_clean, dtype=np.float64))
    return np.searchsorted(ref, s, side='left') / len(ref)


def fuse(names, scores, full):
    """Parameter-free min-p fusion: each detector's score is mapped to its percentile among the
    training clean scores and the maximum percentile is the fused score (OR of per-detector tests
    calibrated jointly on training clean data). Defined after the per-fold results of 13.10.2026
    showed complementary behaviour; it has no tunable parameter (PROVENANCE.md section 5)."""
    def f(n, x):
        """percentile among training clean scores, extended above 1 by the excess over the largest training
        clean score in units of that detector's training spread (breaks the ties at 1; below 1 = plain min-p)"""
        ref = np.asarray(scores[n + ' trainclean'], dtype=np.float64)
        top = ref.max()
        spread = max(np.percentile(ref, 99.9) - np.percentile(ref, 50), 1e-12)
        return ecdf(ref, x) + np.maximum(np.asarray(x, dtype=np.float64) - top, 0.0) / spread
    tr = np.max([f(n, scores[n + ' trainclean']) for n in names], axis=0)
    te = np.max([f(n, scores[n]) for n in names], axis=0)
    fu = {s: np.max([f(n, full[f'{s}|{n}']) for n in names], axis=0) for s in SPOOF_SC}
    return tr, te, fu


def train_cnn(Xtr, ytr, epochs=12, seed=0, device='cuda'):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CNN(w=Xtr.shape[1], n_taps=(Xtr.shape[2] - 1) // 2).to(device)
    pos = float((ytr == 1).mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6), device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr.astype(np.float32))
    n = len(yt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 1024):
            idx = perm[i:i + 1024]
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            loss = lossf(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        print(f'  epoch {ep + 1:2d}/{epochs} loss {tot / n:.4f}')
    return model


@torch.no_grad()
def score_cnn(model, X, device='cuda'):
    model.eval()
    out = []
    for i in range(0, len(X), 4096):
        out.append(model(torch.from_numpy(X[i:i + 4096]).to(device)).cpu().numpy())
    return np.concatenate(out)


def logreg(Ftr, ytr, steps=300):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-12
    A = torch.tensor((Ftr - mu) / sd, dtype=torch.float64)
    yy = torch.tensor(ytr, dtype=torch.float64)
    wv = torch.zeros(A.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([wv], max_iter=steps)
    pos = float(ytr.mean())
    wpos = (1 - pos) / max(pos, 1e-6)

    def closure():
        opt.zero_grad()
        z = A @ wv[:-1] + wv[-1]
        l = nn.functional.binary_cross_entropy_with_logits(z, yy, pos_weight=torch.tensor(wpos, dtype=torch.float64))
        l = l + 1e-4 * (wv[:-1] ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    w = wv.detach().numpy()
    return lambda F: ((F - mu) / sd) @ w[:-1] + w[-1]


def evaluate(name, s_tr_clean, s_te, y_te, res, groups=None):
    """AUC and TPR at thresholds calibrated on training clean scores; optional per-group TPR."""
    r = {'auc': roc_auc(s_te, y_te)}
    for f in FPRS:
        thr = threshold_at_fpr(s_tr_clean, f)
        tpr, fpr = rates(s_te, y_te, thr)
        r[f'thr@trainFPR{f:g}'] = thr
        r[f'tpr@trainFPR{f:g}'] = tpr
        r[f'testFPR@trainFPR{f:g}'] = fpr
        if groups is not None:
            for g in np.unique(groups[y_te == 1]):
                m = (groups == g) & (y_te == 1)
                r[f'tpr@trainFPR{f:g}[{g}]'] = float((s_te[m] > thr).mean())
    if groups is not None:
        for g in np.unique(groups[y_te == 1]):
            m = (y_te == 0) | (groups == g)
            r[f'auc[{g}]'] = roc_auc(s_te[m], y_te[m])
    res[name] = r
    print(f'  {name:22s} AUC {r["auc"]:.4f}  ' + '  '.join(
        f'TPR {r[f"tpr@trainFPR{f:g}"]:.4f} (test FPR {r[f"testFPR@trainFPR{f:g}"]:.4f}) @{f:g}' for f in FPRS))


def train_mask(sc, y, t_eq):
    """Labelled windows before T_SPLIT - GUARD (GPS-aligned); ds7 clean windows are bit-identical
    copies of cleanStatic (verified, PROVENANCE.md section 4) and are dropped so that no window is
    counted twice."""
    m = (t_eq < T_SPLIT - GUARD) & (y >= 0)
    if sc == 'ds7':
        m &= y == 1
    return m


def run_fold(fold, seeds=SEEDS):
    """fold = 'time' (all spoofing scenarios seen in training) or a held-out scenario name."""
    print(f'=== fold: {fold} ===')
    parts = {sc: load(sc) for sc in ['cleanStatic'] + SPOOF_SC}
    tr_sc = ['cleanStatic'] + [s for s in SPOOF_SC if s != fold]
    te_sc = SPOOF_SC if fold == 'time' else [fold]
    aux = {sc: load_aux(sc) for sc in parts}
    trm = {s: train_mask(s, parts[s][1], parts[s][4]) for s in tr_sc}
    Xtr = np.concatenate([parts[s][0][trm[s]] for s in tr_sc])
    ytr = np.concatenate([parts[s][1][trm[s]] for s in tr_sc])
    txtr = np.concatenate([parts[s][3][trm[s]] for s in tr_sc])
    cn0tr = np.concatenate([aux[s]['cn0'][trm[s]] for s in tr_sc])
    pwtr = np.concatenate([aux[s]['pwr'][trm[s]] - aux[s]['pref'] for s in tr_sc])
    Xc, yc, tc, txc, _ = parts['cleanStatic']
    mc = tc >= T_SPLIT                       # clean test: disjoint in time from every training window
    te_X, te_y, te_g, te_t, te_tx = [Xc[mc]], [np.zeros(mc.sum(), int)], [np.full(mc.sum(), 'clean')], [tc[mc]], [txc[mc]]
    te_cn0, te_pw = [aux['cleanStatic']['cn0'][mc]], [aux['cleanStatic']['pwr'][mc] - aux['cleanStatic']['pref']]
    for s in te_sc:
        Xs, ys, ts, txs, teq = parts[s]
        ms = (ys == 1) & ((teq >= T_SPLIT) if fold == 'time' else True)
        te_X.append(Xs[ms]); te_y.append(np.ones(ms.sum(), int)); te_g.append(np.full(ms.sum(), s))
        te_t.append(ts[ms]); te_tx.append(txs[ms])
        te_cn0.append(aux[s]['cn0'][ms]); te_pw.append(aux[s]['pwr'][ms] - aux[s]['pref'])
    Xte, yte, gte = np.concatenate(te_X), np.concatenate(te_y), np.concatenate(te_g)
    tte, txte = np.concatenate(te_t), np.concatenate(te_tx)
    cn0te, pwte = np.concatenate(te_cn0), np.concatenate(te_pw)
    print(f'  train {len(ytr)} (spoofed {int(ytr.sum())})  test {len(yte)} (spoofed {int(yte.sum())})')
    res = {'fold': fold, 'T_SPLIT': T_SPLIT, 'GUARD': GUARD, 'train_scenarios': tr_sc, 'test_scenarios': te_sc,
           'n_train': int(len(ytr)), 'n_train_spoofed': int(ytr.sum()),
           'n_test': int(len(yte)), 'n_test_spoofed': int(yte.sum())}
    scores = {'y': yte, 'group': gte, 't_end': tte, 'txid': txte}
    Ftr, Fte = sqm_features(Xtr), sqm_features(Xte)
    trc = ytr == 0
    for j, nm in enumerate(['B1 delta', 'B2 ratio', 'B3 asym', 'B4 rel. power']):
        ref = np.median(Ftr[trc, j])          # two-sided test around the clean training median
        s_tr, s_te = np.abs(Ftr[trc, j] - ref), np.abs(Fte[:, j] - ref)
        evaluate(nm, s_tr, s_te, yte, res, gte)
        scores[nm] = s_te; scores[nm + ' trainclean'] = s_tr
    # full timelines of every spoofing scenario (all windows, incl. pre-attack and excluded ones),
    # used only for detection-delay analysis of the held-out scenario (scripts/05_detection_delay.py)
    full = {}
    for s in SPOOF_SC:
        Xs, ys, ts, txs, teq = parts[s]
        full[f'{s}|y'], full[f'{s}|t_end'], full[f'{s}|txid'] = ys, ts, txs
        full[f'{s}|Fs'] = sqm_features(Xs)
    for j, nm in enumerate(['B1 delta', 'B2 ratio', 'B3 asym', 'B4 rel. power']):
        ref = np.median(Ftr[trc, j])
        for s in SPOOF_SC:
            full[f'{s}|{nm}'] = np.abs(full[f'{s}|Fs'][:, j] - ref)
    lr = logreg(Ftr, ytr)
    for s in SPOOF_SC:
        full[f'{s}|B5 logistic (SQM)'] = lr(full.pop(f'{s}|Fs'))
    evaluate('B5 logistic (SQM)', lr(Ftr[trc]), lr(Fte), yte, res, gte)
    scores['B5 logistic (SQM)'] = lr(Fte); scores['B5 logistic (SQM) trainclean'] = lr(Ftr[trc])
    # B6: C/N0 monitor, |C/N0 - per-channel median over training clean windows| (receiver C/N0, 5 Hz)
    cref = {int(tx): np.median(cn0tr[trc & (txtr == tx)]) for tx in np.unique(txtr[trc])}
    cdev = lambda c, tx: np.abs(c - np.array([cref.get(int(k), np.nan) for k in tx]))
    evaluate('B6 C/N0', cdev(cn0tr[trc], txtr[trc]), cdev(cn0te, txte), yte, res, gte)
    scores['B6 C/N0'], scores['B6 C/N0 trainclean'] = cdev(cn0te, txte), cdev(cn0tr[trc], txtr[trc])
    # B7: in-band power monitor (2 MHz), |power - start-up reference of the same file| [dB]
    evaluate('B7 in-band power', np.abs(pwtr[trc]), np.abs(pwte), yte, res, gte)
    scores['B7 in-band power'], scores['B7 in-band power trainclean'] = np.abs(pwte), np.abs(pwtr[trc])
    for s in SPOOF_SC:
        full[f'{s}|B6 C/N0'] = cdev(aux[s]['cn0'], parts[s][3])
        full[f'{s}|B7 in-band power'] = np.abs(aux[s]['pwr'] - aux[s]['pref'])
    mdir = tb.ROOT / 'models'
    mdir.mkdir(exist_ok=True)
    for seed in seeds:
        model = train_cnn(Xtr, ytr, seed=seed)
        nm = f'CNN FP32 seed{seed}'
        s_tr, s_te = score_cnn(model, Xtr[trc]), score_cnn(model, Xte)
        evaluate(nm, s_tr, s_te, yte, res, gte)
        scores[nm] = s_te; scores[nm + ' trainclean'] = s_tr
        for s in SPOOF_SC:
            full[f'{s}|{nm}'] = score_cnn(model, parts[s][0])
        torch.save(model.state_dict(), mdir / f'cnn_{fold}_seed{seed}.pt')
    sqm = ['B1 delta', 'B2 ratio', 'B3 asym', 'B4 rel. power']
    pd = ['B1 delta', 'B2 ratio', 'B3 asym', 'B7 in-band power']          # power + distortion
    fusions = [('F SQM min-p', sqm), ('F PD min-p', pd), ('F PD+C/N0 min-p', pd + ['B6 C/N0'])]
    fusions += [(f'F SQM+CNN min-p seed{k}', sqm + [f'CNN FP32 seed{k}']) for k in seeds]
    fusions += [(f'F all min-p seed{k}', sqm + ['B6 C/N0', 'B7 in-band power', f'CNN FP32 seed{k}']) for k in seeds]
    for nm, names in fusions:
        tr, te, fu = fuse(names, scores, full)
        evaluate(nm, tr, te, yte, res, gte)
        scores[nm], scores[nm + ' trainclean'] = te, tr
        for s in SPOOF_SC:
            full[f'{s}|{nm}'] = fu[s]
    (tb.ROOT / 'results' / f'04_eval_{fold}.json').write_text(json.dumps(res, indent=1))
    np.savez_compressed(tb.ROOT / 'results' / f'04_scores_{fold}.npz', **scores)
    np.savez_compressed(tb.ROOT / 'results' / f'04_full_{fold}.npz', **full)


if __name__ == '__main__':
    for fold in (sys.argv[1:] or ['time'] + SPOOF_SC):
        run_fold(fold)
