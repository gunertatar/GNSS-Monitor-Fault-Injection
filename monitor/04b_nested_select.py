"""Day 2: CNN design choices selected by NESTED leave-one-scenario-out validation.

The outer test scenario is never touched. For outer fold o (held-out scenario o), the outer training
set is {cleanStatic, the two other spoofing scenarios} with GPS-aligned time < 225 s. Inside it:
  inner fold i (i = each of the two training spoofing scenarios):
    inner train : cleanStatic aligned t < 175 s  +  the other training scenario (t < 225 s, as outer)
    inner val   : clean  = cleanStatic 180 <= t < 225 s   (inside the outer training period)
                  spoof  = all spoofed windows of scenario i
The configuration with the best mean inner score (AUC + TPR at val-FPR 1e-2, averaged over both inner
folds) is selected per outer fold and then retrained on the full outer training set by
scripts/04_train_eval.py-style evaluation (results/04c_*). Configurations are listed in CONFIGS; they
were fixed before this script was run (PROVENANCE.md).
Output: results/04b_nested_select.json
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
spec = importlib.util.spec_from_file_location('te', HERE / '04_train_eval.py')
te = importlib.util.module_from_spec(spec)
spec.loader.exec_module(te)
tb = te.tb
from common_eval import roc_auc, threshold_at_fpr, rates

# name: (width, dropout, epochs, mirror augmentation, use relative power)
CONFIGS = {
    'base':         dict(width=16, dropout=0.0, epochs=12, mirror=False, relp=True),
    'mirror':       dict(width=16, dropout=0.0, epochs=12, mirror=True,  relp=True),
    'dropout':      dict(width=16, dropout=0.3, epochs=12, mirror=False, relp=True),
    'mirror+drop':  dict(width=16, dropout=0.3, epochs=12, mirror=True,  relp=True),
    'wide32':       dict(width=32, dropout=0.0, epochs=12, mirror=False, relp=True),
    'long24':       dict(width=16, dropout=0.0, epochs=24, mirror=False, relp=True),
    'no-relp':      dict(width=16, dropout=0.0, epochs=12, mirror=False, relp=False),
    'mirror-norelp': dict(width=16, dropout=0.0, epochs=12, mirror=True, relp=False),
}


class CNNv(nn.Module):
    """Same topology as te.CNN with configurable width, dropout and optional relative-power input."""

    def __init__(self, w=10, n_taps=41, width=16, dropout=0.0, relp=True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2 * w, width, 5, padding=2), nn.ReLU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.ReLU(),
        )
        self.relp = relp
        n_in = width * 11 + (w if relp else 0)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_in, 32), nn.ReLU(), nn.Linear(32, 1))
        self.w, self.n_taps = w, n_taps

    def forward(self, x):
        b = x.shape[0]
        iq = x[:, :, :2 * self.n_taps].reshape(b, 2 * self.w, self.n_taps)
        h = self.conv(iq).reshape(b, -1)
        if self.relp:
            h = torch.cat([h, x[:, :, -1]], 1)
        return self.fc(h).squeeze(1)


def mirror_taps(xb):
    """Early/late mirror: reverse the tap axis of I and Q (prompt stays at the centre)."""
    n = (xb.shape[2] - 1) // 2
    out = xb.clone()
    out[:, :, :n] = xb[:, :, :n].flip(2)
    out[:, :, n:2 * n] = xb[:, :, n:2 * n].flip(2)
    return out


def train(Xtr, ytr, cfg, seed=0, device='cuda'):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CNNv(width=cfg['width'], dropout=cfg['dropout'], relp=cfg['relp']).to(device)
    pos = float((ytr == 1).mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6), device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    n = len(yt)
    for ep in range(cfg['epochs']):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 1024):
            idx = perm[i:i + 1024]
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            if cfg['mirror']:
                flip = torch.rand(len(idx), device=device) < 0.5
                xb = torch.where(flip[:, None, None], mirror_taps(xb), xb)
            loss = lossf(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model


def main():
    parts = {sc: te.load(sc) for sc in ['cleanStatic'] + te.SPOOF_SC}
    Xc, yc, tc, _, teqc = parts['cleanStatic']
    out = {'configs': CONFIGS, 'outer': {}}
    for outer in te.SPOOF_SC:
        train_sc = [s for s in te.SPOOF_SC if s != outer]
        out['outer'][outer] = {}
        for name, cfg in CONFIGS.items():
            scores = []
            for inner in train_sc:
                other = [s for s in train_sc if s != inner][0]
                mtr_c = teqc < 175.0
                Xs, ys, ts, _, teq = parts[other]
                mtr_s = te.train_mask(other, ys, teq)
                Xtr = np.concatenate([Xc[mtr_c], Xs[mtr_s]])
                ytr = np.concatenate([np.zeros(mtr_c.sum(), int), ys[mtr_s]])
                mv_c = (teqc >= 180.0) & (teqc < 225.0)
                Xi, yi = parts[inner][0], parts[inner][1]
                Xv = np.concatenate([Xc[mv_c], Xi[yi == 1]])
                yv = np.concatenate([np.zeros(mv_c.sum(), int), np.ones((yi == 1).sum(), int)])
                model = train(Xtr, ytr, cfg)
                s_tr = te.score_cnn(model, Xtr[ytr == 0])
                s_v = te.score_cnn(model, Xv)
                thr = threshold_at_fpr(s_tr, 1e-2)
                tpr, fpr = rates(s_v, yv, thr)
                auc = roc_auc(s_v, yv)
                scores.append(dict(inner=inner, auc=auc, tpr_1e2=tpr, val_fpr=fpr))
                print(f'outer {outer} cfg {name:13s} inner {inner}: AUC {auc:.4f} TPR@1e-2 {tpr:.4f} (val FPR {fpr:.4f})', flush=True)
            crit = float(np.mean([s['auc'] + s['tpr_1e2'] for s in scores]))
            out['outer'][outer][name] = dict(inner=scores, criterion=crit)
        best = max(out['outer'][outer], key=lambda k: out['outer'][outer][k]['criterion'])
        out['outer'][outer]['selected'] = best
        print(f'== outer {outer}: selected {best}', flush=True)
        (tb.ROOT / 'results' / '04b_nested_select.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
