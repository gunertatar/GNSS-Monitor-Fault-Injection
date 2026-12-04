"""Fault-free baseline of the custom HLS kernel on the PYNQ-Z1.

jobs   : writes the board job file (every model x every scenario stream, whole streams).
score  : compares every board logit with the golden logits, then computes the operating point from the
         board logits alone: thresholds on the training clean windows (FPR 1e-3 and 1e-2), FPR on the
         clean test windows and TPR on the attack windows of the held-out scenario (split of 04_train_eval.py,
         as in 01_param_fault_campaign.py).
usage: python 04_board_baseline.py jobs|score
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('camp', HERE / '01_param_fault_campaign.py')
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
from common_eval import threshold_at_fpr  # noqa: E402

EXP = HERE.parent / 'experiments' / 'pynqz1_hls'
VEC = EXP / 'vectors'
OUT = EXP / 'baseline'
SCEN = ['cleanStatic', 'ds2', 'ds3', 'ds7']
MODELS = [f'w8a16ptq_{f}_seed{s}' for f in ('ds2', 'ds3', 'ds7') for s in (0, 1, 2)]
BOARD_DIR = '/root/fi'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'jobs':
        jobs = [f'{m}_{sc} {BOARD_DIR}/vec/params/{m}.bin {BOARD_DIR}/vec/streams/{sc}.bin' for sc in SCEN for m in MODELS]
        (OUT / 'jobs.txt').write_text('\n'.join(jobs) + '\n')
        print(len(jobs), 'jobs')
        return
    parts = {sc: C.te.load(sc) for sc in SCEN}
    widx = {sc: np.load(VEC / 'streams' / f'{sc}_widx.npy') for sc in SCEN}
    log = {l.split()[0]: l.split()[1:] for l in (OUT / 'board' / 'runs.log').read_text().split('\n') if l.strip()}
    res = {}
    for m in MODELS:
        fold = m.split('_')[1]
        L, mism, n = {}, 0, 0
        for sc in SCEN:
            b = np.fromfile(OUT / 'board' / f'{m}_{sc}.bin', dtype=np.int32)
            g = np.fromfile(VEC / 'expected' / f'{m}_{sc}.bin', dtype=np.int32)
            assert log[f'{m}_{sc}'][0] == 'ok' and len(b) == len(g), (m, sc)
            mism += int(np.sum(b != g)); n += len(g)
            full = np.empty(len(g), np.int64)
            full[widx[sc]] = b                        # back to the window order of the dataset files
            L[sc] = full
        tr_sc = ['cleanStatic'] + [s for s in C.te.SPOOF_SC if s != fold]
        trc = np.concatenate([L[s][C.te.train_mask(s, parts[s][1], parts[s][4]) & (parts[s][1] == 0)] for s in tr_sc])
        cl = L['cleanStatic'][parts['cleanStatic'][4] >= C.te.T_SPLIT]
        at = L[fold][parts[fold][1] == 1]
        r = dict(logits=n, mismatches=mism, n_train_clean=len(trc), n_clean_test=len(cl), n_attack_test=len(at))
        for f in (1e-3, 1e-2):
            t = threshold_at_fpr(trc.astype(np.float64), f)
            r[f'{f:g}'] = dict(threshold=float(t), fpr=float(np.mean(cl > t)), tpr=float(np.mean(at > t)))
        res[m] = r
        print(m, json.dumps(r), flush=True)
    tot = dict(models=len(res), logits=sum(r['logits'] for r in res.values()),
               mismatches=sum(r['mismatches'] for r in res.values()))
    for f in ('0.001', '0.01'):
        for k in ('fpr', 'tpr'):
            v = np.array([r[f][k] for r in res.values()])
            tot[f'{k}@{f}_mean'] = float(v.mean()); tot[f'{k}@{f}_min'] = float(v.min()); tot[f'{k}@{f}_max'] = float(v.max())
    (OUT / 'baseline.json').write_text(json.dumps(dict(summary=tot, models=res), indent=1))
    print(json.dumps(tot, indent=1))


if __name__ == '__main__':
    main()
