"""Summary of the exhaustive parameter-memory campaign (01_param_fault_campaign.py) for one network.

Per fault the campaign stores: n_changed (test logits that differ), and at each operating point
cl_up (clean test windows newly above the threshold = false alarms), cl_down, at_down (attack windows
newly below = missed detections), at_up.
Classes at an operating point: masked (n_changed = 0), tolerable (changed, no window crosses the
threshold in either direction), false alarm (cl_up > 0), missed detection (at_down > 0); a fault can be
both. 'decision' = any window crosses the threshold in either direction.
Breakdown by layer, parameter type and bit position; for the decision-changing faults the false-positive
rate and true-positive rate the faulty monitor actually produces.
usage: python 08_param_summary.py <fold> <seed>
writes experiments/host_param/<model>/summary_full.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'experiments' / 'host_param'
LAYER = {'w0': 'conv1', 'b0': 'conv1', 'sh0': 'conv1', 'w1': 'conv2', 'b1': 'conv2', 'sh1': 'conv2',
         'w2': 'conv3', 'b2': 'conv3', 'sh2': 'conv3', 'w3h': 'fc1', 'w3r': 'fc1', 'b3': 'fc1', 'al_h': 'fc1',
         'al_r': 'fc1', 'sh3': 'fc1', 'w4': 'fc2', 'b4': 'fc2'}
KIND = lambda n: 'weight' if n.startswith('w') else ('bias' if n.startswith('b') else 'shift')
COLS = ['n_changed', 'cl_up_1e3', 'cl_down_1e3', 'at_down_1e3', 'at_up_1e3', 'cl_up_1e2', 'cl_down_1e2', 'at_down_1e2', 'at_up_1e2']


def classes(R, op):
    o = 1 if op == '1e3' else 5
    ch = R[:, 0] > 0
    fa = R[:, o] > 0
    ms = R[:, o + 2] > 0
    dec = R[:, o:o + 4].sum(1) > 0
    return dict(n=int(len(R)), masked=int((~ch).sum()), tolerable=int((ch & ~dec).sum()),
                false_alarm=int(fa.sum()), missed=int(ms.sum()), decision=int(dec.sum()),
                both=int((fa & ms).sum()))


def main():
    fold, seed = sys.argv[1], int(sys.argv[2])
    d = ROOT / (f'w8a16ptq_{fold}_seed{seed}' + (sys.argv[3] if len(sys.argv) > 3 else ''))
    meta = json.loads((d / 'meta.json').read_text())
    rows = []
    for f in sorted(d.glob('faults_*.npy')):
        A = np.load(f, allow_pickle=True)
        for r in A:
            name = f.stem[len('faults_'):]
            rows.append((name, int(r[1]), np.array(r[4:], dtype=np.int64)))
    names = np.array([r[0] for r in rows])
    bits = np.array([r[1] for r in rows])
    R = np.stack([r[2] for r in rows])
    out = dict(model=meta['model'], faults=int(len(R)), n_clean=meta['n_clean'], n_attack=meta['n_attack'],
               fault_free=meta['fault_free'])
    for op in ('1e3', '1e2'):
        res = {'all': classes(R, op)}
        for key, lab in (('by_layer', np.array([LAYER[n] for n in names])), ('by_kind', np.array([KIND(n) for n in names])),
                         ('by_tensor', names)):
            res[key] = {k: classes(R[lab == k], op) for k in sorted(set(lab))}
        res['by_kind_bit'] = {}
        for kd in ('weight', 'bias', 'shift'):
            m = np.array([KIND(n) == kd for n in names])
            res['by_kind_bit'][kd] = {int(b): classes(R[m & (bits == b)], op) for b in sorted(set(bits[m]))}
        o = 1 if op == '1e3' else 5
        f0 = meta['fault_free']['0.001' if op == '1e3' else '0.01']
        dec = R[:, o:o + 4].sum(1) > 0
        fpr = f0['fpr'] + (R[dec, o] - R[dec, o + 1]) / meta['n_clean']
        tpr = f0['tpr'] + (R[dec, o + 3] - R[dec, o + 2]) / meta['n_attack']
        q = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
        res['decision_faults_fpr_quantiles'] = dict(zip(map(str, q), map(float, np.quantile(fpr, q)))) if dec.any() else {}
        res['decision_faults_tpr_quantiles'] = dict(zip(map(str, q), map(float, np.quantile(tpr, q)))) if dec.any() else {}
        res['decision_faults_fpr_ge_1e2'] = int((fpr >= 1e-2).sum())
        res['decision_faults_tpr_drop_ge_10pt'] = int((tpr <= f0['tpr'] - 0.10).sum())
        out[op] = res
    (d / 'summary_full.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('model', 'faults')}), json.dumps(out['1e3']['all']), json.dumps(out['1e3']['by_layer']))


if __name__ == '__main__':
    main()
