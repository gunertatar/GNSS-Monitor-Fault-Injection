"""DPU parameter-memory fault injection on the KV260: occupancy map, single-bit targets and outcome analysis.

The DPU returns one int8 output per window (logit = output * 2^-fix_point, fix_point -1); the decision
threshold for a false-positive rate of 1e-3 (1e-2) is taken from the fault-free DPU outputs of all clean
test windows of ds2 (dpu_full.bin): the smallest integer t with FPR(output > t) <= target.
Outcome of a fault on the evaluation subset (experiments/kv260_dpu/idx.bin, 4000 clean + 4000 attack):
  masked     every output equal to the fault-free output
  tolerable  some output differs, no decision at 1e-3 changes
  decision   a clean window rises above the threshold or a detected attack window falls below it
Fractions with Clopper-Pearson 95 % intervals.

usage:
  python 10b_dpu_fi_analysis.py occupancy   -> reads occ/outputs.bin, writes read_blocks.json, targets.txt
  python 10b_dpu_fi_analysis.py analyse     -> reads bits/outputs.bin, writes analysis.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
X = ROOT / 'experiments' / 'kv260_dpu'
import os
R = Path(os.environ.get('DPU_DATA', 'data/dpu'))   # windows, labels and compiled model of the DPU path
E, T, P, SEED, BLK = 0.01, 1.96, 0.5, 20261204, 64


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(k / n), float(lo), float(hi)]


def lines(p):
    return [l.split() for l in Path(p).read_text().split('\n') if l.strip() and not l.startswith('#')]


def thresholds():
    """As for the custom kernel: the threshold is set on the fault-free outputs of the training clean windows
    (dpu_train.bin, 53 598 windows); FPR and TPR are then read on the test windows (dpu_full.bin)."""
    y = np.fromfile(R / 'test_ds2_labels.bin', dtype=np.int8)
    full = np.fromfile(X / 'dpu_full.bin', dtype=np.int8).astype(int)
    tr = np.fromfile(X / 'dpu_train.bin', dtype=np.int8).astype(int)
    assert len(full) == len(y)
    out = {}
    for name, fpr in (('1e-3', 1e-3), ('1e-2', 1e-2)):
        t = next(t for t in range(-128, 128) if np.mean(tr > t) <= fpr)
        out[name] = dict(t=int(t), fpr_train=float(np.mean(tr > t)), fpr=float(np.mean(full[y == 0] > t)),
                         tpr=float(np.mean(full[y == 1] > t)))
    return out


def tensor_bytes():
    """byte offset -> (tensor, role) for the 12 constant tensors of the DPU subgraph (tensor_map.json: ddr_addr of each
    const-fix op inside REG_0, read from the xmodel on the board)."""
    m = json.loads((X / 'tensor_map.json').read_text())
    own = {}
    for t in m:
        for b in range(t['ddr_addr'], t['ddr_addr'] + t['bytes']):
            own[b] = t['name']
    return m, own


def occupancy():
    F = lines(X / 'occupancy_faults.txt')
    nw = len(np.fromfile(X / 'idx.bin', dtype=np.int32))
    O = np.fromfile(X / 'occ' / 'outputs.bin', dtype=np.int8).reshape(len(F), nw)
    ref = O[0]
    assert F[0] == ['none'] and F[-1] == ['none'] and np.array_equal(O[0], O[-1]), 'fault-free runs differ'
    read = sorted(int(f[1]) for f, o in zip(F, O) if f[0] == 'r' and not np.array_equal(o, ref))
    reg0 = np.fromfile(X / 'REG_0.bin', dtype=np.uint8)
    m, own = tensor_bytes()
    tblocks = sorted({b // BLK * BLK for b in own})
    nz_blocks = sorted({int(i) // BLK * BLK for i in np.nonzero(reg0)[0]})
    pop = [(b, bit) for b in sorted(own) for bit in range(8)]          # every bit of every parameter byte
    N = len(pop)
    n = math.ceil(N / (1 + E ** 2 * (N - 1) / (T ** 2 * P * (1 - P))))
    pick = np.sort(np.random.default_rng(SEED).choice(N, n, replace=False))
    order = np.random.default_rng(SEED + 1).permutation(n)              # run in random order
    (X / 'targets.txt').write_text('none\n' + ''.join(f'b {pop[pick[k]][0]} {pop[pick[k]][1]}\n' for k in order) + 'none\n')
    info = dict(reg0_bytes=int(len(reg0)), nonzero_bytes=int(np.count_nonzero(reg0)),
                nonzero_outside_tensors=int(sum(1 for i in np.nonzero(reg0)[0] if int(i) not in own)),
                tensor_bytes=len(own), tensors={t['name']: t['bytes'] for t in m}, block=BLK, blocks_total=len(F) - 2,
                blocks_read=len(read), blocks_with_tensor_bytes=len(tblocks), blocks_with_nonzero=len(nz_blocks),
                read_without_tensor_bytes=sorted(set(read) - set(tblocks)),
                tensor_blocks_not_read=sorted(set(tblocks) - set(read)),
                population_bits=N, n=n, e=E, t=T, p=P, seed=SEED, read_blocks=read)
    (X / 'read_blocks.json').write_text(json.dumps(info, indent=1))
    print({k: v for k, v in info.items() if k != 'read_blocks'})


def analyse():
    F = lines(X / 'targets.txt')
    idx = np.fromfile(X / 'idx.bin', dtype=np.int32)
    y = np.fromfile(R / 'test_ds2_labels.bin', dtype=np.int8)[idx]
    O = np.fromfile(X / 'bits' / 'outputs.bin', dtype=np.int8).reshape(len(F), len(idx)).astype(int)
    done = np.frombuffer((X / 'bits' / 'done.bin').read_bytes(), dtype=np.uint8).astype(bool)
    chk = np.fromfile(X / 'check' / 'outputs.bin', dtype=np.int8).reshape(3, len(idx)).astype(int)[0]
    assert F[0] == ['none'] and F[-1] == ['none'] and done[0] and np.array_equal(O[0], chk), 'fault-free run differs'
    if done[-1]:
        assert np.array_equal(O[0], O[-1]), 'fault-free runs differ'
    interim = not done.all()
    if interim:                                   # targets run in random order: the finished part is a random sample
        print(f'INTERIM: {int(done[1:-1].sum())} of {len(F) - 2} faults finished')
    F = [f for f, d in zip(F, done) if d]
    O = O[done]
    if not done[-1]:                              # keep the shape (none, faults..., none) used below
        F, O = F + [['none']], np.concatenate([O, O[:1]])
    ref = O[0]
    th = thresholds()
    t3, t2 = th['1e-3']['t'], th['1e-2']['t']
    rows, cls = [], {}
    for f, o in zip(F[1:-1], O[1:-1]):
        ch = int(np.sum(o != ref))
        r = dict(byte=int(f[1]), bit=int(f[2]), changed=ch)
        for name, t in (('1e3', t3), ('1e2', t2)):
            r['fa_' + name] = int(np.sum((o > t) & ~(ref > t) & (y == 0)))
            r['miss_' + name] = int(np.sum(~(o > t) & (ref > t) & (y == 1)))
        # the 8-bit DPU output makes the 1e-3 operating point unusable (TPR ~0), so the primary class is at 1e-2
        r['outcome_1e3'] = 'masked' if ch == 0 else ('decision' if r['fa_1e3'] or r['miss_1e3'] else 'tolerable')
        r['outcome'] = 'masked' if ch == 0 else ('decision' if r['fa_1e2'] or r['miss_1e2'] else 'tolerable')
        cls[r['outcome']] = cls.get(r['outcome'], 0) + 1
        rows.append(r)
    assert not any(o is None for o in rows)
    n = len(rows)
    info = json.loads((X / 'read_blocks.json').read_text())
    out = dict(injections=n, interim=bool(interim), population_bits=info['population_bits'], thresholds=th,
               fault_free={k: dict(fpr_subset=float(np.mean(ref[y == 0] > t)), tpr_subset=float(np.mean(ref[y == 1] > t)))
                           for k, t in (('1e-3', t3), ('1e-2', t2))},
               classes={k: dict(count=v, frac_ci=cp(v, n)) for k, v in sorted(cls.items())})
    for key in ('fa_1e3', 'miss_1e3', 'fa_1e2', 'miss_1e2'):
        c = sum(r[key] > 0 for r in rows)
        out[key] = dict(count=c, frac_ci=cp(c, n))
    _, own = tensor_bytes()
    for r in rows:
        r['tensor'] = own.get(r['byte'], 'none')
        r['kind'] = 'bias' if 'bias' in r['tensor'] else 'weight'
    out['by_bit'] = {k: {b: dict(n=sum(1 for r in rows if r['kind'] == k and r['bit'] == b),
                                 decision=cp(sum(r['outcome'] == 'decision' for r in rows if r['kind'] == k and r['bit'] == b),
                                             max(1, sum(1 for r in rows if r['kind'] == k and r['bit'] == b))))
                         for b in range(8)} for k in ('weight', 'bias')}
    out['by_tensor'] = {t: dict(n=sum(1 for r in rows if r['tensor'] == t),
                                classes={c: sum(1 for r in rows if r['tensor'] == t and r['outcome'] == c)
                                         for c in ('masked', 'tolerable', 'decision')})
                        for t in sorted({r['tensor'] for r in rows})}
    # severity, as for the configuration memory: >= 40 extra false alarms among 4000 clean windows (one point, ten
    # times the calibrated rate) and >= 400 lost attack windows (a tenth of the attack windows)
    out['severe_1e2'] = dict(fa_ge_40=sum(r['fa_1e2'] >= 40 for r in rows), fa_ge_400=sum(r['fa_1e2'] >= 400 for r in rows),
                             miss_ge_400=sum(r['miss_1e2'] >= 400 for r in rows))
    c3 = {}
    for r in rows:
        c3[r['outcome_1e3']] = c3.get(r['outcome_1e3'], 0) + 1
    out['classes_1e3'] = {k: dict(count=v, frac_ci=cp(v, n)) for k, v in sorted(c3.items())}
    out['primary_operating_point'] = '1e-2'
    out['changed_quartiles_decision'] = [int(np.percentile([r['changed'] for r in rows if r['outcome'] == 'decision'], q))
                                         for q in (0, 25, 50, 75, 100)] if cls.get('decision') else []
    out['decision_bits_estimate'] = [x * info['population_bits'] for x in cp(cls.get('decision', 0), n)]
    name = 'analysis_interim.json' if interim else 'analysis.json'
    (X / name).write_text(json.dumps(out, indent=1))
    if not interim:
        json.dump(rows, open(X / 'rows.json', 'w'))
    print(json.dumps({k: v for k, v in out.items() if k != 'by_bit'}, indent=1))


if __name__ == '__main__':
    dict(occupancy=occupancy, analyse=analyse)[sys.argv[1]]()
