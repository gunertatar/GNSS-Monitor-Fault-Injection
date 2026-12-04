"""Board validation of the parameter-memory fault model on the PYNQ-Z1.

prepare: draws a stratified sample of single-bit parameter faults for one model, writes one faulty
         parameter image per fault (the image the kernel copies into its on-chip parameter arrays, so the
         fault is present in on-chip storage for the whole stream), a board job file, and the host
         prediction of the fault-free logits.
predict: host prediction of every logit of the chosen streams for every fault, computed with a full
         recompute of the hardware model of 01_param_fault_campaign.py (independent of the campaign's
         incremental update).
         Strata: every (tensor, bit position); weights 2 faults per stratum, biases 1, shifts all 36.
compare: reads the board logits, checks them against the host predictions bit for bit, and classifies
         each fault on the test split at the fault-free thresholds (as in the campaign).
usage: python 03_board_param_faults.py prepare|compare [fold seed]
       python 03_board_param_faults.py predict fold seed worker n_workers
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
camp = importlib.util.spec_from_file_location('camp', HERE / '01_param_fault_campaign.py')
C = importlib.util.module_from_spec(camp)
camp.loader.exec_module(C)

EXP = HERE.parent / 'experiments' / 'pynqz1_hls'
VEC = EXP / 'vectors'
ORDER = ['w0', 'b0', 'w1', 'b1', 'w2', 'b2', 'w3h', 'w3r', 'b3', 'w4', 'b4']
SHIFTS = ['sh0', 'sh1', 'sh2', 'al_h', 'al_r', 'sh3']
BOARD_DIR = '/root/fi'


def offsets(p):
    off, o = {}, 0
    for n in ORDER:
        off[n] = o
        o += int(np.asarray(p[n]).size)
    for n in SHIFTS:
        off[n] = o
        o += 1
    assert o == 10231
    return off


def sample(p, rng):
    faults = []
    for n in ORDER:
        arr = np.asarray(p[n])
        width = 8 if n.startswith('w') else 32
        per = 2 if width == 8 else 1
        for b in range(width):
            for flat in rng.choice(arr.size, per, replace=False):
                faults.append((n, tuple(int(i) for i in np.unravel_index(int(flat), arr.shape)), b, width))
    for n in SHIFTS:
        faults += [(n, (), b, 6) for b in range(6)]
    return faults


def main():
    mode = sys.argv[1]
    fold, seed = (sys.argv[2], int(sys.argv[3])) if len(sys.argv) > 3 else ('ds2', 0)
    model = f'w8a16ptq_{fold}_seed{seed}'
    scen = ['cleanStatic', fold]
    out = EXP / 'param_faults' / model
    pz = np.load(C.GNSS / 'models' / f'{model}.npz')
    p = {k: (pz[k] if pz[k].ndim else int(pz[k])) for k in pz.files}
    hw = C.HW(p)
    blob0 = np.fromfile(VEC / 'params' / f'{model}.bin', dtype=np.int32)
    off = offsets(hw.p)
    widx = {sc: np.load(VEC / 'streams' / f'{sc}_widx.npy') for sc in scen}
    if mode == 'prepare':
        (out / 'params').mkdir(parents=True, exist_ok=True)
        (out / 'host').mkdir(parents=True, exist_ok=True)
        faults = sample(hw.p, np.random.default_rng(20261124))
        X = {sc: C.split_x(np.load(C.GNSS / 'results' / f'06_int_features_{sc}.npz')['Xq']) for sc in scen}
        jobs, rows = [], []
        for sc in scen:   # fault-free control, also checks the hardware model against the golden logits
            L = hw.forward_all(*X[sc])['logit'][widx[sc]].astype(np.int32)
            g = np.fromfile(VEC / 'expected' / f'{model}_{sc}.bin', dtype=np.int32)
            assert np.array_equal(L, g), f'hardware model != golden on {sc}'
            L.tofile(out / 'host' / f'f0000_{sc}.bin')
        blob0.tofile(out / 'params' / 'f0000.bin')
        for sc in scen:
            jobs.append(f'f0000_{sc} {BOARD_DIR}/pf/params/f0000.bin {BOARD_DIR}/vec/streams/{sc}.bin')
        for k, (n, ix, b, width) in enumerate(faults, start=1):
            old = int(hw.p[n][ix]) if ix != () else int(hw.p[n])
            new = C.flip(old, b, width, signed=width != 6)
            pf = dict(hw.p)
            if ix == ():
                pf[n] = new
                w = off[n]
            else:
                arr = hw.p[n].copy(); arr[ix] = new; pf[n] = arr
                w = off[n] + int(np.ravel_multi_index(ix, arr.shape))
            blob = blob0.copy()
            assert blob[w] == old
            blob[w] = new
            name = f'f{k:04d}'
            blob.tofile(out / 'params' / f'{name}.bin')
            for sc in scen:
                jobs.append(f'{name}_{sc} {BOARD_DIR}/pf/params/{name}.bin {BOARD_DIR}/vec/streams/{sc}.bin')
            rows.append(dict(id=name, param=n, index=list(ix), bit=b, width=width, old=old, new=new, word=w))
        for sc in scen:   # fault-free control again at the end of the board run
            jobs.append(f'f9999_{sc} {BOARD_DIR}/pf/params/f0000.bin {BOARD_DIR}/vec/streams/{sc}.bin')
        (out / 'jobs.txt').write_text('\n'.join(jobs) + '\n')
        (out / 'faults.json').write_text(json.dumps(rows, indent=0))
        print(f'{len(rows)} faults, {len(jobs)} board jobs -> {out}')
    elif mode == 'predict':      # host predictions, worker w of nw (run several in parallel)
        w_i, nw = int(sys.argv[4]), int(sys.argv[5])
        rows = json.loads((out / 'faults.json').read_text())
        X = {sc: C.split_x(np.load(C.GNSS / 'results' / f'06_int_features_{sc}.npz')['Xq']) for sc in scen}
        for r in rows[w_i::nw]:
            pf = dict(hw.p)
            if r['index']:
                arr = hw.p[r['param']].copy(); arr[tuple(r['index'])] = r['new']; pf[r['param']] = arr
            else:
                pf[r['param']] = r['new']
            for sc in scen:
                f = out / 'host' / f"{r['id']}_{sc}.bin"
                if not f.exists():
                    C.HW(pf).forward_all(*X[sc])['logit'][widx[sc]].astype(np.int32).tofile(f)
            print(r['id'], flush=True)
    else:
        rows = json.loads((out / 'faults.json').read_text())
        meta = json.loads((C.OUT_ROOT / model / 'meta.json').read_text())
        thr = {float(k): v for k, v in meta['thresholds'].items()}
        # test split in emission order: clean windows of cleanStatic with t_eq >= T_SPLIT, attack windows of the fold
        parts = {sc: C.te.load(sc) for sc in scen}
        sel = {'cleanStatic': parts['cleanStatic'][4][widx['cleanStatic']] >= C.te.T_SPLIT,
               fold: parts[fold][1][widx[fold]] == 1}
        log = {l.split()[0]: l.split()[1:] for l in (out / 'board' / 'runs.log').read_text().split('\n') if l.strip()}

        def load(kind, name, sc):
            return np.fromfile(out / kind / f'{name}_{sc}.bin', dtype=np.int32)

        L0 = {sc: load('host', 'f0000', sc) for sc in scen}
        res, n_mis_faults, n_mis_logits = [], 0, 0
        for r in [dict(id='f0000'), dict(id='f9999')] + rows:
            name = r['id']
            hname = 'f0000' if name == 'f9999' else name
            st = [log.get(f'{name}_{sc}', ['missing'])[0] for sc in scen]
            mis = 0
            for sc in scen:
                bl, hl = load('board', name, sc), load('host', hname, sc)
                mis += max(len(bl), len(hl)) if len(bl) != len(hl) else int(np.sum(bl != hl))
            n_mis_faults += mis > 0
            n_mis_logits += mis
            cls = {}
            for f, t in thr.items():
                cl_up = int(np.sum((load('board', name, 'cleanStatic') > t) & ~(L0['cleanStatic'] > t) & sel['cleanStatic']))
                at_dn = int(np.sum(~(load('board', name, fold) > t) & (L0[fold] > t) & sel[fold]))
                cls[f'{f:g}'] = dict(false_alarm_windows=cl_up, missed_windows=at_dn)
            changed = sum(int(np.sum(load('board', name, sc) != L0[sc])) for sc in scen)
            res.append(dict(r, status=st, mismatches=mis, changed_logits=changed, decisions=cls))
        summ = dict(model=model, faults=len(rows), board_jobs=len(log), faults_with_mismatch=n_mis_faults,
                    mismatching_logits=n_mis_logits, logits_per_fault=int(sum(len(L0[sc]) for sc in scen)),
                    timeouts=sum(1 for v in log.values() if v[0] != 'ok'))
        (out / 'compare.json').write_text(json.dumps(dict(summary=summ, faults=res), indent=0))
        print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
