"""Short record streams for the configuration-memory campaign on the PYNQ-Z1.

A full evaluation stream takes about 11 s on the board, too long for thousands of injections. The CRAM
campaign therefore runs two contiguous slices per injection:
  clean  : N records of cleanStatic starting just after the clean test boundary (t_eq >= T_SPLIT + 1 s)
  attack : N records of the held-out scenario starting where its attack windows begin
Every emitted logit of a slice gets a label (0 clean test window, 1 attack window, -1 other) from the
dataset files. The reference for each slice is the fault-free board run of the same slice. Windows that
would need records from before the slice start are not emitted (their emit flag is cleared), because the
ring buffers would still hold records of the previous run.
writes experiments/pynqz1_sem/vectors/{clean,attack}.bin, {clean,attack}_label.npy, slices.json
usage: python 05_cram_vectors.py [fold] [n_records]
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
VEC = HERE.parent / 'experiments' / 'pynqz1_hls' / 'vectors'
OUT = HERE.parent / 'experiments' / 'pynqz1_sem' / 'vectors'


def main():
    fold = sys.argv[1] if len(sys.argv) > 1 else 'ds2'
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, sc in (('clean', 'cleanStatic'), ('attack', fold)):
        R = np.fromfile(VEC / 'streams' / f'{sc}.bin', dtype=np.int32).reshape(-1, 84)
        widx = np.load(VEC / 'streams' / f'{sc}_widx.npy')
        _, y, _, _, t_eq = C.te.load(sc)
        emit = ((R[:, 0] >> 8) & 1).astype(bool)
        rec_of_emit = np.nonzero(emit)[0]                    # record index of every emitted logit
        if name == 'clean':
            k0 = int(np.argmax(t_eq[widx] >= C.te.T_SPLIT + 1.0))
        else:
            k0 = int(np.argmax(y[widx] == 1))
        a = int(rec_of_emit[k0])
        S = R[a:a + N].copy()
        e0 = int(emit[:a].sum())
        ne = int(emit[a:a + N].sum())
        w = widx[e0:e0 + ne]
        # a window whose ten records are not all inside the slice would read records of the previous run
        # from the ring buffer; its emit flag is cleared so that every slice logit depends on the slice only
        ch = S[:, 0] & 0xFF
        ordinal = np.zeros(len(S), np.int64)
        for c in np.unique(ch):
            m = ch == c
            ordinal[m] = np.arange(m.sum())
        e_in = ((S[:, 0] >> 8) & 1).astype(bool)
        keep = ordinal[e_in] >= 9
        S[e_in & (ordinal < 9), 0] &= 0xFF
        w = w[keep]
        ne = int(len(w))
        if name == 'clean':
            lab = np.where(t_eq[w] >= C.te.T_SPLIT, 0, -1)
        else:
            lab = np.where(y[w] == 1, 1, -1)
        S.tofile(OUT / f'{name}.bin')
        np.save(OUT / f'{name}_label.npy', lab.astype(np.int8))
        info[name] = dict(scenario=sc, first_record=a, records=int(len(S)), logits=ne,
                          labelled=int((lab >= 0).sum()), t_eq_first=float(t_eq[w[0]]), t_eq_last=float(t_eq[w[-1]]))
        print(name, info[name], flush=True)
    (OUT / 'slices.json').write_text(json.dumps(dict(fold=fold, **info), indent=1))


if __name__ == '__main__':
    main()
