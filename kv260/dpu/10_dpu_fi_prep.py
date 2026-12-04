"""Inputs for the DPU parameter-memory campaign on the KV260 (scripts/dpu_fi.cpp).

1. Evaluation subset: 4000 clean and 4000 attack windows drawn at random (seed 20261203) from the ds2 test
   windows (labels: 0 clean, 1 attack), written as int32 indices; the same windows for every fault.
2. Occupancy map of the parameter block REG_0 (53 248 bytes): one fault per 64-byte block that inverts the
   whole block. A block whose inversion leaves every output unchanged is not read by the DPU for this model.
3. Single-bit targets are drawn later from the bytes of the blocks that are read (see 10b).
writes experiments/kv260_dpu/{idx.bin, occupancy_faults.txt, prep.json}
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import os
R = Path(os.environ.get('DPU_DATA', 'data/dpu'))   # windows, labels and compiled model of the DPU path
OUT = ROOT / 'experiments' / 'kv260_dpu'
SEED, NC, NA, BLK, REG0 = 20261203, 4000, 4000, 64, 53248

y = np.fromfile(R / 'test_ds2_labels.bin', dtype=np.int8)
rng = np.random.default_rng(SEED)
ic = np.sort(rng.choice(np.nonzero(y == 0)[0], NC, replace=False))
ia = np.sort(rng.choice(np.nonzero(y == 1)[0], NA, replace=False))
idx = np.concatenate([ic, ia]).astype(np.int32)
OUT.mkdir(parents=True, exist_ok=True)
idx.tofile(OUT / 'idx.bin')
lines = ['none'] + [f'r {s} {BLK}' for s in range(0, REG0, BLK)] + ['none']
(OUT / 'occupancy_faults.txt').write_text('\n'.join(lines) + '\n')
json.dump(dict(seed=SEED, n_clean=NC, n_attack=NA, test_windows=len(y), block=BLK, reg0=REG0,
               n_occupancy_faults=len(lines)), open(OUT / 'prep.json', 'w'), indent=1)
print(len(idx), len(lines))
