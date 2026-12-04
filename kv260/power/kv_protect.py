"""Processor-side protection cost on the KV260 (one ARM Cortex-A53 core, time.perf_counter), as on the PYNQ-Z1:
  CRC-32 of the parameter image of the custom kernel (cram/params.bin, 10 231 int32 words = 40 924 bytes) and of the
  DPU parameter block (REG_0.bin, 53 248 bytes), and the output range check of 600 logits.
Every measurement is repeated 2000 times after 200 warm-up calls; the median and the 99th percentile are printed.
usage: python3 kv_protect.py <params.bin> <REG_0.bin>
"""
import json
import sys
import time
import zlib

import numpy as np

par = open(sys.argv[1], 'rb').read()
reg = open(sys.argv[2], 'rb').read()
logits = np.random.default_rng(1).integers(-60000, 3500000, 600).astype(np.int64)
lo, hi = -420996.1, 3900553.1                     # bounds of the range check (training logits, widened by a tenth)


def bench(f, reps=2000, warm=200):
    for _ in range(warm):
        f()
    t = np.empty(reps)
    for k in range(reps):
        a = time.perf_counter()
        f()
        t[k] = time.perf_counter() - a
    return dict(median_us=round(float(np.median(t)) * 1e6, 2), p99_us=round(float(np.percentile(t, 99)) * 1e6, 2))


out = dict(crc_kernel_params=dict(bytes=len(par), **bench(lambda: zlib.crc32(par))),
           crc_dpu_params=dict(bytes=len(reg), **bench(lambda: zlib.crc32(reg))),
           range_check_600=bench(lambda: bool(np.any((logits < lo) | (logits > hi)))))
print(json.dumps(out))
