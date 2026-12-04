"""Cost of the low-cost protections of the custom kernel on the PYNQ-Z1 (runs on the board, overlay gnss.bit).

  crc     : CRC-32 (zlib) of the 10 231-word parameter image in DDR, as the processor would check it
            before a call (median of 2000 repetitions)
  reload  : parameter reload into the on-chip arrays on every call (load_params = 1) against loading once,
            for chunks of 1, 10, 60 and 600 records: device time per call (start -> done) and the
            end-to-end time per record of a full stream
  range   : output range check on the processor (two comparisons per logit) for 600 logits
All times from time.perf_counter on the ARM core. Output: one JSON line.
usage: python3 pynq_protect.py <params.bin> <stream.bin>
"""
import json
import sys
import time
import zlib

import numpy as np
from pynq import Overlay, allocate

REC = 84
par = np.fromfile(sys.argv[1], dtype=np.int32)
st = np.memmap(sys.argv[2], dtype=np.int32, mode='r').reshape(-1, REC)
ol = Overlay('gnss.bit')
ip = ol.gnss_monitor_0
OFF = {}
for line in open('regmap.txt'):
    p = line.split()
    OFF[p[1].replace('XGNSS_MONITOR_CONTROL_ADDR_', '').replace('_DATA', '').lower()] = int(p[2], 16)
b_rec = allocate(shape=(600 * REC,), dtype=np.int32)
b_par = allocate(shape=(len(par),), dtype=np.int32)
b_out = allocate(shape=(600,), dtype=np.int32)
b_par[:] = par
b_par.flush()
for name, buf in (('rec', b_rec), ('params', b_par), ('logits', b_out)):
    ip.write(OFF[name], (getattr(buf, 'device_address', None) or buf.physical_address) & 0xFFFFFFFF)
    ip.write(OFF[name] + 4, 0)
res = {}

t = []
ref = zlib.crc32(np.asarray(b_par).tobytes())
for _ in range(2000):
    a = time.perf_counter()
    c = zlib.crc32(np.asarray(b_par).tobytes())
    t.append(time.perf_counter() - a)
    assert c == ref
res['crc_us_median'] = float(np.median(t) * 1e6)
res['crc_us_p99'] = float(np.percentile(t, 99) * 1e6)


def call(blk, load, rst):
    n = len(blk)
    b_rec[:n * REC] = blk.ravel()
    b_rec.flush()
    ip.write(OFF['n_acc'], n)
    ip.write(OFF['load_params'], load)
    ip.write(OFF['reset_state'], rst)
    a = time.perf_counter()
    ip.write(0x00, 1)
    while (ip.read(0x00) & 0x2) == 0:
        pass
    return time.perf_counter() - a


N = 60000
for chunk in (1, 10, 60, 600):
    for load in (0, 1):
        dev = []
        a = time.perf_counter()
        for s in range(0, N, chunk):
            blk = np.array(st[s:s + chunk])
            dev.append(call(blk, 1 if (s == 0 or load) else 0, 1 if s == 0 else 0))
        wall = time.perf_counter() - a
        res[f'chunk{chunk}_load{load}_dev_us_per_call'] = float(np.median(dev) * 1e6)
        res[f'chunk{chunk}_load{load}_wall_us_per_record'] = float(wall / N * 1e6)
lg = np.random.default_rng(0).integers(-10 ** 6, 10 ** 6, 600)
t = []
for _ in range(2000):
    a = time.perf_counter()
    bad = bool(np.any((lg < -420996) | (lg > 3900553)))
    t.append(time.perf_counter() - a)
res['range_us_median_600'] = float(np.median(t) * 1e6)
print(json.dumps(res), flush=True)
