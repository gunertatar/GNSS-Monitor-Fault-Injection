"""Selective-duplication kernel (v6dmr) on the PYNQ-Z1 (runs on the board, overlay gnss_dmr.bit).

  check : the four complete streams with one network, 600 records per call; every logit is compared with the
          golden logit and the error count register n_err is read after every call (must stay 0)
  power : one phase of continuous streaming of the clean recording for <seconds>, as in pynq_power.py
          (run / reload / crc), for the inline USB power meter
usage: python3 pynq_dmr.py check <params.bin> <streams_dir> <expected_dir> <model>
       python3 pynq_dmr.py power <params.bin> <stream.bin> <phase> <seconds>
"""
import json
import sys
import time
import zlib

import numpy as np
from pynq import Overlay, allocate

REC = 84
CH = 600
ol = Overlay('gnss_dmr.bit')
ip = ol.gnss_monitor_0
OFF = {}
for line in open('regmap_dmr.txt'):
    p = line.split()
    OFF[p[1].replace('XGNSS_MONITOR_CONTROL_ADDR_', '').replace('_DATA', '').lower()] = int(p[2], 16)
par = np.fromfile(sys.argv[2], dtype=np.int32)
b_rec = allocate(shape=(CH * REC,), dtype=np.int32)
b_par = allocate(shape=(len(par),), dtype=np.int32)
b_out = allocate(shape=(CH,), dtype=np.int32)
b_par[:] = par
b_par.flush()
for name, buf in (('rec', b_rec), ('params', b_par), ('logits', b_out)):
    ip.write(OFF[name], (getattr(buf, 'device_address', None) or buf.physical_address) & 0xFFFFFFFF)
    ip.write(OFF[name] + 4, 0)


def call(blk, load, rst):
    n = len(blk)
    b_rec[:n * REC] = blk.ravel()
    b_rec.flush()
    ip.write(OFF['n_acc'], n)
    ip.write(OFF['load_params'], load)
    ip.write(OFF['reset_state'], rst)
    ip.write(0x00, 1)
    while (ip.read(0x00) & 0x2) == 0:
        pass
    return ip.read(OFF['n_err'])


if sys.argv[1] == 'check':
    sdir, edir, model = sys.argv[3], sys.argv[4], sys.argv[5]
    res = {}
    for sc in ('cleanStatic', 'ds2', 'ds3', 'ds7'):
        st = np.fromfile(f'{sdir}/{sc}.bin', dtype=np.int32).reshape(-1, REC)
        ex = np.fromfile(f'{edir}/{model}_{sc}.bin', dtype=np.int32)
        out, errs, t0 = [], 0, time.time()
        for s in range(0, len(st), CH):
            blk = np.array(st[s:s + CH])
            ne = int(((blk[:, 0] >> 8) & 1).sum())
            errs += call(blk, 1 if s == 0 else 0, 1 if s == 0 else 0)
            b_out.invalidate()
            out.append(np.array(b_out[:ne]))
        out = np.concatenate(out)
        res[sc] = dict(records=len(st), logits=int(len(out)), expected=int(len(ex)),
                       mismatches=int(np.sum(out != ex)) if len(out) == len(ex) else -1, n_err=int(errs),
                       seconds=round(time.time() - t0, 1))
        print(json.dumps({sc: res[sc]}), flush=True)
    print(json.dumps(res), flush=True)
else:
    st = np.memmap(sys.argv[3], dtype=np.int32, mode='r').reshape(-1, REC)
    phase, dur = sys.argv[4], float(sys.argv[5])
    ref = zlib.crc32(np.asarray(b_par).tobytes())
    t0 = time.time()
    print(json.dumps({'phase': phase, 'start': time.strftime('%H:%M:%S')}), flush=True)
    calls = recs = errs = s = 0
    while time.time() - t0 < dur:
        if s + CH > len(st):
            s = 0
        if phase == 'crc':
            assert zlib.crc32(np.asarray(b_par).tobytes()) == ref
        errs += call(np.array(st[s:s + CH]), 1 if (calls == 0 or phase in ('reload', 'crc')) else 0, 1 if s == 0 else 0)
        s += CH
        calls += 1
        recs += CH
    el = time.time() - t0
    print(json.dumps({'phase': phase, 'stop': time.strftime('%H:%M:%S'), 'seconds': round(el, 1), 'calls': calls,
                      'records_per_s': round(recs / el, 1), 'n_err': errs}), flush=True)
