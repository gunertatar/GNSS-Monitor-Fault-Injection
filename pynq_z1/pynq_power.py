"""Power phases of the PYNQ-Z1 for an inline USB power meter (runs on the board, overlay gnss.bit).

Each call runs one phase for <seconds> and prints start/stop time and the work done, so the meter
reading of that interval can be matched to it.
  idle    : overlay loaded, kernel idle, processor idle (sleep)
  spin    : processor busy-polls a register of the idle kernel (the driver's wait loop, no kernel work)
  run     : clean recording streamed through the kernel, 600 records per call, parameters loaded once
  reload  : as run, parameters loaded into the on-chip arrays on every call
  crc     : as reload, plus a CRC-32 of the parameter image before every call
usage: python3 pynq_power.py <params.bin> <stream.bin> <phase> <seconds>
"""
import json
import sys
import time
import zlib

import numpy as np
from pynq import Overlay, allocate

REC = 84
CH = 600
par = np.fromfile(sys.argv[1], dtype=np.int32)
st = np.memmap(sys.argv[2], dtype=np.int32, mode='r').reshape(-1, REC)
phase, dur = sys.argv[3], float(sys.argv[4])
ol = Overlay('gnss.bit')
ip = ol.gnss_monitor_0
OFF = {}
for line in open('regmap.txt'):
    p = line.split()
    OFF[p[1].replace('XGNSS_MONITOR_CONTROL_ADDR_', '').replace('_DATA', '').lower()] = int(p[2], 16)
b_rec = allocate(shape=(CH * REC,), dtype=np.int32)
b_par = allocate(shape=(len(par),), dtype=np.int32)
b_out = allocate(shape=(CH,), dtype=np.int32)
b_par[:] = par
b_par.flush()
for name, buf in (('rec', b_rec), ('params', b_par), ('logits', b_out)):
    ip.write(OFF[name], (getattr(buf, 'device_address', None) or buf.physical_address) & 0xFFFFFFFF)
    ip.write(OFF[name] + 4, 0)
ref = zlib.crc32(np.asarray(b_par).tobytes())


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


t0 = time.time()
print(json.dumps({'phase': phase, 'start': time.strftime('%H:%M:%S')}), flush=True)
calls = recs = 0
s = 0
while time.time() - t0 < dur:
    if phase == 'idle':
        time.sleep(0.5)
        continue
    if phase == 'spin':
        for _ in range(1000):
            ip.read(0x00)
        continue
    if s + CH > len(st):
        s = 0
    if phase == 'crc':
        assert zlib.crc32(np.asarray(b_par).tobytes()) == ref
    call(np.array(st[s:s + CH]), 1 if (calls == 0 or phase in ('reload', 'crc')) else 0, 1 if s == 0 else 0)
    s += CH
    calls += 1
    recs += CH
el = time.time() - t0
print(json.dumps({'phase': phase, 'stop': time.strftime('%H:%M:%S'), 'seconds': round(el, 1), 'calls': calls,
                  'records_per_s': round(recs / el, 1)}), flush=True)
