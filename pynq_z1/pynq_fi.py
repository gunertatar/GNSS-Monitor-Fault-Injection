"""PYNQ-Z1 runner for the fault-injection study (runs on the board, PYNQ 3.0).

Loads the overlay once and runs a list of jobs. Each job streams one record file through the kernel with
one parameter image and stores every logit the kernel emits, in emission order, as int32. The comparison
with the host predictions is done on the host; the board only produces data.

job file: one job per line,  <out_name> <params.bin> <stream.bin>
  the whole stream is run; the parameters are loaded and the ring buffers cleared on the first call.
output: <out_dir>/<out_name>.bin, and one status line per job in <out_dir>/runs.log:
  <out_name> ok|timeout <records> <logits> <seconds>
A call that does not raise ap_done within TIMEOUT seconds is reported as a time-out (detected failure)
and the job is stopped; the overlay is then reloaded before the next job.
usage: python3 pynq_fi.py <job_file> <out_dir> [chunk]
"""
import os
import sys
import time

import numpy as np
from pynq import Overlay, allocate

REC = 84
TIMEOUT = 2.0                       # s per call; a fault-free call of 600 records takes about 12 ms
job_file, out_dir = sys.argv[1], sys.argv[2]
chunk = int(sys.argv[3]) if len(sys.argv) > 3 else 600
os.makedirs(out_dir, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))

OFF = {}
for line in open(os.path.join(HERE, 'regmap.txt')):
    parts = line.split()
    OFF[parts[1].replace('XGNSS_MONITOR_CONTROL_ADDR_', '').replace('_DATA', '').lower()] = int(parts[2], 16)

state = {}


def load_overlay():
    if os.environ.get('FI_SEM_DIR'):          # same kernel inside the SEM design: no PCAP reconfiguration
        sys.path.insert(0, os.environ['FI_SEM_DIR'])
        import pynq_sem
        ol, _ = pynq_sem.load()
    else:
        ol = Overlay(os.path.join(HERE, 'gnss.bit'))
    ip = ol.gnss_monitor_0
    if 'b_rec' not in state:
        state['b_rec'] = allocate(shape=(chunk * REC,), dtype=np.int32)
        state['b_par'] = allocate(shape=(10231,), dtype=np.int32)
        state['b_out'] = allocate(shape=(chunk,), dtype=np.int32)
    for name, buf in (('rec', state['b_rec']), ('params', state['b_par']), ('logits', state['b_out'])):
        addr = getattr(buf, 'device_address', None) or buf.physical_address
        ip.write(OFF[name], addr & 0xFFFFFFFF)
        ip.write(OFF[name] + 4, 0)
    state['ip'] = ip


def run_job(params_path, stream_path):
    ip, b_rec, b_par, b_out = state['ip'], state['b_rec'], state['b_par'], state['b_out']
    par = np.fromfile(params_path, dtype=np.int32)
    assert len(par) == len(b_par), params_path
    b_par[:] = par
    b_par.flush()
    st = np.memmap(stream_path, dtype=np.int32, mode='r').reshape(-1, REC)
    start, end = 0, len(st)
    out = []
    for s in range(start, end, chunk):
        k = min(chunk, end - s)
        blk = np.array(st[s:s + k])
        b_rec[:k * REC] = blk.ravel()
        b_rec.flush()
        ip.write(OFF['n_acc'], k)
        ip.write(OFF['load_params'], 1 if s == start else 0)
        ip.write(OFF['reset_state'], 1 if s == start else 0)
        ip.write(0x00, 1)
        t0 = time.perf_counter()
        while (ip.read(0x00) & 0x2) == 0:
            if time.perf_counter() - t0 > TIMEOUT:
                return 'timeout', end - start, np.array(out, dtype=np.int32)
        ne = int(((blk[:, 0] >> 8) & 1).sum())
        if ne:
            b_out.invalidate()
            out.extend(b_out[:ne].tolist())
    return 'ok', end - start, np.array(out, dtype=np.int32)


def main():
    load_overlay()
    log = open(os.path.join(out_dir, 'runs.log'), 'a')
    for line in open(job_file):
        f = line.split()
        if not f or f[0].startswith('#'):
            continue
        name, pp, sp = f[0], f[1], f[2]
        a = time.perf_counter()
        status, nrec, logits = run_job(pp, sp)
        dt = time.perf_counter() - a
        logits.tofile(os.path.join(out_dir, f'{name}.bin'))
        msg = f'{name} {status} {nrec} {len(logits)} {dt:.3f}'
        print(msg, flush=True)
        log.write(msg + '\n')
        log.flush()
        if status != 'ok':
            load_overlay()


if __name__ == '__main__':
    main()
