"""Board power on the KV260 from the on-board INA260 (hwmon power1_input, microwatts), sampled every 0.1 s.

modes (run on the board):
  idle  <seconds>                 nothing started by this script
  hls   <seconds>                 the gnss_monitor kernel of the gnss_semu overlay runs the clean and attack
                                  slices back to back for the whole interval (kv_cram.run_slice)
  cmd   <seconds> <command ...>   any command (e.g. the DPU runner) started at t=0 and stopped at the end
Writes one line per sample "t_s power_W" to stdout-named file <mode>_<tag>.txt and prints mean, std, n,
and for 'hls' the number of windows processed (decisions per second).
usage: python3 kv_power.py <mode> <seconds> <tag> [command ...]
"""
import glob
import os
import subprocess
import sys
import threading
import time

mode, secs, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
hw = next(d for d in glob.glob('/sys/class/hwmon/hwmon*') if open(d + '/name').read().strip().startswith('ina260'))
PW = hw + '/power1_input'
samples, stop = [], threading.Event()


def sampler():
    t0 = time.time()
    while not stop.is_set():
        samples.append((time.time() - t0, int(open(PW).read()) / 1e6))
        time.sleep(0.1)


th = threading.Thread(target=sampler, daemon=True)
extra = {}
if mode == 'idle':
    th.start(); time.sleep(secs)
elif mode == 'hls':
    sys.argv = ['kv_cram', 'targets.txt', '/tmp/pw', '0', '0']
    import kv_cram as k
    k.kernel_setup()
    th.start()
    t0, nwin = time.time(), 0
    while time.time() - t0 < secs:
        for n in ('clean', 'attack'):
            r = k.run_slice(n)
            assert r is not None, 'kernel did not answer'
            nwin += len(r)
    extra = dict(windows=nwin, seconds=time.time() - t0, windows_per_s=nwin / (time.time() - t0))
elif mode == 'cmd':
    p = subprocess.Popen(sys.argv[4:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    th.start(); time.sleep(secs)
    p.terminate()
    try:
        extra = dict(cmd_output=p.communicate(timeout=10)[0].decode(errors='replace')[-400:])
    except Exception:
        p.kill()
stop.set(); th.join()
w = [s[1] for s in samples if s[0] > 2.0]          # skip the first 2 s
m = sum(w) / len(w)
sd = (sum((x - m) ** 2 for x in w) / (len(w) - 1)) ** 0.5
with open(f'power_{mode}_{tag}.txt', 'w') as f:
    f.writelines(f'{t:.2f} {p:.4f}\n' for t, p in samples)
print(dict(mode=mode, tag=tag, mean_W=round(m, 4), std_W=round(sd, 4), n=len(w), **extra))
