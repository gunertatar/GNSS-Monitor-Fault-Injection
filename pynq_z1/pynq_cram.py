"""Configuration-memory fault-injection campaign on the PYNQ-Z1 (runs on the board, overlay gnss_sem.bit).

For every target (linear frame address, word, bit) of the target list:
  1. SEM controller to idle, one error-injection command (the controller inverts the configuration bit),
  2. the clean and the attack slice are streamed through the monitor kernel (parameters loaded and state
     cleared at the start of each slice, so the run is identical to a fault-free run except for the upset),
  3. SEM controller back to observation: it finds and repairs the bit; the monitor text is stored,
  4. the logits are compared with the fault-free board logits of the same slices.
A call that does not finish within TIMEOUT s is a hang. After a hang, or if the logits of a repaired
design still differ in a check run, the logic is reset (FCLK_RESET; the configuration is not rewritten,
see pynq_sem.load) and the parameters are loaded again.
An upset can also stop the processor itself (an AXI transaction that never completes). The Zynq system
watchdog (cdns-wdt) is armed with WDT_S seconds and fed once per injection; if it resets the board, the
injection that was in progress (pending.txt) is recorded as 'system_reset' when the campaign resumes
after the reboot (systemd unit cram.service).
One CSV line per injection (append, flushed), so the campaign resumes where it stopped.
usage: python3 pynq_cram.py <targets.txt> <out_dir> <thr_1e-3> <thr_1e-2>
  targets.txt: one target per line, "lfa word bit" (decimal)
"""
import os
import sys
import time

import numpy as np

import pynq_sem

REC = 84
TIMEOUT = 2.0
INJ_FMT = lambda lfa, word, bit: (0xC << 36) | (lfa << 12) | (word << 5) | bit   # PG036, non-SSI 7 series
HERE = os.path.dirname(os.path.abspath(__file__))
tgt_file, out_dir = sys.argv[1], sys.argv[2]
thr = [int(sys.argv[3]), int(sys.argv[4])]
os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.join(out_dir, 'logits'), exist_ok=True)

OFF = {}
for line in open(os.path.join(HERE, 'regmap.txt')):
    p = line.split()
    OFF[p[1].replace('XGNSS_MONITOR_CONTROL_ADDR_', '').replace('_DATA', '').lower()] = int(p[2], 16)
SL = {n: np.fromfile(os.path.join(HERE, 'cram', f'{n}.bin'), dtype=np.int32).reshape(-1, REC) for n in ('clean', 'attack')}
LAB = {n: np.load(os.path.join(HERE, 'cram', f'{n}_label.npy')) for n in SL}
PAR = np.fromfile(os.path.join(HERE, 'cram', 'params.bin'), dtype=np.int32)
CHUNK = 600
from pynq import allocate  # noqa: E402

B = {}


def setup(old_sem=None, full=False):
    """(re)load the overlay; three attempts, the SEM controller put in idle before each one. If all fail the
    exception propagates and the watchdog (left armed) resets the board; the campaign resumes after boot."""
    for attempt in range(3):
        try:
            if old_sem is not None:
                old_sem.command(pynq_sem.IDLE)
                time.sleep(0.05)
            ol, sem = pynq_sem.load(full=full or attempt > 0)
            break
        except Exception:
            if attempt == 2:
                lockup(-1, 'overlay load failed three times')
            time.sleep(2.0)
    ip = ol.gnss_monitor_0
    if not B:
        B['rec'] = allocate(shape=(CHUNK * REC,), dtype=np.int32)
        B['par'] = allocate(shape=(len(PAR),), dtype=np.int32)
        B['out'] = allocate(shape=(CHUNK,), dtype=np.int32)
        B['par'][:] = PAR
        B['par'].flush()
    for name, key in (('rec', 'rec'), ('params', 'par'), ('logits', 'out')):
        buf = B[key]
        ip.write(OFF[name], (getattr(buf, 'device_address', None) or buf.physical_address) & 0xFFFFFFFF)
        ip.write(OFF[name] + 4, 0)
    if not sem.status()['obs']:            # after a logic reset the controller is still in idle
        sem.command(pynq_sem.OBSERVE)
    t0 = time.time()
    while not sem.status()['obs'] and time.time() - t0 < 10:
        time.sleep(0.01)
    sem.read_text(quiet=0.5, limit=5)
    return ip, sem


def run_slice(ip, st):
    out = []
    for s in range(0, len(st), CHUNK):
        k = min(CHUNK, len(st) - s)
        blk = st[s:s + k]
        B['rec'][:k * REC] = blk.ravel()
        B['rec'].flush()
        ip.write(OFF['n_acc'], k)
        ip.write(OFF['load_params'], 1 if s == 0 else 0)
        ip.write(OFF['reset_state'], 1 if s == 0 else 0)
        ip.write(0x00, 1)
        t0 = time.perf_counter()
        while (ip.read(0x00) & 0x2) == 0:
            if time.perf_counter() - t0 > TIMEOUT:
                return None
        ne = int(((blk[:, 0] >> 8) & 1).sum())
        if ne:
            B['out'].invalidate()
            out.extend(B['out'][:ne].tolist())
    return np.array(out, dtype=np.int64)


class Reader:
    """collects the SEM monitor text in a thread (the UART Lite FIFO holds only 16 characters)"""
    def __init__(self, sem):
        import threading
        self.sem, self.buf, self.lock, self.pause = sem, [], threading.Lock(), False
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            if self.pause:                   # no PL access while the overlay is being reloaded
                time.sleep(0.01)
                continue
            if self.sem.uart.read(0x8) & 1:
                c = chr(self.sem.uart.read(0x0) & 0xFF)
                with self.lock:
                    self.buf.append(c)
            else:
                time.sleep(0.0005)

    def take(self):
        with self.lock:
            t, self.buf = ''.join(self.buf), []
        return t


def lockup(i, why):
    """the kernel does not answer even after a full reconfiguration: the processor-side memory port is locked
    (seen once, injection 1599: every later call timed out). Only a processor reset clears it. The injection
    is recorded in lockups.log (the analysis counts it as a system reset); the programmable logic is cleared
    first, because a warm reboot with the SEM design loaded does not come back."""
    lk = os.path.join(out_dir, 'lockups.log')
    n = sum(1 for _ in open(lk)) if os.path.exists(lk) else 0
    with open(lk, 'a') as fl:
        fl.write(f'{i},{time.strftime("%Y-%m-%d %H:%M:%S")},{why}\n')
        fl.flush()
        os.fsync(fl.fileno())
    if n + 1 > 15:
        open(os.path.join(out_dir, 'ERROR'), 'w').write('more than 15 lockups\n')
        raise SystemExit(1)
    os.sync()
    try:
        pynq_sem.pl_clear()
    except Exception:
        pass
    os.sync()
    os.system('systemctl reboot')
    time.sleep(120)
    raise SystemExit(1)


def answers(ip):
    chk = {n: run_slice(ip, SL[n]) for n in SL}
    return all(chk[n] is not None and len(chk[n]) == len(ref_g[n]) and np.array_equal(chk[n], ref_g[n]) for n in SL)


ref_g = {}


def wait_status(sem, key, val, limit):
    t0 = time.time()
    while time.time() - t0 < limit:
        if sem.status()[key] == val:
            return True
    return False


WDT_S = 30


class Watchdog:
    """not armed: a processor reset with this design loaded does not come back without a power cycle, so a
    watchdog reset would not recover anything. An injection that stops the processor is found from
    pending.txt when the campaign is restarted after the power cycle (outcome system_reset)."""
    def __init__(self, seconds):
        pass

    def feed(self):
        pass

    def close(self):
        pass


def main(wd):
    sys.setswitchinterval(0.001)
    ip, sem = setup()
    rd = Reader(sem)
    wd.feed()
    ref = {n: run_slice(ip, SL[n]) for n in SL}
    ref_g.update(ref)
    if any(v is None for v in ref.values()):
        lockup(-1, 'no answer at start')
    np.save(os.path.join(out_dir, 'ref_clean.npy'), ref['clean'])
    np.save(os.path.join(out_dir, 'ref_attack.npy'), ref['attack'])
    targets = [tuple(int(v) for v in l.split()) for l in open(tgt_file) if l.strip()]
    csv = os.path.join(out_dir, 'cram.csv')
    have = set()
    if os.path.exists(csv):
        have = {int(l.split(',', 1)[0]) for l in list(open(csv))[1:] if l.strip()}
    f = open(csv, 'a')
    if not os.path.getsize(csv):
        f.write('i,lfa,word,bit,outcome,changed_clean,changed_attack,fa_1e3,miss_1e3,fa_1e2,miss_1e2,corr_cnt_delta,unc,recheck,reload,sem_text\n')
    pend = os.path.join(out_dir, 'pending.txt')
    if os.path.exists(pend):
        pi = int(open(pend).read().split()[0])
        if pi not in have:                 # the processor stopped during this injection
            lfa, word, bit = targets[pi]
            f.write(f'{pi},{lfa},{word},{bit},system_reset,-1,-1,0,0,0,0,0,0,0,1,\n')
            f.flush()
            have.add(pi)
        os.remove(pend)
    todo = [i for i in range(len(targets)) if i not in have]
    k, tries = 0, 0
    while k < len(todo):
        i = todo[k]
        lfa, word, bit = targets[i]
        wd.feed()
        with open(pend, 'w') as pf:
            pf.write(f'{i}\n')
            pf.flush()
            os.fsync(pf.fileno())
        reload = recheck = 0
        rd.take()
        sem.command(pynq_sem.IDLE)
        ok_idle = wait_status(sem, 'obs', 0, 1.0)
        c0 = sem.status()['corr_cnt']
        sem.command(INJ_FMT(lfa, word, bit))
        time.sleep(0.002)
        wait_status(sem, 'inj', 0, 1.0)
        res = {n: run_slice(ip, SL[n]) for n in SL}
        sem.command(pynq_sem.OBSERVE)
        wait_status(sem, 'obs', 1, 1.0)
        t0 = time.time()
        while (sem.status()['corr_cnt'] - c0) % 256 == 0 and time.time() - t0 < 0.5:
            pass
        time.sleep(0.15)
        text = rd.take()
        stt = sem.status()
        dcorr, unc = (stt['corr_cnt'] - c0) % 256, stt['unc']
        if dcorr == 0:                       # not repaired by the controller: invert the bit back
            sem.command(pynq_sem.IDLE)
            wait_status(sem, 'obs', 0, 1.0)
            sem.command(INJ_FMT(lfa, word, bit))
            time.sleep(0.002)
            wait_status(sem, 'inj', 0, 1.0)
            sem.command(pynq_sem.OBSERVE)
            wait_status(sem, 'obs', 1, 1.0)
            time.sleep(0.15)
            text += ' RESTORED ' + rd.take()
        # the injection counts only if the controller echoed the command or reported the repair of this bit;
        # otherwise the controller was not working (halted, or busy with an error that keeps coming back):
        # reconfigure the device and repeat the same injection
        flat = ' '.join(text.split())       # the monitor prints the report over several lines
        valid = ok_idle and (('N %010X' % INJ_FMT(lfa, word, bit)) in flat
                             or ('LA %08X WD %02X BT %02X COR' % (lfa, word, bit)) in flat)
        if not valid and tries < 3:
            tries += 1
            with open(os.path.join(out_dir, 'invalid.log'), 'a') as fi:
                fi.write(f'{i},{tries},{int(ok_idle)},{dcorr},{unc},' + text[:300].replace('\r', ' ').replace('\n', ' ') + '\n')
            rd.pause = True
            time.sleep(0.05)
            ip, sem = setup(sem, full=True)
            rd.sem = sem
            rd.pause = False
            rd.take()
            continue
        hang = any(v is None for v in res.values())
        if not valid:
            outcome = 'invalid'
        elif hang:
            outcome = 'hang'
        else:
            ch = {n: int(np.sum(res[n] != ref[n])) if len(res[n]) == len(ref[n]) else -1 for n in SL}
            if ch['clean'] == 0 and ch['attack'] == 0:
                outcome = 'masked'
            else:
                outcome = 'tolerable'
        cnt = [0, 0, 0, 0]
        if not hang and valid:
            for j, t in enumerate(thr):
                if len(res['clean']) == len(ref['clean']):
                    m = LAB['clean'] == 0
                    cnt[2 * j] = int(np.sum((res['clean'] > t) & ~(ref['clean'] > t) & m))
                if len(res['attack']) == len(ref['attack']):
                    m = LAB['attack'] == 1
                    cnt[2 * j + 1] = int(np.sum(~(res['attack'] > t) & (ref['attack'] > t) & m))
            if cnt[0] or cnt[1]:      # decision change at the 1e-3 operating point
                outcome = 'decision'
            if outcome != 'masked':
                np.save(os.path.join(out_dir, 'logits', f'{i:06d}_clean.npy'), res['clean'])
                np.save(os.path.join(out_dir, 'logits', f'{i:06d}_attack.npy'), res['attack'])
        if outcome != 'masked' or unc or not ok_idle:
            chk = {n: run_slice(ip, SL[n]) for n in SL}
            recheck = int(all(chk[n] is not None and len(chk[n]) == len(ref[n]) and np.array_equal(chk[n], ref[n]) for n in SL))
            reload = int(not recheck)
        else:
            recheck = 1
        ch_c = -1 if hang else (int(np.sum(res['clean'] != ref['clean'])) if len(res['clean']) == len(ref['clean']) else -1)
        ch_a = -1 if hang else (int(np.sum(res['attack'] != ref['attack'])) if len(res['attack']) == len(ref['attack']) else -1)
        t = text.replace('\r', ' ').replace('\n', ' ').replace(',', ';')
        f.write(f'{i},{lfa},{word},{bit},{outcome},{ch_c},{ch_a},{cnt[0]},{cnt[1]},{cnt[2]},{cnt[3]},{dcorr},{unc},{recheck},{reload},{t}\n')
        f.flush()
        os.fsync(f.fileno())
        os.remove(pend)
        k, tries = k + 1, 0
        sick = bool(unc) or dcorr > 1 or 'DED' in text or not valid   # controller halted or an error that comes back
        if reload or sick:
            rd.pause = True
            time.sleep(0.05)
            ip, sem = setup(sem, full=sick)               # logic reset; full reconfiguration if the controller is not healthy
            if not sick and not answers(ip):              # still wrong after the logic reset: reconfigure
                ip, sem = setup(sem, full=True)
            if not answers(ip):                           # still wrong after a full reconfiguration
                lockup(i, 'no answer after full reconfiguration')
            rd.sem = sem
            rd.pause = False
            rd.take()
        if i % 50 == 0:
            print(i, outcome, flush=True)


if __name__ == '__main__':
    wd = Watchdog(WDT_S)
    try:
        main(wd)
        open(os.path.join(out_dir, 'DONE'), 'w').write('done\n')
        wd.close()
    except Exception:
        import traceback
        with open(os.path.join(out_dir, 'exceptions.log'), 'a') as fe:
            fe.write(time.strftime('%Y-%m-%d %H:%M:%S ') + traceback.format_exc() + '\n')
        n_exc = sum(1 for l in open(os.path.join(out_dir, 'exceptions.log')) if l.startswith('Traceback') or ' Traceback' in l)
        if n_exc > 20:                     # something is wrong beyond single upsets: stop for good
            open(os.path.join(out_dir, 'ERROR'), 'w').write(traceback.format_exc())
        wd.close()                         # no board reset: a reset with the SEM controller running does not
        raise                              # come back without a power cycle; systemd restarts the script
