"""Configuration-memory fault-injection campaign on the KV260 (runs on the board; overlay gnss_semu, SEM
UltraScale+ controller). Same procedure and outcome classes as pynq_cram.py on the PYNQ-Z1.

For every target (linear frame address, word, bit) of the target list:
  1. SEM controller to idle (monitor command I), one error-injection command through the command port
     (44-bit code, PG187: 1100 0000 0000 ss LFA[17:0] word[6:0] bit[4:0]),
  2. the clean and the attack slice are streamed through the monitor kernel (parameters loaded and state
     cleared at the start of each slice),
  3. SEM controller back to observation (monitor command O): it finds and repairs the bit; the text is kept,
  4. the logits are compared with the fault-free board logits of the same slices.
An injection counts only if the controller echoed the command (N C00...) or reported the repair of this bit
(LA, COR, WD, BT). A kernel call that does not finish within TIMEOUT s is a hang.

Recovery needs a new PL configuration, and on the MPSoC the configuration port has to be handed back to the
ICAP over JTAG after every PL load (csu pcap_ctrl is secure-only). The board therefore cannot recover by
itself: whenever the design must be reloaded the script writes reload.txt and exits with code 3; the PC-side
guard (experiments/kv260_sem/kv_guard.sh) reloads the overlay, gives the ICAP to the controller and starts the
script again, which resumes from the CSV. If the processor stops, the guard resets the board over JTAG and
the injection in pending.txt is recorded as system_reset.

usage: python3 kv_cram.py <targets.txt> <out_dir> <thr_1e-3> <thr_1e-2> [--baseline]
"""
import mmap
import os
import struct
import sys
import threading
import time

import numpy as np

import semu

REC, CHUNK, TIMEOUT = 84, 600, 2.0
GNT, REQ = 1 << 13, 1 << 12
HERE = os.path.dirname(os.path.abspath(__file__))
OFF = dict(rec=0x10, params=0x1C, logits=0x28, n_acc=0x34, load_params=0x3C, reset_state=0x44)


def inj_code(lfa, word, bit):
    return (0xC << 40) | (lfa << 12) | (word << 5) | bit


# ---------------------------------------------------------------- kernel and buffers
def dma_buffer(size=1 << 20):
    """physically contiguous buffer for the kernel's AXI masters, without a kernel module: allocated from the
    CMA dma-heap (it stays ours while the fd is open), physical address from /proc/self/pagemap, accessed
    through an uncached /dev/mem mapping (the HP0 port is not cache-coherent)."""
    import fcntl
    hfd = os.open('/dev/dma_heap/reserved', os.O_RDWR)
    req = bytearray(struct.pack('<QIIQ', size, 0, os.O_RDWR | os.O_CLOEXEC, 0))
    fcntl.ioctl(hfd, 0xC0184800, req)                      # DMA_HEAP_IOCTL_ALLOC
    bfd = struct.unpack_from('<QIIQ', req)[1]
    cm = mmap.mmap(bfd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    pm = os.open('/proc/self/pagemap', os.O_RDONLY)
    import ctypes
    cref = ctypes.c_char.from_buffer(cm)                  # pins the mapping; only used for its address
    addr = ctypes.addressof(cref)
    pfns = []
    for k in range(0, size, 4096):
        _ = cm[k]                                          # read only: fault the page in, no dirty lines
        os.lseek(pm, (addr + k) // 4096 * 8, 0)
        e = struct.unpack('<Q', os.read(pm, 8))[0]
        assert e >> 63, 'page not present'
        pfns.append(e & ((1 << 55) - 1))
    assert all(pfns[j] == pfns[0] + j for j in range(len(pfns))), 'not contiguous'
    phys = pfns[0] * 4096
    keep.extend([hfd, bfd, cm, pm, cref])
    # the heap zeroes the pages through the cached kernel mapping: those dirty lines would later be written
    # back over data the kernel or the PL put in DRAM. Evict the 1 MB L2 (and L1) by streaming 64 MB.
    ev = np.ones(64 << 20, dtype=np.uint8)
    _ = int(ev[::64].sum())
    del ev
    mfd = os.open('/dev/mem', os.O_RDWR | os.O_SYNC)
    return phys, mmap.mmap(mfd, size, offset=phys)


keep = []
PHYS, BUF = dma_buffer()
O_REC, O_PAR, O_OUT = 0, 256 << 10, 320 << 10
_fd = os.open('/dev/mem', os.O_RDWR | os.O_SYNC)
K = mmap.mmap(_fd, 0x10000, offset=0xA0000000)


def kr(o): return struct.unpack_from('<I', K, o)[0]
def kw(o, v): struct.pack_into('<I', K, o, v)


SL = {n: np.fromfile(os.path.join(HERE, 'cram', f'{n}.bin'), dtype=np.int32).reshape(-1, REC) for n in ('clean', 'attack')}
LAB = {n: np.load(os.path.join(HERE, 'cram', f'{n}_label.npy')) for n in SL}
PAR = np.fromfile(os.path.join(HERE, 'cram', 'params.bin'), dtype=np.int32)
NE = {n: [int(((SL[n][s:s + CHUNK, 0] >> 8) & 1).sum()) for s in range(0, len(SL[n]), CHUNK)] for n in SL}


def kernel_setup():
    BUF[O_PAR:O_PAR + PAR.nbytes] = PAR.tobytes()
    for name, off in (('rec', O_REC), ('params', O_PAR), ('logits', O_OUT)):
        kw(OFF[name], (PHYS + off) & 0xFFFFFFFF)
        kw(OFF[name] + 4, (PHYS + off) >> 32)


def run_slice(name):
    st, out = SL[name], []
    for j, s in enumerate(range(0, len(st), CHUNK)):
        blk = st[s:s + CHUNK]
        k = len(blk)
        BUF[O_REC:O_REC + blk.nbytes] = blk.tobytes()
        kw(OFF['n_acc'], k)
        kw(OFF['load_params'], 1 if s == 0 else 0)
        kw(OFF['reset_state'], 1 if s == 0 else 0)
        kw(0x00, 1)
        t0 = time.perf_counter()
        while (kr(0x00) & 0x2) == 0:                    # ap_done
            if time.perf_counter() - t0 > TIMEOUT:
                return None
        kw(0x00, 0x10)                                  # ap_continue: the Vitis kernel uses ap_ctrl_chain
        ne = NE[name][j]
        if ne:
            out.extend(np.frombuffer(BUF[O_OUT:O_OUT + 4 * ne], dtype=np.int32).tolist())
    return np.array(out, dtype=np.int64)


# ---------------------------------------------------------------- SEM controller
def st():
    v = semu.status()
    return dict(hb=v & 1, init=(v >> 1) & 1, obs=(v >> 2) & 1, corr=(v >> 3) & 1, cls=(v >> 4) & 1,
                inj=(v >> 5) & 1, ess=(v >> 6) & 1, unc=(v >> 7) & 1, corr_cnt=(v >> 16) & 0xFF, busy=(v >> 24) & 1)


def strobe(code):
    hi = (code >> 32) & 0xFFF
    semu.W(semu.G, 0, code & 0xFFFFFFFF); semu.R(semu.G, 0)
    semu.W(semu.G, 8, GNT | hi); semu.R(semu.G, 8)
    time.sleep(0.0005)
    semu.W(semu.G, 8, GNT | hi | REQ); semu.R(semu.G, 8)
    time.sleep(0.0005)
    semu.W(semu.G, 8, GNT | hi); semu.R(semu.G, 8)


class Reader:
    """collects the monitor text in a thread (the UART Lite RX FIFO holds 16 characters)"""
    def __init__(self):
        self.buf, self.lock = [], threading.Lock()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            if semu.R(semu.U, 8) & 1:
                c = chr(semu.R(semu.U, 0) & 0xFF)
                with self.lock:
                    self.buf.append(c)
            else:
                time.sleep(0.0003)

    def take(self):
        with self.lock:
            t, self.buf = ''.join(self.buf), []
        return t


def wait(key, val, limit):
    t0 = time.time()
    while time.time() - t0 < limit:
        if st()[key] == val:
            return True
        time.sleep(0.0005)
    return False


def to_idle():
    semu.send('I\r')
    return wait('obs', 0, 1.0)


def to_obs():
    semu.send('O\r')
    return wait('obs', 1, 1.0)


SENTINEL = (10693, 37, 10)   # injection 0: an essential bit that the controller repaired in every run


def probe():
    """Is the controller still injecting and repairing? Inject the sentinel bit and wait for its repair report."""
    code = inj_code(*SENTINEL)
    to_idle()
    c0 = st()['corr_cnt']
    strobe(code)
    time.sleep(0.002)
    wait('inj', 0, 1.0)
    to_obs()
    t0 = time.time()
    while (st()['corr_cnt'] - c0) % 256 == 0 and time.time() - t0 < 0.5:
        time.sleep(0.001)
    ok = (st()['corr_cnt'] - c0) % 256 > 0
    if not ok:                                  # put the sentinel bit back
        to_idle(); strobe(code); time.sleep(0.002); wait('inj', 0, 1.0); to_obs()
    time.sleep(0.15)
    return ok


def need_reload(out_dir, why):
    open(os.path.join(out_dir, 'reload.txt'), 'a').write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {why}\n')
    os.sync()
    sys.exit(3)


# ---------------------------------------------------------------- campaign
def main():
    tgt_file, out_dir = sys.argv[1], sys.argv[2]
    thr = [int(sys.argv[3]), int(sys.argv[4])]
    baseline = '--baseline' in sys.argv
    os.makedirs(os.path.join(out_dir, 'logits'), exist_ok=True)
    sys.setswitchinterval(0.001)
    rd = Reader()
    kernel_setup()
    if not st()['obs']:
        to_obs()
    ref = {n: run_slice(n) for n in SL}
    if any(v is None for v in ref.values()):
        need_reload(out_dir, 'no answer at start')
    if baseline:
        for n in SL:
            np.save(os.path.join(out_dir, f'baseline_{n}.npy'), ref[n])
        print('baseline', {n: len(ref[n]) for n in ref}, flush=True)
        return
    rf = os.path.join(out_dir, 'ref_clean.npy')
    if os.path.exists(rf):                 # every restart must reproduce the fault-free logits
        for n in SL:
            old = np.load(os.path.join(out_dir, f'ref_{n}.npy'))
            if not np.array_equal(old, ref[n]):
                need_reload(out_dir, f'fault-free run differs from the reference ({n})')
    else:
        for n in SL:
            np.save(os.path.join(out_dir, f'ref_{n}.npy'), ref[n])
    targets = [tuple(int(v) for v in l.split()) for l in open(tgt_file) if l.strip()]
    csv = os.path.join(out_dir, 'cram.csv')
    have = set()
    if os.path.exists(csv):
        have = {int(l.split(',', 1)[0]) for l in list(open(csv))[1:] if l.strip()}
    f = open(csv, 'a')
    if not os.path.getsize(csv):
        f.write('i,lfa,word,bit,outcome,changed_clean,changed_attack,fa_1e3,miss_1e3,fa_1e2,miss_1e2,'
                'corr_cnt_delta,unc,recheck,reload,sem_text\n')
    pend = os.path.join(out_dir, 'pending.txt')
    tries_f = os.path.join(out_dir, 'tries.txt')
    if os.path.exists(pend):
        pi = int(open(pend).read().split()[0])
        if pi not in have:                 # the processor stopped during this injection (JTAG reset by the guard)
            lfa, word, bit = targets[pi]
            f.write(f'{pi},{lfa},{word},{bit},system_reset,-1,-1,0,0,0,0,0,0,0,1,\n')
            f.flush(); os.fsync(f.fileno())
            have.add(pi)
        os.remove(pend)
    todo = [i for i in range(len(targets)) if i not in have]
    for i in todo:
        lfa, word, bit = targets[i]
        with open(pend, 'w') as pf:
            pf.write(f'{i}\n'); pf.flush(); os.fsync(pf.fileno())
        rd.take()
        ok_idle = to_idle()
        c0 = st()['corr_cnt']
        strobe(inj_code(lfa, word, bit))
        time.sleep(0.002)
        wait('inj', 0, 1.0)
        res = {n: run_slice(n) for n in SL}
        to_obs()
        t0 = time.time()
        while (st()['corr_cnt'] - c0) % 256 == 0 and time.time() - t0 < 0.5:
            time.sleep(0.001)
        time.sleep(0.15)
        text = rd.take()
        s1 = st()
        dcorr, unc = (s1['corr_cnt'] - c0) % 256, s1['unc']
        if dcorr == 0:                       # not repaired by the controller: invert the bit back
            to_idle()
            strobe(inj_code(lfa, word, bit))
            time.sleep(0.002)
            wait('inj', 0, 1.0)
            to_obs()
            time.sleep(0.15)
            text += ' RESTORED ' + rd.take()
        flat = ' '.join(text.split())
        valid = ok_idle and (('N %011X' % inj_code(lfa, word, bit)) in flat
                             or ('LA %08X' % lfa in flat and 'WD %02X BT %02X' % (word, bit) in flat))
        # without a repair report the sentinel probe decides: if the controller still repairs the sentinel bit, the
        # injected bit is one it does not repair (recorded with corr_cnt_delta 0); if not, the controller has stopped
        # working, the design is reloaded and the injection is repeated (at most three times)
        healthy = True
        if valid and dcorr == 0:
            rd.take()
            healthy = probe()
            text += ' PROBE ' + ('ok' if healthy else 'fail')
            rd.take()
            flat = ' '.join(text.split())
        if not valid or not healthy:
            tries = int(open(tries_f).read()) if os.path.exists(tries_f) else 0
            if tries < (3 if not valid else 1):   # a stopped controller is accepted when a fresh bring-up reproduces it
                open(tries_f, 'w').write(str(tries + 1))
                with open(os.path.join(out_dir, 'invalid.log'), 'a') as fi:
                    fi.write(f'{i},{tries + 1},{int(ok_idle)},{dcorr},{unc},' + flat[:300] + '\n')
                os.remove(pend)
                need_reload(out_dir, f'invalid injection {i}' if not valid else f'not repaired {i}')
        if os.path.exists(tries_f):
            os.remove(tries_f)
        hang = any(v is None for v in res.values())
        if not valid:
            outcome = 'invalid'
        elif hang:
            outcome = 'hang'
        else:
            ch = {n: int(np.sum(res[n] != ref[n])) if len(res[n]) == len(ref[n]) else -1 for n in SL}
            outcome = 'masked' if ch['clean'] == 0 and ch['attack'] == 0 else 'tolerable'
        cnt = [0, 0, 0, 0]
        if not hang and valid:
            for j, t in enumerate(thr):
                if len(res['clean']) == len(ref['clean']):
                    m = LAB['clean'] == 0
                    cnt[2 * j] = int(np.sum((res['clean'] > t) & ~(ref['clean'] > t) & m))
                if len(res['attack']) == len(ref['attack']):
                    m = LAB['attack'] == 1
                    cnt[2 * j + 1] = int(np.sum(~(res['attack'] > t) & (ref['attack'] > t) & m))
            if cnt[0] or cnt[1]:
                outcome = 'decision'
            if outcome != 'masked':
                np.save(os.path.join(out_dir, 'logits', f'{i:06d}_clean.npy'), res['clean'])
                np.save(os.path.join(out_dir, 'logits', f'{i:06d}_attack.npy'), res['attack'])
        recheck, reload = 1, 0
        if outcome != 'masked' or unc or not ok_idle:
            chk = {n: run_slice(n) for n in SL}
            recheck = int(all(chk[n] is not None and len(chk[n]) == len(ref[n]) and np.array_equal(chk[n], ref[n]) for n in SL))
            reload = int(not recheck)
        ch_c = -1 if hang else (int(np.sum(res['clean'] != ref['clean'])) if len(res['clean']) == len(ref['clean']) else -1)
        ch_a = -1 if hang else (int(np.sum(res['attack'] != ref['attack'])) if len(res['attack']) == len(ref['attack']) else -1)
        t = flat.replace(',', ';')
        f.write(f'{i},{lfa},{word},{bit},{outcome},{ch_c},{ch_a},{cnt[0]},{cnt[1]},{cnt[2]},{cnt[3]},'
                f'{dcorr},{unc},{recheck},{reload},{t}\n')
        f.flush(); os.fsync(f.fileno())
        os.remove(pend)
        sick = bool(unc) or dcorr > 1 or 'DED' in text or not valid or not healthy
        if reload or sick:
            need_reload(out_dir, f'after {i}: reload={reload} sick={int(sick)}')
        if i % 50 == 0:
            print(i, outcome, flush=True)
    open(os.path.join(out_dir, 'DONE'), 'w').write('done\n')


if __name__ == '__main__':
    main()
