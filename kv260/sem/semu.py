"""KV260 SEM UltraScale+ helper (runs on the board): monitor UART (AXI UART Lite @0xA0030000),
command GPIO (@0xA0010000; ch2 bit 13 = cap_gnt) and status GPIO (@0xA0020000).

Writes to the UART TX FIFO are posted: a full-flag check before each write does not see the writes still in
flight, the FIFO overflows and the UART answers SLVERR, which the A53 takes as an asynchronous SError
(kernel panic). send() therefore writes one character only when the TX FIFO is empty and reads the status
back after every write.
"""
import mmap, os, struct, time
_fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
U = mmap.mmap(_fd, 0x1000, offset=0xA0030000)
G = mmap.mmap(_fd, 0x1000, offset=0xA0010000)
S = mmap.mmap(_fd, 0x1000, offset=0xA0020000)
def R(m, o): return struct.unpack_from("<I", m, o)[0]
def W(m, o, v): struct.pack_into("<I", m, o, v)
def status(): return R(S, 0)
def read(t=0.5, until=None):
    out = b""; e = time.time() + t
    while time.time() < e:
        if R(U, 8) & 1:
            out += bytes([R(U, 0) & 0xFF])
            if until and out.endswith(until): break
    return out.decode(errors="replace")
def send(txt):
    for c in txt.encode():
        while not (R(U, 8) & 4): pass          # TX FIFO empty
        W(U, 4, c)
        R(U, 8)
def cmd(txt, t=1.0, until=None):
    pre = read(0.05); send(txt + "\r"); return read(t, until)
