"""SEM controller access on the PYNQ-Z1 (runs on the board, overlay gnss_sem.bit).

Commands are applied through the error-injection pins of the controller (AXI GPIO gpio_inj); the
controller's monitor output (AXI UART Lite sem_uart, 9600 baud) is read back as text.
usage:
  python3 pynq_sem.py probe                 load overlay, print status and the monitor text
  python3 pynq_sem.py cmd <hex40> [...]     issue raw 40-bit commands, print status and monitor text
"""
import mmap
import os
import struct
import sys
import time

from pynq import MMIO, Overlay

HERE = os.path.dirname(os.path.abspath(__file__))
IDLE, OBSERVE, RESET = 0xE000000000, 0xA000000000, 0xB000000000


class SEM:
    def __init__(self, ol):
        d = ol.ip_dict
        self.inj = MMIO(d['gpio_inj']['phys_addr'], 0x1000)
        self.st = MMIO(d['gpio_status']['phys_addr'], 0x1000)
        self.uart = MMIO(d['sem_uart']['phys_addr'], 0x1000)
        self.req = 0
        self.inj.write(0x04, 0)          # channel 1 direction (outputs)
        self.inj.write(0x0C, 0)          # channel 2 direction
        self.inj.write(0x08, 0)

    def status(self):
        v = self.st.read(0x0)
        return dict(hb=v & 1, init=(v >> 1) & 1, obs=(v >> 2) & 1, corr=(v >> 3) & 1, cls=(v >> 4) & 1,
                    inj=(v >> 5) & 1, ess=(v >> 6) & 1, unc=(v >> 7) & 1, hb_cnt=(v >> 8) & 0xFF,
                    corr_cnt=(v >> 16) & 0xFF, raw=v)

    def command(self, a):
        """one command through the injection pins: address first, then a rising edge on the request bit"""
        self.inj.write(0x00, a & 0xFFFFFFFF)
        self.inj.write(0x08, (a >> 32) & 0xFF)
        self.inj.write(0x08, ((a >> 32) & 0xFF) | 0x100)
        self.inj.write(0x08, (a >> 32) & 0xFF)

    def read_text(self, quiet=0.3, limit=5.0):
        """monitor text until the line has been quiet for `quiet` s (or `limit` s in total)"""
        out, t0, last = [], time.time(), time.time()
        while time.time() - t0 < limit:
            if self.uart.read(0x8) & 1:
                out.append(chr(self.uart.read(0x0) & 0xFF))
                last = time.time()
            elif time.time() - last > quiet:
                break
        return ''.join(out)

    def send_text(self, s):
        for ch in s:
            while self.uart.read(0x8) & 0x8:
                pass
            self.uart.write(0x4, ord(ch))


MARK = os.path.join(HERE, '.pl_content')


def _regs(base):
    fd = os.open('/dev/mem', os.O_RDWR | os.O_SYNC)
    m = mmap.mmap(fd, 4096, offset=base)
    os.close(fd)
    return m


def pl_configured():
    """PCFG_DONE (devcfg INT_STS bit 2): the programmable logic holds a configuration"""
    return (struct.unpack('<I', _regs(0xF8007000)[0xC:0x10])[0] >> 2) & 1


def pl_reset():
    """pulse FCLK_RESET0..3 (SLCR FPGA_RST_CTRL): resets the kernel, the GPIOs, the UART and the AXI
    interconnects through rst_ps7_100M. The SEM controller has no reset input and keeps running."""
    m = _regs(0xF8000000)
    m[0x8:0xC] = struct.pack('<I', 0xDF0D)        # SLCR unlock
    m[0x240:0x244] = struct.pack('<I', 0xF)
    time.sleep(0.01)
    m[0x240:0x244] = struct.pack('<I', 0x0)
    m[0x4:0x8] = struct.pack('<I', 0x767B)        # SLCR lock
    time.sleep(0.01)


def pl_clear():
    """erase the configuration: PROG_B pulse through devcfg. After an uncorrectable error the configuration
    logic holds INIT_B low; the Linux FPGA manager waits for INIT_B high before it pulses PROG_B and times
    out ("Timeout waiting for PCFG_INIT"), so the pulse is given here first."""
    m = _regs(0xF8007000)
    rd = lambda o: struct.unpack('<I', m[o:o + 4])[0]
    def wr(o, v):
        m[o:o + 4] = struct.pack('<I', v)
    wr(0, rd(0) | (1 << 27) | (1 << 26))          # PCAP_PR, PCAP_MODE
    wr(0, rd(0) & ~(1 << 30))                     # PROG_B low
    t0 = time.time()
    while (rd(0x14) >> 4) & 1 and time.time() - t0 < 1:
        pass
    wr(0, rd(0) | (1 << 30))                      # PROG_B high
    t0 = time.time()
    while not (rd(0x14) >> 4) & 1 and time.time() - t0 < 5:
        pass
    wr(0xC, 0xFFFFFFFF)                           # clear INT_STS (PCFG_DONE is sticky)
    ok = (rd(0x14) >> 4) & 1
    if os.path.exists(MARK):
        os.remove(MARK)
    return ok


def load(bit='gnss_sem.bit', full=False):
    """Overlay object for `bit`. Full configuration through PCAP only if the logic does not already hold
    this design (power-up) or if `full` is set (configuration erased first, see pl_clear). Otherwise the
    bitstream is not written again and the logic is only reset (pl_reset)."""
    path = os.path.join(HERE, bit)
    if full:                                       # the only recovery from an uncorrectable upset
        pl_clear()
    same = pl_configured() and os.path.exists(MARK) and open(MARK).read().strip() == bit
    if same:
        ol = Overlay(path, download=False)
        pl_reset()
    else:
        if os.path.exists(MARK):
            os.remove(MARK)
        ol = Overlay(path)
        with open(MARK, 'w') as f:
            f.write(bit + '\n')
            f.flush()
            os.fsync(f.fileno())
    return ol, SEM(ol)


if __name__ == '__main__':
    ol, s = load()
    print('status after load', s.status())
    print('monitor:', repr(s.read_text(quiet=1.0, limit=10)))
    print('status', s.status())
    if sys.argv[1] == 'cmd':
        for h in sys.argv[2:]:
            s.command(int(h, 16))
            print(h, s.status(), repr(s.read_text(quiet=0.5, limit=5)))
