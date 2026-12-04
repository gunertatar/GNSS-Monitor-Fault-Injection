"""Injection targets for the configuration-memory campaign (statistical fault injection, Leveugle et al. 2009).

Population: the essential bits of the PYNQ-Z1 design (gnss_sem.ebd, written by Vivado with
BITSTREAM.SEU.ESSENTIALBITS) in the frames the SEM controller can address. On the board the linear
frame address (LFA) of the controller equals the frame index of the .ebd data (checked by injection: the
physical address reported by the controller matched the logic-location file in all three rows, and the
frames the controller does not repair are exactly LFA > 7693 and the four frames between the first and the
second row, which hold no essential bits except 296 bits in frames 7937, 7944 and 7945; those 296 bits
are outside the population).
Bit numbering: each .ebd line is one 32-bit word written most significant bit first.
Sample size n = N / (1 + e^2 (N - 1) / (t^2 p (1 - p))) with e = 0.01, t = 1.96 (95 %), p = 0.5.
writes experiments/pynqz1_sem/targets.txt ("lfa word bit") and targets.json
usage: python 06_cram_targets.py
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EBD = ROOT / 'hw' / 'pynqz1_sem' / 'out' / 'gnss_sem.ebd'
OUT = ROOT / 'experiments' / 'pynqz1_sem'
LFA_MAX, GAP = 7693, (2562, 2565)
E, T, P, SEED = 0.01, 1.96, 0.5, 20261124


def main():
    lines = [l for l in EBD.read_text().split('\n')[8:] if l.strip()]
    assert len(lines) % 101 == 0
    bits = np.array([[c == '1' for c in l] for l in lines], dtype=bool)          # [word, 32] MSB first
    nf = len(lines) // 101
    frame = np.repeat(np.arange(nf), 101)
    word = np.tile(np.arange(101), nf)
    valid = (frame <= LFA_MAX) & ~((frame >= GAP[0]) & (frame <= GAP[1]))
    wi, ci = np.nonzero(bits & valid[:, None])
    N_all, N = int(bits.sum()), len(wi)
    n = math.ceil(N / (1 + E ** 2 * (N - 1) / (T ** 2 * P * (1 - P))))
    pick = np.random.default_rng(SEED).choice(N, n, replace=False)     # random order: any prefix is a random sample
    lfa, wd, bt = frame[wi[pick]], word[wi[pick]], 31 - ci[pick]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'targets.txt').write_text(''.join(f'{a} {b} {c}\n' for a, b, c in zip(lfa, wd, bt)))
    info = dict(essential_bits_all=N_all, essential_bits_population=N, excluded=N_all - N, frames=nf,
                lfa_max=LFA_MAX, gap=list(GAP), e=E, t=T, p=P, n=n, seed=SEED)
    (OUT / 'targets.json').write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == '__main__':
    main()
