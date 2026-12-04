"""Injection targets for the configuration-memory campaign on the KV260 (statistical fault injection,
Leveugle et al. 2009), same rule as 06_cram_targets.py for the PYNQ-Z1.

Population: the essential bits of the KV260 design (gnss_semu.ebd, BITSTREAM.SEU.ESSENTIALBITS) in the frames
the SEM UltraScale+ controller can address: linear frame address (LFA) 0 .. MF-2, MF = 0x45F3 = 17907 frames
as reported by the controller's status command (PG187: valid LFA 0 .. Max Frame - 2).
Layout (checked against the logic-location file, 2000/2000 bits): the .ebd data hold 118 leading words, then
93-word frames; bit b of word w of LFA f is character 31-b of .ebd data line 118 + 93 f + w.
On the board the controller reported PA 00002E0C / LA 00000622 for an injection at LFA 1570, the frame
address the logic-location file gives for offset 1570*2976: LFA = frame index of the .ll offsets.
Sample size n = N / (1 + e^2 (N - 1) / (t^2 p (1 - p))) with e = 0.01, t = 1.96 (95 %), p = 0.5.
writes experiments/kv260_sem/targets.txt ("lfa word bit") and targets.json
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EBD = ROOT / 'hw' / 'kv260_sem' / 'out' / 'gnss_semu.ebd'
OUT = ROOT / 'experiments' / 'kv260_sem'
LEAD, WPF, MF = 118, 93, 0x45F3
E, T, P, SEED = 0.01, 1.96, 0.5, 20261203


def main():
    lines = [l for l in EBD.read_text().split('\n')[8:] if l.strip()]
    data = lines[LEAD:]
    assert len(data) % WPF == 0, len(data)
    nf = len(data) // WPF
    bits = np.frombuffer(''.join(data).encode(), dtype=np.uint8).reshape(-1, 32) == ord('1')
    frame = np.repeat(np.arange(nf), WPF)
    word = np.tile(np.arange(WPF), nf)
    valid = frame <= MF - 2
    wi, ci = np.nonzero(bits & valid[:, None])
    N_all, N = int(bits.sum()), len(wi)
    n = math.ceil(N / (1 + E ** 2 * (N - 1) / (T ** 2 * P * (1 - P))))
    pick = np.random.default_rng(SEED).choice(N, n, replace=False)
    lfa, wd, bt = frame[wi[pick]], word[wi[pick]], 31 - ci[pick]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'targets.txt').write_text(''.join(f'{a} {b} {c}\n' for a, b, c in zip(lfa, wd, bt)))
    info = dict(essential_bits_all=N_all, essential_bits_population=N, excluded=N_all - N, frames=nf,
                lead_words=LEAD, words_per_frame=WPF, max_frame=MF, e=E, t=T, p=P, n=n, seed=SEED,
                lead_essential=int(np.frombuffer(''.join(lines[:LEAD]).encode(), dtype=np.uint8).__eq__(ord('1')).sum()))
    (OUT / 'targets.json').write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == '__main__':
    main()
