"""Readers for the TEXBAT processed outputs of the UT GRID receiver.

Column definitions follow the official documentation saved in
docs/logFileDocumentation/ (channeldef.txt, iqdef.txt, iqtapsdef.txt).
Every .mat matrix is stored transposed (processed/readme.txt).
"""
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / 'data' / 'texbat_processed'

GPS_L1_CA = 0      # signaltype.h: GenericType GPS_L1_CA = 0
SBAS_L1_I = 13     # signaltype.h: GenericType SBAS_L1_I = 13

# Scenario metadata. Times are taken verbatim from the TEXBAT documents
# (tbION_for_distribution.pdf, texbat_ds7_and_ds8.pdf); see PROVENANCE.md.
SCENARIOS = {
    'cleanStatic': dict(spoofed=False),
    'ds2': dict(spoofed=True, clean_before=60.0, spoof_after=150.0, exact=False),
    'ds3': dict(spoofed=True, clean_before=60.0, spoof_after=150.0, exact=False),
    'ds7': dict(spoofed=True, clean_before=110.0, spoof_after=110.0, exact=True),
}


def load_matrix(scenario, name):
    """Return the rows x columns matrix of <scenario>/<name>.mat."""
    m = sio.loadmat(PROC / scenario / f'{name}.mat')
    keys = [k for k in m if not k.startswith('__')]
    if len(keys) != 1:
        raise ValueError(f'unexpected keys {keys}')
    a = m[keys[0]]
    return a.T


def load_channel(scenario):
    """channel.mat columns (1-based in channeldef.txt) -> dict of arrays."""
    A = load_matrix(scenario, 'channel')
    return dict(
        t=A[:, 1],                       # col 2: RRT seconds
        doppler=A[:, 5],                 # col 6: apparent Doppler [Hz]
        carrier_phase=A[:, 6],           # col 7: beat carrier phase [cycles]
        pseudorange=A[:, 7],             # col 8: pseudorange [m]
        cn0=A[:, 8],                     # col 9: C/N0 [dB-Hz]
        valid=A[:, 9].astype(int),       # col 10: measurement valid flag
        err=A[:, 10].astype(int),        # col 11: error indicator bits
        status=A[:, 11].astype(int),     # col 12: channel status
        sigtype=A[:, 12].astype(int),    # col 13: signal type
        txid=A[:, 13].astype(int),       # col 14: transmitter ID
    )


def spoof_flag(err):
    """Bit 1 of the error indicator: 'Spoofing detected' (channeldef.txt)."""
    return (err >> 1) & 1


def load_iqtaps(scenario):
    """iqtaps.mat: col 2 RRT s, col 3 signal type, col 4 TXID, then N I taps, N Q taps."""
    A = load_matrix(scenario, 'iqtaps')
    n_taps = (A.shape[1] - 4) // 2
    return dict(
        t=A[:, 1],
        sigtype=A[:, 2].astype(int),
        txid=A[:, 3].astype(int),
        I=A[:, 4:4 + n_taps],
        Q=A[:, 4 + n_taps:4 + 2 * n_taps],
        n_taps=n_taps,
    )


def load_power(scenario, bw):
    """Total in-band power files (<prefix>power<bw>MHz.mat) with keys t, power."""
    prefix = {'cleanStatic': 'cd1', 'ds2': 'tb2', 'ds3': 'tb3', 'ds7': 'tb7'}[scenario]
    m = sio.loadmat(PROC / scenario / f'{prefix}power{bw}MHz.mat')
    return m['t'].ravel(), m['power'].ravel()


def label_time(scenario, t):
    """Window labels from PROVENANCE.md rules: 0 clean, 1 spoofed, -1 excluded."""
    meta = SCENARIOS[scenario]
    lab = np.full(t.shape, -1, dtype=int)
    if not meta['spoofed']:
        lab[:] = 0
        return lab
    lab[t < meta['clean_before']] = 0
    lab[t >= meta['spoof_after']] = 1
    return lab


def ort_minus_rrt(scenario):
    """Constant offset ORT - RRT [s] of a scenario's receiver run (channel.mat cols 2, 4, 5).

    RRT starts at 0 when each recording starts, so RRT of different scenarios refers to different
    GPS instants. ORT (valid once col 3 != 9999) is constant relative to RRT within a run
    (peak-to-peak 6e-11 s, PROVENANCE.md section 4)."""
    A = load_matrix(scenario, 'channel')
    ok = A[:, 2] != 9999
    off = A[ok, 3] + A[ok, 4] - A[ok, 1]
    return float(np.median(off))


def clean_equivalent_time(scenario, t):
    """Map a scenario's RRT to the cleanStatic RRT of the same GPS instant."""
    return t + (ort_minus_rrt(scenario) - ort_minus_rrt('cleanStatic'))
