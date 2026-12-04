"""Figure fig_results.pdf: outcome of single-bit upsets in the four targets, on evaluation sets of about 8000 windows.

All four at the FPR 1e-2 operating point.
(a) share of injections in each outcome class (stacked, 100 %), with the decision-changing share and its
    Clopper-Pearson 95 % interval printed at the right;
(b) number of bits per design whose upset changes at least one decision (log scale): exact for the custom
    kernel's parameters, estimated (share x population, 95 % interval) for the DPU parameters and the CRAM.
Sources (all written by the scripts of this repository):
  experiments/host_param/w8a16ptq_ds2_seed0_subset/summary_full.json   custom kernel, 4000 + 4000 windows
  experiments/kv260_dpu/analysis.json                                   DPU, same 4000 + 4000 windows
  experiments/board_pynq/cram/analysis.json                             CRAM PYNQ-Z1, 3976 + 3983 windows
  experiments/kv260_sem/out/analysis.json                               CRAM KV260, same slices
"""
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'experiments'
OUT = ROOT / 'paper' / 'figs' / 'fig_results.pdf'

from matplotlib import font_manager
for f in sorted((ROOT / 'paper' / 'figs' / 'src' / 'fonts').glob('*.otf')):   # Latin Modern, as in the TikZ figures
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Latin Modern Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.sf': 'Latin Modern Sans', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8.5, 'legend.fontsize': 8,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 3, 'ytick.major.size': 0, 'pdf.fonttype': 3})

# Okabe-Ito colours (safe for the common colour-vision deficiencies)
C = dict(masked='#BFC5CC', tolerable='#56B4E9', decision='#D55E00', failure='#000000')
EDGE = 'white'


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return k / n, lo, hi


OP = '1e2'   # all four targets at FPR 1e-2: the 8-bit output of the DPU leaves no usable operating point at 1e-3


def kernel():
    s = json.loads((E / 'host_param' / 'w8a16ptq_ds2_seed0_subset' / 'summary_full.json').read_text())[OP]['all']
    n = s['n']
    return dict(n=n, masked=s['masked'], tolerable=s['tolerable'], decision=s['decision'], failure=0,
                pop=n, exact=True)


def dpu():
    a = json.loads((E / 'kv260_dpu' / 'analysis.json').read_text())
    c = {k: v['count'] for k, v in a['classes'].items()}
    n = a['injections']
    return dict(n=n, masked=c.get('masked', 0), tolerable=c.get('tolerable', 0), decision=c.get('decision', 0),
                failure=c.get('hang', 0), pop=a['population_bits'], exact=False)


def cram(d):
    """classes at FPR 1e-2 from the injection records (07_cram_analysis.py gives them at 1e-3)."""
    a = json.loads((d / 'analysis.json').read_text())
    bad = set(a['not_valid'])
    lk = d / 'lockups.log'    # runs that needed a processor reset: system resets, as in 07_cram_analysis.py
    locked = {int(l.split(',')[0]) for l in lk.read_text().split('\n') if l.strip()} if lk.exists() else set()
    text = (d / 'cram.csv').read_bytes().replace(b'\x00', b'?').decode(errors='replace')
    c = dict(masked=0, tolerable=0, decision=0, failure=0)
    for r in csv.DictReader(io.StringIO(text)):
        if int(r['i']) in bad or r['outcome'] == 'invalid':
            continue
        if r['outcome'] in ('hang', 'system_reset') or int(r['i']) in locked:
            c['failure'] += 1
        elif int(r['fa_1e2']) or int(r['miss_1e2']):
            c['decision'] += 1
        elif int(r['changed_clean']) or int(r['changed_attack']):
            c['tolerable'] += 1
        else:
            c['masked'] += 1
    return dict(n=sum(c.values()), pop=a['population'], exact=False, **c)


rows = []
for label, fn in (('Custom kernel parameters\n(W8A16)', kernel), ('DPU parameters\n(W8A8, KV260)', dpu),
                  ('Configuration memory\nPYNQ-Z1 (28 nm)', lambda: cram(E / 'board_pynq' / 'cram')),
                  ('Configuration memory\nKV260 (16 nm)', lambda: cram(E / 'kv260_sem' / 'out'))):
    try:
        rows.append((label, fn()))
    except FileNotFoundError as e:
        print('missing:', e.filename)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 0.55 * len(rows) + 0.9),
                             gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.62))
y = list(range(len(rows)))[::-1]
for yi, (label, r) in zip(y, rows):
    left = 0.0
    for key in ('masked', 'tolerable', 'decision', 'failure'):
        w = 100.0 * r[key] / r['n']
        ax.barh(yi, w, left=left, height=0.6, color=C[key], edgecolor=EDGE, linewidth=0.6)
        left += w
    f, lo, hi = cp(r['decision'], r['n'])
    txt = f'{100 * f:.1f}%' if r['exact'] else f'{100 * f:.1f}%  [{100 * lo:.1f}, {100 * hi:.1f}]'
    ax.text(103, yi + 0.12, txt, va='center', ha='left', fontsize=8, color=C['decision'], clip_on=False)
    ax.text(103, yi - 0.2, ('all ' if r['exact'] else 'n = ') + f'{r["n"]:,}'.replace(',', '$\,$'),
            va='center', ha='left', fontsize=7, color='#555555', clip_on=False)
ax.set_yticks(y)
ax.set_yticklabels([l for l, _ in rows], linespacing=1.1)
ax.set_xlim(0, 100)
ax.set_ylim(-0.55, len(rows) - 0.45)
ax.set_xlabel('Share of injected upsets (%)')
ax.xaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
for sp in ('top', 'right', 'left'):
    ax.spines[sp].set_visible(False)
ax.set_title('(a) Outcome of one upset', loc='left', fontweight='bold')

for yi, (label, r) in zip(y, rows):
    f, lo, hi = cp(r['decision'], r['n'])
    v = f * r['pop']
    if r['exact']:
        bx.plot(v, yi, 'D', ms=4.2, color=C['decision'], mec='black', mew=0.5)
        bx.text(v * 1.45, yi, f'{v:,.0f}'.replace(',', '$\,$') + ' (exact)', va='center', ha='left', fontsize=8)
    else:
        bx.errorbar(v, yi, xerr=[[v - lo * r['pop']], [hi * r['pop'] - v]], fmt='o', ms=4.2, color=C['decision'],
                    mec='black', mew=0.5, ecolor='black', elinewidth=0.7, capsize=2.2)
        v3 = float(f'{v:.3g}')   # an estimate: three significant figures
        bx.text(hi * r['pop'] * 1.3, yi, f'{v3:,.0f}'.replace(',', r'$\,$'), va='center', ha='left', fontsize=8)
bx.set_xscale('log')
bx.set_xlim(1e4, 1e8)
bx.set_ylim(-0.55, len(rows) - 0.45)
bx.set_yticks(y)
bx.set_yticklabels([])
bx.grid(axis='x', which='major', color='#E3E3E3', linewidth=0.5)
bx.set_axisbelow(True)
bx.xaxis.set_major_locator(FixedLocator([1e4, 1e5, 1e6, 1e7, 1e8]))
bx.xaxis.set_minor_formatter(NullFormatter())
bx.set_xlabel('Bits whose upset changes a decision')
for sp in ('top', 'right', 'left'):
    bx.spines[sp].set_visible(False)
bx.set_title('(b) Decision-changing bits per design', loc='left', fontweight='bold')
handles = [plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in ('masked', 'tolerable', 'decision', 'failure')]
fig.legend(handles, ['masked', 'tolerable corruption', 'decision changed', 'hang or system reset'],
           ncol=4, loc='lower center', bbox_to_anchor=(0.5, 0.0), frameon=False, handlelength=1.1,
           handleheight=0.9, columnspacing=1.4)
fig.subplots_adjust(bottom=0.62 / fig.get_figheight())
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches='tight', pad_inches=0.03)
fig.savefig(OUT.with_suffix('.png'), dpi=220, bbox_inches='tight', pad_inches=0.03)
print('written', OUT, [l for l, _ in rows])
