"""Custom kernel (W8A16, exhaustive) against the DPU (W8A8, board sample) on the same 4000 + 4000 test windows of
ds2 seed 0, at the FPR 1e-2 operating point (the DPU's 8-bit output leaves no usable point at 1e-3).
Writes paper/tables/tab_dpu.tex and paper/figs/fig_dpu.pdf (decision share by layer and by weight bit).
Sources: experiments/host_param/w8a16ptq_ds2_seed0_subset/summary_full.json ('1e2'),
         experiments/kv260_dpu/analysis.json (or analysis_interim.json while the run is not finished) and rows.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'experiments'
H = json.loads((E / 'host_param' / 'w8a16ptq_ds2_seed0_subset' / 'summary_full.json').read_text())['1e2']
af = E / 'kv260_dpu' / 'analysis.json'
if not af.exists():
    af = E / 'kv260_dpu' / 'analysis_interim.json'
A = json.loads(af.read_text())
LAYER = {'c0': 'conv1', 'c1': 'conv2', 'c2': 'conv3', 'fh': 'fc1', 'fr': 'fc1', 'DPUNet_Conv2d_fr': 'fc1', 'f2': 'fc2'}
NAMES = [('conv1', 'Conv 1'), ('conv2', 'Conv 2'), ('conv3', 'Conv 3'), ('fc1', 'FC 1'), ('fc2', 'FC 2')]


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return k / n, lo, hi


def layer_of(t):
    for k, v in LAYER.items():
        if t.startswith(k):
            return v
    raise KeyError(t)


# DPU per layer: from the per-tensor counts
dl = {}
for t, v in A['by_tensor'].items():
    L = layer_of(t)
    d = dl.setdefault(L, dict(n=0, decision=0, masked=0, tolerable=0))
    d['n'] += v['n']
    for c in ('decision', 'masked', 'tolerable'):
        d[c] += v['classes'][c]
tmap = json.loads((E / 'kv260_dpu' / 'tensor_map.json').read_text())
dpu_bits = {}
for t in tmap:
    L = layer_of(t['name'])
    dpu_bits[L] = dpu_bits.get(L, 0) + 8 * t['bytes']

n = A['injections']
cls = {k: v['count'] for k, v in A['classes'].items()}


def pct(k, m):
    return f'{100 * k / m:.1f}'


def ci(k, m):
    f, lo, hi = cp(k, m)
    return f'{100 * f:.1f} ({100 * lo:.1f}--{100 * hi:.1f})'


rows = [
    ('Masked', pct(H['all']['masked'], H['all']['n']), ci(cls.get('masked', 0), n)),
    ('Tolerable corruption', pct(H['all']['tolerable'], H['all']['n']), ci(cls.get('tolerable', 0), n)),
    ('Any decision', pct(H['all']['decision'], H['all']['n']), ci(cls.get('decision', 0), n)),
    (r'\quad false alarm', pct(H['all']['false_alarm'], H['all']['n']), ci(A['fa_1e2']['count'], n)),
    (r'\quad missed detection', pct(H['all']['missed'], H['all']['n']), ci(A['miss_1e2']['count'], n)),
]
lines = [r'\begin{table}[!htbp]', r'\centering',
         r'\caption{Parameter-memory faults of the custom kernel (W8A16, every bit) and of the DPU (W8A8, random sample of '
         r'the parameter bits run on the board), network ds2 seed~0, judged on the same \num{4000} clean and \num{4000} '
         r'attack test windows at the FPR $10^{-2}$ operating point. Shares in percent; for the DPU with Clopper--Pearson '
         r'95\,\% intervals. By layer: share of the faults of that layer that change a decision.}\label{tab:dpu}',
         r'\small', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
         r' & \multicolumn{2}{c}{Custom kernel (W8A16)} & \multicolumn{2}{c}{DPU (W8A8)} \\',
         r'\cmidrule(lr){2-3}\cmidrule(l){4-5}',
         r' & Bits & \% & Bits (sample) & \% (95\,\% CI) \\', r'\midrule']
for lab, h, d in rows:
    lines.append(f'{lab} & & {h} & & {d} \\\\')
lines.append(r'\midrule')
for key, lab in NAMES:
    h = H['by_layer'][key]
    d = dl.get(key, dict(n=0, decision=0))
    lines.append(f'{lab} & \\num{{{h["n"]}}} & {pct(h["decision"], h["n"])} & \\num{{{dpu_bits[key]}}} ({d["n"]}) & '
                 f'{ci(d["decision"], d["n"]) if d["n"] else "--"} \\\\')
lines.append(r'\midrule')
pop = A['population_bits']
fd, lo, hi = cp(cls.get('decision', 0), n)
lines.append(f'All & \\num{{{H["all"]["n"]}}} & {pct(H["all"]["decision"], H["all"]["n"])} & \\num{{{pop}}} ({n}) & '
             f'{ci(cls.get("decision", 0), n)} \\\\')
lines.append(f'Decision-changing bits & \\multicolumn{{2}}{{r}}{{\\num{{{H["all"]["decision"]}}}}} & '
             f'\\multicolumn{{2}}{{r}}{{\\num{{{int(round(fd * pop, -2))}}} (\\num{{{int(round(lo * pop, -2))}}}--\\num{{{int(round(hi * pop, -2))}}})}} \\\\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(ROOT / 'paper' / 'tables' / 'tab_dpu.tex').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))

# ------------------------------------------------------------------ figure
for f in sorted((ROOT / 'paper' / 'figs' / 'src' / 'fonts').glob('*.otf')):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Latin Modern Sans', 'DejaVu Sans'],
                     'mathtext.fontset': 'custom', 'mathtext.sf': 'Latin Modern Sans', 'font.size': 8.5,
                     'axes.titlesize': 9, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'pdf.fonttype': 3})
CK, CD = '#0072B2', '#D55E00'
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.28))
x = np.arange(len(NAMES))
hk = [100 * H['by_layer'][k]['decision'] / H['by_layer'][k]['n'] for k, _ in NAMES]
dk = [cp(dl[k]['decision'], dl[k]['n']) if dl.get(k, {}).get('n') else (np.nan, np.nan, np.nan) for k, _ in NAMES]
w = 0.36
ax.bar(x - w / 2, hk, w, color=CK, label='custom kernel, W8A16 (all bits)')
ax.bar(x + w / 2, [100 * d[0] for d in dk], w, color=CD, label='DPU, W8A8 (board sample)')
ax.errorbar(x + w / 2, [100 * d[0] for d in dk], yerr=[[100 * (d[0] - d[1]) for d in dk], [100 * (d[2] - d[0]) for d in dk]],
            fmt='none', ecolor='black', elinewidth=0.7, capsize=2)
ax.set_xticks(x)
ax.set_xticklabels([l for _, l in NAMES])
ax.set_ylim(0, 105)
ax.set_ylabel('Faults that change a decision (%)')
ax.set_title('(a) By layer', loc='left', fontweight='bold')
ax.grid(axis='y', color='#E3E3E3', linewidth=0.5)
ax.set_axisbelow(True)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
bits = np.arange(8)
hb = [100 * H['by_kind_bit']['weight'][str(b)]['decision'] / H['by_kind_bit']['weight'][str(b)]['n'] for b in bits]
db = [A['by_bit']['weight'][str(b)] for b in bits]
bx.plot(bits, hb, '-o', color=CK, ms=3.8, lw=1.2, label='custom kernel, W8A16 (all bits)')
bx.errorbar(bits, [100 * d['decision'][0] for d in db],
            yerr=[[100 * (d['decision'][0] - d['decision'][1]) for d in db], [100 * (d['decision'][2] - d['decision'][0]) for d in db]],
            fmt='-s', color=CD, ms=3.6, lw=1.2, elinewidth=0.7, capsize=2, label='DPU, W8A8 (board sample)')
bx.set_xticks(bits)
bx.set_xticklabels(['0\n(LSB)', '1', '2', '3', '4', '5', '6', '7\n(sign)'])
bx.set_xlabel('Bit position in the 8-bit weight')
bx.set_ylim(0, 105)
bx.set_title('(b) Weights, by bit position', loc='left', fontweight='bold')
bx.grid(axis='y', color='#E3E3E3', linewidth=0.5)
bx.set_axisbelow(True)
for sp in ('top', 'right'):
    bx.spines[sp].set_visible(False)
h1, l1 = ax.get_legend_handles_labels()
fig.legend(h1, l1, ncol=2, loc='lower center', bbox_to_anchor=(0.5, -0.02), frameon=False, handlelength=1.4, columnspacing=2.0)
fig.subplots_adjust(bottom=0.30)
out = ROOT / 'paper' / 'figs' / 'fig_dpu.pdf'
fig.savefig(out, bbox_inches='tight', pad_inches=0.03)
fig.savefig(out.with_suffix('.png'), dpi=220, bbox_inches='tight', pad_inches=0.03)
print('written', out, 'from', af.name, 'n =', n)
