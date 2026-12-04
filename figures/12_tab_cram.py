"""Write paper/tables/tab_cram.tex (configuration-memory upsets on both boards) from the two analysis files of
07_cram_analysis.py: experiments/board_pynq/cram/analysis.json and experiments/kv260_sem/out/analysis.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = {'pynq': json.loads((ROOT / 'experiments' / 'board_pynq' / 'cram' / 'analysis.json').read_text()),
     'kv': json.loads((ROOT / 'experiments' / 'kv260_sem' / 'out' / 'analysis.json').read_text())}


def num(v):
    return f'\\num{{{v}}}' if v >= 1000 else str(v)


def cell(a, count, frac):
    f, lo, hi = frac
    return f'{num(count)} & {100 * f:.2f} & {100 * lo:.2f}--{100 * hi:.2f}'


def row(label, get):
    return label + ' & ' + ' & '.join(cell(a, *get(a)) for a in (A['pynq'], A['kv'])) + ' \\\\'


def cls(name):
    return lambda a: (a['classes'].get(name, {'count': 0})['count'],
                      a['classes'].get(name, {'frac_ci': [0, 0, 0]})['frac_ci'])


def key(name):
    return lambda a: (a[name]['count'], a[name]['frac_ci'])


lines = [r'\begin{table}[!htbp]', r'\centering',
         r'\caption{Configuration-memory upsets on both boards, network ds2 seed~0: essential bits drawn at random, each '
         r'inverted once and repaired by the controller. Share of the injections in each class with Clopper--Pearson '
         r'95\,\% intervals, at the FPR $10^{-3}$ operating point. A fault counts as false alarm (missed detection) if at '
         r'least one of the \num{3976} clean (\num{3983} attack) windows of the two slices crosses the threshold; it can be both. '
         r'Controller stopped: the controller reported an error it could not repair or stopped answering.}\label{tab:cram}',
         r'\footnotesize', r'\setlength{\tabcolsep}{3.2pt}', r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule',
         r' & \multicolumn{3}{c}{PYNQ-Z1 (XC7Z020, 28\,nm)} & \multicolumn{3}{c}{KV260 (XCK26, 16\,nm)} \\',
         r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',
         r'Class & $n$ & \% & 95\,\% CI & $n$ & \% & 95\,\% CI \\', r'\midrule',
         row('Masked', cls('masked')),
         row('Tolerable corruption', cls('tolerable')),
         row('Any decision', cls('decision')),
         row(r'\quad false alarm', key('false_alarm_1e3')),
         row(r'\quad missed detection', key('missed_1e3')),
         row(r'\quad both', key('both_directions_1e3')),
         row(r'Hang (over 2\,s)', cls('hang')),
         row('System reset', cls('system_reset')),
         r'\midrule',
         row('Controller stopped', key('controller_halted')),
         r'\midrule',
         'Injections & ' + ' & '.join(f'{num(a["injections"])} & 100 & ' for a in (A['pynq'], A['kv'])) + r' \\',
         'Essential bits & ' + ' & '.join(f'\\multicolumn{{3}}{{r}}{{{num(a["population"])}}}' for a in (A['pynq'], A['kv'])) + r' \\',
         'Decision-changing bits & ' + ' & '.join(
             f'\\multicolumn{{3}}{{r}}{{{num(int(round(a["decision_bits_estimate"][0], -3)))} '
             f'({num(int(round(a["decision_bits_estimate"][1], -3)))}--{num(int(round(a["decision_bits_estimate"][2], -3)))})}}'
             for a in (A['pynq'], A['kv'])) + r' \\',
         r'\bottomrule', r'\end{tabular}', r'\end{table}']
out = ROOT / 'paper' / 'tables' / 'tab_cram.tex'
out.write_text('\n'.join(lines) + '\n')
print(out.read_text())
