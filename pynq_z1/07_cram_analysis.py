"""Analysis of the configuration-memory campaign (PYNQ-Z1, SEM controller).

Outcome classes (judged on the two slices, threshold for FPR 1e-3 unless stated):
  masked        every logit equal to the fault-free board logit
  tolerable     some logit differs, no decision at 1e-3 changes
  decision      a clean test window rises above the threshold (false alarm) or an attack window that was
                detected falls below it (missed detection)
  hang          a kernel call did not finish within 2 s (detected failure)
  system_reset  the processor stopped or stayed unresponsive after reconfiguration; the board was
                rebooted, reset over JTAG or power-cycled (detected failure)
Fractions with Clopper-Pearson 95 % intervals; the decision-changing fraction times the essential-bit
population gives the expected number of decision-changing bits of the design.
Output range check: a logit outside [min, max] of the fault-free logits of the training windows of the
same network (clean and attack, golden model), widened by 10 % of the range, is flagged.
usage: python 07_cram_analysis.py <campaign_dir> [kv260]      (contains cram.csv, logits/, ref_*.npy)
  kv260: KV260 campaign (SEM UltraScale+): 44-bit command code, report 'LA .. COR WD .. BT ..',
         targets in experiments/kv260_sem/targets.json
writes <campaign_dir>/analysis.json
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / 'experiments'


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(k / n), float(lo), float(hi)]


def train_range(fold='ds2', seed=0):
    spec = importlib.util.spec_from_file_location('camp', HERE / '01_param_fault_campaign.py')
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    pz = np.load(C.GNSS / 'models' / f'w8a16ptq_{fold}_seed{seed}.npz')
    p = {k: (pz[k] if pz[k].ndim else int(pz[k])) for k in pz.files}
    q = C.q8m.QNet(p)
    v = []
    for sc in ['cleanStatic'] + C.te.SPOOF_SC:
        if sc == fold:
            continue
        _, y, _, _, t_eq = C.te.load(sc)
        m = C.te.train_mask(sc, y, t_eq)
        Xq = np.load(C.GNSS / 'results' / f'06_int_features_{sc}.npz')['Xq']
        v.append(q.forward(Xq[m]))
    v = np.concatenate(v)
    lo, hi = float(v.min()), float(v.max())
    pad = 0.1 * (hi - lo)
    return lo - pad, hi + pad, lo, hi


def main():
    d = Path(sys.argv[1])
    # a crash while the file was written can leave NUL-filled blocks: such lines are not complete records
    rows = list(csv.DictReader(l for l in open(d / 'cram.csv', errors='replace') if '\0' not in l))
    kv = len(sys.argv) > 2 and sys.argv[2] == 'kv260'
    tg = json.loads((EXP / ('kv260_sem' if kv else 'pynqz1_sem') / 'targets.json').read_text())
    n_all = len(rows)

    def valid(r):
        # an injection counts only if the controller echoed the command or reported the repair of this bit
        lfa, w, b = int(r['lfa']), int(r['word']), int(r['bit'])
        if kv:
            cmd = 'N %011X' % ((0xC << 40) | (lfa << 12) | (w << 5) | b)
            t = ' '.join(r['sem_text'].split())
            rep_ok = ('LA %08X' % lfa) in t and ('WD %02X BT %02X' % (w, b)) in t
        else:
            cmd = 'N %010X' % ((0xC << 36) | (lfa << 12) | (w << 5) | b)
            rep = 'LA %08X WD %02X BT %02X COR' % (lfa, w, b)
        if int(r['i']) in locked or r['outcome'] == 'system_reset':
            return True   # the processor stopped during this injection (index recovered from the pending file)
        t = ' '.join(r['sem_text'].split())
        if not kv:
            rep_ok = rep in t
        return r['outcome'] not in ('invalid', 'system_reset') and (cmd in t or rep_ok)

    lk = d / 'lockups.log'
    locked = {int(l.split(',')[0]) for l in lk.read_text().split('\n') if l.strip()} if lk.exists() else set()
    for r in rows:
        if int(r['i']) in locked:      # needed a processor reset: the memory port stayed locked after reconfiguration
            r['outcome'] = 'system_reset'
    bad = [int(r['i']) for r in rows if not valid(r)]
    rows = [r for r in rows if valid(r)]
    assert len({r['i'] for r in rows}) == len(rows), 'duplicate injection index'
    n = len(rows)
    cls = {}
    for r in rows:
        cls[r['outcome']] = cls.get(r['outcome'], 0) + 1
    out = dict(injections=n, rows_in_file=n_all, not_valid=bad, target_n=tg['n'], population=tg['essential_bits_population'],
               classes={k: dict(count=v, frac_ci=cp(v, n)) for k, v in sorted(cls.items())})
    # direction counts only over the runs classified as decision changes; a run reclassified as a system reset
    # (lockups.log) keeps the logit counts written before the processor stopped, and must not be counted twice
    drows = [r for r in rows if r['outcome'] == 'decision']
    fa = sum(int(r['fa_1e3']) > 0 for r in drows)
    ms = sum(int(r['miss_1e3']) > 0 for r in drows)
    fa2 = sum(int(r['fa_1e2']) > 0 for r in drows)
    ms2 = sum(int(r['miss_1e2']) > 0 for r in drows)
    out['false_alarm_1e3'] = dict(count=fa, frac_ci=cp(fa, n))
    out['missed_1e3'] = dict(count=ms, frac_ci=cp(ms, n))
    out['false_alarm_1e2'] = dict(count=fa2, frac_ci=cp(fa2, n))
    out['missed_1e2'] = dict(count=ms2, frac_ci=cp(ms2, n))
    dec = cls.get('decision', 0)
    out['decision_bits_estimate'] = [x * tg['essential_bits_population'] for x in cp(dec, n)]
    out['not_repaired'] = sum(int(r['corr_cnt_delta']) == 0 for r in rows if r['outcome'] != 'system_reset')
    out['reloads'] = sum(int(r['reload']) for r in rows)
    # the scrubber itself: halted with an uncorrectable error, or an error that it repairs and that comes back
    halted = [int(r['i']) for r in rows if r['unc'] == '1' or 'DED' in r['sem_text'] or 'PROBE fail' in r['sem_text']]
    recur = [int(r['i']) for r in rows if int(r['corr_cnt_delta']) > 1 and int(r['i']) not in halted]
    out['controller_halted'] = dict(count=len(halted), frac_ci=cp(len(halted), n), injections=halted,
                                    outcomes={i: next(r['outcome'] for r in rows if int(r['i']) == i) for i in halted})
    out['repair_repeated'] = dict(count=len(recur), frac_ci=cp(len(recur), n), injections=recur,
                                  outcomes={i: next(r['outcome'] for r in rows if int(r['i']) == i) for i in recur})
    for name, key in (('false_alarm_only', lambda r: int(r['fa_1e3']) > 0 and int(r['miss_1e3']) == 0),
                      ('missed_only', lambda r: int(r['fa_1e3']) == 0 and int(r['miss_1e3']) > 0),
                      ('both_directions', lambda r: int(r['fa_1e3']) > 0 and int(r['miss_1e3']) > 0)):
        c = sum(key(r) for r in drows)
        out[name + '_1e3'] = dict(count=c, frac_ci=cp(c, n))
    dw = sorted(int(r['changed_clean']) + int(r['changed_attack']) for r in rows if r['outcome'] == 'decision')
    out['decision_changed_logits_quartiles'] = [int(np.percentile(dw, q)) for q in (0, 25, 50, 75, 100)] if dw else []
    out['slice_logits'] = int(sum(len(np.load(d / f'ref_{s}.npy')) for s in ('clean', 'attack')))
    out['persistent_after_repair'] = sum(1 for r in rows if r['outcome'] not in ('masked', 'system_reset') and r['recheck'] == '0')
    # output range check on the injections whose logits were stored
    lo, hi, tlo, thi = train_range()
    ref = {s: np.load(d / f'ref_{s}.npy') for s in ('clean', 'attack')}
    out['range_check'] = dict(bounds=[lo, hi], train_min_max=[tlo, thi],
                              fault_free_flagged=int(sum(np.sum((ref[s] < lo) | (ref[s] > hi)) for s in ref)))
    caught = {'decision': [0, 0], 'tolerable': [0, 0]}
    fa_caught = [0, 0]
    ms_caught = [0, 0]
    lost = set()
    for r in rows:
        o = r['outcome']
        if o not in caught:
            continue
        i = int(r['i'])
        flag = False
        files = [d / 'logits' / f'{i:06d}_{s}.npy' for s in ('clean', 'attack')]
        if any(f.exists() and f.stat().st_size == 0 for f in files):
            lost.add(i)        # written just before a processor stop and never reached the card: not counted
            continue
        for f in files:
            if f.exists():
                L = np.load(f)
                flag |= bool(np.any((L < lo) | (L > hi)))
        caught[o][0] += flag
        caught[o][1] += 1
        if int(r['fa_1e3']) > 0:
            fa_caught[0] += flag; fa_caught[1] += 1
        if int(r['miss_1e3']) > 0:
            ms_caught[0] += flag; ms_caught[1] += 1
    out['range_check'].update({f'{k}_flagged': v for k, v in caught.items()},
                              false_alarm_flagged=fa_caught, missed_flagged=ms_caught,
                              logits_lost_in_hang=sorted(lost))
    (d / 'analysis.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
