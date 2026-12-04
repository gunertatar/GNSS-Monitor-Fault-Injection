"""Board input vectors for the PYNQ-Z1 runs (fault-free baseline and parameter-fault validation).

The record stream depends only on the scenario, the parameter image only on the model, so they are
written separately:
  vectors/streams/<sc>.bin        int32 records [(emit << 8) | chan, relp_q, I[41], Q[41]], all GPS
                                  channels interleaved in receiver-time order (as a receiver delivers them)
  vectors/streams/<sc>_widx.npy   int64, for every emitted logit (in emission order) the index of its
                                  window in results/03_dataset_<sc>.npz (the order used by the host models)
  vectors/params/<model>.bin      int32 parameter image in the layout of gnss_monitor.h (10 231 words)
  vectors/expected/<model>_<sc>.bin  int32 golden logits (06_int8.py QNet, ACT_BITS=16) in emission order
The emission rule is that of 03_build_dataset.py, the same as in 07_export_hls.py; the assertions below
check that the emitted windows are exactly the windows of the dataset file.
usage: python 02_board_vectors.py
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ['ACT_BITS'] = '16'
import os
GNSS = Path(os.environ.get('GNSS_ROOT', Path(__file__).resolve().parents[1]))   # holds results/ of the monitor pipeline
MON = Path(__file__).resolve().parents[1] / 'monitor'
OUT = Path(__file__).resolve().parents[1] / 'experiments' / 'pynqz1_hls' / 'vectors'
sys.path.insert(0, str(MON))


def _mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, MON / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


q8 = _mod('q8', '06_int8.py')
ex = _mod('ex', '07_export_hls.py')
bd, tb = q8.bd, q8.tb
SCEN = ['cleanStatic', 'ds2', 'ds3', 'ds7']
MODELS = [f'w8a16ptq_{f}_seed{s}' for f in ('ds2', 'ds3', 'ds7') for s in (0, 1, 2)]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def stream(sc):
    ref = np.load(GNSS / 'results' / f'03_dataset_{sc}.npz')
    d = tb.load_iqtaps(sc)
    gps = d['sigtype'] == tb.GPS_L1_CA
    txs = np.unique(d['txid'][gps])
    recs, rec_t = [], []
    wi = 0
    for ci, tx in enumerate(txs):
        m = gps & (d['txid'] == tx)
        t = d['t'][m]
        o = np.argsort(t)
        t = t[o]
        I, Q = d['I'][m][o].astype(np.int64), d['Q'][m][o].astype(np.int64)
        _, _, pw = bd.channel_features(I, Q)
        relp = np.log10(pw / bd.running_ref(pw)).astype(np.float32)
        rq = q8.quant_relp(np.nan_to_num(relp, nan=0.0)).astype(np.int64)
        emit = np.zeros(len(t), bool)
        for e in range(bd.W - 1, len(t), bd.STRIDE):
            s = e - bd.W + 1
            if np.isnan(relp[s:e + 1]).any() or np.max(np.diff(t[s:e + 1])) > 0.0105:
                continue
            emit[e] = True
        ne = int(emit.sum())
        assert np.array_equal(ref['txid'][wi:wi + ne], np.full(ne, tx)) and np.allclose(ref['t_end'][wi:wi + ne], t[emit])
        win_index = np.full(len(t), -1)
        win_index[emit] = np.arange(wi, wi + ne)
        wi += ne
        r = np.zeros((len(t), 84), np.int64)
        r[:, 0] = (emit.astype(np.int64) << 8) | ci
        r[:, 1] = rq
        r[:, 2:43] = I
        r[:, 43:84] = Q
        recs.append(r)
        rec_t.append(np.stack([t, win_index], 1))
    assert wi == len(ref['t_end'])
    R, TW = np.concatenate(recs), np.concatenate(rec_t)
    order = np.argsort(TW[:, 0], kind='stable')
    R, TW = R[order], TW[order]
    assert np.abs(R[:, 2:]).max() < 2 ** 31
    widx = TW[:, 1].astype(np.int64)
    widx = widx[widx >= 0]
    assert np.array_equal(np.sort(widx), np.arange(wi))
    return R.astype(np.int32), widx, len(txs)


def main():
    for sub in ('streams', 'params', 'expected'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    man = {'streams': {}, 'params': {}, 'expected': {}}
    P = {}
    for m in MODELS:
        pz = np.load(GNSS / 'models' / f'{m}.npz')
        P[m] = {k: (pz[k] if pz[k].ndim else int(pz[k])) for k in pz.files}
        f = OUT / 'params' / f'{m}.bin'
        ex.param_blob(P[m]).tofile(f)
        man['params'][m] = dict(words=int(f.stat().st_size // 4), md5=md5(f))
    for sc in SCEN:
        R, widx, nch = stream(sc)
        f = OUT / 'streams' / f'{sc}.bin'
        R.tofile(f)
        np.save(OUT / 'streams' / f'{sc}_widx.npy', widx)
        man['streams'][sc] = dict(records=int(len(R)), logits=int(len(widx)), channels=nch, md5=md5(f))
        Xq = np.load(GNSS / 'results' / f'06_int_features_{sc}.npz')['Xq']
        for m in MODELS:
            g = q8.QNet(P[m]).forward(Xq)[widx].astype(np.int32)
            f = OUT / 'expected' / f'{m}_{sc}.bin'
            g.tofile(f)
            man['expected'][f'{m}_{sc}'] = dict(logits=int(len(g)), md5=md5(f))
        print(sc, man['streams'][sc], flush=True)
    (OUT / 'manifest.json').write_text(json.dumps(man, indent=1))


if __name__ == '__main__':
    main()
