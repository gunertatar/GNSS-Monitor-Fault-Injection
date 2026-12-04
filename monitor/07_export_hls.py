"""Day 2-3: test vectors for the HLS kernel / ARM reference / board runs.

For one integer model (models/int8_<fold>_seed<k>.npz) and one scenario, writes
  params.bin    int32 parameter blob in the layout of hls/gnss_monitor/gnss_monitor.h
  stream.bin    int32 accumulation records [(emit << 8) | chan, relp_q, I[41], Q[41]], all GPS channels
                interleaved in receiver-time order (as a receiver would deliver them)
  expected.bin  int32 logits of the golden model (scripts/06_int8.py QNet) in emission order
  meta.json     counts, model, scenario, and the window (txid, t_end) of every expected logit
The emit flag marks the accumulations that end a valid window under the rules of 03_build_dataset.py,
so the kernel's outputs must equal the golden logits bit for bit.
usage: ACT_BITS=16 python 07_export_hls.py <model_tag> <fold> <seed> <scenario> <out_dir> [max_records]
       (model file models/<model_tag>_<fold>_seed<seed>.npz, e.g. model_tag = w8a16ptq; ACT_BITS must match)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


q8 = _mod('q8', '06_int8.py')
bd = q8.bd
tb = q8.tb


def param_blob(p):
    parts = [p['w0'].ravel(), p['b0'].ravel(), p['w1'].ravel(), p['b1'].ravel(), p['w2'].ravel(), p['b2'].ravel(),
             p['w3h'].ravel(), p['w3r'].ravel(), p['b3'].ravel(), p['w4'].ravel(), p['b4'].ravel(),
             np.array([p['sh0'], p['sh1'], p['sh2'], p['al_h'], p['al_r'], p['sh3']])]
    blob = np.concatenate([np.asarray(x, dtype=np.int64).ravel() for x in parts])
    assert blob.min() >= -2 ** 31 and blob.max() < 2 ** 31
    assert len(blob) == 16 * 20 * 5 + 16 + 2 * (16 * 16 * 5 + 16) + 32 * 176 + 32 * 10 + 32 + 32 + 1 + 6
    return blob.astype(np.int32)


def main(tag, fold, seed, sc, out, max_records=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pz = np.load(tb.ROOT / 'models' / f'{tag}_{fold}_seed{seed}.npz')
    p = {k: (pz[k] if pz[k].ndim else int(pz[k])) for k in pz.files}
    blob = param_blob(p)
    blob.tofile(out / 'params.bin')
    Xq = np.load(tb.ROOT / 'results' / f'06_int_features_{sc}.npz')['Xq']
    golden = q8.QNet(p).forward(Xq)                         # 03 window order
    ref = np.load(tb.ROOT / 'results' / f'03_dataset_{sc}.npz')
    d = tb.load_iqtaps(sc)
    gps = d['sigtype'] == tb.GPS_L1_CA
    txs = np.unique(d['txid'][gps])
    recs, rec_t, win_keys = [], [], []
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
    assert wi == len(golden)
    R = np.concatenate(recs)
    TW = np.concatenate(rec_t)
    order = np.argsort(TW[:, 0], kind='stable')              # receiver-time interleaving of channels
    R, TW = R[order], TW[order]
    if max_records:
        R, TW = R[:max_records], TW[:max_records]
    assert np.abs(R[:, 2:]).max() < 2 ** 31
    R.astype(np.int32).tofile(out / 'stream.bin')
    widx = TW[:, 1].astype(np.int64)
    widx = widx[widx >= 0]
    golden[widx].astype(np.int32).tofile(out / 'expected.bin')
    meta = dict(model=tag, act_bits=q8.ACT_BITS, fold=fold, seed=seed, scenario=sc, n_records=int(len(R)), n_expected=int(len(widx)),
                n_channels=int(len(txs)), params_words=int(len(blob)),
                expected_windows=[[int(ref['txid'][i]), float(ref['t_end'][i])] for i in widx[:50]])
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'{sc}: {len(R)} records, {len(widx)} expected logits, params {len(blob)} words -> {out}')


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), a[3], a[4], int(a[5]) if len(a) > 5 else None)
