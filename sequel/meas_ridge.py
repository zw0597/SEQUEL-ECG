"""Same-protocol interval estimation for TRACE: ridge regression on frozen features (patient-level 5-fold), as for baselines."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from eval_internal import eval_index, get_feats, ROOT
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
model = sys.argv[1]; cfgs = sys.argv[2].split(',')
outp = f'{ROOT}/runs/results/internal_{model.replace(":", "_")}.json'; res = json.load(open(outp))
u, inc, incs, ser = eval_index(); pos = {v: i for i, v in enumerate(u)}
D = np.load(f'{ROOT}/data/proc/mimic/derived.npz')
mz, mm, mu, sd = D['meas'][ser.idx.values], D['meas_mask'][ser.idx.values], D['meas_mu'], D['meas_sd']
ic = np.array([pos[i] for i in ser.idx])
for cfg in cfgs:
    Fc = get_feats(model, cfg, u)
    for j, name in enumerate(['rr', 'pr', 'qrs', 'qt', 'qtc']):
        ok = mm[:, j]; yt = mz[ok, j] * sd[j] + mu[j]; Xf = Fc['f'][ic[ok]]; pred = np.zeros(ok.sum()); gg = ser.subject_id.values[ok]
        for tr, te in GroupKFold(5).split(Xf, yt, gg):
            s_ = StandardScaler().fit(Xf[tr]); pred[te] = Ridge(10.0).fit(s_.transform(Xf[tr]), yt[tr]).predict(s_.transform(Xf[te]))
        res[f'measridge|{cfg}|{name}'] = dict(mae=float(np.mean(np.abs(pred - yt))), r=float(np.corrcoef(pred, yt)[0, 1]), n=int(ok.sum()))
        print(cfg, name, round(res[f'measridge|{cfg}|{name}']['mae'], 1), 'head:', round(res[f'meas|{cfg}|{name}']['mae'], 1), flush=True)
json.dump(res, open(outp, 'w'), indent=1)
