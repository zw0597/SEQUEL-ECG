"""Complementarity on one-year incident AF (held-out MIMIC, patient-level 5-fold CV): ECGFounder vs [ECGFounder ‖ TRACE],
all labels and 10/100 training positives (5 seeds). Paired patient-cluster bootstrap for the all-label difference.
Writes runs/results/rev_fusion_inc.json."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sklearn.metrics import roc_auc_score
from eval_internal import eval_index, get_feats, cv_auc
ROOT = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); outp = f'{ROOT}/runs/results/rev_fusion_inc.json'
u, inc, _, _ = eval_index(); pos = {v: i for i, v in enumerate(u)}; ii = [pos[i] for i in inc.idx]
y = inc.y.values; g = inc.subject_id.values
Fe = get_feats('ecgfounder12', '12', u)['f'][ii]; Ft = get_feats('trace:trace_main', '12', u)['f'][ii]
V = {'ecgfounder': Fe, 'trace': Ft, 'fusion': np.concatenate([Fe, Ft], 1)}
for npos in [10, 100, None]:
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    P0 = {}
    for vn, X in V.items():
        k = f'incAF|{vn}|npos{npos}'
        if k in res and npos is not None: continue
        seeds = [0] if npos is None else [0, 1, 2, 3, 4]
        Ps = [cv_auc(X, y, g, npos, seed=s) for s in seeds]; a = [roc_auc_score(y, p) for p in Ps]
        res[k] = dict(auc=float(np.mean(a)), sd=float(np.std(a)), runs=a); P0[vn] = Ps[0]
        print(k, round(res[k]['auc'], 4), flush=True); json.dump(res, open(outp, 'w'), indent=1)
    if npos is None:
        ug = np.unique(g); gi = {v: np.where(g == v)[0] for v in ug}; rng = np.random.default_rng(0)
        for other in ['ecgfounder', 'trace']:
            d = []
            for _ in range(2000):
                b = np.concatenate([gi[v] for v in rng.choice(ug, len(ug))])
                d.append(roc_auc_score(y[b], P0['fusion'][b]) - roc_auc_score(y[b], P0[other][b]))
            d = np.array(d); res[f'incAF|fusion-{other}|all'] = dict(delta=float(roc_auc_score(y, P0['fusion']) - roc_auc_score(y, P0[other])),
                lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / 2000)))
            print(other, res[f'incAF|fusion-{other}|all'], flush=True)
        json.dump(res, open(outp, 'w'), indent=1)
print('DONE')
