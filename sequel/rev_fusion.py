"""Complementarity test: linear probes on [ECGFounder features ‖ TRACE state+trait] vs ECGFounder alone, MERL benchmark
splits (1/10/100%, 12-lead and lead I). Paired bootstrap of the 100% difference (test-set resampling, B=1000).
Writes runs/results/rev_fusion.json"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import evalkit
from eval_benchmark import TASKS, load_task, features
ROOT = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); outp = f'{ROOT}/runs/results/rev_fusion.json'
res = json.load(open(outp)) if os.path.exists(outp) else {}
for task in TASKS:
    ds, cols, sp = load_task(task); (itr, ytr), (iva, yva), (ite, yte) = sp['train'], sp['val'], sp['test']
    for cfg in ['12', 'I']:
        Fe = features('ecgfounder12', ds, cfg, 'state+trait'); Ft = features('trace:trace_main', ds, cfg, 'state+trait')
        F = np.concatenate([Fe, Ft], 1).astype(np.float32)
        for frac in [0.01, 0.1, 1.0]:
            k = f'{task}|{cfg}|lp{frac}'
            if k in res: continue
            vals = []
            for seed in ([0] if frac == 1.0 else [0, 1, 2]):
                r = np.random.default_rng(seed); sel = r.choice(len(itr), max(int(round(len(itr) * frac)), 1), replace=False)
                P = evalkit.linear_probe(F[itr[sel]], ytr[sel], F[iva], yva, F[ite]); vals.append(evalkit.macro_auc(yte, P))
            res[k] = {'auc': float(np.mean(vals)), 'sd': float(np.std(vals)), 'runs': vals}
            if frac == 1.0:
                pe = f'{ROOT}/runs/results/pred_ecgfounder12_feat_{task}_{cfg}.npy'
                if os.path.exists(pe):
                    Pe = np.load(pe); rng = np.random.default_rng(0); d = []
                    for _ in range(1000):
                        b = rng.integers(0, len(yte), len(yte)); d.append(evalkit.macro_auc(yte[b], P[b]) - evalkit.macro_auc(yte[b], Pe[b]))
                    d = np.array(d); res[k].update(delta=float(vals[0] - evalkit.macro_auc(yte, Pe)), lo=float(np.nanpercentile(d, 2.5)),
                                                   hi=float(np.nanpercentile(d, 97.5)), p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / 1000)))
            print(k, {a: round(b, 4) for a, b in res[k].items() if a != 'runs'}, flush=True); json.dump(res, open(outp, 'w'), indent=1)
print('DONE')
