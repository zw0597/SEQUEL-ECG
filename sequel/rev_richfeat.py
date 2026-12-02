"""Richer frozen TRACE representation: [state ‖ trait ‖ global token mean ‖ lead-wise token means (12×256)].
Evaluated with the same MERL-benchmark linear probes (1% / 10% / 100%). Writes runs/results/bench_trace_rich.json"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import evalkit, featcache
from eval_benchmark import TASKS, load_task
ROOT = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); dev = 'mps'
m = evalkit.load_trace('trace_main')
CACHE = f'{ROOT}/runs/feats/trace_rich'; os.makedirs(CACHE, exist_ok=True)


@torch.no_grad()
def rich(ds, leads):
    p = f'{CACHE}/{ds}_{"-".join(map(str, leads))}.npy'
    if os.path.exists(p): return np.load(p)
    X = featcache.load_x(ds); li = torch.tensor(leads, device=dev); out = []
    for s in range(0, len(X), 256):
        x = torch.from_numpy(np.asarray(X[s:s + 256])[:, leads].astype(np.float32)).to(dev)
        with torch.autocast('mps', dtype=torch.bfloat16):
            o = m.enc(x, li)
        tok = o['tok'].float()                                         # (B, L, NT, d)
        lead_mean = torch.zeros(x.shape[0], 12, tok.shape[-1], device=dev); lead_mean[:, li] = tok.mean(2)
        out.append(torch.cat([o['state'].float(), o['trait'].float(), tok.mean((1, 2)), lead_mean.flatten(1)], 1).cpu())
    F = torch.cat(out).numpy().astype(np.float32); np.save(p, F); return F


outp = f'{ROOT}/runs/results/bench_trace_rich.json'
res = json.load(open(outp)) if os.path.exists(outp) else {}
for task in TASKS:
    ds, cols, sp = load_task(task); (itr, ytr), (iva, yva), (ite, yte) = sp['train'], sp['val'], sp['test']
    for cfg, leads in [('12', list(range(12))), ('I', [0])]:
        F = rich(ds, leads)
        for frac in [0.01, 0.1, 1.0]:
            k = f'{task}|{cfg}|lp{frac}'
            if k in res: continue
            vals = []
            for seed in ([0] if frac == 1.0 else [0, 1, 2]):
                r = np.random.default_rng(seed); sel = r.choice(len(itr), max(int(round(len(itr) * frac)), 1), replace=False)
                vals.append(evalkit.macro_auc(yte, evalkit.linear_probe(F[itr[sel]], ytr[sel], F[iva], yva, F[ite], Cs=(0.0003, 0.001, 0.01, 0.1))))
            res[k] = {'auc': float(np.mean(vals)), 'sd': float(np.std(vals)), 'runs': vals}
            print(k, round(res[k]['auc'], 4), flush=True); json.dump(res, open(outp, 'w'), indent=1)
print('DONE')
