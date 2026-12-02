"""Fairness check: comparators on NATIVE 500 Hz PTB-XL waveforms (records500, no 0.5 Hz high-pass, no 100 Hz bottleneck),
each with its authors' preprocessing, vs the standardised-100 Hz pipeline used in the main analysis.
Writes runs/results/rev_native500.json"""
import os, sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import baselines, evalkit
from eval_benchmark import load_task
from ecgprep import lead_index
ROOT = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work'))
D = f'{ROOT}/data/raw/ptbxl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3'
cache = f'{ROOT}/data/proc/ptbxl/x500.npy'
if not os.path.exists(cache):
    import wfdb
    m = pd.read_parquet(f'{ROOT}/data/proc/ptbxl/meta.parquet')
    X = np.lib.format.open_memmap(cache, mode='w+', dtype=np.float16, shape=(len(m), 12, 5000))
    for i, f in enumerate(m.filename_hr):
        r = wfdb.rdrecord(f'{D}/{f}'); x = np.nan_to_num(r.p_signal.T[:, :5000]); out = np.zeros((12, 5000), np.float32)
        for k, j in enumerate(lead_index(r.sig_name)):
            if j is not None: out[j] = x[k]
        X[i] = out
        if i % 5000 == 0: print(i, flush=True)
    X.flush()
X = np.load(cache, mmap_mode='r')


@torch.no_grad()
def feats_native(name, leads=list(range(12)), bs=128):
    m = baselines._cache.get(name) or {'ecgfounder12': lambda: baselines._founder(12), 'merl_res18': baselines._merl}[name]()
    baselines._cache[name] = m; out = []
    from scipy.signal import iirnotch, filtfilt, butter
    for s in range(0, len(X), bs):
        x = np.asarray(X[s:s + bs]).astype(np.float64); xm = np.zeros_like(x); xm[:, leads] = x[:, leads]
        if name == 'ecgfounder12':     # authors' filter_bandpass: 50 Hz notch + 0.67-40 Hz band-pass at 500 Hz, then z-score
            b, a = iirnotch(50, 30, 500); xm = filtfilt(b, a, xm, axis=2)
            b, a = butter(4, [0.67, 40], btype='bandpass', fs=500); xm = filtfilt(b, a, xm, axis=2)
            xm = (xm - xm.mean((1, 2), keepdims=True)) / (xm.std((1, 2), keepdims=True) + 1e-8)
            _, f = m(torch.from_numpy(xm).float().to(baselines.DEV)); out.append(f.cpu())
        else:                          # MERL: raw 500 Hz record min-max to [0, 1]
            mn, mx = xm.min((1, 2), keepdims=True), xm.max((1, 2), keepdims=True); xm = (xm - mn) / (mx - mn + 1e-8)
            out.append(m(torch.from_numpy(xm).float().to(baselines.DEV)).mean(-1).cpu())
    return torch.cat(out).numpy()


res = {}
for name in ['ecgfounder12', 'merl_res18']:
    F = feats_native(name)
    std = json.load(open(f'{ROOT}/runs/results/bench_{name}_feat.json'))
    for task in ['ptbxl_super', 'ptbxl_sub', 'ptbxl_form', 'ptbxl_rhythm']:
        ds, cols, sp = load_task(task); (itr, ytr), (iva, yva), (ite, yte) = sp['train'], sp['val'], sp['test']
        for frac in [0.01, 1.0]:
            vals = []
            for seed in ([0] if frac == 1.0 else [0, 1, 2]):
                r = np.random.default_rng(seed); sel = r.choice(len(itr), max(int(round(len(itr) * frac)), 1), replace=False)
                vals.append(evalkit.macro_auc(yte, evalkit.linear_probe(F[itr[sel]], ytr[sel], F[iva], yva, F[ite])))
            res[f'{name}|{task}|lp{frac}'] = dict(native500=float(np.mean(vals)), standardised100=std[f'{task}|12|lp{frac}']['auc'])
            print(name, task, frac, res[f'{name}|{task}|lp{frac}'], flush=True)
json.dump(res, open(f'{ROOT}/runs/results/rev_native500.json', 'w'), indent=1)
print('DONE')
