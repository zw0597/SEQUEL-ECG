"""Model size and single-ECG CPU latency (batch 1, 12-lead, 10 s; median of 50 runs after 5 warm-up, 4 CPU threads).
Writes runs/results/rev_efficiency.json"""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
torch.set_num_threads(4)
import baselines, evalkit
baselines.DEV = 'cpu'
ROOT = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); out = {}


def bench(fn):
    for _ in range(5): fn()
    ts = []
    for _ in range(50):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)


with torch.no_grad():
    tr = evalkit.load_trace('trace_main', dev='cpu')
    x = torch.randn(1, 12, 1000); li = torch.arange(12)
    out['TRACE'] = dict(params_M=sum(p.numel() for p in tr.enc.parameters()) / 1e6, ms=bench(lambda: tr.enc(x, li)),
                        ms_lead_I=bench(lambda: tr.enc(x[:, :1], li[:1])), input='any lead subset, 100 Hz, 10 s')
    f = baselines._founder(12); x5 = torch.randn(1, 12, 5000)
    out['ECGFounder'] = dict(params_M=sum(p.numel() for p in f.parameters()) / 1e6, ms=bench(lambda: f(x5)), input='12 leads, 500 Hz, 10 s')
    mr = baselines._merl()
    out['MERL'] = dict(params_M=sum(p.numel() for p in mr.parameters()) / 1e6, ms=bench(lambda: mr(x5)), input='12 leads, 500 Hz, 10 s')
    hb = baselines._hubert().to('cpu'); xh = torch.randn(1, 6000)
    out['HuBERT-ECG'] = dict(params_M=sum(p.numel() for p in hb.parameters()) / 1e6, ms=2 * bench(lambda: hb(xh)), input='12 leads, 100 Hz, 2 x 5 s')
for k, v in out.items(): print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()}, flush=True)
json.dump(out, open(f'{ROOT}/runs/results/rev_efficiency.json', 'w'), indent=1)
