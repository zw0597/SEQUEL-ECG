"""Figure 6: explaining the serial-change head on held-out pairs.
For new atrial fibrillation, new LBBB and new acute MI/ST elevation: one correctly identified held-out pair each (the positive
pair with the highest change-head logit among pairs <=180 d apart). Integrated gradients (32 steps, zero baseline) of the
change-head logit for the finding w.r.t. the CURRENT ECG; per-lead attribution share and time profile; top-3 predicted new
findings with probabilities. Also reports, over ALL positive pairs, the mean per-lead attribution share (population-level).
Writes paper/figs/fig6_explain.{pdf,png} and runs/results/rev_explain.json"""
import os, sys, json, numpy as np, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from evalkit import load_trace, ROOT
from eval_internal import eval_index
dev = 'mps'
m = load_trace('trace_main'); m.eval()
voc = json.load(open(f'{ROOT}/data/proc/text/vocab.json'))['concepts']; vi = {n: i for i, n in enumerate(voc)}
X = np.load(f'{ROOT}/data/proc/mimic/x.npy', mmap_mode='r')
_, _, _, ser = eval_index(); ser = ser[ser.split == 'test'].reset_index(drop=True)
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
li = torch.arange(12, device=dev)
NICE = {'atrial_fibrillation': 'new atrial fibrillation', 'lbbb': 'new LBBB', 'acute_mi_stemi': 'new acute MI/STEMI'}
_UP = {'lbbb': 'LBBB', 'rbbb': 'RBBB', 'ecg': 'ECG', 'mi': 'MI', 'stemi': 'STEMI', 'st': 'ST', 't': 'T', 'av': 'AV', 'lvh': 'LVH', 'qt': 'QT', 'pvc': 'PVC', 'pac': 'PAC', 'svt': 'SVT'}
def pretty(c):
    w = [_UP.get(x, x) for x in c.split('_')]; s_ = ' '.join(w).replace('ST T', 'ST–T').replace('MI STEMI', 'MI/STEMI')
    return s_[0].upper() + s_[1:]


def tens(ix): return torch.tensor(np.asarray(X[ix]).astype(np.float32), device=dev)


@torch.no_grad()
def logits(cur, prev, dt):
    sc = m.enc(tens(cur), li)['state']; sp = m.enc(tens(prev), li)['state']
    n, r, a, _ = m.change(sc, sp, torch.tensor(dt, dtype=torch.float32, device=dev))
    return n.float().cpu().numpy()


def ig(cur, prev, dt, k, steps=32):
    xc = tens([cur]); xp = tens([prev])
    with torch.no_grad(): sp = m.enc(xp, li)['state']
    tot = torch.zeros_like(xc)
    for a in torch.linspace(1 / steps, 1, steps, device=dev):
        x = (a * xc).requires_grad_(True)
        n, _, _, _ = m.change(m.enc(x, li)['state'], sp, torch.tensor([dt], dtype=torch.float32, device=dev))
        n[0, k].backward(); tot += x.grad
    return (xc * tot / steps)[0].detach().cpu().numpy()


res = {}; examples = []
PLOT_ONLY = len(sys.argv) > 1 and sys.argv[1] == 'plot'
if PLOT_ONLY:
    Z = np.load(f'{ROOT}/runs/results/rev_explain_arrays.npz'); J = json.load(open(f'{ROOT}/runs/results/rev_explain.json'))
    for X_ in ['atrial_fibrillation', 'lbbb', 'acute_mi_stemi']:
        ids = Z[X_ + '_ids']; best = {'idx': int(ids[0]), 'prev': int(ids[1]), 'dt': float(ids[2])}
        examples.append((X_, best, Z[X_ + '_A'], [tuple(v) for v in J[X_]['top3']], (Z[X_ + '_share'], Z[X_ + '_share_sd']))); res[X_] = J[X_]
for X_ in ([] if PLOT_ONLY else ['atrial_fibrillation', 'lbbb', 'acute_mi_stemi']):
    k = vi[X_]
    posi = ser[(ser['new_' + X_]) & (ser.dt <= 180)]
    L = np.concatenate([logits(posi.idx.values[i:i + 512], posi.prev.values[i:i + 512], posi.dt.values[i:i + 512])[:, k] for i in range(0, len(posi), 512)])
    best = posi.iloc[int(np.argmax(L))]
    A = ig(int(best['idx']), int(best['prev']), float(best['dt']), k)
    lg = logits([int(best['idx'])], [int(best['prev'])], [float(best['dt'])])[0]; prob = 1 / (1 + np.exp(-lg))
    top = [(voc[j], float(prob[j])) for j in np.argsort(-prob)[:3]]
    # population-level lead attribution (up to 200 positives)
    share = []
    for _, r in posi.sample(min(200, len(posi)), random_state=0).iterrows():
        a = np.abs(ig(int(r['idx']), int(r['prev']), float(r['dt']), k, steps=16)).sum(1); share.append(a / a.sum())
    share_all = np.array(share); share = share_all.mean(0); share_sd = share_all.std(0)
    res[X_] = dict(idx=int(best['idx']), prev=int(best['prev']), dt=float(best['dt']), top3=top, lead_share=[float(s) for s in share], lead_share_sd=[float(s) for s in share_sd], n_pos=int(len(posi)))
    examples.append((X_, best, A, top, (share, share_sd)))
    print(X_, 'dt', round(float(best['dt']), 1), 'top3', [(a, round(b, 3)) for a, b in top], 'lead share max', LEADS[int(np.argmax(share[0] if isinstance(share, tuple) else share))], flush=True)

if not PLOT_ONLY: np.savez(f'{ROOT}/runs/results/rev_explain_arrays.npz', **{f'{e[0]}_A': e[2] for e in examples}, **{f'{e[0]}_share': e[4][0] for e in examples}, **{f'{e[0]}_share_sd': e[4][1] for e in examples},
         **{f'{e[0]}_ids': np.array([int(e[1]['idx']), int(e[1]['prev']), float(e[1]['dt'])]) for e in examples})
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.4), gridspec_kw=dict(width_ratios=[1.0, 1.45, 0.75], hspace=0.75, wspace=0.32))
tt = np.arange(1000) / 100
for r_, (X_, best, A, top, share) in enumerate(examples):
    lead = int(np.argmax(np.abs(A).sum(1)))
    prior, cur = np.asarray(X[int(best['prev'])], np.float32), np.asarray(X[int(best['idx'])], np.float32)
    ax = axs[r_, 0]; ax.plot(tt, prior[lead], color='#6b7280', lw=0.6); ax.set_title(f'{"abc"[r_]}  Prior ECG, lead {LEADS[lead]} (Δt {best["dt"]:.0f} d)', loc='left', fontsize=7)
    ax.set_ylabel('mV'); ax.set_xlim(0, 10); ax.set_xticks(range(0, 11, 2))
    ax = axs[r_, 1]; sal = np.convolve(np.abs(A[lead]), np.ones(25) / 25, mode='same'); sal = sal / (sal.max() + 1e-9)
    ax.fill_between(tt, cur[lead].min() - 0.1, cur[lead].max() + 0.1, where=sal > 0.35, color='#fdba74', alpha=0.5, lw=0, step='mid')
    ax.plot(tt, cur[lead], color='#111827', lw=0.6); ax.set_xlim(0, 10)
    ax.set_title(f'Current ECG, lead {LEADS[lead]}; attribution for {NICE[X_]}', loc='left', fontsize=7)
    ax.text(0.0, -0.30 if r_ < 2 else -0.45, 'Top predicted new findings: ' + '; '.join(f'{pretty(a)} ({b:.2f})' for a, b in top), transform=ax.transAxes, fontsize=5.6, color='#c2410c')
    sh, sd = share; ax = axs[r_, 2]; ax.errorbar(range(12), sh, yerr=sd, fmt='o', color='#c2410c', ms=3, lw=0.7, capsize=1.2); ax.axhline(1 / 12, color='#9ca3af', ls=':', lw=0.6)
    ax.set_xticks(range(12)); ax.set_xticklabels(LEADS, fontsize=5.5, rotation=90)
    ax.set_ylim(0, None); ax.set_ylabel('Attribution share', fontsize=6)
    if r_ == 0: ax.set_title('Lead share (200 positives)', fontsize=7)
for a in axs[-1, :2]: a.set_xlabel('Time (s)')
fig.savefig(f'{ROOT}/paper/figs/fig6_explain.pdf', bbox_inches='tight'); fig.savefig(f'{ROOT}/paper/figs/fig6_explain.png', dpi=300, bbox_inches='tight')
json.dump(res, open(f'{ROOT}/runs/results/rev_explain.json', 'w'), indent=1); print('DONE')
