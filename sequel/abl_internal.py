"""Ablations on the large internal cohorts (held-out MIMIC): pooled novelty (12-lead and current lead I vs prior 12-lead),
label-free new-finding detection by the change head, and 1-year incident AF; paired bootstrap of each variant vs abl_full.
Writes runs/results/ablation_internal.json and paper/tables/tableS_ablation_internal.md"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from eval_internal import eval_index, get_feats, cv_auc, change_logits, NOVELTY, ROOT
from tasks_mimic import CHANGE_TARGETS
from stats_tests import boot_delta, holm
from sklearn.metrics import roc_auc_score

VARS = ['full', 'no_serial', 'no_trait', 'hard_clip', 'no_distill']
SUF = sys.argv[1] if len(sys.argv) > 1 else ''
u, inc, incs, ser = eval_index(); pos = {v: i for i, v in enumerate(u)}
ic = np.array([pos[i] for i in ser.idx]); ip = np.array([pos[i] for i in ser.prev])
vocab = json.load(open(f'{ROOT}/data/proc/text/vocab.json'))['concepts']
rows = []
for j, X_ in enumerate(NOVELTY):
    rows += [(r, j) for r in np.where(ser['cur_' + X_].values)[0]]
rr = np.array([r[0] for r in rows]); jj = np.array([r[1] for r in rows])
yy = np.array([ser['new_' + NOVELTY[j]].values[r] for r, j in rows]).astype(int); gg = ser.subject_id.values[rr]; oh = np.eye(len(NOVELTY))[jj]
ii = [pos[i] for i in inc.idx]; ya = inc.y.values; ga = inc.subject_id.values
P = {}; out = {}
for v in VARS:
    tag = f'trace:abl_{v}{SUF}'; F12 = get_feats(tag, '12', u); FI = get_feats(tag, 'I', u)
    for cfg, FC in [('12', F12), ('I', FI)]:
        _, H = change_logits(tag, FC['state'][ic[rr]], F12['state'][ip[rr]], ser.dt.values[rr])
        P[(v, f'novelty_{cfg}')] = cv_auc(np.concatenate([FC['f'][ic[rr]], F12['f'][ip[rr]], H, oh], 1), yy, gg)
        out[f'{v}|novelty_{cfg}'] = float(roc_auc_score(yy, P[(v, f'novelty_{cfg}')]))
    zl, _ = change_logits(tag, F12['state'][ic], F12['state'][ip], ser.dt.values)
    out[f'{v}|newX_head'] = float(np.mean([roc_auc_score(ser['new_' + x].values[~ser['prev_' + x].values], zl[~ser['prev_' + x].values, vocab.index(x)])
                                            for x in CHANGE_TARGETS if ser['new_' + x].values[~ser['prev_' + x].values].sum() >= 20]))
    P[(v, 'incAF')] = cv_auc(F12['f'][ii], ya, ga); out[f'{v}|incAF'] = float(roc_auc_score(ya, P[(v, 'incAF')]))
    P[(v, 'incAF10')] = np.mean([roc_auc_score(ya, cv_auc(F12['f'][ii], ya, ga, 10, seed=s)) for s in range(5)]); out[f'{v}|incAF_npos10'] = float(P[(v, 'incAF10')])
    print(v, {k.split('|')[1]: round(x, 4) for k, x in out.items() if k.startswith(v + '|')}, flush=True)
fam = []
for v in VARS[1:]:
    for t, y_, g_ in [('novelty_12', yy, gg), ('novelty_I', yy, gg), ('incAF', ya, ga)]:
        fam.append((f'full-{v}|{t}', boot_delta(y_, P[('full', t)], P[(v, t)], g_)))
adj = holm(np.array([d['p'] for _, d in fam]))
for (k, d), a in zip(fam, adj): d['p_holm'] = float(a); out[k] = d; print(k, {kk: round(vv, 4) for kk, vv in d.items()}, flush=True)
json.dump(out, open(f'{ROOT}/runs/results/ablation_internal{SUF}.json', 'w'), indent=1)
T = pd.DataFrame([{'Variant': v, 'Novelty 12-lead (pooled AUROC)': f"{out[f'{v}|novelty_12']:.3f}", 'Novelty lead I vs prior 12-lead': f"{out[f'{v}|novelty_I']:.3f}",
                   'New-finding detection, change head (no labels)': f"{out[f'{v}|newX_head']:.3f}", 'Incident AF, all labels': f"{out[f'{v}|incAF']:.3f}",
                   'Incident AF, 10 positives': f"{out[f'{v}|incAF_npos10']:.3f}",
                   **({} if v == 'full' else {f'Δ full−variant ({t})': f"{out[f'full-{v}|{t}']['delta']:+.3f} (p_Holm={out[f'full-{v}|{t}']['p_holm']:.3f})" for t in ['novelty_12', 'novelty_I', 'incAF']})}
                  for v in VARS])
open(f'{ROOT}/paper/tables/tableS_ablation_internal{SUF}.md', 'w').write(T.to_markdown(index=False))
