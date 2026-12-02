"""Revision analyses on held-out MIMIC cohorts (reviewer-anticipated questions).
 (1) Incident AF clinical utility: calibration (Platt within CV folds is already in probabilities from balanced LR -> we recalibrate
     with isotonic-free Platt on out-of-fold scores), decision curve (net benefit), operating points (sens/spec/PPV/NPV at
     specificity 0.80 and 0.90).
 (2) Incident AF sensitivity analyses: horizons 180 d and 730 d; 30-day washout (events within 30 d excluded); index ECGs
     restricted to patients with >=2 later ECGs.
 (3) Serial novelty with conventional interval measurements (prior, current, delta of RR/PR/QRS/QT/QTc/axes) vs TRACE, and
     measurements + TRACE.
Writes runs/results/rev_internal.json"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from eval_internal import eval_index, get_feats, cv_auc, change_logits, NOVELTY, ROOT
from stats_tests import boot_delta
from mimic_data import load_mimic
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
import featcache

MODELS = {'TRACE': 'trace:trace_main', 'ECGFounder': 'ecgfounder12', 'MERL': 'merl_res18', 'HuBERT-ECG': 'hubert_base'}
out = {}
D = load_mimic(); meta = D['meta']; C = D['concepts']
voc = json.load(open(f'{ROOT}/data/proc/text/vocab.json'))['concepts']; ci = {n: i for i, n in enumerate(voc)}
af = C[:, ci['atrial_fibrillation']] | C[:, ci['atrial_flutter']]
sr = C[:, ci['sinus_rhythm']] | C[:, ci['sinus_bradycardia']] | C[:, ci['sinus_tachycardia']] | C[:, ci['sinus_arrhythmia']]
good, t, subj, split = D['good'], D['tdays'], D['subj'], meta.split.values


def cohort(horizon=365, washout=1, min_later=1):
    ev = np.where(np.isin(split, ['test', 'val']))[0]; starts = ev[np.r_[True, subj[ev][1:] != subj[ev][:-1]]]; rows = []
    for s in starts:
        e = s
        while e + 1 < len(subj) and subj[e + 1] == subj[s]: e += 1
        idx = np.arange(s, e + 1); prior_af = np.cumsum(af[idx]) - af[idx] > 0
        cand = [i for k, i in enumerate(idx) if sr[i] and not af[i] and not prior_af[k] and good[i]]
        if not cand: continue
        i = cand[0]; later = idx[idx > i]; dt = t[later] - t[i]
        if len(later) < min_later: continue
        early = later[(dt > 0) & (dt <= washout)]
        if washout > 1 and af[early].any(): continue          # event within washout: exclude
        win = later[(dt > washout) & (dt <= horizon)]
        if af[win].any(): y = 1
        elif (dt > horizon).any(): y = 0
        else: continue
        rows.append((i, subj[i], y))
    return pd.DataFrame(rows, columns=['idx', 'subject_id', 'y'])


def feats_for(model, idx, name):
    f = featcache.get(model, 'mimic', '12', idx=np.asarray(idx), sub=name)
    return f['feat'] if 'feat' in f else np.concatenate([f['state'], f['trait']], 1)


# ---------- (1) clinical utility on the main cohort ----------
u, inc, incs, ser = eval_index(); pos = {v: i for i, v in enumerate(u)}
ii = [pos[i] for i in inc.idx]; y = inc.y.values; g = inc.subject_id.values; prev = y.mean()
F12 = {m: get_feats(k, '12', u) for m, k in MODELS.items()}
P = {m: cv_auc(F12[m]['f'][ii], y, g) for m in MODELS}
thr = np.arange(0.02, 0.41, 0.01)
for m, p in P.items():
    # recalibrate out-of-fold scores to absolute risk (Platt; balanced-weight LR outputs are not risks)
    z = np.log(p / (1 - p + 1e-12) + 1e-12)[:, None]
    from sklearn.model_selection import StratifiedGroupKFold
    risk = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(z, y, g):
        risk[te] = LogisticRegression(C=1e6).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
    nb = [(np.mean((risk >= th) & (y == 1)) - np.mean((risk >= th) & (y == 0)) * th / (1 - th)) for th in thr]
    fpr, tpr, cut = roc_curve(y, p); ops = {}
    for spec in [0.8, 0.9]:
        k = np.where(1 - fpr >= spec)[0][-1]; pred = p >= cut[k]
        tp, fp = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(); fn, tn = (~pred & (y == 1)).sum(), (~pred & (y == 0)).sum()
        ops[f'spec{spec}'] = dict(sens=float(tp / (tp + fn)), spec=float(tn / (tn + fp)), ppv=float(tp / max(tp + fp, 1)), npv=float(tn / max(tn + fn, 1)))
    bins = np.quantile(risk, np.linspace(0, 1, 11)); b = np.clip(np.digitize(risk, bins[1:-1]), 0, 9)
    cal = [(float(risk[b == k].mean()), float(y[b == k].mean())) for k in range(10)]
    slope = LogisticRegression(C=1e6).fit(np.log(risk / (1 - risk))[:, None], y).coef_[0, 0]
    out[f'incAF_utility|{m}'] = dict(net_benefit=[float(x) for x in nb], thresholds=[float(x) for x in thr], treat_all=[float(prev - (1 - prev) * th / (1 - th)) for th in thr],
                                     operating=ops, calibration_deciles=cal, calibration_slope=float(slope), brier=float(np.mean((risk - y) ** 2)), prevalence=float(prev))
    print(m, 'ops', {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in ops.items()}, 'slope', round(slope, 3), flush=True)

# ---------- (2) sensitivity analyses of the incident-AF definition ----------
for name, kw in [('h180', dict(horizon=180)), ('h730', dict(horizon=730)), ('washout30', dict(washout=30)), ('min2later', dict(min_later=2))]:
    co = cohort(**kw); res = {'n': int(len(co)), 'pos': int(co.y.sum())}
    for m, k in MODELS.items():
        Fm = feats_for(k, co.idx.values, f'incAF_{name}')
        res[m] = float(roc_auc_score(co.y.values, cv_auc(Fm, co.y.values, co.subject_id.values)))
        res[m + '_npos10'] = float(np.mean([roc_auc_score(co.y.values, cv_auc(Fm, co.y.values, co.subject_id.values, 10, seed=s)) for s in range(5)]))
    out[f'incAF_sens|{name}'] = res; print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)

# ---------- (3) serial novelty: conventional measurements vs TRACE ----------
ic = np.array([pos[i] for i in ser.idx]); ip = np.array([pos[i] for i in ser.prev])
rows = []
for j, X_ in enumerate(NOVELTY): rows += [(r, j) for r in np.where(ser['cur_' + X_].values)[0]]
rr = np.array([r[0] for r in rows]); jj = np.array([r[1] for r in rows]); oh = np.eye(len(NOVELTY))[jj]
yy = np.array([ser['new_' + NOVELTY[j]].values[r] for r, j in rows]).astype(int); gg = ser.subject_id.values[rr]
Mz, Mm = D['meas'], D['meas_mask']
def mfeat(ix): return np.concatenate([Mz[ix] * Mm[ix], Mm[ix].astype(float)], 1)
mc, mp = mfeat(ser.idx.values[rr]), mfeat(ser.prev.values[rr])
Xm = np.concatenate([mc, mp, mc - mp, oh, ser.dt.values[rr, None] / 365], 1)
_, H = change_logits('trace:trace_main', F12['TRACE']['state'][ic[rr]], F12['TRACE']['state'][ip[rr]], ser.dt.values[rr])
Xt = np.concatenate([F12['TRACE']['f'][ic[rr]], F12['TRACE']['f'][ip[rr]], H, oh], 1)
Pm = cv_auc(Xm, yy, gg); Pt = cv_auc(Xt, yy, gg); Pmt = cv_auc(np.concatenate([Xt, Xm], 1), yy, gg)
out['novelty_meas'] = dict(measurements=float(roc_auc_score(yy, Pm)), trace=float(roc_auc_score(yy, Pt)), trace_plus_meas=float(roc_auc_score(yy, Pmt)),
                           delta_trace_vs_meas=boot_delta(yy, Pt, Pm, gg), delta_combined_vs_trace=boot_delta(yy, Pmt, Pt, gg))
per = {}
for j, X_ in enumerate(NOVELTY):
    s_ = jj == j
    if 20 <= yy[s_].sum() < s_.sum() - 20: per[X_] = dict(meas=float(roc_auc_score(yy[s_], Pm[s_])), trace=float(roc_auc_score(yy[s_], Pt[s_])))
out['novelty_meas']['per_finding'] = per
print('novelty meas', {k: v for k, v in out['novelty_meas'].items() if k != 'per_finding'}, flush=True)
json.dump(out, open(f'{ROOT}/runs/results/rev_internal.json', 'w'), indent=1)
print('DONE')
