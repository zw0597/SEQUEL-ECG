"""Paired comparisons for the main claims (same patients, same folds/subsamples for every model).
Patient-cluster bootstrap (2000 resamples) of AUROC differences; two-sided p from the bootstrap distribution; Holm correction
within each claim family. Writes runs/results/stats.json and paper/tables/table_stats.md"""
import os, sys, json, ast, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from eval_internal import eval_index, get_feats, cv_auc, change_logits, NOVELTY, ROOT
from eval_external import feats as ext_feats, SCP2C
from sklearn.metrics import roc_auc_score

MODELS = {'TRACE': 'trace:trace_main', 'ECGFounder': 'ecgfounder12', 'MERL': 'merl_res18', 'HuBERT-ECG': 'hubert_base'}
B = 2000


def boot_delta(y, pa, pb, groups, seed=0):
    r = np.random.default_rng(seed); ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    d0 = roc_auc_score(y, pa) - roc_auc_score(y, pb); ds = []
    for _ in range(B):
        i = np.concatenate([members[g] for g in r.integers(0, len(ug), len(ug))])
        if y[i].min() == y[i].max(): continue
        ds.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    ds = np.array(ds); p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return dict(delta=float(d0), lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5)), p=float(max(p, 1 / B)))


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); m = len(ps); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (m - k) * ps[i])); adj[i] = run
    return adj


def main():
    out = {}
    u, inc, incs, ser = eval_index(); pos = {v: i for i, v in enumerate(u)}
    F = {m: get_feats(k, '12', u) for m, k in MODELS.items()}
    FI = {m: get_feats(k, 'I', u) for m, k in MODELS.items()}
    # 1) incident AF (all labels) and label efficiency (identical subsamples across models: same seeds)
    ii = [pos[i] for i in inc.idx]; y = inc.y.values; g = inc.subject_id.values
    P = {m: cv_auc(F[m]['f'][ii], y, g) for m in MODELS}
    fam = []
    for c in ['MERL', 'ECGFounder', 'HuBERT-ECG']:
        fam.append((f'incAF_all|TRACE-{c}', boot_delta(y, P['TRACE'], P[c], g)))
    for npos in [10, 100]:
        for c in ['MERL', 'ECGFounder', 'HuBERT-ECG']:
            ds = []
            for s in range(5):
                pa = cv_auc(F['TRACE']['f'][ii], y, g, npos, seed=s); pb = cv_auc(F[c]['f'][ii], y, g, npos, seed=s)
                ds.append(roc_auc_score(y, pa) - roc_auc_score(y, pb))
                if s == 0: bd = boot_delta(y, pa, pb, g)
            bd.update(seed_deltas=[float(x) for x in ds], mean_delta_5seeds=float(np.mean(ds)))
            fam.append((f'incAF_npos{npos}|TRACE-{c}', bd))
    adj = holm(np.array([v['p'] for _, v in fam]))
    for (k, v), a in zip(fam, adj): v['p_holm'] = float(a); out[k] = v; print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != 'seed_deltas'}, flush=True)
    # 2) internal novelty (12 findings pooled: one row per pair-finding, finding one-hot as covariate)
    ic = np.array([pos[i] for i in ser.idx]); ip = np.array([pos[i] for i in ser.prev])
    fam = []
    for cfg, FC in [('12', F), ('I', FI)]:
        rows = []
        for j, X_ in enumerate(NOVELTY):
            sel = np.where(ser['cur_' + X_].values)[0]; rows += [(s_, j) for s_ in sel]
        rr = np.array([r[0] for r in rows]); jj = np.array([r[1] for r in rows])
        yy = np.array([ser['new_' + NOVELTY[j]].values[r] for r, j in rows]).astype(int); gg = ser.subject_id.values[rr]
        oh = np.eye(len(NOVELTY))[jj]; PP = {}
        for m in MODELS:
            fc, fp = FC[m]['f'][ic[rr]], F[m]['f'][ip[rr]]
            if m == 'TRACE':
                _, H = change_logits('trace:trace_main', FC[m]['state'][ic[rr]], F[m]['state'][ip[rr]], ser.dt.values[rr])
                X = np.concatenate([fc, fp, H, oh], 1)
            else:
                X = np.concatenate([fc, fp, fc - fp, oh], 1)
            PP[m] = cv_auc(X, yy, gg)
        for c in ['ECGFounder', 'MERL', 'HuBERT-ECG']:
            fam.append((f'novelty_pooled_{cfg}|TRACE-{c}', boot_delta(yy, PP['TRACE'], PP[c], gg)))
        for m in MODELS: out[f'novelty_pooled_{cfg}|auc|{m}'] = float(roc_auc_score(yy, PP[m]))
    adj = holm(np.array([v['p'] for _, v in fam]))
    for (k, v), a in zip(fam, adj): v['p_holm'] = float(a); out[k] = v; print(k, v, flush=True)
    # 3) external PTB-XL serial (same pairs, same folds)
    m_ = pd.read_parquet(f'{ROOT}/data/proc/ptbxl/meta.parquet'); m_['row'] = np.arange(len(m_)); m_['t'] = pd.to_datetime(m_.recording_date)
    m_ = m_.sort_values(['patient_id', 't']); concepts = sorted(set(SCP2C.values()))
    C = np.zeros((len(m_), len(concepts)), bool)
    for r_, codes in zip(m_.row, m_.scp_codes.apply(ast.literal_eval)):
        for k in codes:
            if k in SCP2C: C[r_, concepts.index(SCP2C[k])] = True
    pairs = []
    for pid, gdf in m_.groupby('patient_id'):
        rows_, ts = gdf.row.values, gdf.t.values
        for a in range(1, len(rows_)):
            dt = (ts[a] - ts[a - 1]) / np.timedelta64(1, 'D')
            if 0 <= dt <= 365: pairs.append((rows_[a], rows_[a - 1], dt, pid))
    Pp = pd.DataFrame(pairs, columns=['cur', 'prev', 'dt', 'pid'])
    rows = [(i, j) for i in range(len(Pp)) for j in range(len(concepts)) if C[Pp.cur[i], j]]
    ii2 = np.array([r[0] for r in rows]); jj2 = np.array([r[1] for r in rows])
    y2 = np.array([not C[Pp.prev[i], j] for i, j in rows]).astype(int); g2 = Pp.pid.values[ii2]; oh2 = np.eye(len(concepts))[jj2]
    ynew = np.array([(C[c] & ~C[p]).any() for c, p in zip(Pp.cur, Pp.prev)]).astype(int)
    PN, PA = {}, {}
    for m, k in MODELS.items():
        Fx, raw = ext_feats(k, 'ptbxl')
        if raw is not None:
            zl, H = change_logits(k, raw['state'][Pp.cur], raw['state'][Pp.prev], Pp.dt.values); pairX = np.concatenate([Fx[Pp.cur], Fx[Pp.prev], H], 1)
            vocab = json.load(open(f'{ROOT}/data/proc/text/vocab.json'))['concepts']; PA['TRACE_head'] = zl[:, [vocab.index(c) for c in concepts]].max(1)
        else:
            pairX = np.concatenate([Fx[Pp.cur], Fx[Pp.prev], Fx[Pp.cur] - Fx[Pp.prev]], 1)
        PN[m] = cv_auc(np.concatenate([pairX[ii2], oh2], 1), y2, g2); PA[m] = cv_auc(pairX, ynew, Pp.pid.values)
    fam = []
    for c in ['ECGFounder', 'MERL', 'HuBERT-ECG']:
        fam.append((f'ptbxl_novelty|TRACE-{c}', boot_delta(y2, PN['TRACE'], PN[c], g2)))
        fam.append((f'ptbxl_anynew|TRACEhead-{c}pair', boot_delta(ynew, PA['TRACE_head'], PA[c], Pp.pid.values)))
    adj = holm(np.array([v['p'] for _, v in fam]))
    for (k, v), a in zip(fam, adj): v['p_holm'] = float(a); out[k] = v; print(k, v, flush=True)
    for m in MODELS: out[f'ptbxl_novelty|auc|{m}'] = float(roc_auc_score(y2, PN[m])); out[f'ptbxl_anynew|auc|{m}'] = float(roc_auc_score(ynew, PA[m]))
    out['ptbxl_anynew|auc|TRACE_head'] = float(roc_auc_score(ynew, PA['TRACE_head']))
    json.dump(out, open(f'{ROOT}/runs/results/stats.json', 'w'), indent=1)
    rows = [{'Comparison': k, 'ΔAUROC': f"{v['delta']:+.3f}", '95% CI': f"{v['lo']:+.3f} to {v['hi']:+.3f}", 'p': f"{v['p']:.4f}", 'p (Holm)': f"{v['p_holm']:.4f}",
             **({'Δ over 5 seeds': ' '.join(f'{x:+.3f}' for x in v['seed_deltas'])} if 'seed_deltas' in v else {})} for k, v in out.items() if isinstance(v, dict)]
    open(f'{ROOT}/paper/tables/table_stats.md', 'w').write(pd.DataFrame(rows).to_markdown(index=False))


if __name__ == '__main__':
    main()
