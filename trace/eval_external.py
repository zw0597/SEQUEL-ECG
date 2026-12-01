"""External evaluations beyond the MERL benchmark.
  ptbxl_serial : PTB-XL consecutive same-patient pairs (<=365 d), cardiologist-validated SCP statements mapped to TRACE concepts.
                 new-finding detection (at-risk pairs) and pooled novelty discrimination (new vs pre-existing).
  cinc2017     : real single-lead (AliveCor) AF detection; zero-shot (TRACE) and 5-fold linear probe incl. label efficiency.
  code15       : CODE-15% (Brazil) six abnormalities (5-fold linear probe) and all-cause mortality (Cox, C-index) from first exam.
usage: eval_external.py MODEL TASK[,TASK]"""
import os, sys, json, ast, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import featcache, evalkit
from eval_internal import cv_auc, auc_ci, change_logits
from sklearn.metrics import roc_auc_score

ROOT = (os.environ.get('TRACE_ROOT') or os.path.expanduser('~/trace_work')) + ('')
SCP2C = {'AFIB': 'atrial_fibrillation', 'AFLT': 'atrial_flutter', 'CLBBB': 'lbbb', 'CRBBB': 'rbbb', '1AVB': 'first_degree_av_block',
         'LVH': 'lvh', 'IMI': 'inferior_infarct', 'ILMI': 'inferior_infarct', 'IPMI': 'inferior_infarct', 'IPLMI': 'inferior_infarct',
         'ASMI': 'anterior_infarct', 'AMI': 'anterior_infarct', 'ALMI': 'anterior_infarct', 'LNGQT': 'prolonged_qt',
         'PACE': 'paced_rhythm', 'LAFB': 'lafb', 'STACH': 'sinus_tachycardia', 'SBRAD': 'sinus_bradycardia',
         'ISCAL': 'st_t_ischemia', 'ISCAS': 'st_t_ischemia', 'ISCIN': 'st_t_ischemia', 'ISCIL': 'st_t_ischemia', 'ISCA': 'st_t_ischemia',
         'ISCI': 'st_t_ischemia', 'ISCLA': 'st_t_ischemia', 'ISCAN': 'st_t_ischemia', 'ISC_': 'st_t_ischemia', 'INJAS': 'acute_mi_stemi',
         'INJAL': 'acute_mi_stemi', 'INJIN': 'acute_mi_stemi', 'INJLA': 'acute_mi_stemi', 'INJIL': 'acute_mi_stemi', 'LAO/LAE': 'left_atrial_abnormality'}


def feats(model, ds, cfg='12'):
    f = featcache.get(model, ds, cfg)
    return (f['feat'], None) if 'feat' in f else (np.concatenate([f['state'], f['trait']], 1), f)


def ptbxl_serial(model, res):
    m = pd.read_parquet(f'{ROOT}/data/proc/ptbxl/meta.parquet'); m['row'] = np.arange(len(m))
    m['t'] = pd.to_datetime(m.recording_date); m = m.sort_values(['patient_id', 't'])
    concepts = sorted(set(SCP2C.values()))
    C = np.zeros((len(m), len(concepts)), bool)
    for r, codes in zip(m.row, m.scp_codes.apply(ast.literal_eval)):
        for k in codes:
            if k in SCP2C: C[r, concepts.index(SCP2C[k])] = True
    pairs = []
    for pid, g in m.groupby('patient_id'):
        rows, ts = g.row.values, g.t.values
        for a in range(1, len(rows)):
            dt = (ts[a] - ts[a - 1]) / np.timedelta64(1, 'D')
            if 0 <= dt <= 365: pairs.append((rows[a], rows[a - 1], dt, pid))
    P = pd.DataFrame(pairs, columns=['cur', 'prev', 'dt', 'pid']); print('ptbxl pairs', len(P), flush=True)
    F, raw = feats(model, 'ptbxl')
    vocab = json.load(open(f'{ROOT}/data/proc/text/vocab.json'))['concepts']; vi = {n: i for i, n in enumerate(vocab)}
    if raw is not None:
        zl, H = change_logits(model, raw['state'][P.cur], raw['state'][P.prev], P.dt.values)
        pairX = np.concatenate([F[P.cur], F[P.prev], H], 1)
    else:
        pairX = np.concatenate([F[P.cur], F[P.prev], F[P.cur] - F[P.prev]], 1)
    # pooled novelty: rows = (pair, concept) with concept present now
    rows = [(i, j) for i in range(len(P)) for j in range(len(concepts)) if C[P.cur[i], j]]
    ii = np.array([r[0] for r in rows]); jj = np.array([r[1] for r in rows])
    y = np.array([not C[P.prev[i], j] for i, j in rows]).astype(int); g = P.pid.values[ii]
    print('pooled novelty rows', len(y), 'new', y.sum(), flush=True)
    onehot = np.eye(len(concepts))[jj]
    res['ptbxl_serial|novelty|single'] = auc_ci(y, cv_auc(np.concatenate([F[P.cur.values[ii]], onehot], 1), y, g), g)
    res['ptbxl_serial|novelty|pair'] = auc_ci(y, cv_auc(np.concatenate([pairX[ii], onehot], 1), y, g), g)
    if raw is not None:
        res['ptbxl_serial|novelty|zeroshot_head'] = auc_ci(y, zl[ii, [vi[concepts[j]] for j in jj]], g)
    # any new finding among pairs (prior lacking at least one mapped concept that is present now)
    ynew = np.array([(C[c] & ~C[p]).any() for c, p in zip(P.cur, P.prev)]).astype(int)
    res['ptbxl_serial|anynew|pair'] = auc_ci(ynew, cv_auc(pairX, ynew, P.pid.values), P.pid.values)
    res['ptbxl_serial|anynew|single'] = auc_ci(ynew, cv_auc(F[P.cur], ynew, P.pid.values), P.pid.values)
    if raw is not None:
        idx = [vi[c] for c in concepts]
        res['ptbxl_serial|anynew|zeroshot_head'] = auc_ci(ynew, zl[:, idx].max(1), P.pid.values)
    for k in [k for k in res if k.startswith('ptbxl_serial')]: print(k, round(res[k]['auc'], 4), flush=True)


def cinc2017(model, res):
    m = pd.read_parquet(f'{ROOT}/data/proc/cinc2017/meta.parquet')
    F, raw = feats(model, 'cinc2017', 'I')
    ok = m.label.isin(['N', 'A', 'O']).values
    y = (m.label.values == 'A').astype(int)
    grp = np.arange(len(m))
    for npos in [10, 25, 50, 100, None]:
        k = f'cinc2017|AF|lp_npos{npos}'
        aucs = [roc_auc_score(y[ok], cv_auc(F[ok], y[ok], grp[ok], npos, seed=s)) for s in ([0] if npos is None else range(5))]
        res[k] = dict(auc=float(np.mean(aucs)), sd=float(np.std(aucs))); print(k, res[k], flush=True)
    if raw is not None:
        mdl = evalkit.load_trace(*model.split(':')[1:]) if model.count(':') > 1 else evalkit.load_trace(model.split(':')[1])
        names, S = evalkit.zero_shot_scores(mdl, raw['u'], {'af': ['atrial fibrillation'], 'sr': ['sinus rhythm', 'normal ecg']})
        res['cinc2017|AF|zeroshot'] = auc_ci(y[ok], (S[:, 0] - S[:, 1])[ok]); print('zs', res['cinc2017|AF|zeroshot'], flush=True)


def code15(model, res):
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index
    from sklearn.decomposition import PCA
    from sklearn.model_selection import GroupKFold
    m = pd.read_parquet(f'{ROOT}/data/proc/code15/meta.parquet')
    F, raw = feats(model, 'code15')
    labs = ['1dAVb', 'RBBB', 'LBBB', 'SB', 'AF', 'ST']
    r = np.random.default_rng(0); sub = r.choice(len(m), min(60000, len(m)), replace=False)
    for l in labs:
        y = m[l].values[sub].astype(int); g = m.patient_id.values[sub]
        res[f'code15|{l}|lp'] = auc_ci(y, cv_auc(F[sub], y, g), g); print(l, res[f'code15|{l}|lp']['auc'], flush=True)
    d = m[m.death.astype(str).isin(['True', 'False']) & m.timey.notna()].copy(); d = d[d.timey > 0]
    X = F[d.index.values]; age = d.age.values.astype(float); sex = d.is_male.values.astype(float)
    ev = (d.death.astype(str).values == 'True').astype(int); T = d.timey.values.astype(float); g = d.patient_id.values
    for name, use_ecg, use_demo in [('agesex', False, True), ('ecg', True, False), ('ecg+agesex', True, True)]:
        risk = np.zeros(len(d))
        for tr, te in GroupKFold(5).split(X, ev, g):
            cols = []
            if use_ecg:
                p = PCA(32, random_state=0).fit(X[tr]); Z = p.transform(X); Z = (Z - Z[tr].mean(0)) / Z[tr].std(0); cols.append(Z)
            if use_demo: cols.append(np.stack([(age - age[tr].mean()) / age[tr].std(), sex], 1))
            Z = np.concatenate(cols, 1)
            df = pd.DataFrame(Z, columns=[f'z{i}' for i in range(Z.shape[1])]); df['T'] = T; df['E'] = ev
            cph = CoxPHFitter(penalizer=0.01).fit(df.iloc[tr], 'T', 'E')
            risk[te] = cph.predict_partial_hazard(df.iloc[te]).values
        ci = concordance_index(T, -risk, ev)
        boots = []
        for b in range(200):
            i = r.integers(0, len(T), len(T)); boots.append(concordance_index(T[i], -risk[i], ev[i]))
        res[f'code15|mortality|{name}'] = dict(cindex=float(ci), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                                              n=int(len(T)), deaths=int(ev.sum()))
        print('mortality', name, res[f'code15|mortality|{name}'], flush=True)


if __name__ == '__main__':
    model, tasks = sys.argv[1], sys.argv[2].split(',')
    outp = f'{ROOT}/runs/results/external_{model.replace(":", "_")}.json'
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for t in tasks:
        globals()[t](model, res); json.dump(res, open(outp, 'w'), indent=1)
