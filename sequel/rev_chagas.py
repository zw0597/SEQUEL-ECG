"""New clinical external tasks (Brazil):
 (a) Chagas disease detection in CODE-15% (self-reported labels, PhysioNet Challenge 2025): patient-level 5-fold CV and
     label efficiency (10/50/100/500 training positives).
 (b) Transfer to serology-confirmed Chagas cardiomyopathy: probe trained on CODE-15% applied unchanged to SaMi-Trop patients
     (positives) vs held-out CODE-15% patients without Chagas (negatives, same telehealth network).
 (c) SaMi-Trop all-cause mortality (Cox on 16 principal components of frozen embeddings, with/without age and sex,
     5-fold CV, Harrell's C with bootstrap CI).
Writes runs/results/rev_chagas.json"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import featcache
from eval_internal import cv_auc, auc_ci
from stats_tests import boot_delta
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
ROOT = (os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')); P = f'{ROOT}/data/proc'
MODELS = {'TRACE': 'trace:trace_main', 'ECGFounder': 'ecgfounder12', 'MERL': 'merl_res18', 'HuBERT-ECG': 'hubert_base'}
feat = lambda k, ds: (lambda f: f['feat'] if 'feat' in f else np.concatenate([f['state'], f['trait']], 1))(featcache.get(k, ds, '12'))
out = {}
m = pd.read_parquet(f'{P}/code15/meta.parquet')
lab = pd.read_csv(f'{ROOT}/data/raw/chagas_labels/code15_chagas_labels.csv')[['exam_id', 'chagas']]
m = m.reset_index().merge(lab, on='exam_id', how='left'); m = m[m.chagas.notna()]
y_all = m.chagas.astype(bool).values.astype(int); pid = m.patient_id.values; rows = m['index'].values
# subsample: all positives + 60 000 negatives (fixed seed), one exam per patient
r = np.random.default_rng(0)
first = ~pd.Series(pid).duplicated().values
posi = np.where((y_all == 1) & first)[0]; negi = r.choice(np.where((y_all == 0) & first)[0], 60000, replace=False)
sel = np.sort(np.concatenate([posi, negi])); y = y_all[sel]; g = pid[sel]
print('CODE-15% Chagas cohort', len(sel), 'pos', y.sum(), flush=True)
st = pd.read_parquet(f'{P}/samitrop/meta.parquet')
PP = {}
for name, k in MODELS.items():
    F = feat(k, 'code15')[rows[sel]]
    PP[name] = cv_auc(F, y, g); out[f'chagas_cv|{name}'] = auc_ci(y, PP[name], g)
    for npos in [10, 50, 100, 500]:
        out[f'chagas_cv_npos{npos}|{name}'] = float(np.mean([roc_auc_score(y, cv_auc(F, y, g, npos, seed=s)) for s in range(5)]))
    # (b) transfer: train on 80% of patients, test SaMi-Trop positives vs remaining 20% negatives
    ug = np.unique(g); te_p = set(r.choice(ug, len(ug) // 5, replace=False)) if name == 'TRACE' else te_p
    te = np.isin(g, list(te_p)); sc = StandardScaler().fit(F[~te])
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight='balanced').fit(sc.transform(F[~te]), y[~te])
    Fs = feat(k, 'samitrop')
    s_pos = clf.predict_proba(sc.transform(Fs))[:, 1]; s_neg = clf.predict_proba(sc.transform(F[te & (y == 0)]))[:, 1]
    yt = np.r_[np.ones(len(s_pos)), np.zeros(len(s_neg))].astype(int); st_ = np.r_[s_pos, s_neg]
    out[f'chagas_samitrop|{name}'] = auc_ci(yt, st_); PP[name + '_st'] = (yt, st_)
    # (c) SaMi-Trop mortality
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index
    from sklearn.decomposition import PCA
    from sklearn.model_selection import StratifiedKFold
    T_ = st.timey.values.astype(float); E_ = st.death.astype(str).str.lower().eq('true').values.astype(int)
    age = st.age.values.astype(float); sex = st.is_male.astype(str).str.lower().eq('true').values.astype(float)
    for nm, use_e, use_d in [('agesex', False, True), ('ecg', True, False), ('ecg+agesex', True, True)]:
        risk = np.zeros(len(T_))
        for tr, tst in StratifiedKFold(5, shuffle=True, random_state=0).split(Fs, E_):
            cols = []
            if use_e:
                pc = PCA(16, random_state=0).fit(Fs[tr]); Z = pc.transform(Fs); Z = (Z - Z[tr].mean(0)) / Z[tr].std(0); cols.append(Z)
            if use_d: cols.append(np.stack([(age - age[tr].mean()) / age[tr].std(), sex], 1))
            Z = np.concatenate(cols, 1); df = pd.DataFrame(Z, columns=[f'z{i}' for i in range(Z.shape[1])]); df['T'] = T_; df['E'] = E_
            risk[tst] = CoxPHFitter(penalizer=0.1).fit(df.iloc[tr], 'T', 'E').predict_partial_hazard(df.iloc[tst]).values
        c = concordance_index(T_, -risk, E_); bs = []
        for b in range(500):
            i = r.integers(0, len(T_), len(T_)); bs.append(concordance_index(T_[i], -risk[i], E_[i]))
        out[f'samitrop_mortality|{nm}|{name}'] = dict(cindex=float(c), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(len(T_)), deaths=int(E_.sum()))
    print(name, {k_.split('|')[0] + '|' + k_.split('|')[1]: (round(v['auc'], 3) if isinstance(v, dict) and 'auc' in v else (round(v['cindex'], 3) if isinstance(v, dict) else round(v, 3)))
                 for k_, v in out.items() if k_.endswith('|' + name)}, flush=True)
for c in ['ECGFounder', 'MERL', 'HuBERT-ECG']:
    out[f'chagas_cv_delta|TRACE-{c}'] = boot_delta(y, PP['TRACE'], PP[c], g)
json.dump(out, open(f'{ROOT}/runs/results/rev_chagas.json', 'w'), indent=1); print('DONE')
