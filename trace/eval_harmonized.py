"""Single-source development, multinational deployment with calibrated abstention (trust analysis, contribution C5).
Six harmonised diagnoses (the CODE-15% label set): AF, 1st-degree AV block, RBBB, LBBB, sinus bradycardia, sinus tachycardia.
Source: MIMIC-IV-ECG validation-split patients (never used for pretraining; machine-statement labels) -> per-label logistic
probe on frozen features; 50% of source patients held for calibration (temperature/Platt scaling + split conformal).
Targets (unchanged model): PTB-XL (DE), CPSC2018 (CN), Chapman-Ningbo (CN), Georgia (US), CODE-15% (BR), MIMIC held-out test.
Metrics per site x lead configuration: AUROC, ECE (after Platt scaling on source calibration), conformal coverage at
alpha=0.1 (marginal split conformal), abstention rate (set = {0,1}) and accuracy among decisive predictions.
TRACE additionally reports zero-shot AUROC (no labelled source data at all).
usage: eval_harmonized.py MODEL [--configs 12,I,II]"""
import os, sys, json, ast, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import featcache, evalkit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT = (os.environ.get('TRACE_ROOT') or os.path.expanduser('~/trace_work')) + (''); P = f'{ROOT}/data/proc'
LABELS = ['AF', '1dAVb', 'RBBB', 'LBBB', 'SB', 'ST']
SNOMED = {'AF': {'164889003'}, '1dAVb': {'270492004'}, 'RBBB': {'59118001', '713427006'}, 'LBBB': {'164909002', '733534002'},
          'SB': {'426177001'}, 'ST': {'427084000'}}
SCP = {'AF': {'AFIB'}, '1dAVb': {'1AVB'}, 'RBBB': {'CRBBB'}, 'LBBB': {'CLBBB'}, 'SB': {'SBRAD'}, 'ST': {'STACH'}}
CONC = {'AF': 'atrial_fibrillation', '1dAVb': 'first_degree_av_block', 'RBBB': 'rbbb', 'LBBB': 'lbbb', 'SB': 'sinus_bradycardia', 'ST': 'sinus_tachycardia'}
PROMPTS = {'AF': ['atrial fibrillation'], '1dAVb': ['first degree AV block', 'prolonged PR interval'], 'RBBB': ['right bundle branch block'],
           'LBBB': ['left bundle branch block'], 'SB': ['sinus bradycardia'], 'ST': ['sinus tachycardia']}
NEG = ['sinus rhythm', 'normal ecg']


def site_labels(ds):
    if ds == 'ptbxl':
        m = pd.read_parquet(f'{P}/ptbxl/meta.parquet'); c = m.scp_codes.apply(ast.literal_eval)
        return np.array([[bool(SCP[l] & set(k)) for l in LABELS] for k in c]), np.arange(len(m)), m.patient_id.values
    if ds in ('cpsc2018', 'georgia', 'ecgarr'):
        m = pd.read_parquet(f'{P}/{ds}/meta.parquet'); c = m.dx.astype(str).str.split(',').apply(lambda v: set(x.strip() for x in v))
        return np.array([[bool(SNOMED[l] & k) for l in LABELS] for k in c]), np.arange(len(m)), np.arange(len(m))
    if ds == 'code15':
        m = pd.read_parquet(f'{P}/code15/meta.parquet')
        return m[LABELS].values.astype(bool), np.arange(len(m)), m.patient_id.values
    if ds.startswith('mimic_'):
        sp = ds.split('_')[1]; d = np.load(f'{P}/mimic/derived.npz'); C = np.load(f'{P}/text/ecg_concepts.npy')
        voc = json.load(open(f'{P}/text/vocab.json'))['concepts']
        idx = np.where((d['split'] == sp) & d['good'] & d['has_text'])[0]
        if sp == 'test': idx = np.random.default_rng(0).choice(idx, 30000, replace=False); idx.sort()
        return C[idx][:, [voc.index(CONC[l]) for l in LABELS]], idx, d['subj'][idx]
    raise ValueError(ds)


def site_demo(ds, n):
    """sex ('F'/'M'/'') and age (float, nan if unknown) per row of the site"""
    if ds == 'ptbxl':
        m = pd.read_parquet(f'{P}/ptbxl/meta.parquet'); return np.where(m.sex == 1, 'F', 'M'), pd.to_numeric(m.age, errors='coerce').values
    if ds in ('cpsc2018', 'georgia', 'ecgarr'):
        m = pd.read_parquet(f'{P}/{ds}/meta.parquet'); sx = m.sex.astype(str).str.lower().str[:1].map({'f': 'F', 'm': 'M'}).fillna('').values
        return sx, pd.to_numeric(m.age, errors='coerce').values
    if ds == 'code15':
        m = pd.read_parquet(f'{P}/code15/meta.parquet'); return np.where(m.is_male.astype(bool), 'M', 'F'), pd.to_numeric(m.age, errors='coerce').values
    return np.array([''] * n), np.full(n, np.nan)


def get_feats(model, ds, cfg, idx):
    if ds.startswith('mimic_'):
        f = featcache.get(model, 'mimic', cfg, idx=idx, sub=ds)
    else:
        f = featcache.get(model, ds, cfg)
    if 'feat' in f: return f['feat'], None
    return np.concatenate([f['state'], f['trait']], 1), f['u']


def ece(y, p, bins=10):
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.sum(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def conformal_marginal(p_cal, y_cal, p_te, alpha=0.1):
    """standard (marginal) split conformal: score = 1 - p(true class); finite-sample marginal coverage >= 1 - alpha"""
    s = np.where(y_cal == 1, 1 - p_cal, p_cal); n = len(s); k = int(np.ceil((n + 1) * (1 - alpha)))
    q = np.sort(s)[k - 1] if k <= n else 1.0
    return p_te <= q, (1 - p_te) <= q


def conformal_sets(p_cal, y_cal, p_te, alpha=0.1):
    """label-conditional split conformal for a binary label; returns (include0, include1) masks on test"""
    q = {}
    for c in (0, 1):
        s = 1 - (p_cal[y_cal == c] if c == 1 else 1 - p_cal[y_cal == c])     # nonconformity of the true class
        n = len(s); k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
        q[c] = np.sort(s)[k - 1] if n else 1.0
    inc1 = (1 - p_te) <= q[1]; inc0 = p_te <= q[0]
    return inc0, inc1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--configs', default='12,I,II')
    ap.add_argument('--sites', default='mimic_test,ptbxl,cpsc2018,ecgarr,georgia,code15'); a = ap.parse_args()
    outp = f'{ROOT}/runs/results/harmonized_{a.model.replace(":", "_")}.json'
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    Ys, Is, Gs = site_labels('mimic_val')
    r = np.random.default_rng(0); us = np.unique(Gs); cal_pat = set(r.choice(us, len(us) // 2, replace=False))
    is_cal = np.isin(Gs, list(cal_pat))
    zs_T = None
    if a.model.startswith('trace:'):
        parts = a.model.split(':'); mdl = evalkit.load_trace(parts[1], parts[2] if len(parts) > 2 else 'model_final.pt')
        T = []
        for l in LABELS:
            t = evalkit.text_embed(mdl, evalkit.encode_prompts(PROMPTS[l])).mean(0); T.append(t / np.linalg.norm(t))
        tn = evalkit.text_embed(mdl, evalkit.encode_prompts(NEG)).mean(0); zs_T = (np.stack(T), tn / np.linalg.norm(tn))
    for cfg in a.configs.split(','):
        Fs, _ = get_feats(a.model, 'mimic_val', cfg, Is)
        sc = StandardScaler().fit(Fs[~is_cal]); probes = []
        for j, l in enumerate(LABELS):
            m = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Fs[~is_cal]), Ys[~is_cal, j])
            z_cal = m.decision_function(sc.transform(Fs[is_cal]))
            platt = LogisticRegression(C=1e6).fit(z_cal[:, None], Ys[is_cal, j])      # Platt scaling on source calibration
            p_cal = platt.predict_proba(z_cal[:, None])[:, 1]
            probes.append((m, platt, p_cal, Ys[is_cal, j]))
        for site in a.sites.split(','):
            if site == 'code15' and not os.path.exists(f'{P}/code15/meta.parquet'): continue
            key0 = f'{site}|{cfg}'
            if f'{key0}|AF|auc' in res: continue
            Y, I, G = site_labels(site)
            F, U = get_feats(a.model, site, cfg, I)
            if not site.startswith('mimic_'): F = F[I]; U = None if U is None else U[I]
            Z = sc.transform(F)
            for j, l in enumerate(LABELS):
                y = Y[:, j].astype(int)
                if y.sum() < 10: continue
                m, platt, p_cal, y_cal = probes[j]
                p = platt.predict_proba(m.decision_function(Z)[:, None])[:, 1]
                inc0, inc1 = conformal_marginal(p_cal, y_cal, p)
                cover = np.where(y == 1, inc1, inc0); decisive = inc0 ^ inc1
                acc_dec = float(((inc1 & decisive) == (y == 1))[decisive].mean()) if decisive.any() else float('nan')
                res[f'{key0}|{l}|auc'] = dict(auc=float(roc_auc_score(y, p)), n=int(len(y)), pos=int(y.sum()))
                res[f'{key0}|{l}|trust'] = dict(ece=ece(y, p), coverage=float(cover.mean()), cov_pos=float(cover[y == 1].mean()),
                                                abstain=float(1 - decisive.mean()), acc_decisive=acc_dec)
                # local recalibration: 200 labelled ECGs from the target site (patient-disjoint) re-estimate the quantiles
                rr = np.random.default_rng(1); ug = np.unique(G); rr.shuffle(ug); loc = np.isin(G, ug[:max(1, int(len(ug) * 200 / len(G)))])
                if loc.sum() >= 100:
                    i0, i1 = conformal_marginal(p[loc], y[loc], p[~loc]); yt = y[~loc]
                    cv = np.where(yt == 1, i1, i0); dc = i0 ^ i1
                    res[f'{key0}|{l}|trust_local200'] = dict(coverage=float(cv.mean()), cov_pos=float(cv[yt == 1].mean()), abstain=float(1 - dc.mean()),
                                                             n_cal=int(loc.sum()))
                sx, age = site_demo(site, len(y))
                age = np.where((age > 0) & (age < 110), age, np.nan)
                for gname, gm in [('female', sx == 'F'), ('male', sx == 'M'), ('age<50', age < 50), ('age50-69', (age >= 50) & (age < 70)), ('age>=70', age >= 70)]:
                    if gm.sum() >= 50 and 5 <= y[gm].sum() < gm.sum():
                        res[f'{key0}|{l}|sub|{gname}'] = dict(auc=float(roc_auc_score(y[gm], p[gm])), n=int(gm.sum()), pos=int(y[gm].sum()),
                                                              ece=ece(y[gm], p[gm]))
                if zs_T is not None and U is not None:
                    s = U @ zs_T[0][j] - U @ zs_T[1]
                    res[f'{key0}|{l}|zs'] = dict(auc=float(roc_auc_score(y, s)))
            print(site, cfg, {l: round(res[f'{key0}|{l}|auc']['auc'], 3) for l in LABELS if f'{key0}|{l}|auc' in res}, flush=True)
            json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
