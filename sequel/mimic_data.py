"""Load preprocessed MIMIC-IV-ECG + derived arrays (cached in data/proc/mimic/derived.npz).
Patient-level split (seed 2026): 80% train (pretraining), 5% val, 15% test (internal downstream; never seen in pretraining)."""
import os, json, numpy as np, pandas as pd

ROOT = ((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/data/proc')
MEAS_NAMES = ['rr', 'pr', 'qrs', 'qt', 'qtc', 'p_sin', 'p_cos', 'qrs_sin', 'qrs_cos', 't_sin', 't_cos']


def _derive():
    meta = pd.read_parquet(f'{ROOT}/mimic/meta.parquet')
    n = len(meta)
    subj = meta.subject_id.values.astype(np.int64)
    us = np.unique(subj); r = np.random.default_rng(2026).permutation(len(us))
    part = np.empty(len(us), '<U5'); part[r[:int(.8 * len(us))]] = 'train'
    part[r[int(.8 * len(us)):int(.85 * len(us))]] = 'val'; part[r[int(.85 * len(us)):]] = 'test'
    split = part[np.searchsorted(us, subj)]
    first = np.zeros(n, np.int64); f = 0
    for i in range(1, n):
        if subj[i] != subj[i - 1]: f = i
        first[i] = f
    t = pd.to_datetime(meta.ecg_time).values.astype('datetime64[s]').astype(np.int64) / 86400.0
    # measurements
    def num(c): return pd.to_numeric(meta[c], errors='coerce').values.astype(float)
    rr, po, qo, qe, te = num('rr_interval'), num('p_onset'), num('qrs_onset'), num('qrs_end'), num('t_end')
    bad = lambda v: (v <= 0) | (v >= 29999) | np.isnan(v)
    pr = np.where(bad(po) | bad(qo), np.nan, qo - po); qrs = np.where(bad(qo) | bad(qe), np.nan, qe - qo)
    qt = np.where(bad(qo) | bad(te), np.nan, te - qo); rr = np.where(bad(rr), np.nan, rr)
    qtc = qt / np.sqrt(rr / 1000.0)
    rng_ok = dict(rr=(250, 2500), pr=(60, 400), qrs=(40, 250), qt=(200, 700), qtc=(250, 750))
    cols = []
    for k, v in zip(['rr', 'pr', 'qrs', 'qt', 'qtc'], [rr, pr, qrs, qt, qtc]):
        lo, hi = rng_ok[k]; cols.append(np.where((v >= lo) & (v <= hi), v, np.nan))
    for c in ['p_axis', 'qrs_axis', 't_axis']:
        a = num(c); a = np.where((np.abs(a) > 360) | np.isnan(a), np.nan, a) * np.pi / 180
        cols += [np.sin(a), np.cos(a)]
    M = np.stack(cols, 1)
    trm = split == 'train'
    mu = np.nanmean(M[trm], 0); sd = np.nanstd(M[trm], 0)
    mu[5:] = 0; sd[5:] = 1
    Mz = (M - mu) / sd; mmask = ~np.isnan(Mz); Mz = np.nan_to_num(Mz).astype(np.float32)
    # text
    S = np.load(f'{ROOT}/text/ecg_stmt_ids.npy'); E = np.load(f'{ROOT}/text/stmt_emb.npy')
    has_text = S[:, 0] >= 0
    rep = np.zeros((n, E.shape[1]), np.float32)
    for k in range(S.shape[1]):
        v = S[:, k] >= 0; rep[v] += E[S[v, k]]
    cnt = (S >= 0).sum(1, keepdims=True); rep = rep / np.maximum(cnt, 1)
    rep /= np.maximum(np.linalg.norm(rep, axis=1, keepdims=True), 1e-6)
    keys = [tuple(sorted(r[r >= 0])) for r in S]
    _, rep_id = np.unique(np.array([hash(k) for k in keys]), return_inverse=True)
    good = (meta.nan_frac.values < 0.05) & (meta.n_leads.values == 12)
    np.savez(f'{ROOT}/mimic/derived.npz', split=split, first=first, tdays=t, meas=Mz, meas_mask=mmask,
             meas_mu=mu, meas_sd=sd, has_text=has_text, rep_emb=rep.astype(np.float16), rep_id=rep_id, good=good, subj=subj)


def load_mimic(mmap=True):
    if not os.path.exists(f'{ROOT}/mimic/derived.npz'): _derive()
    d = dict(np.load(f'{ROOT}/mimic/derived.npz'))
    meta = pd.read_parquet(f'{ROOT}/mimic/meta.parquet', columns=['subject_id', 'study_id', 'ecg_time', 'nan_frac', 'n_leads'])
    meta['split'] = d['split']
    x = np.load(f'{ROOT}/mimic/x.npy', mmap_mode='r' if mmap else None)
    return dict(x=x, meta=meta, concepts=np.load(f'{ROOT}/text/ecg_concepts.npy'), rep_emb=d['rep_emb'].astype(np.float32),
                rep_id=d['rep_id'], has_text=d['has_text'], meas=d['meas'], meas_mask=d['meas_mask'], good=d['good'],
                first=d['first'], tdays=d['tdays'], subj=d['subj'], meas_mu=d['meas_mu'], meas_sd=d['meas_sd'])
