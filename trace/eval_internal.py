"""Internal (held-out MIMIC patients) evaluation.
 incAF      : 1-year incident AF/flutter from a sinus-rhythm ECG; patient-level stratified 5-fold CV; label-efficiency.
 incAF_ser  : same outcome, index ECG + prior sinus ECG (serial features) vs index only.
 novelty    : among pairs whose current ECG shows finding X, discriminate NEW (absent on prior) vs PRE-EXISTING (present on prior)
              -> requires comparison with the prior ECG; single-ECG models serve as the reference.
 newX       : detect newly appeared X among all consecutive pairs (prior without X), cross-device: current ECG in reduced-lead
              configuration, prior 12-lead.
 meas       : interval estimation (HR, PR, QRS, QT, QTc) against the machine measurements.
usage: eval_internal.py MODEL [--configs 12,I,II,limb6]"""
import os, sys, json, argparse, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import featcache, evalkit
from tasks_mimic import CHANGE_TARGETS
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT = (os.environ.get('TRACE_ROOT') or os.path.expanduser('~/trace_work')) + ('')
T = f'{ROOT}/data/proc/tasks'
NOVELTY = ['atrial_fibrillation', 'lbbb', 'rbbb', 'first_degree_av_block', 'acute_mi_stemi', 'st_t_ischemia', 'prolonged_qt',
           'lvh', 'paced_rhythm', 'left_axis_deviation', 'inferior_infarct', 'anterior_infarct']


def eval_index():
    a = pd.read_parquet(f'{T}/mimic_incAF.parquet'); b = pd.read_parquet(f'{T}/mimic_incAF_serial.parquet')
    s = pd.read_parquet(f'{T}/mimic_serial.parquet')
    u = np.unique(np.concatenate([a.idx, b.idx, b.prior_idx, s.idx, s.prev]))
    return u, a, b, s


def get_feats(model, cfg, u):
    f = featcache.get(model, 'mimic', cfg, idx=u, sub='evalset')
    if 'feat' in f: return {'f': f['feat']}
    return {'f': np.concatenate([f['state'], f['trait']], 1), 'state': f['state'], 'trait': f['trait'], 'meas': f['meas']}


def cv_auc(X, y, groups, n_pos=None, seed=0, C=0.1):
    """patient-level stratified 5-fold CV; optional subsample of training positives (label efficiency)"""
    P = np.zeros(len(y)); r = np.random.default_rng(seed)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        if n_pos is not None:
            pos = tr[y[tr] == 1]; neg = tr[y[tr] == 0]
            if len(pos) > n_pos: pos = r.choice(pos, n_pos, replace=False)
            tr = np.concatenate([pos, neg])
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(sc.transform(X[tr]), y[tr])
        P[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return P


def auc_ci(y, p, groups=None):
    a = roc_auc_score(y, p); lo, hi = evalkit.boot_ci(y[:, None], p[:, None], n=500, groups=groups)
    return dict(auc=float(a), lo=lo, hi=hi, n=int(len(y)), pos=int(y.sum()))


@torch.no_grad()
def change_logits(model_tag, s_cur, s_prev, dt):
    m = evalkit.load_trace(*model_tag.split(':')[1:]) if model_tag.count(':') > 1 else evalkit.load_trace(model_tag.split(':')[1])
    dev = 'mps'; outs = []
    for i in range(0, len(s_cur), 4096):
        n, r, a, h = m.change(torch.tensor(s_cur[i:i + 4096], device=dev), torch.tensor(s_prev[i:i + 4096], device=dev),
                              torch.tensor(dt[i:i + 4096], dtype=torch.float32, device=dev))
        outs.append((n.cpu().numpy(), h.cpu().numpy()))
    return np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--configs', default='12,I,II,limb6')
    a = ap.parse_args(); is_trace = a.model.startswith('trace:')
    outp = f'{ROOT}/runs/results/internal_{a.model.replace(":", "_")}.json'
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    save = lambda: json.dump(res, open(outp, 'w'), indent=1)
    u, inc, incs, ser = eval_index(); pos = {v: i for i, v in enumerate(u)}
    vocab = json.load(open(f'{ROOT}/data/proc/text/vocab.json'))['concepts']; ci = {n: i for i, n in enumerate(vocab)}
    F12 = get_feats(a.model, '12', u)
    # ---- incident AF (single ECG), label efficiency
    X = F12['f'][[pos[i] for i in inc.idx]]; y = inc.y.values; g = inc.subject_id.values
    for npos in [10, 25, 50, 100, 250, None]:
        k = f'incAF|12|npos{npos}'
        if k in res: continue
        aucs = [roc_auc_score(y, cv_auc(X, y, g, npos, seed=s)) for s in ([0] if npos is None else [0, 1, 2, 3, 4])]
        res[k] = dict(auc=float(np.mean(aucs)), sd=float(np.std(aucs)), runs=aucs); print(k, res[k]['auc'], flush=True); save()
    k = 'incAF|12|all_ci'
    if k not in res: res[k] = auc_ci(y, cv_auc(X, y, g)); save()
    # ---- incident AF, serial cohort: index only vs index+prior (+change representation)
    yi, gi = incs.y.values, incs.subject_id.values
    Xi = F12['f'][[pos[i] for i in incs.idx]]; Xp = F12['f'][[pos[i] for i in incs.prior_idx]]
    variants = {'index': Xi, 'index+prior': np.concatenate([Xi, Xp, Xi - Xp], 1)}
    if is_trace:
        sc_, sp_ = F12['state'][[pos[i] for i in incs.idx]], F12['state'][[pos[i] for i in incs.prior_idx]]
        _, h = change_logits(a.model, sc_, sp_, incs.prior_dt.values)
        variants['index+prior+change'] = np.concatenate([Xi, Xp, h], 1)
    for vn, Xv in variants.items():
        k = f'incAF_ser|12|{vn}'
        if k not in res:
            P = cv_auc(Xv, yi, gi); res[k] = auc_ci(yi, P, gi); np.save(f'{ROOT}/runs/results/predincs_{a.model.replace(":", "_")}_{vn}.npy', P)
            print(k, res[k]['auc'], flush=True); save()
    # ---- novelty: new vs pre-existing finding (requires the prior ECG)
    for cfg in a.configs.split(','):
        Fc = F12 if cfg == '12' else get_feats(a.model, cfg, u)
        ic = np.array([pos[i] for i in ser.idx]); ip = np.array([pos[i] for i in ser.prev])
        if is_trace:
            zl, H = change_logits(a.model, Fc['state'][ic], F12['state'][ip], ser.dt.values)
        for X_ in NOVELTY:
            sel = ser['cur_' + X_].values
            yy = ser['new_' + X_].values[sel].astype(int); gg = ser.subject_id.values[sel]
            if yy.sum() < 20 or (1 - yy).sum() < 20: continue
            k1, k2 = f'novelty|{cfg}|{X_}|single', f'novelty|{cfg}|{X_}|pair'
            if k1 not in res:
                res[k1] = auc_ci(yy, cv_auc(Fc['f'][ic[sel]], yy, gg), gg)
            if k2 not in res:
                Xpair = np.concatenate([Fc['f'][ic[sel]], F12['f'][ip[sel]], (H[sel] if is_trace else Fc['f'][ic[sel]] - F12['f'][ip[sel]])], 1)
                res[k2] = auc_ci(yy, cv_auc(Xpair, yy, gg), gg)
            if is_trace and f'novelty|{cfg}|{X_}|zeroshot_head' not in res:
                res[f'novelty|{cfg}|{X_}|zeroshot_head'] = auc_ci(yy, zl[sel, ci[X_]], gg)
            print('novelty', cfg, X_, {kk.split('|')[-1]: round(res[kk]['auc'], 3) for kk in res if kk.startswith(f'novelty|{cfg}|{X_}|')}, flush=True)
            save()
        # ---- newX among all at-risk pairs (prior without X); TRACE zero-shot change head and pair probe
        for X_ in CHANGE_TARGETS:
            sel = ~ser['prev_' + X_].values
            yy = ser['new_' + X_].values[sel].astype(int); gg = ser.subject_id.values[sel]
            k = f'newX|{cfg}|{X_}|pair'
            if yy.sum() < 20 or k in res: continue
            Xpair = np.concatenate([Fc['f'][ic[sel]], F12['f'][ip[sel]], (H[sel] if is_trace else Fc['f'][ic[sel]] - F12['f'][ip[sel]])], 1)
            res[k] = auc_ci(yy, cv_auc(Xpair, yy, gg), gg)
            if is_trace: res[f'newX|{cfg}|{X_}|zeroshot_head'] = auc_ci(yy, zl[sel, ci[X_]], gg)
            save()
        # ---- measurement estimation on current ECGs of the pairs (one per patient-pair row)
        D = np.load(f'{ROOT}/data/proc/mimic/derived.npz')
        mz, mm, mu, sd = D['meas'][ser.idx.values], D['meas_mask'][ser.idx.values], D['meas_mu'], D['meas_sd']
        for j, name in enumerate(['rr', 'pr', 'qrs', 'qt', 'qtc']):
            k = f'meas|{cfg}|{name}'
            if k in res: continue
            ok = mm[:, j]; ytrue = mz[ok, j] * sd[j] + mu[j]
            if is_trace:
                pred = Fc['meas'][ic[ok], j] * sd[j] + mu[j]
            else:   # ridge on frozen features, patient-level 5-fold CV
                Xf = Fc['f'][ic[ok]]; pred = np.zeros(ok.sum()); gg = ser.subject_id.values[ok]
                from sklearn.model_selection import GroupKFold
                for tr, te in GroupKFold(5).split(Xf, ytrue, gg):
                    s_ = StandardScaler().fit(Xf[tr]); pred[te] = Ridge(10.0).fit(s_.transform(Xf[tr]), ytrue[tr]).predict(s_.transform(Xf[te]))
            res[k] = dict(mae=float(np.mean(np.abs(pred - ytrue))), r=float(np.corrcoef(pred, ytrue)[0, 1]), n=int(ok.sum()))
            print(k, res[k], flush=True); save()


if __name__ == '__main__':
    main()
