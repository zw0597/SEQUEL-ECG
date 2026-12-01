"""Shared downstream utilities: load a TRACE checkpoint, embed datasets under a lead configuration,
linear probes, zero-shot scoring, bootstrap CIs."""
import os, sys, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from trace_model import Trace

ROOT = (os.environ.get('TRACE_ROOT') or os.path.expanduser('~/trace_work')) + ('')
CONFIGS = {'12': list(range(12)), 'limb6': [0, 1, 2, 3, 4, 5], 'I+II+V1-6': [0, 1] + list(range(6, 12)),
           'precordial6': list(range(6, 12)), 'I+II': [0, 1], 'II': [1], 'I': [0], 'II+V1+V5': [1, 6, 10]}


def load_trace(tag, which='model_final.pt', dev='mps'):
    a = json.load(open(f'{ROOT}/runs/{tag}/args.json'))
    sd = torch.load(f'{ROOT}/runs/{tag}/{which}', map_location='cpu')['model']
    K = sd['change.new.weight'].shape[0]; nmeas = sd['meas.2.weight'].shape[0]; dtext = sd['txt_proj.0.weight'].shape[1]
    m = Trace(d=a['d'], depth=a['depth'], K=K, nmeas=nmeas, dtext=dtext)
    m.load_state_dict(sd); return m.to(dev).eval()


@torch.no_grad()
def embed(model, X, leads, bs=512, dev='mps', lead_mask=None):
    """X: (N,12,1000) array-like. Returns dict(state, trait, u=normalised text-space projection, meas)."""
    out = {k: [] for k in ['state', 'trait', 'u', 'meas']}
    li = torch.tensor(leads, device=dev)
    for s in range(0, len(X), bs):
        x = torch.from_numpy(np.asarray(X[s:s + bs])[:, leads].astype(np.float32)).to(dev)
        lm = None if lead_mask is None else torch.from_numpy(np.asarray(lead_mask[s:s + bs])[:, leads]).to(dev)
        if lm is not None: lm[lm.sum(1) == 0] = True
        with torch.autocast('mps', dtype=torch.bfloat16):
            o = model.enc(x, li, None, lm)
        st, tr = o['state'].float(), o['trait'].float()
        out['state'].append(st.cpu()); out['trait'].append(tr.cpu())
        out['u'].append(model.embed_ecg(st).cpu()); out['meas'].append(model.meas(torch.cat([tr, st], 1)).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


@torch.no_grad()
def text_embed(model, prompts_emb, dev='mps'):
    return model.embed_text(torch.from_numpy(np.asarray(prompts_emb, np.float32)).to(dev)).cpu().numpy()


_ST = None


def encode_prompts(texts):
    """frozen sentence encoder (same as pretraining) -> (n, 768) normalised"""
    global _ST
    from sentence_transformers import SentenceTransformer
    if _ST is None: _ST = SentenceTransformer('FremyCompany/BioLORD-2023', device='cpu')
    return _ST.encode(texts, normalize_embeddings=True)


def zero_shot_scores(model, U, class_prompts):
    """class_prompts: dict class -> list of prompt strings (positive). Score = cosine to mean prompt embedding."""
    names = list(class_prompts)
    T = []
    for n in names:
        e = encode_prompts(class_prompts[n]); t = text_embed(model, e); t = t.mean(0); T.append(t / np.linalg.norm(t))
    return names, U @ np.stack(T).T


def linear_probe(Ftr, Ytr, Fva, Yva, Fte, Cs=(0.001, 0.01, 0.1, 1.0), max_iter=2000):
    """per-label L2 logistic regression; C chosen on validation AUROC. Returns test scores (n_te, n_labels)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    sc = StandardScaler().fit(Ftr); Ftr, Fva, Fte = sc.transform(Ftr), sc.transform(Fva), sc.transform(Fte)
    P = np.full((len(Fte), Ytr.shape[1]), np.nan)
    for j in range(Ytr.shape[1]):
        if Ytr[:, j].sum() < 1 or Ytr[:, j].sum() == len(Ytr): continue
        best, bm = -1, None
        for C in Cs:
            m = LogisticRegression(C=C, max_iter=max_iter, class_weight='balanced').fit(Ftr, Ytr[:, j])
            if Yva is None or len(np.unique(Yva[:, j])) < 2: best, bm = 0, m; break
            a = roc_auc_score(Yva[:, j], m.predict_proba(Fva)[:, 1])
            if a > best: best, bm = a, m
        P[:, j] = bm.predict_proba(Fte)[:, 1]
    return P


def macro_auc(Y, P):
    from sklearn.metrics import roc_auc_score
    a = [roc_auc_score(Y[:, j], P[:, j]) for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y) and not np.isnan(P[:, j]).any()]
    return float(np.mean(a)) if a else float('nan')


def boot_ci(Y, P, fn=macro_auc, n=1000, seed=0, groups=None):
    """percentile bootstrap (patient-cluster bootstrap if groups given)"""
    r = np.random.default_rng(seed); vals = []
    if groups is None:
        for _ in range(n):
            i = r.integers(0, len(Y), len(Y)); vals.append(fn(Y[i], P[i]))
    else:
        ug, inv = np.unique(groups, return_inverse=True); members = [np.where(inv == g)[0] for g in range(len(ug))]
        for _ in range(n):
            i = np.concatenate([members[g] for g in r.integers(0, len(ug), len(ug))]); vals.append(fn(Y[i], P[i]))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
