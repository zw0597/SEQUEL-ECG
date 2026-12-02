"""Cached frozen features: get(model, dataset, config) -> dict of arrays.
model: 'trace:<tag>[:<ckpt file>]' or a baseline name from baselines.py. config: key of evalkit.CONFIGS."""
import os, numpy as np
from evalkit import CONFIGS, ROOT

DATA = f'{ROOT}/data/proc'
CACHE = f'{ROOT}/runs/feats'


def load_x(dataset):
    if dataset == 'mimic': return np.load(f'{DATA}/mimic/x.npy', mmap_mode='r')
    return np.load(f'{DATA}/{dataset}/x.npy', mmap_mode='r')


def get(model, dataset, config='12', idx=None, sub=None):
    """idx: optional row indices (for MIMIC subsets); sub: cache-name suffix identifying idx"""
    key = f'{model.replace(":", "_")}/{dataset}{"_" + sub if sub else ""}_{config}.npz'
    p = f'{CACHE}/{key}'
    if os.path.exists(p): return dict(np.load(p))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    X = load_x(dataset)
    if idx is not None:
        o = np.argsort(idx); Xs = np.empty((len(idx), 12, 1000), np.float16); Xs[o] = X[np.asarray(idx)[o]]; X = Xs
    leads = CONFIGS[config]
    if model.startswith('trace:'):
        from evalkit import load_trace, embed
        parts = model.split(':'); m = load_trace(parts[1], parts[2] if len(parts) > 2 else 'model_final.pt')
        lm = np.load(f'{DATA}/{dataset}/mask.npy') if os.path.exists(f'{DATA}/{dataset}/mask.npy') and idx is None else None
        out = embed(m, X, leads, lead_mask=lm)
    else:
        import baselines
        if model == 'ecgfounder1': leads = leads[:1]
        out = {'feat': baselines.feats(model, X, leads)}
    np.savez(p, **out)
    return out
