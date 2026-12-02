"""Minimal SEQUEL usage: embed ECGs with any lead subset, zero-shot scoring and serial-change scoring.
Input: float array (N, 12, 1000) in mV, 100 Hz, 10 s, lead order I II III aVR aVL aVF V1-V6
(use sequel/ecgprep.standardize(x, fs, lead_names) to convert raw recordings)."""
import sys, json, numpy as np, torch
sys.path.insert(0, 'sequel')
from trace_model import Sequel

dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
a = json.load(open('weights/sequel_v1_args.json'))
sd = torch.load('weights/sequel_v1.pt', map_location='cpu')['model']
model = Sequel(d=a['d'], depth=a['depth'], K=sd['change.new.weight'].shape[0], nmeas=sd['meas.2.weight'].shape[0],
              dtext=sd['txt_proj.0.weight'].shape[1])
model.load_state_dict(sd); model = model.to(dev).eval()
CONCEPTS = json.load(open('derived/vocab.json'))['concepts']


@torch.no_grad()
def embed(x, leads=range(12)):
    """x: (N, 12, 1000); leads: indices of the leads that are present (others are ignored)."""
    leads = list(leads); xt = torch.tensor(np.asarray(x)[:, leads], dtype=torch.float32, device=dev)
    o = model.enc(xt, torch.tensor(leads, device=dev))
    return o['state'], o['trait']


@torch.no_grad()
def zero_shot(state, prompts):
    """cosine similarity between ECG states and text prompts (needs sentence-transformers + BioLORD-2023)."""
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer('FremyCompany/BioLORD-2023', device='cpu')
    t = model.embed_text(torch.tensor(st.encode(prompts, normalize_embeddings=True), device=dev))
    return (model.embed_ecg(state) @ t.T).cpu().numpy()


@torch.no_grad()
def new_findings(state_current, state_prior, dt_days):
    """probabilities that each of the 46 report concepts newly appeared between the prior and current ECG"""
    n, r, a_, _ = model.change(state_current, state_prior, torch.tensor(dt_days, dtype=torch.float32, device=dev))
    return torch.sigmoid(n).cpu().numpy()


if __name__ == '__main__':
    x = np.random.default_rng(0).normal(0, 0.1, (2, 12, 1000)).astype(np.float32)   # replace with real ECGs
    s12, _ = embed(x); s1, _ = embed(x, leads=[0])                                  # 12-lead and lead-I only
    p = new_findings(s1[:1], s12[1:2], [30.0])
    print('state', tuple(s12.shape), '| top new-finding concepts:', [CONCEPTS[i] for i in np.argsort(-p[0])[:3]])
