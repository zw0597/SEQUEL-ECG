"""Frozen feature extractors for public ECG foundation models, applied to our standardised 100 Hz arrays
(each re-sampled / normalised following the original authors' preprocessing as closely as possible).
  ecgfounder12 / ecgfounder1 : Net1D (Li et al., NEJM AI 2025), 500 Hz x 10 s, z-score; 1024-d
  merl_res18                 : MERL ResNet18 (Liu et al., ICML 2024), 500 Hz x 10 s, record min-max to [0,1]; 512-d
  hubert_base                : HuBERT-ECG base (Coppola et al.), 100 Hz x 5 s x 12 leads flattened, per-lead [-1,1]; 768-d
usage as module: feats(name, X, leads) -> (N, d)"""
import os, sys, numpy as np, torch
from scipy.signal import resample_poly
B = ((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/baselines')
DEV = 'mps'
_cache = {}


def _founder(nlead):
    sys.path.insert(0, f'{B}/src_ECGFounder/ECGFounder-HEAD')
    from net1d import Net1D
    m = Net1D(in_channels=nlead, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
              m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16, verbose=False,
              use_bn=False, use_do=False, n_classes=150)
    sd = torch.load(f'{B}/ecgfounder_{nlead}_lead_ECGFounder.pth', map_location='cpu', weights_only=False)['state_dict']
    m.load_state_dict(sd); m.return_features = True
    return m.eval().to(DEV)


def _merl():
    sys.path.insert(0, f'{B}/src_MERL-ICML2024/MERL-ICML2024-HEAD/utils')
    from resnet1d import ResNet18
    m = ResNet18(); sd = torch.load(f'{B}/merl_w/res18_best_encoder.pth', map_location='cpu', weights_only=False)
    sd = sd.get('state_dict', sd); sd = {k.replace('module.', '').replace('ecg_encoder.', ''): v for k, v in sd.items()}
    miss = m.load_state_dict(sd, strict=False); assert not [k for k in miss.missing_keys if 'linear' not in k], miss
    return m.eval().to(DEV)


def _hubert():
    sys.path.insert(0, f'{B}/hubert-ecg-base')
    from hubert_ecg import HuBERTECG, HuBERTECGConfig
    m = HuBERTECG.from_pretrained(f'{B}/hubert-ecg-base')
    return m.eval().to(DEV)


@torch.no_grad()
def feats(name, X, leads=None, bs=128):
    if name not in _cache:
        _cache[name] = {'ecgfounder12': lambda: _founder(12), 'ecgfounder1': lambda: _founder(1),
                        'merl_res18': _merl, 'hubert_base': _hubert}[name]()
    m = _cache[name]; out = []
    leads = list(range(12)) if leads is None else leads
    for s in range(0, len(X), bs):
        x = np.asarray(X[s:s + bs]).astype(np.float32)
        xm = np.zeros_like(x); xm[:, leads] = x[:, leads]                  # absent leads zero-filled (fixed-input models)
        if name.startswith('ecgfounder'):
            x5 = resample_poly(xm, 5, 1, axis=2)
            if name == 'ecgfounder1': x5 = x5[:, [leads[0]]]
            x5 = (x5 - x5.mean((1, 2), keepdims=True)) / (x5.std((1, 2), keepdims=True) + 1e-8)
            _, f = m(torch.from_numpy(x5).float().to(DEV)); out.append(f.cpu())
        elif name == 'merl_res18':
            x5 = resample_poly(xm, 5, 1, axis=2)
            mn, mx = x5.min((1, 2), keepdims=True), x5.max((1, 2), keepdims=True)
            x5 = (x5 - mn) / (mx - mn + 1e-8)
            f = m(torch.from_numpy(x5).float().to(DEV)).mean(-1); out.append(f.cpu())
        elif name == 'hubert_base':
            fs = []
            for w in (slice(0, 500), slice(500, 1000)):
                xw = xm[:, :, w]; a = np.abs(xw).max(2, keepdims=True); xw = xw / np.where(a > 0, a, 1)
                h = m(torch.from_numpy(xw.reshape(len(xw), -1)).float().to(DEV)).last_hidden_state.mean(1)
                fs.append(h.cpu())
            out.append((fs[0] + fs[1]) / 2)
    return torch.cat(out).numpy()


if __name__ == '__main__':
    X = np.load(((os.environ.get('SEQUEL_ROOT') or os.path.expanduser('~/sequel_work')) + '/data/proc/ptbxl/x.npy'), mmap_mode='r')[:8]
    for n in ['ecgfounder12', 'ecgfounder1', 'merl_res18', 'hubert_base']:
        f = feats(n, X, [0] if n == 'ecgfounder1' else None); print(n, f.shape, float(np.abs(f).mean()))
