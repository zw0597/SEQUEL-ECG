"""MERL (ResNet18) zero-shot on the MERL benchmark test splits with the official CKEPE prompts (one prompt string per class,
as in MERL's zeroshot_val.py), for a head-to-head comparison with TRACE. Also computes TRACE with the same whole-string prompts.
Writes runs/results/bench_merl_zeroshot.json and adds '|zs_whole' keys to TRACE's bench json."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import featcache, evalkit
from eval_benchmark import TASKS, load_task
from scipy.signal import resample_poly
R = (os.environ.get('TRACE_ROOT') or os.path.expanduser('~/trace_work')) + (''); M = f'{R}/baselines/src_MERL-ICML2024/MERL-ICML2024-HEAD'
sys.path.insert(0, f'{M}/utils')
import utils_builder
cfg = {'ecg_model': 'resnet18', 'num_leads': 12, 'text_model': 'ncbi/MedCPT-Query-Encoder', 'free_layers': 6, 'feature_dim': 768,
       'projection_head': {'mlp_hidden_size': 256, 'projection_size': 256}}
dev = 'mps'
model = utils_builder.ECGCLIP(cfg)
sd = torch.load(f'{R}/baselines/merl_w/res18_best_ckpt.pth', map_location='cpu', weights_only=False)
sd = {k.replace('module.', ''): v for k, v in sd.items()}
print(model.load_state_dict(sd, strict=False))
model = model.to(dev).eval()
model._tokenize = lambda text: model.tokenizer(text, add_special_tokens=True, truncation=True, max_length=256, padding='max_length', return_tensors='pt')
prompts = json.load(open(f'{M}/zeroshot/CKEPE_prompt.json'))


@torch.no_grad()
def class_emb(names):
    out = []
    for n in names:
        t = model._tokenize([prompts.get(n, n).lower()])
        e = model.proj_t(model.get_text_emb(t.input_ids.to(dev), t.attention_mask.to(dev)))
        out.append(torch.nn.functional.normalize(e, dim=-1)[0])
    return torch.stack(out).T


@torch.no_grad()
def ecg_emb(X, leads):
    out = []
    for s in range(0, len(X), 128):
        x = np.asarray(X[s:s + 128]).astype(np.float32); xm = np.zeros_like(x); xm[:, leads] = x[:, leads]
        x5 = resample_poly(xm, 5, 1, axis=2); mn, mx = x5.min((1, 2), keepdims=True), x5.max((1, 2), keepdims=True)
        x5 = (x5 - mn) / (mx - mn + 1e-8)
        e = model.ext_ecg_emb(torch.from_numpy(x5).float().to(dev)); out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out).numpy()


res = {}; tr_p = f'{R}/runs/results/bench_trace_trace_main_state+trait.json'; tr = json.load(open(tr_p))
tm = evalkit.load_trace('trace_main')
for task in TASKS:
    ds, cols, sp = load_task(task); ite, yte = sp['test']
    W = class_emb(cols).cpu().numpy()
    for cname, leads in [('12', list(range(12))), ('I', [0])]:
        X = featcache.load_x(ds)
        o = np.argsort(ite); Xs = np.empty((len(ite), 12, 1000), np.float16); Xs[o] = X[ite[o]]
        S = ecg_emb(Xs, leads) @ W
        res[f'{task}|{cname}|zs'] = {'auc': evalkit.macro_auc(yte, S)}
        U = featcache.get('trace:trace_main', ds, cname)['u'][ite]
        names, S2 = evalkit.zero_shot_scores(tm, U, {c: [prompts.get(c, c)] for c in cols})
        tr[f'{task}|{cname}|zs_whole'] = {'auc': evalkit.macro_auc(yte, S2)}
        print(task, cname, 'MERL', round(res[f'{task}|{cname}|zs']['auc'], 4), 'TRACE(split)', round(tr.get(f'{task}|{cname}|zs', {}).get('auc', np.nan), 4),
              'TRACE(whole)', round(tr[f'{task}|{cname}|zs_whole']['auc'], 4), flush=True)
json.dump(res, open(f'{R}/runs/results/bench_merl_zeroshot.json', 'w'), indent=1); json.dump(tr, open(tr_p, 'w'), indent=1)
