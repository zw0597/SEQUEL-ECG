"""TRACE pretraining on MIMIC-IV-ECG (train patients only).
Objectives: masked patch reconstruction, concept-soft report contrast, measurement grounding,
trait (patient) contrast, Δt-conditioned report-change prediction, lead-subset self-distillation, trait/state decorrelation.
usage: pretrain.py --tag NAME [--steps N] [--no_serial] [--no_trait] [--hard_clip] [--no_meas] [--no_distill] ..."""
import os, sys, json, time, math, argparse, threading, queue, numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from trace_model import Trace, NT, P

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--steps', type=int, default=30000)
ap.add_argument('--bs', type=int, default=128)
ap.add_argument('--lr', type=float, default=5e-4)
ap.add_argument('--wd', type=float, default=0.05)
ap.add_argument('--d', type=int, default=256)
ap.add_argument('--depth', type=int, default=6)
ap.add_argument('--mask', type=float, default=0.3)
ap.add_argument('--p_full', type=float, default=0.4)
ap.add_argument('--p_self', type=float, default=0.15)
ap.add_argument('--gamma', type=float, default=2.0)
ap.add_argument('--w', type=str, default='mae=1,text=1,meas=0.5,trait=0.5,change=0.5,distill=1,decor=0.1')
for f in ['no_serial', 'no_trait', 'hard_clip', 'no_meas', 'no_distill', 'no_text', 'no_mae', 'no_compile']:
    ap.add_argument('--' + f, action='store_true')
ap.add_argument('--frac', type=float, default=1.0, help='fraction of train patients (data-scaling ablation)')
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
W = {k: float(v) for k, v in (kv.split('=') for kv in args.w.split(','))}
if args.no_serial: W['change'] = 0
if args.no_trait: W['trait'] = 0; W['decor'] = 0
if args.no_meas: W['meas'] = 0
if args.no_distill: W['distill'] = 0; args.p_full = 1.0
if args.no_text: W['text'] = 0
if args.no_mae: W['mae'] = 0

ROOT = (os.environ.get('TRACE_ROOT') or os.path.expanduser('~/trace_work')) + ('')
RUN = f'{ROOT}/runs/{args.tag}'; os.makedirs(RUN, exist_ok=True)
dev = torch.device('mps')
torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)

# ---------------- data ----------------
from mimic_data import load_mimic
D = load_mimic()
X, meta, C, REP, MEAS, MMASK = D['x'], D['meta'], D['concepts'], D['rep_emb'], D['meas'], D['meas_mask']
tr = np.where(meta.split.values == 'train')[0]
if args.frac < 1:
    subj = meta.subject_id.values[tr]; us = np.unique(subj)
    keep = set(rng.choice(us, int(len(us) * args.frac), replace=False)); tr = tr[np.isin(subj, list(keep))]
ok = tr[D['good'][tr]]
first = D['first']                    # index of the subject's first ECG
has_prior = ok[(ok > first[ok])]
tdays = D['tdays']
print(f'train ECGs {len(ok)}, with prior {len(has_prior)}', flush=True)
json.dump(vars(args) | {'W': W, 'n_train': int(len(ok))}, open(f'{RUN}/args.json', 'w'), indent=1)

SUBSETS = [[0], [1], [0, 1], [0, 1, 2, 3, 4, 5], list(range(6, 12)), [0, 1] + list(range(6, 12)), [1, 6, 10]]


def sample_batch():
    B = args.bs
    nself = int(round(B * args.p_self)) if not args.no_serial or not args.no_trait else B
    cur = np.concatenate([rng.choice(has_prior, B - nself), rng.choice(ok, nself)])
    prev = cur.copy()
    for k in range(B - nself):
        i = cur[k]; f = first[i]
        prev[k] = i - 1 if rng.random() < 0.5 else rng.integers(f, i)
    is_self = np.zeros(B, bool); is_self[B - nself:] = True
    badp = ~D['good'][prev]; prev[badp] = cur[badp]; is_self |= badp
    if rng.random() < args.p_full: sub = list(range(12))
    elif rng.random() < 0.85: sub = SUBSETS[rng.integers(len(SUBSETS))]
    else: sub = sorted(rng.choice(12, rng.integers(1, 12), replace=False).tolist())
    idx = np.concatenate([cur, prev]); o = np.argsort(idx); xs = np.empty((2 * B, 12, 1000), np.float16)
    xs[o] = X[idx[o]]
    dt = np.clip(tdays[cur] - tdays[prev], 0, None)
    return dict(xc=xs[:B], xp=xs[B:], cur=cur, prev=prev, dt=dt.astype(np.float32), sub=sub, self=is_self)


def loader(q):
    while True: q.put(sample_batch())


q = queue.Queue(maxsize=6)
for _ in range(3): threading.Thread(target=loader, args=(q,), daemon=True).start()

# ---------------- model ----------------
K = C.shape[1]
model = Trace(d=args.d, depth=args.depth, K=K, nmeas=MEAS.shape[1], dtext=REP.shape[1]).to(dev)
enc = model.enc if args.no_compile else torch.compile(model.enc)
dec, nodec = [], []
for n, p_ in model.named_parameters():
    (nodec if p_.ndim < 2 or 'emb' in n or 'tok' in n or 'pool_q' in n else dec).append(p_)
opt = torch.optim.AdamW([{'params': dec, 'weight_decay': args.wd}, {'params': nodec, 'weight_decay': 0}], lr=args.lr, betas=(0.9, 0.98))
step0 = 0
if os.path.exists(f'{RUN}/ckpt.pt'):
    ck = torch.load(f'{RUN}/ckpt.pt', map_location='cpu'); model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
    step0 = ck['step']; print('resumed at', step0, flush=True)
warm = 1000


def lr_at(s):
    return args.lr * min(1, s / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))


Ct = torch.tensor(C, dtype=torch.float32)
REPt = torch.tensor(REP); MEASt = torch.tensor(MEAS); MMt = torch.tensor(MMASK)
HAS_TXT = torch.tensor(D['has_text'])


def soft_targets(ci, si):
    """concept-Jaccard soft targets (rows sum to 1); hard identity if --hard_clip"""
    n = ci.shape[0]
    if args.hard_clip: return torch.eye(n, device=dev)
    inter = ci @ ci.T; uni = ci.sum(1)[:, None] + ci.sum(1)[None] - inter
    J = torch.where(uni > 0, inter / uni.clamp(min=1), torch.zeros_like(inter))
    same_rep = (si[:, None] == si[None]).float()                         # identical report string
    T = torch.maximum(J ** args.gamma, same_rep) + torch.eye(n, device=dev)
    return T / T.sum(1, keepdim=True)


def run_enc(x, sub, mask_ratio):
    x = torch.from_numpy(x[:, sub]).to(dev, non_blocking=True).float()
    B, L, _ = x.shape
    tm = (torch.rand(B, L, NT, device=dev) < mask_ratio) if mask_ratio > 0 else None
    li = torch.tensor(sub, device=dev)
    with torch.autocast('mps', dtype=torch.bfloat16):
        o = enc(x, li, tm)
    o = {k: v.float() for k, v in o.items()}
    if tm is not None and W['mae'] > 0:
        tgt = x.view(B, L, NT, P)
        o['l_mae'] = ((o['recon'] - tgt) ** 2).mean(-1)[tm].mean()
    else:
        o['l_mae'] = torch.zeros((), device=dev)
    return o


log = open(f'{RUN}/log.jsonl', 'a'); t0 = time.time(); hist = {}
model.train()
for step in range(step0, args.steps):
    for g in opt.param_groups: g['lr'] = lr_at(step)
    b = q.get(); B = args.bs
    full = list(range(12))
    oc = run_enc(b['xc'], b['sub'], args.mask)
    op = run_enc(b['xp'], full, args.mask)
    idx = torch.from_numpy(np.concatenate([b['cur'], b['prev']]))
    st = torch.cat([oc['state'], op['state']]); trt = torch.cat([oc['trait'], op['trait']])
    L = {'mae': 0.5 * (oc['l_mae'] + op['l_mae'])}
    # report contrast (state)
    if W['text'] > 0:
        ht = HAS_TXT[idx].to(dev)
        u = model.embed_ecg(st[ht]); t = model.embed_text(REPt[idx][ht.cpu()].to(dev))
        tgt = soft_targets(Ct[idx][ht.cpu()].to(dev), torch.from_numpy(D['rep_id'][idx.numpy()][ht.cpu().numpy()]).to(dev))
        s = model.logit_scale.exp().clamp(max=100)
        lg = s * u @ t.T
        L['text'] = 0.5 * (-(tgt * F.log_softmax(lg, 1)).sum(1).mean() - (tgt.T * F.log_softmax(lg.T, 1)).sum(1).mean()
                           if not args.hard_clip else F.cross_entropy(lg, torch.arange(len(u), device=dev)) + F.cross_entropy(lg.T, torch.arange(len(u), device=dev)))
    # measurement grounding
    if W['meas'] > 0:
        pm = model.meas(torch.cat([trt, st], 1)); mm = MMt[idx].to(dev)
        L['meas'] = (F.smooth_l1_loss(pm, MEASt[idx].to(dev), reduction='none') * mm).sum() / mm.sum().clamp(min=1)
    # trait contrast: same patient across time
    if W['trait'] > 0:
        a = F.normalize(model.trait_proj(oc['trait']), dim=-1); c = F.normalize(model.trait_proj(op['trait']), dim=-1)
        lg = a @ c.T / 0.1
        same = torch.from_numpy(D['subj'][b['cur']][:, None] == D['subj'][b['prev']][None]).to(dev).float()
        L['trait'] = 0.5 * (-(same / same.sum(1, keepdim=True) * F.log_softmax(lg, 1)).sum(1).mean()
                            - (same.T / same.T.sum(1, keepdim=True) * F.log_softmax(lg.T, 1)).sum(1).mean())
        zt = (trt - trt.mean(0)) / (trt.std(0) + 1e-4); zs = (st - st.mean(0)) / (st.std(0) + 1e-4)
        L['decor'] = ((zt.T @ zs) / len(zt)).pow(2).mean()
    # serial change (Δt-conditioned, report-supervised)
    if W['change'] > 0:
        cc, cp = Ct[b['cur']].to(dev), Ct[b['prev']].to(dev)
        new, res = cc * (1 - cp), cp * (1 - cc)
        anyc = ((new + res).sum(1) > 0).float()
        ln, lr_, la, _ = model.change(oc['state'], op['state'], torch.from_numpy(b['dt']).to(dev))
        L['change'] = F.binary_cross_entropy_with_logits(ln, new) * 10 + F.binary_cross_entropy_with_logits(lr_, res) * 10 \
            + F.binary_cross_entropy_with_logits(la, anyc)
    # lead-subset self-distillation to the 12-lead view of the same ECG
    if W['distill'] > 0 and len(b['sub']) < 12:
        with torch.no_grad():
            ot = run_enc(b['xc'], full, 0.0)
        L['distill'] = (1 - F.cosine_similarity(oc['state'], ot['state']).mean()) + (1 - F.cosine_similarity(oc['trait'], ot['trait']).mean())
    loss = sum(W[k] * v for k, v in L.items())
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    for k, v in L.items(): hist.setdefault(k, []).append(float(v))
    if (step + 1) % 50 == 0:
        rec = {'step': step + 1, 'lr': lr_at(step), 'sec': round(time.time() - t0, 1)} | {k: round(float(np.mean(v)), 4) for k, v in hist.items()}
        log.write(json.dumps(rec) + '\n'); log.flush(); print(rec, flush=True); hist = {}
    if (step + 1) % 1000 == 0 or step + 1 == args.steps:
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step + 1}, f'{RUN}/ckpt.tmp')
        os.replace(f'{RUN}/ckpt.tmp', f'{RUN}/ckpt.pt')
        if (step + 1) % 10000 == 0: torch.save({'model': model.state_dict(), 'step': step + 1}, f'{RUN}/model_{step+1}.pt')
torch.save({'model': model.state_dict(), 'step': args.steps}, f'{RUN}/model_final.pt')
open(f'{RUN}/DONE', 'w').write('ok')
print('DONE', flush=True)
