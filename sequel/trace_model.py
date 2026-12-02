"""TRACE: Temporally-aware, Report-Aligned, Configuration-Elastic ECG encoder.
Lead-wise patch tokens + lead/time embeddings + factorised (temporal | cross-lead) attention.
Accepts any subset of the 12 standard leads (lead_idx) and an optional key-padding lead mask."""
import math, torch, torch.nn as nn, torch.nn.functional as F

NL, T = 12, 1000
P = 50                           # patch length (0.5 s)
NT = T // P                      # 20 time tokens per lead


class Attn(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)

    def forward(s, x, kpm=None):  # x (N, L, d); kpm (N, L) True = keep
        N, L, d = x.shape
        q, k, v = s.qkv(x).view(N, L, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        m = None if kpm is None else kpm[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return s.o(y.transpose(1, 2).reshape(N, L, d))


class Block(nn.Module):
    def __init__(s, d, h, r=4, dp=0.0):
        super().__init__()
        s.n1, s.n2, s.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.ta, s.sa = Attn(d, h), Attn(d, h)
        s.mlp = nn.Sequential(nn.Linear(d, r * d), nn.GELU(), nn.Linear(r * d, d))
        s.dp = dp

    def _dp(s, y):
        if not s.training or s.dp == 0: return y
        keep = (torch.rand(y.shape[0], *([1] * (y.dim() - 1)), device=y.device) > s.dp).to(y.dtype)
        return y * keep / (1 - s.dp)

    def forward(s, x, lmask):  # x (B, L, NT, d); lmask (B, L) bool
        B, L, Tn, d = x.shape
        x = x + s._dp(s.ta(s.n1(x).reshape(B * L, Tn, d)).view(B, L, Tn, d))
        xs = s.n2(x).transpose(1, 2).reshape(B * Tn, L, d)
        km = lmask[:, None, :].expand(B, Tn, L).reshape(B * Tn, L)
        x = x + s._dp(s.sa(xs, km).view(B, Tn, L, d).transpose(1, 2))
        return x + s._dp(s.mlp(s.n3(x)))


class TraceEncoder(nn.Module):
    def __init__(s, d=256, depth=6, heads=8, dout=256, dp=0.1):
        super().__init__()
        s.d = d
        s.patch = nn.Sequential(nn.Linear(P, d), nn.GELU(), nn.Linear(d, d))  # within-patch morphology (MLP)
        s.lead_emb = nn.Parameter(torch.randn(NL, d) * 0.02)
        s.time_emb = nn.Parameter(torch.randn(NT, d) * 0.02)
        s.mask_tok = nn.Parameter(torch.zeros(d))
        s.blocks = nn.ModuleList([Block(d, heads, dp=dp * i / max(1, depth - 1)) for i in range(depth)])
        s.norm = nn.LayerNorm(d)
        s.pool_q = nn.Parameter(torch.randn(2, d) * 0.02)                 # [trait, state] attentive-pool queries
        s.pool = nn.MultiheadAttention(d, heads, batch_first=True)
        s.trait = nn.Sequential(nn.Linear(d, dout), nn.LayerNorm(dout))
        s.state = nn.Sequential(nn.Linear(d, dout), nn.LayerNorm(dout))
        s.recon = nn.Linear(d, P)                                         # SimMIM-style linear decoder

    def tokens(s, x, lead_idx, tok_mask=None, lmask=None):
        """x (B, L, T) for the leads in lead_idx (list/1-D tensor of standard indices)."""
        B, L, _ = x.shape
        h = s.patch(x.reshape(B, L, NT, P))
        if tok_mask is not None:                                          # (B, L, NT) True = masked
            h = torch.where(tok_mask[..., None], s.mask_tok.to(h.dtype), h)
        h = h + s.lead_emb[lead_idx][None, :, None, :] + s.time_emb[None, None]
        if lmask is None: lmask = torch.ones(B, L, dtype=torch.bool, device=x.device)
        for b in s.blocks: h = b(h, lmask)
        return s.norm(h), lmask

    def forward(s, x, lead_idx, tok_mask=None, lmask=None):
        h, lmask = s.tokens(x, lead_idx, tok_mask, lmask)
        B, L, Tn, d = h.shape
        kv = h.reshape(B, L * Tn, d)
        kpm = ~lmask[:, :, None].expand(B, L, Tn).reshape(B, L * Tn)      # True = ignore
        q = s.pool_q[None].expand(B, -1, -1)
        pooled, _ = s.pool(q, kv, kv, key_padding_mask=kpm, need_weights=False)
        return dict(trait=s.trait(pooled[:, 0]), state=s.state(pooled[:, 1]), tok=h,
                    recon=s.recon(h))                                      # recon (B, L, NT, P)


def fourier_dt(dt_days, n=8):
    """Fourier features of log(1+Δt in days)."""
    u = torch.log1p(dt_days.clamp(min=0))[:, None]
    f = 2 ** torch.arange(n, device=u.device, dtype=u.dtype)[None] * 0.25
    return torch.cat([u, torch.sin(u * f), torch.cos(u * f)], 1)


class ChangeHead(nn.Module):
    """Δt-conditioned serial-change head: predicts newly appearing / resolved report statements."""
    def __init__(s, dz, K, nf=8, hid=512):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(3 * dz + 2 * nf + 1, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
        s.new, s.res, s.any = nn.Linear(hid, K), nn.Linear(hid, K), nn.Linear(hid, 1)

    def forward(s, z_cur, z_prev, dt_days):
        h = s.net(torch.cat([z_cur - z_prev, z_cur * z_prev, z_prev, fourier_dt(dt_days)], 1))
        return s.new(h), s.res(h), s.any(h)[:, 0], h


class Trace(nn.Module):
    def __init__(s, d=256, depth=6, heads=8, dz=256, dtext=768, K=150, nmeas=11):
        super().__init__()
        s.enc = TraceEncoder(d, depth, heads, dz)
        s.img_proj = nn.Sequential(nn.Linear(dz, dz), nn.GELU(), nn.Linear(dz, dz))
        s.txt_proj = nn.Sequential(nn.Linear(dtext, 512), nn.GELU(), nn.Linear(512, dz))
        s.meas = nn.Sequential(nn.Linear(2 * dz, 256), nn.GELU(), nn.Linear(256, nmeas))
        s.trait_proj = nn.Sequential(nn.Linear(dz, dz), nn.GELU(), nn.Linear(dz, 128))
        s.change = ChangeHead(dz, K)
        s.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def embed_text(s, e):
        return F.normalize(s.txt_proj(e), dim=-1)

    def embed_ecg(s, state):
        return F.normalize(s.img_proj(state), dim=-1)


Sequel = Trace  # public model name (SEQUEL); the class keeps its development name
