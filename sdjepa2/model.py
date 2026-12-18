"""SD-JEPA v2 network (protocol section 4). Requires torch.

A shared column encoder maps each borehole to NBIN depth tokens. The predictor starts the hidden
query column from depth embeddings and alternates (i) cross-attention from query bins to every
context bin, with an additive per-head bias of horizontal geometry and depth offset, and (ii)
self-attention along the query column. JEPA regresses predictor outputs onto layer-normalised depth
tokens of the query borehole computed by an exponential-moving-average copy of the column encoder.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import DZ, LOG_SPT_CAP, NBIN, NCLASS

FEAT = NCLASS + 4          # one-hot class, observed flag, SPT value, exact flag, refusal flag


def features(cls, spt_val, spt_flag):
    """cls [..., B] long (-1 unobserved), spt_val [..., B] float (NaN none), spt_flag [..., B] int."""
    obs = cls >= 0
    oh = F.one_hot(cls.clamp(min=0), NCLASS).float() * obs[..., None]
    f1 = (spt_flag == 1).float()
    f2 = (spt_flag == 2).float()
    v = torch.nan_to_num(spt_val.float(), nan=0.0) / LOG_SPT_CAP * (f1 + f2)
    return torch.cat([oh, obs[..., None].float(), v[..., None], f1[..., None], f2[..., None]], -1)


class ColumnEncoder(nn.Module):
    def __init__(self, d, heads, layers):
        super().__init__()
        self.inp = nn.Linear(FEAT, d)
        self.depth = nn.Parameter(torch.randn(NBIN, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, feat):                       # [..., NBIN, FEAT] -> [..., NBIN, d]
        lead = feat.shape[:-2]
        h = self.inp(feat) + self.depth
        h = self.tf(h.reshape(-1, NBIN, h.shape[-1]))
        return self.norm(h).reshape(*lead, NBIN, -1)


class SpatialBias(nn.Module):
    """Low-rank bias b[h, q, (n, k)] = sum_r H[n, h, r](geometry) * V[h, r, q, k](depth offset)."""

    def __init__(self, heads, rank, use_distance):
        super().__init__()
        self.heads, self.rank, self.use_distance = heads, rank, use_distance
        self.hmlp = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, heads * rank))
        self.vmlp = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, heads * rank))
        dz = (torch.arange(NBIN)[None, :] - torch.arange(NBIN)[:, None]).float() * DZ   # [q, k]
        self.register_buffer('dzf', torch.stack([dz / 5, dz.abs() / 5, torch.ones_like(dz)], -1),
                             persistent=False)

    def forward(self, dxy):                        # dxy [B, N, 2] metres (context minus query)
        B, N, _ = dxy.shape
        r = dxy.norm(dim=-1, keepdim=True)
        g = torch.cat([torch.log1p(r / 10), r / 500, dxy / (r + 1)], -1)
        if not self.use_distance:
            g = torch.zeros_like(g)
        Hf = self.hmlp(g).view(B, N, self.heads, self.rank)
        V = self.vmlp(self.dzf).view(NBIN, NBIN, self.heads, self.rank).permute(2, 3, 0, 1)
        bias = torch.einsum('bnhr,hrqk->bhqnk', Hf, V)
        return bias.reshape(B, self.heads, NBIN, N * NBIN)


class CrossBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.lnq, self.lnm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.lns = nn.LayerNorm(d)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.lnf = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mem, bias):
        B, L, d = x.shape
        M = mem.shape[1]
        dh = d // self.h
        q = self.q(self.lnq(x)).view(B, L, self.h, dh).transpose(1, 2)
        m = self.lnm(mem)
        k = self.k(m).view(B, M, self.h, dh).transpose(1, 2)
        v = self.v(m).view(B, M, self.h, dh).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.o(a.transpose(1, 2).reshape(B, L, d))
        y = self.lns(x)
        x = x + self.sa(y, y, y, need_weights=False)[0]
        return x + self.ff(self.lnf(x))


class SDJEPA(nn.Module):
    def __init__(self, d=128, heads=4, enc_layers=2, pred_layers=3, rank=4, use_distance=True):
        super().__init__()
        self.encoder = ColumnEncoder(d, heads, enc_layers)
        self.target = copy.deepcopy(self.encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.bias = SpatialBias(heads, rank, use_distance)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.qdepth = nn.Parameter(torch.randn(NBIN, d) * 0.02)
        self.qbase = nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList(CrossBlock(d, heads) for _ in range(pred_layers))
        self.norm = nn.LayerNorm(d)
        self.cls_head = nn.Linear(d, NCLASS)
        self.rock_head = nn.Linear(d, 1)
        self.spt_head = nn.Linear(d, 2)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.heads = heads

    def predict(self, ctx_feat, ctx_obs, ctx_valid, dxy, return_tokens=False):
        """ctx_feat [B, N, NBIN, FEAT], ctx_obs [B, N, NBIN] bool, ctx_valid [B, N] bool, dxy [B, N, 2]."""
        B, N = ctx_valid.shape
        tokens = self.encoder(ctx_feat)
        mem = tokens.reshape(B, N * NBIN, -1)
        mem = torch.cat([self.null.expand(B, 1, -1).to(mem.dtype), mem], 1)
        bias = self.bias(dxy)
        hide = ~(ctx_obs & ctx_valid[..., None]).reshape(B, 1, 1, N * NBIN)
        bias = bias.masked_fill(hide, float('-inf'))
        bias = torch.cat([bias.new_zeros(B, self.heads, NBIN, 1), bias], -1)
        x = (self.qbase + self.qdepth).expand(B, NBIN, -1)
        for blk in self.blocks:
            x = blk(x, mem, bias)
        return (self.norm(x), tokens) if return_tokens else self.norm(x)

    def outputs(self, z):
        return dict(logits=self.cls_head(z), hazard=self.rock_head(z)[..., 0], spt=self.spt_head(z))

    @torch.no_grad()
    def target_tokens(self, q_feat):
        t = self.target(q_feat)
        return F.layer_norm(t.float(), t.shape[-1:])

    @torch.no_grad()
    def ema_update(self, momentum):
        for pt, p in zip(self.target.parameters(), self.encoder.parameters()):
            pt.mul_(momentum).add_(p.detach(), alpha=1 - momentum)


# ----------------------------------------------------------------------------- losses
def rock_log_terms(hazard):
    log_h = F.logsigmoid(hazard.float())
    log_1mh = F.logsigmoid(-hazard.float())
    cum = torch.cumsum(log_1mh, 1)                                       # log P(no rock in bins <= i)
    before = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], 1)   # log P(no rock in bins < i)
    return log_h, before, cum


def rock_nll(hazard, rock, rock_obs, term):
    """Discrete-time hazard likelihood with right-censoring at the termination (or 40 m)."""
    log_h, before, cum = rock_log_terms(hazard)
    b_r = torch.floor(rock / DZ).long()
    event = rock_obs & (b_r < NBIN)
    br = b_r.clamp(0, NBIN - 1)
    ll_event = log_h.gather(1, br[:, None])[:, 0] + before.gather(1, br[:, None])[:, 0]
    c = torch.where(rock_obs, rock, term)
    b_c = torch.floor(c / DZ).long()
    ll_cens = torch.where(b_c >= NBIN, cum[:, -1], before.gather(1, b_c.clamp(0, NBIN - 1)[:, None])[:, 0])
    return -torch.where(event, ll_event, ll_cens).mean()


def spt_nll(spt_out, val, flag):
    mu = spt_out[..., 0].float()
    log_s = spt_out[..., 1].float().clamp(-3, 2)
    s = log_s.exp()
    v = torch.nan_to_num(val.float(), nan=0.0)
    exact = flag == 1
    cens = flag == 2
    nll_e = 0.5 * ((v - mu) / s) ** 2 + log_s
    nll_c = -torch.special.log_ndtr((mu - LOG_SPT_CAP) / s)
    n = (exact | cens).sum()
    if n == 0:
        return mu.sum() * 0.0
    return (nll_e * exact + nll_c * cens).sum() / n


def supervised_loss(out, q, w_rock=0.2, w_spt=0.2):
    obs = q['cls'] >= 0
    ce = F.cross_entropy(out['logits'][obs].float(), q['cls'][obs])
    rn = rock_nll(out['hazard'], q['rock'], q['rock_obs'], q['term'])
    sn = spt_nll(out['spt'], q['spt_val'], q['spt_flag'])
    return ce + w_rock * rn + w_spt * sn, dict(ce=ce.item(), rock=rn.item(), spt=sn.item())


def jepa_loss(model, z, q_feat, q_obs):
    pred = model.proj(z).float()
    target = model.target_tokens(q_feat)
    se = ((pred - target) ** 2).mean(-1)
    loss = (se * q_obs).sum() / q_obs.sum().clamp(min=1)
    stats = dict(target_std=target.std(0).mean().item(), pred_std=pred.std(0).mean().item())
    return loss, stats


# ----------------------------------------------------------------------------- inference helpers
@torch.no_grad()
def rock_distribution(hazard):
    """Probability of first rock in each bin and beyond 40 m: ([B, NBIN], [B])."""
    log_h, before, cum = rock_log_terms(hazard)
    return (log_h + before).exp(), cum[:, -1].exp()


def rock_quantile(p_bin, p_beyond, level):
    """Depth (m) at which the cumulative first-rock probability reaches `level`; 40 m if beyond."""
    cdf = torch.cumsum(p_bin, 1)
    hit = cdf >= level
    b = torch.argmax(hit.int(), 1)
    reached = hit.any(1)
    prev = torch.where(b > 0, cdf.gather(1, (b - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(b, dtype=cdf.dtype))
    here = p_bin.gather(1, b[:, None])[:, 0].clamp(min=1e-9)
    frac = ((level - prev) / here).clamp(0, 1)
    depth = (b.float() + frac) * DZ
    return torch.where(reached, depth, torch.full_like(depth, NBIN * DZ))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def cosine_lr(step, total, base, warmup=300):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
