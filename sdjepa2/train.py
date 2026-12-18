"""GPU training and inference for SD-JEPA v2 (protocol section 4). Requires torch.

Episodes reproduce the evaluation geometry: a hidden query borehole, up to K_CONTEXT visible holes
chosen from its precomputed admissible candidates after a random thinning radius. Batches are drawn
from a generator seeded by (seed, step), so the JEPA model and the supervised control with the same
seed see identical batches, and a resumed run continues the exact sequence.
"""
import json
import os
import time

import numpy as np
import torch

from .common import K_CONTEXT, MIN_SEP, NBIN, TRAIN_THIN_RADII, load_npz, save_json
from .model import (SDJEPA, cosine_lr, count_parameters, features, jepa_loss, rock_distribution,
                    supervised_loss)


class Atlas:
    """Borehole tensors resident on the device."""

    def __init__(self, arrays, device):
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
        self.device = device
        self.xy = t(arrays['xy'], torch.float64)
        self.cls = t(arrays['cls'], torch.int8)
        self.spt_val = t(arrays['spt_val'], torch.float16)
        self.spt_flag = t(arrays['spt_flag'], torch.int8)
        self.rock = t(arrays['rock'], torch.float32)
        self.rock_obs = t(arrays['rock_obs'], torch.bool)
        self.term = t(arrays['term'], torch.float32)

    def column(self, idx):
        """Features of holes idx (any shape, -1 = padding)."""
        safe = idx.clamp(min=0).long()
        cls = self.cls[safe].long()
        cls = torch.where((idx >= 0)[..., None], cls, torch.full_like(cls, -1))
        return cls, self.spt_val[safe].float(), self.spt_flag[safe].long() * (idx >= 0)[..., None]


def thin_torch(cand_idx, cand_dist, radius, k=K_CONTEXT):
    """GPU version of episodes.thin with a per-row radius tensor."""
    ok = (cand_idx >= 0) & torch.isfinite(cand_dist) & (cand_dist >= MIN_SEP)
    ok &= (radius[:, None] <= 0) | (cand_dist > radius[:, None])
    rank = torch.cumsum(ok.int(), 1) - 1
    sel = ok & (rank < k)
    out_i = torch.full((cand_idx.shape[0], k + 1), -1, dtype=cand_idx.dtype, device=cand_idx.device)
    out_d = torch.full((cand_idx.shape[0], k + 1), float('inf'), device=cand_idx.device)
    col = torch.where(sel, rank, torch.full_like(rank, k))         # overflow column k is discarded
    out_i.scatter_(1, col.long(), torch.where(sel, cand_idx, torch.full_like(cand_idx, -1)))
    out_d.scatter_(1, col.long(), torch.where(sel, cand_dist, torch.full_like(cand_dist, float('inf'))))
    return out_i[:, :k], out_d[:, :k]


def episode(atlas, q, cand_idx, cand_dist, radius, with_target=True):
    """Model inputs (and targets) for queries q [B] with candidates [B, Kc] and radii [B]."""
    ctx, _ = thin_torch(cand_idx, cand_dist, radius)
    valid = ctx >= 0
    c_cls, c_val, c_flag = atlas.column(ctx)
    batch = dict(ctx_feat=features(c_cls, c_val, c_flag), ctx_obs=c_cls >= 0, ctx_valid=valid,
                 dxy=torch.where(valid[..., None],
                                 (atlas.xy[ctx.clamp(min=0).long()] - atlas.xy[q.long()][:, None, :]),
                                 torch.zeros((), dtype=torch.float64, device=atlas.device)).float())
    if with_target:
        q_cls, q_val, q_flag = atlas.column(q)
        batch['q'] = dict(cls=q_cls, spt_val=q_val, spt_flag=q_flag, rock=atlas.rock[q.long()],
                          rock_obs=atlas.rock_obs[q.long()], term=atlas.term[q.long()])
        batch['q_feat'] = features(q_cls, q_val, q_flag)
    return batch


def _amp(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else \
        torch.autocast('cpu', enabled=False)


def variance_hinge(tokens, obs):
    """Keep the content part of online encoder tokens from collapsing (std across samples >= 1)."""
    x = tokens.float()                                  # [B, N, NBIN, d]
    m = obs[..., None].float()
    mean = (x * m).sum((0, 1), keepdim=True) / m.sum((0, 1), keepdim=True).clamp(min=1)
    var = (((x - mean) ** 2) * m).sum((0, 1)) / m.sum((0, 1)).clamp(min=2)   # [NBIN, d]
    return torch.relu(1.0 - torch.sqrt(var + 1e-4)).mean()


def forward_losses(model, b, cfg, phase):
    """phase: 'jepa' (pretraining), 'joint' (supervised + JEPA auxiliary) or 'sup'."""
    z, tokens = model.predict(b['ctx_feat'], b['ctx_obs'], b['ctx_valid'], b['dxy'], return_tokens=True)
    logs = {}
    total = z.new_zeros(()).float()
    if phase in ('jepa', 'joint'):
        jl, st = jepa_loss(model, z, b['q_feat'], b['q']['cls'] >= 0)
        weight = 1.0 if phase == 'jepa' else cfg['jepa_aux_weight']
        total = total + weight * jl
        logs.update(jepa=jl.item(), **st)
        if cfg['variance_weight'] > 0:
            vh = variance_hinge(tokens, b['ctx_obs'] & b['ctx_valid'][..., None])
            total = total + cfg['variance_weight'] * vh
            logs['var_hinge'] = vh.item()
    if phase in ('joint', 'sup'):
        out = model.outputs(z)
        sl, st = supervised_loss(out, b['q'], cfg['w_rock'], cfg['w_spt'])
        total = total + sl
        logs.update(sup=sl.item(), **st)
    return total, logs


class Sampler:
    """Project-balanced query sampling: each project contributes in proportion to min(n, 8)."""

    def __init__(self, project_codes, device):
        _, inv, counts = np.unique(project_codes, return_inverse=True, return_counts=True)
        w = np.minimum(counts, 8) / counts
        self.weights = torch.as_tensor(w[inv], dtype=torch.float32, device=device)

    def draw(self, gen, n):
        return torch.multinomial(self.weights, n, replacement=True, generator=gen)


def _generator(device, seed, step):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed) * 1_000_003 + int(step))
    return g


@torch.no_grad()
def validation_loss(model, atlas, val, radii, cfg):
    model.eval()
    tot, n = 0.0, 0
    dev = atlas.device
    for r in radii:
        for a in range(0, len(val['q']), cfg['eval_batch']):
            sl = slice(a, a + cfg['eval_batch'])
            q = val['q'][sl]
            rad = torch.full((len(q),), float(r), device=dev)
            b = episode(atlas, q, val['cand_idx'][sl], val['cand_dist'][sl], rad)
            with _amp(dev):
                loss, _ = forward_losses(model, b, cfg, 'sup')
            tot += loss.item() * len(q)
            n += len(q)
    model.train()
    return tot / max(n, 1)


def _to_device(d, device):
    return {k: torch.as_tensor(v, device=device) for k, v in d.items()}


def _atomic_torch_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_run(prep, out_dir, cfg, variant, lr, seed, device, commit_fn=None, log=print):
    """Train one (variant, lr, seed). Resumes from out_dir/last.pt if present.

    variant: dict(name, jepa: bool, distance: bool). Writes last.pt each epoch, best.pt (lowest
    validation loss after pretraining), history.json and summary.json.
    """
    os.makedirs(out_dir, exist_ok=True)
    atlas = Atlas(load_npz(os.path.join(prep, 'atlas.npz')), device)
    tr = load_npz(os.path.join(prep, 'queries_train.npz'))
    va = load_npz(os.path.join(prep, 'queries_val.npz'))
    train_q = _to_device(dict(q=tr['q'], cand_idx=tr['cand_idx'], cand_dist=tr['cand_dist']), device)
    val_q = _to_device(dict(q=va['q'], cand_idx=va['cand_idx'], cand_dist=va['cand_dist']), device)
    sampler = Sampler(tr['project'], device)
    radii_train = torch.as_tensor(TRAIN_THIN_RADII, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    model = SDJEPA(cfg['d'], cfg['heads'], cfg['enc_layers'], cfg['pred_layers'], cfg['rank'],
                   use_distance=variant['distance']).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=cfg['weight_decay'], betas=(0.9, 0.98))
    total, epoch_steps = cfg['steps'], cfg['epoch_steps']
    pre = int(cfg['jepa_pre_frac'] * total) if variant['jepa'] else 0
    hist, start, best = [], 0, dict(loss=float('inf'), step=None)
    last = os.path.join(out_dir, 'last.pt')
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        start, hist, best = ck['step'], ck['history'], ck['best']
        log(f'resumed at step {start}')
    t0, window = time.time(), []
    model.train()
    for step in range(start, total):
        for g in opt.param_groups:
            g['lr'] = cosine_lr(step, total, lr, cfg['warmup'])
        gen = _generator(device, seed, step)
        pick = sampler.draw(gen, cfg['batch'])
        rad = radii_train[torch.randint(len(radii_train), (cfg['batch'],), generator=gen, device=device)]
        b = episode(atlas, train_q['q'][pick], train_q['cand_idx'][pick], train_q['cand_dist'][pick], rad)
        phase = 'jepa' if step < pre else ('joint' if variant['jepa'] else 'sup')
        with _amp(device):
            loss, logs = forward_losses(model, b, cfg, phase)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
        opt.step()
        if variant['jepa']:
            m = 1.0 - (1.0 - cfg['ema']) * 0.5 * (1 + np.cos(np.pi * step / total))
            model.ema_update(m)
        window.append(dict(loss=loss.item(), gnorm=float(gnorm), **logs))
        if (step + 1) % epoch_steps == 0 or step + 1 == total:
            rec = {k: float(np.mean([w[k] for w in window if k in w])) for k in window[-1]}
            rec.update(step=step + 1, phase=phase, seconds=time.time() - t0)
            if step + 1 > pre:
                rec['val_loss'] = validation_loss(model, atlas, val_q, cfg['val_radii'], cfg)
                if rec['val_loss'] < best['loss']:
                    best = dict(loss=rec['val_loss'], step=step + 1)
                    _atomic_torch_save(dict(model=model.state_dict(), step=step + 1, cfg=cfg,
                                            variant=variant, lr=lr, seed=seed),
                                       os.path.join(out_dir, 'best.pt'))
            hist.append(rec)
            window = []
            _atomic_torch_save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step + 1,
                                    history=hist, best=best), last)
            save_json(os.path.join(out_dir, 'history.json'), hist)
            log(json.dumps(rec))
            if commit_fn is not None:
                commit_fn()
    summary = dict(variant=variant, lr=lr, seed=seed, steps=total, pretrain_steps=pre,
                   best_val_loss=best['loss'], best_step=best['step'],
                   parameters=count_parameters(model), seconds=time.time() - t0)
    save_json(os.path.join(out_dir, 'summary.json'), summary)
    return summary


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg, variant = ck['cfg'], ck['variant']
    model = SDJEPA(cfg['d'], cfg['heads'], cfg['enc_layers'], cfg['pred_layers'], cfg['rank'],
                   use_distance=variant['distance']).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck


@torch.no_grad()
def predict(model, atlas, q, cand_idx, cand_dist, radius, batch=256):
    """Probabilities [Q, NBIN, C], first-rock distribution ([Q, NBIN], [Q]) and SPT (mu, sd) [Q, NBIN]."""
    dev = atlas.device
    q, ci, cd = (torch.as_tensor(a, device=dev) for a in (q, cand_idx, cand_dist))
    outs = dict(prob=[], rock_bin=[], rock_beyond=[], spt_mu=[], spt_sd=[])
    for a in range(0, len(q), batch):
        sl = slice(a, a + batch)
        rad = torch.full((len(q[sl]),), float(radius), device=dev)
        b = episode(atlas, q[sl], ci[sl], cd[sl], rad, with_target=False)
        with _amp(dev):
            z = model.predict(b['ctx_feat'], b['ctx_obs'], b['ctx_valid'], b['dxy'])
            o = model.outputs(z)
        outs['prob'].append(torch.softmax(o['logits'].float(), -1))
        pb, pe = rock_distribution(o['hazard'].float())
        outs['rock_bin'].append(pb)
        outs['rock_beyond'].append(pe)
        outs['spt_mu'].append(o['spt'][..., 0].float())
        outs['spt_sd'].append(o['spt'][..., 1].float().clamp(-3, 2).exp())
    return {k: torch.cat(v).cpu().numpy().astype(np.float32) for k, v in outs.items()}


def throughput(cfg, device, n_holes=20000, steps=30):
    """Synthetic timing used by the smoke stage to size the step budget (no real data)."""
    rng = np.random.default_rng(0)
    cls = rng.integers(-1, 9, size=(n_holes, NBIN)).astype(np.int8)
    arrays = dict(xy=rng.uniform(0, 5000, (n_holes, 2)), cls=cls,
                  spt_val=np.where(rng.random((n_holes, NBIN)) < 0.1, 2.0, np.nan).astype(np.float16),
                  spt_flag=(rng.random((n_holes, NBIN)) < 0.1).astype(np.int8),
                  rock=rng.uniform(0, 50, n_holes).astype(np.float32),
                  rock_obs=rng.random(n_holes) < 0.6, term=np.full(n_holes, 30.0, np.float32))
    atlas = Atlas(arrays, device)
    model = SDJEPA(cfg['d'], cfg['heads'], cfg['enc_layers'], cfg['pred_layers'], cfg['rank']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cand = torch.as_tensor(rng.integers(0, n_holes, (cfg['batch'], 64)), device=device)
    dist = torch.sort(torch.as_tensor(rng.uniform(1, 1000, (cfg['batch'], 64)), device=device).float(), 1)[0]
    q = torch.as_tensor(rng.integers(0, n_holes, cfg['batch']), device=device)
    times = []
    for i in range(steps):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t = time.time()
        b = episode(atlas, q, cand, dist, torch.zeros(cfg['batch'], device=device))
        with _amp(device):
            loss, _ = forward_losses(model, b, cfg, 'joint')
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.ema_update(0.99)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        times.append(time.time() - t)
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == 'cuda' else None
    return dict(sec_per_step=float(np.median(times[5:])), parameters=count_parameters(model), max_mem_gib=mem)


def predict_splits(prep, run_dir, radii, device, splits=('val', 'cal', 'devtest')):
    """Predictions of the best checkpoint for development splits at each thinning radius."""
    from .common import save_npz
    model, ck = load_model(os.path.join(run_dir, 'best.pt'), device)
    atlas = Atlas(load_npz(os.path.join(prep, 'atlas.npz')), device)
    os.makedirs(os.path.join(run_dir, 'preds'), exist_ok=True)
    for split in splits:
        qd = load_npz(os.path.join(prep, f'queries_{split}.npz'))
        for r in radii:
            p = predict(model, atlas, qd['q'], qd['cand_idx'], qd['cand_dist'], r)
            save_npz(os.path.join(run_dir, 'preds', f'{split}_r{int(r)}.npz'),
                     prob=p['prob'].astype(np.float16), rock_bin=p['rock_bin'], rock_beyond=p['rock_beyond'],
                     spt_mu=p['spt_mu'].astype(np.float16), spt_sd=p['spt_sd'].astype(np.float16))
    return dict(best_step=ck['step'])
