"""Stage logic of the v2 pipeline (protocol section 7). Modal wrappers live in v2_modal.py.

Every stage writes into a fresh folder and returns a JSON-serialisable summary; sealing and
verification of folders is done by the caller with common.seal / common.verify.
"""
import json
from pathlib import Path

import numpy as np

from . import baselines as BL
from . import episodes as E
from . import evaluate as EV
from . import korea as KR
from . import metrics as M
from .common import (DMAX, LTYPES, NBIN, NCLASS, ROLE_NAMES, THIN_RADII, load_npz, save_json,
                     save_npz, sha256_bytes)

CONVENTIONAL = ('prior', 'nearest', 'idw', 'ik', 'gc')


def _q(a, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {str(q): float(np.quantile(a, q)) for q in qs} if len(a) else {}


# ============================================================================ cohort
def stage_cohort(raw, schema, out):
    """Development logs and the label-blind test manifest. Test layer/SPT values are not read."""
    out = Path(out)
    paths = KR.verified_paths(raw, schema)
    dev, test, rep = KR.build_cohorts(paths, schema)
    ids = dev.site_id.to_numpy()
    logs = KR.layer_logs(paths, ids)
    spt = KR.spt_logs(paths, ids)
    cls = logs['cls']
    rep.update(
        dev_layer_conflict_bins=logs['conflicts'],
        dev_observed_bin_fraction=KR.observed_fraction(cls),
        dev_rock_agreement_with_BRDPG=KR.rock_agreement(logs['rock'], logs['rock_obs'], dev.brdpg.to_numpy()),
        dev_rock_found_fraction=float(logs['rock_obs'].mean()),
        dev_termination_quantiles_m=_q(logs['term']),
        dev_reaches_40m_fraction=float((logs['term'] >= DMAX).mean()),
        dev_class_bin_counts={LTYPES[c]: int((cls == c).sum()) for c in range(NCLASS)},
        dev_spt=spt['counts'],
        dev_spt_bins_exact=int((spt['flag'] == 1).sum()), dev_spt_bins_refusal=int((spt['flag'] == 2).sum()))
    save_npz(out / 'dev.npz', site_id=ids.astype('U'), project_id=dev.project_id.to_numpy().astype('U'),
             xy=dev[['x', 'y']].to_numpy(np.float64), year=dev.year.to_numpy(np.float64),
             brdpg=dev.brdpg.to_numpy(np.float64), cls=cls, term=logs['term'], rock=logs['rock'],
             rock_obs=logs['rock_obs'], first_top=logs['first_top'],
             spt_val=spt['val'].astype(np.float16), spt_flag=spt['flag'])
    txy = test[['x', 'y']].to_numpy(np.float64)
    tpid = test.project_id.to_numpy().astype('U')
    tq, tb, tax, tay = E.select_queries(txy, tpid, np.ones(len(test), bool))
    save_npz(out / 'test_manifest.npz', site_id=test.site_id.to_numpy().astype('U'), project_id=tpid,
             xy=txy, stre=test.stre.to_numpy().astype('U'), dist_dev=test.dist_dev.to_numpy(np.float64),
             year=test.year.to_numpy(np.float64), query=tq, bracketed=tb, axis_x=tax, axis_y=tay)
    rep.update(test_queries=int(len(tq)), test_bracketed=int(tb.sum()),
               test_query_projects=int(len(np.unique(tpid[tq]))),
               test_bracketed_projects=int(len(np.unique(tpid[tq[tb]]))),
               test_query_dist_dev_quantiles_m=_q(test.dist_dev.to_numpy()[tq]),
               note='Test layer and SPT values were not read in this stage; only site identifiers, '
                    'codes, coordinates and child-table presence.')
    save_json(out / 'report.json', rep)
    return {k: rep[k] for k in ('dev_sites', 'dev_projects', 'test_sites', 'test_projects', 'test_queries',
                                'test_bracketed', 'test_bracketed_projects')}


# ============================================================================ prepare
def _split_hash(names):
    return sha256_bytes('\n'.join(sorted(map(str, names))).encode())


def _context_report(qd, radii=THIN_RADII):
    rep = {}
    for r in radii:
        ctx, dist = E.thin(qd['cand_idx'], qd['cand_dist'], r)
        n = (ctx >= 0).sum(1)
        rep[str(int(r))] = dict(nearest_m=_q(E.nearest_distance(dist)), mean_context=float(n.mean()),
                                no_context=int((n == 0).sum()))
    return rep


def stage_prepare(cohort_dir, cfg, out):
    out = Path(out)
    d = load_npz(Path(cohort_dir) / 'dev.npz')
    names, proj = np.unique(d['project_id'], return_inverse=True)
    proj = proj.astype(np.int32)
    role = E.assign_roles(d['project_id'], cfg['split_seed'])
    xy = d['xy']
    save_npz(out / 'atlas.npz', xy=xy, project=proj, role=role, cls=d['cls'], spt_val=d['spt_val'],
             spt_flag=d['spt_flag'], rock=d['rock'], rock_obs=d['rock_obs'], term=d['term'])
    train = role == 0
    y40, known = M.rock40(d['rock'], d['rock_obs'], d['term'])
    sv = d['spt_val'].astype(np.float32)
    exact = (d['spt_flag'] == 1) & train[:, None]
    spt_mean = np.where(exact.sum(0) > 0, np.nansum(np.where(exact, sv, 0), 0) / np.maximum(exact.sum(0), 1),
                        float(sv[exact].mean()))
    save_npz(out / 'prior.npz', cls=BL.class_prior(d['cls'][train]), spt=spt_mean.astype(np.float32),
             rock=np.float32(np.median(y40[train & known])))
    rep = dict(sites=int(len(xy)), projects=int(len(names)), split_seed=cfg['split_seed'], splits={})
    q = np.flatnonzero(train)
    ci, cd = E.neighbours(xy, proj, role, q)
    save_npz(out / 'queries_train.npz', q=q, project=proj[q], cand_idx=ci, cand_dist=cd)
    rep['splits']['train'] = dict(projects=int(len(np.unique(proj[q]))), sites=int(len(q)),
                                  queries=int(len(q)), project_hash=_split_hash(names[np.unique(proj[q])]),
                                  context=_context_report(dict(cand_idx=ci[:20000], cand_dist=cd[:20000])))
    for r, name in enumerate(ROLE_NAMES[1:], start=1):
        members = role == r
        q, brk, ax, ay = E.select_queries(xy, proj, members)
        ci, cd = E.neighbours(xy, proj, role, q)
        save_npz(out / f'queries_{name}.npz', q=q, project=proj[q], bracketed=brk, axis_x=ax, axis_y=ay,
                 cand_idx=ci, cand_dist=cd)
        rep['splits'][name] = dict(projects=int(len(np.unique(proj[members]))), sites=int(members.sum()),
                                   queries=int(len(q)), bracketed=int(brk.sum()),
                                   query_projects=int(len(np.unique(proj[q]))),
                                   project_hash=_split_hash(names[np.unique(proj[members])]),
                                   context=_context_report(dict(cand_idx=ci, cand_dist=cd)))
    save_json(out / 'report.json', rep)
    return dict(sites=rep['sites'], projects=rep['projects'],
                queries={k: v['queries'] for k, v in rep['splits'].items()},
                hashes={k: v['project_hash'] for k, v in rep['splits'].items()})


# ============================================================================ conventional methods
def hole_arrays(atlas):
    y40, known = M.rock40(atlas['rock'], atlas['rock_obs'], atlas['term'])
    return dict(y40=y40, known=known, spt=atlas['spt_val'].astype(np.float32))


def context_np(atlas, aux, qd, radius):
    ctx, dist = E.thin(qd['cand_idx'], qd['cand_dist'], radius)
    q = qd['q']
    return dict(ctx=ctx, dist=dist.astype(np.float64), cls=BL.gather(atlas['cls'], ctx, -1),
                xy=BL.gather(atlas['xy'], ctx, 0.0), q_xy=atlas['xy'][q],
                rock=BL.gather(aux['y40'], ctx, np.nan), known=BL.gather(aux['known'], ctx, False),
                spt=BL.gather(aux['spt'], ctx, np.nan),
                side=E.sides(atlas['xy'], q, ctx, qd['axis_x'], qd['axis_y']),
                nn=E.nearest_distance(dist), n_ctx=(ctx >= 0).sum(1))


def _chunks(n, size=2048):
    return [slice(a, min(a + size, n)) for a in range(0, n, size)]


def idw_raw(c, prior, power, m):
    Q = len(c['ctx'])
    out = np.empty((Q, NBIN, NCLASS), np.float32)
    for sl in _chunks(Q):
        out[sl] = BL.idw_classes(c['cls'][sl], c['dist'][sl], prior, power, m, 0.0)
    return out


def ik_raw(c, prior, vgrams):
    return BL.indicator_kriging(c['cls'], c['xy'], c['q_xy'], prior, vgrams, 0.0)


def nearest_rock(c, fallback):
    k = c['known'] & np.isfinite(c['dist'])
    first = np.argmax(k, 1)
    v = np.take_along_axis(c['rock'], first[:, None], 1)[:, 0]
    return np.where(k.any(1), v, fallback)


def conventional(c, priors, params, vgrams, gc_cache=None):
    """Predictions of every conventional method for one context set `c` with tuned `params`."""
    prior, spt_prior, rock_prior = priors['cls'], priors['spt'], float(priors['rock'])
    Q = len(c['ctx'])
    rp, sp = params['rock_idw'], params['spt_idw']
    rock_idw = BL.idw_scalar(c['rock'], c['known'], c['dist'], rp['power'], rp['m'], rock_prior)
    spt_idw = BL.spt_profile(c['spt'], c['dist'], sp['power'], sp['m'], spt_prior)
    spt_nn = BL.spt_profile(c['spt'], c['dist'], 8.0, 16, spt_prior)
    ip = params['idw']
    idw = BL.mix(idw_raw(c, prior, ip['power'], ip['m']), prior, ip['eps'])
    oh, gc_rock, two = gc_cache if gc_cache is not None else \
        BL.layer_correlation(c['cls'], c['dist'], c['side'], c['rock'], c['known'])
    a = params['gc']['alpha']
    has = oh.sum(-1, keepdims=True) > 0
    gc = np.where(has, (1 - a) * oh + a * idw, idw).astype(np.float32)
    ok_mean, ok_sd = BL.ordinary_kriging_scalar(c['rock'], c['known'], c['xy'], c['q_xy'], vgrams['rock'],
                                                rock_prior, np.nan)
    out = {
        'prior': dict(prob=BL.depth_prior(Q, prior), rock=np.full(Q, rock_prior, np.float32),
                      spt=np.broadcast_to(spt_prior, (Q, NBIN)).astype(np.float32)),
        'nearest': dict(prob=BL.nearest(c['cls'], prior, params['nearest']['eps']),
                        rock=nearest_rock(c, rock_prior), spt=spt_nn),
        'idw': dict(prob=idw, rock=rock_idw, spt=spt_idw),
        'ik': dict(prob=BL.mix(ik_raw(c, prior, vgrams['ik']), prior, params['ik']['eps']),
                   rock=np.clip(ok_mean, 0, DMAX), rock_sd=ok_sd, spt=spt_idw),
        'gc': dict(prob=gc, rock=np.where(np.isfinite(gc_rock), gc_rock, rock_idw), spt=spt_idw),
    }
    for v in out.values():
        v['rock'] = np.clip(np.asarray(v['rock'], np.float32), 0, DMAX)
    meta = dict(nn=c['nn'], n_ctx=c['n_ctx'], gc_two_sided=two)
    return out, meta


def truth_of(atlas, aux, q):
    return dict(cls=atlas['cls'][q], rock_y=aux['y40'][q], rock_known=aux['known'][q],
                spt_val=aux['spt'][q], spt_flag=atlas['spt_flag'][q])


def _pm_brier(prob, cls, proj):
    b = M.brier(prob, cls)
    ok = np.isfinite(b)
    return float(M.project_mean(b[ok], proj[ok])[1].mean())


def tune_conventional(contexts, truths, projs, priors, vgrams, grid):
    """Validation tuning, pooled over thinning radii (each radius a separate query instance)."""
    prior = priors['cls']
    cls = np.concatenate([t['cls'] for t in truths])
    proj = np.concatenate([p for p in projs])
    table = dict(nearest=[], idw=[], ik=[], gc=[], rock_idw=[], spt_idw=[])
    nn = np.concatenate([BL.nearest(c['cls'], prior, 0.0) for c in contexts])
    for e in grid['eps']:
        table['nearest'].append(dict(eps=e, brier=_pm_brier(BL.mix(nn, prior, e), cls, proj)))
    best_idw = None
    for pw in grid['idw_power']:
        for m in grid['idw_m']:
            raw = np.concatenate([idw_raw(c, prior, pw, m) for c in contexts])
            for e in grid['eps']:
                s = _pm_brier(BL.mix(raw, prior, e), cls, proj)
                table['idw'].append(dict(power=pw, m=m, eps=e, brier=s))
                if best_idw is None or s < best_idw[0]:
                    best_idw = (s, pw, m, e)
    _, pw, m, e = best_idw
    idw_best = np.concatenate([BL.mix(idw_raw(c, prior, pw, m), prior, e) for c in contexts])
    ik = np.concatenate([ik_raw(c, prior, vgrams['ik']) for c in contexts])
    for e2 in grid['eps']:
        table['ik'].append(dict(eps=e2, brier=_pm_brier(BL.mix(ik, prior, e2), cls, proj)))
    gcs = [BL.layer_correlation(c['cls'], c['dist'], c['side'], c['rock'], c['known']) for c in contexts]
    oh = np.concatenate([g[0] for g in gcs])
    has = oh.sum(-1, keepdims=True) > 0
    for a in grid['gc_alpha']:
        p = np.where(has, (1 - a) * oh + a * idw_best, idw_best)
        table['gc'].append(dict(alpha=a, brier=_pm_brier(p, cls, proj)))
    ry = np.concatenate([t['rock_y'] for t in truths])
    rk = np.concatenate([t['rock_known'] for t in truths])
    for pw2 in grid['idw_power']:
        for m2 in grid['rock_m']:
            est = np.concatenate([BL.idw_scalar(c['rock'], c['known'], c['dist'], pw2, m2, float(priors['rock']))
                                  for c in contexts])
            table['rock_idw'].append(dict(power=pw2, m=m2, mae=float(np.abs(np.clip(est, 0, DMAX) - ry)[rk].mean())))
    sv = np.concatenate([t['spt_val'] for t in truths])
    sf = np.concatenate([t['spt_flag'] for t in truths])
    for pw2 in grid['idw_power']:
        for m2 in grid['idw_m']:
            est = np.concatenate([BL.spt_profile(c['spt'], c['dist'], pw2, m2, priors['spt']) for c in contexts])
            se, _ = M.spt_sq_errors(est.astype(np.float64), sv, sf)
            table['spt_idw'].append(dict(power=pw2, m=m2, mse=float(se.mean())))
    pick = lambda rows, key: {k: v for k, v in min(rows, key=lambda r: r[key]).items() if k != key}
    params = dict(nearest=pick(table['nearest'], 'brier'), idw=pick(table['idw'], 'brier'),
                  ik=pick(table['ik'], 'brier'), gc=pick(table['gc'], 'brier'),
                  rock_idw=pick(table['rock_idw'], 'mae'), spt_idw=pick(table['spt_idw'], 'mse'))
    return params, table, gcs


def _f16(pred):
    return {k: (v.astype(np.float16) if k in ('prob', 'spt') else np.asarray(v, np.float32))
            for k, v in pred.items()}


def save_predictions(path, preds, meta):
    arrays = {}
    for name, p in preds.items():
        for k, v in _f16(p).items():
            arrays[f'{name}__{k}'] = v
    for k, v in meta.items():
        arrays[f'meta__{k}'] = np.asarray(v)
    save_npz(path, **arrays)


def load_predictions(path):
    z = load_npz(path)
    preds, meta = {}, {}
    for key, v in z.items():
        name, k = key.split('__', 1)
        (meta if name == 'meta' else preds.setdefault(name, {}))[k] = v
    return preds, meta


def stage_baselines(prep, cfg, out):
    prep, out = Path(prep), Path(out)
    atlas = load_npz(prep / 'atlas.npz')
    aux = hole_arrays(atlas)
    priors = load_npz(prep / 'prior.npz')
    tr = load_npz(prep / 'queries_train.npz')
    rng = np.random.default_rng(cfg['split_seed'])
    rows = np.sort(rng.choice(len(tr['q']), size=min(cfg['baselines']['anchors'], len(tr['q'])), replace=False))
    pi_rows, pj, h = BL.pair_sample(tr['cand_idx'], tr['cand_dist'], rows)
    pi = tr['q'][pi_rows]
    vgrams = dict(ik=BL.indicator_variograms(atlas['cls'], pi, pj, h),
                  rock=BL.scalar_variogram(aux['y40'], aux['known'], pi, pj, h))
    save_json(out / 'variograms.json', dict(ik={f'{b}_{c}': v for (b, c), v in vgrams['ik'].items()},
                                            rock=vgrams['rock'], pairs=int(len(h)), anchors=int(len(rows))))
    splits = {name: load_npz(prep / f'queries_{name}.npz') for name in ROLE_NAMES[1:]}
    va = splits['val']
    contexts = [context_np(atlas, aux, va, r) for r in THIN_RADII]
    truths = [truth_of(atlas, aux, va['q'])] * len(THIN_RADII)
    params, table, gcs = tune_conventional(contexts, truths, [va['project']] * len(THIN_RADII), priors,
                                           vgrams, cfg['baselines'])
    save_json(out / 'params.json', dict(params=params, tuning=table))
    summary = dict(params=params, pairs=int(len(h)), predictions={})
    for name, qd in splits.items():
        for i, r in enumerate(THIN_RADII):
            c = contexts[i] if name == 'val' else context_np(atlas, aux, qd, r)
            preds, meta = conventional(c, priors, params, vgrams, gcs[i] if name == 'val' else None)
            save_predictions(out / f'preds_{name}_r{int(r)}.npz', preds, meta)
            summary['predictions'][f'{name}_r{int(r)}'] = int(len(qd['q']))
    return summary


def load_vgrams(base):
    v = json.loads((Path(base) / 'variograms.json').read_text())
    ik = {tuple(int(x) for x in k.split('_')): val for k, val in v['ik'].items()}
    return dict(ik=ik, rock=v['rock'])


# ============================================================================ neural predictions
def neural_from_npz(z):
    return dict(prob=z['prob'].astype(np.float32),
                rock=EV.rock_median(z['rock_bin'].astype(np.float32), z['rock_beyond'].astype(np.float32)),
                spt=z['spt_mu'].astype(np.float32))


def ensemble(preds):
    return dict(prob=np.mean([p['prob'] for p in preds], 0),
                rock=np.median([p['rock'] for p in preds], 0) if len(preds) > 2 else np.mean([p['rock'] for p in preds], 0),
                spt=np.mean([p['spt'] for p in preds], 0))


def ensemble_raw(zs):
    """Mean of seeds' class probabilities and first-rock distributions; mean SPT."""
    rb = np.mean([z['rock_bin'].astype(np.float32) for z in zs], 0)
    re = np.mean([z['rock_beyond'].astype(np.float32) for z in zs], 0)
    return dict(prob=np.mean([z['prob'].astype(np.float32) for z in zs], 0), rock=EV.rock_median(rb, re),
                spt=np.mean([z['spt_mu'].astype(np.float32) for z in zs], 0))


def run_name(variant, lr, seed):
    return f'{variant}_lr{lr:g}_s{seed}'


def select_neural(train_root, cfg):
    """lr per variant from seed-0 validation loss; returns {variant: (lr, [run folders])}."""
    root = Path(train_root)
    chosen, table = {}, {}
    for v in cfg['variants']:
        rows = []
        for lr in cfg['lrs']:
            f = root / run_name(v, lr, 0) / 'summary.json'
            if f.exists():
                rows.append((json.loads(f.read_text())['best_val_loss'], lr))
        if not rows:
            continue
        table[v] = {f'{lr:g}': loss for loss, lr in rows}
        lr = min(rows)[1]
        runs = [root / run_name(v, lr, s) for s in cfg['seeds'] if (root / run_name(v, lr, s) / 'summary.json').exists()]
        chosen[v] = dict(lr=lr, runs=[str(r) for r in runs])
    return chosen, table


# ============================================================================ develop
def method_predictions(base, train_root, chosen, split, r):
    """All methods' predictions for one split and radius (neural: per seed and ensemble)."""
    preds, meta = load_predictions(Path(base) / f'preds_{split}_r{int(r)}.npz')
    seeds = {}
    for v, info in chosen.items():
        zs = [load_npz(Path(run) / 'preds' / f'{split}_r{int(r)}.npz') for run in info['runs']]
        preds[v] = ensemble_raw(zs)
        seeds[v] = [neural_from_npz(z) for z in zs]
    return preds, meta, seeds


def stage_develop(prep, base, train_root, cfg, out):
    prep, out = Path(prep), Path(out)
    atlas = load_npz(prep / 'atlas.npz')
    aux = hole_arrays(atlas)
    chosen, lr_table = select_neural(train_root, cfg)
    qds = {s: load_npz(prep / f'queries_{s}.npz') for s in ROLE_NAMES[1:]}
    preds_cal, _, seeds_cal = method_predictions(base, train_root, chosen, 'cal', 0)
    truth_cal = truth_of(atlas, aux, qds['cal']['q'])
    calib = {m: EV.fit_calibration(p, truth_cal) for m, p in preds_cal.items()}
    for v, ps in seeds_cal.items():
        for s, p in enumerate(ps):
            calib[f'{v}#s{s}'] = EV.fit_calibration(p, truth_cal)
    results, perq = {}, {}
    for split in ('val', 'devtest'):
        qd = qds[split]
        truth = truth_of(atlas, aux, qd['q'])
        for r in THIN_RADII:
            preds, meta, seeds = method_predictions(base, train_root, chosen, split, r)
            for v, ps in seeds.items():
                for s, p in enumerate(ps):
                    preds[f'{v}#s{s}'] = p
            masks = EV.subsets(qd['bracketed'], meta['nn'])
            key = f'{split}_r{int(r)}'
            results[key] = {}
            for m, p in preds.items():
                pc = EV.calibrate(p, calib[m]['temperature'])
                results[key][m] = {sub: EV.summarize(pc, truth, qd['project'], mk, calib[m]['rock_half'])
                                   for sub, mk in masks.items()}
                perq[f'{key}__{m}'] = M.brier(pc['prob'], truth['cls']).astype(np.float32)
            perq[f'{key}__meta_nn'] = meta['nn'].astype(np.float32)
    conv = {m: results['val_r0'][m]['bracketed']['brier'] for m in CONVENTIONAL}
    comparator = min(conv, key=conv.get)
    exploratory = {}
    for split in ('val', 'devtest'):
        qd = qds[split]
        mk = qd['bracketed']
        a = perq.get(f'{split}_r0__jepa_dist')
        if a is None:
            continue
        exploratory[split] = dict(
            H1=EV.hypothesis(a, perq[f'{split}_r0__{comparator}'], qd['project'], mk,
                             reps=cfg['bootstrap']['reps'], seed=cfg['bootstrap']['seed']),
            H2=EV.hypothesis(a, perq[f'{split}_r0__sup_dist'], qd['project'], mk,
                             reps=cfg['bootstrap']['reps'], seed=cfg['bootstrap']['seed'])
            if f'{split}_r0__sup_dist' in perq else None)
    save_npz(out / 'per_query_brier.npz', **perq)
    selection = dict(comparator=comparator, comparator_val_brier=conv, neural=chosen, lr_table=lr_table)
    save_json(out / 'selection.json', selection)
    save_json(out / 'calibration.json', calib)
    save_json(out / 'results.json', dict(results=results, exploratory=exploratory))
    return dict(comparator=comparator, neural={v: c['lr'] for v, c in chosen.items()},
                val_bracketed_r0={m: results['val_r0'][m]['bracketed']['brier'] for m in results['val_r0']
                                  if '#' not in m},
                devtest_bracketed_r0={m: results['devtest_r0'][m]['bracketed']['brier']
                                      for m in results['devtest_r0'] if '#' not in m},
                exploratory={s: {h: (d[h]['skill'], d[h]['lo'], d[h]['hi']) for h in d if d[h]}
                             for s, d in exploratory.items()})


# ============================================================================ test
def combined_atlas(prep, cohort, t_logs, t_spt):
    """Development holes (all visible, role 0) followed by test-pool holes (role 4)."""
    a = load_npz(Path(prep) / 'atlas.npz')
    dev = load_npz(Path(cohort) / 'dev.npz')
    tm = load_npz(Path(cohort) / 'test_manifest.npz')
    n_dev = len(a['xy'])
    pid = np.concatenate([dev['project_id'], tm['project_id']])
    _, proj = np.unique(pid, return_inverse=True)
    atlas = dict(xy=np.concatenate([a['xy'], tm['xy']]), project=proj.astype(np.int32),
                 role=np.concatenate([np.zeros(n_dev, np.int8), np.full(len(tm['xy']), 4, np.int8)]),
                 cls=np.concatenate([a['cls'], t_logs['cls']]),
                 spt_val=np.concatenate([a['spt_val'], t_spt['val'].astype(np.float16)]),
                 spt_flag=np.concatenate([a['spt_flag'], t_spt['flag']]),
                 rock=np.concatenate([a['rock'], t_logs['rock']]),
                 rock_obs=np.concatenate([a['rock_obs'], t_logs['rock_obs']]),
                 term=np.concatenate([a['term'], t_logs['term']]))
    q = n_dev + tm['query']
    ci, cd = E.neighbours(atlas['xy'], atlas['project'], atlas['role'], q)
    qd = dict(q=q, project=atlas['project'][q], bracketed=tm['bracketed'], axis_x=tm['axis_x'],
              axis_y=tm['axis_y'], cand_idx=ci, cand_dist=cd, dist_dev=tm['dist_dev'][tm['query']])
    return atlas, qd


def score_test(atlas, qd, preds_by_r, seeds_by_r, frozen, cfg):
    aux = hole_arrays(atlas)
    truth = truth_of(atlas, aux, qd['q'])
    calib = frozen['calibration']
    comparator = frozen['selection']['comparator']
    results, perq = {}, {}
    for r, (preds, meta) in preds_by_r.items():
        allp = dict(preds)
        for v, ps in seeds_by_r[r].items():
            for s, p in enumerate(ps):
                allp[f'{v}#s{s}'] = p
        masks = EV.subsets(qd['bracketed'], meta['nn'])
        dd = qd['dist_dev']
        for lo, hi in ((0, 50), (50, 200), (200, 1000), (1000, np.inf)):
            masks[f'devdist_{lo}_{hi if np.isfinite(hi) else "inf"}'] = qd['bracketed'] & (dd > lo) & (dd <= hi)
        key = f'test_r{int(r)}'
        results[key] = {}
        for m, p in allp.items():
            pc = EV.calibrate(p, calib[m]['temperature'])
            results[key][m] = {sub: EV.summarize(pc, truth, qd['project'], mk, calib[m]['rock_half'])
                               for sub, mk in masks.items()}
            perq[f'{key}__{m}'] = M.brier(pc['prob'], truth['cls']).astype(np.float32)
        perq[f'{key}__meta_nn'] = meta['nn'].astype(np.float32)
    bs = cfg['bootstrap']
    mk = qd['bracketed']
    seeds_of = lambda v: np.stack([perq[f'test_r0__{v}#s{s}'] for s in range(len(seeds_by_r[0.0][v]))])
    seeds_jepa, seeds_sup = seeds_of('jepa_dist'), seeds_of('sup_dist')
    h = dict(
        H1=EV.hypothesis(perq['test_r0__jepa_dist'], perq[f'test_r0__{comparator}'], qd['project'], mk,
                         level=bs['level'], reps=bs['reps'], seed=bs['seed'], a_seeds=seeds_jepa),
        H2=EV.hypothesis(perq['test_r0__jepa_dist'], perq['test_r0__sup_dist'], qd['project'], mk,
                         level=bs['level'], reps=bs['reps'], seed=bs['seed'], a_seeds=seeds_jepa,
                         b_seeds=seeds_sup))
    exploratory = {}
    for r in preds_by_r:
        key = f'test_r{int(r)}'
        for a_name, b_name in (('jepa_dist', 'jepa_nodist'), ('sup_dist', 'sup_nodist'), ('jepa_dist', comparator),
                               ('sup_dist', comparator), ('jepa_dist', 'sup_dist')):
            if f'{key}__{a_name}' in perq and f'{key}__{b_name}' in perq:
                for sub in ('bracketed', 'one_sided'):
                    m2 = qd['bracketed'] if sub == 'bracketed' else ~qd['bracketed']
                    exploratory[f'{key}|{a_name}_vs_{b_name}|{sub}'] = EV.hypothesis(
                        perq[f'{key}__{a_name}'], perq[f'{key}__{b_name}'], qd['project'], m2,
                        level=0.95, reps=bs['reps'], seed=bs['seed'])
    return dict(confirmatory=h, results=results, exploratory=exploratory, comparator=comparator), perq


# ============================================================================ freeze
def stage_freeze(root, cfg, upstream, protocol_sha, commit, out):
    """Pin every decision needed by the test stage before any test log is read."""
    root, out = Path(root), Path(out)
    selection = json.loads((root / 'develop' / 'selection.json').read_text())
    calibration = json.loads((root / 'develop' / 'calibration.json').read_text())
    params = json.loads((root / cfg.get('baseline_stage', 'baselines') / 'params.json').read_text())['params']
    from .common import sha256_file
    checkpoints = {}
    for v, info in selection['neural'].items():
        for run in info['runs']:
            checkpoints[str(Path(run) / 'best.pt')] = sha256_file(Path(run) / 'best.pt')
    frozen = dict(protocol_sha256=protocol_sha, code_commit=commit, config=cfg, upstream=upstream,
                  selection=selection, calibration=calibration, baseline_params=params,
                  checkpoints=checkpoints,
                  test_manifest_sha256=sha256_file(root / 'cohort' / 'test_manifest.npz'),
                  radii=list(THIN_RADII), primary=dict(endpoint='project-mean multiclass Brier, bracketed, r=0',
                                                       H1=f"jepa_dist vs {selection['comparator']}",
                                                       H2='jepa_dist vs sup_dist',
                                                       level=cfg['bootstrap']['level']))
    save_json(out / 'frozen.json', frozen)
    return dict(comparator=selection['comparator'], checkpoints=len(checkpoints),
                test_manifest_sha256=frozen['test_manifest_sha256'])
