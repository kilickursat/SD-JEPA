"""Scoring shared by the develop and test stages (protocol section 6). numpy only."""
import numpy as np

from . import metrics as M
from .common import DMAX, DZ, NBIN

SUPPORTS = ('bracketed', 'one_sided', 'all')


def rock_median(rock_bin, rock_beyond):
    """Median depth (m, capped at 40) of a discrete first-rock distribution [Q, NBIN] (+ beyond)."""
    cdf = np.cumsum(rock_bin.astype(np.float64), 1)
    hit = cdf >= 0.5
    reached = hit.any(1)
    b = np.argmax(hit, 1)
    prev = np.where(b > 0, np.take_along_axis(cdf, np.maximum(b - 1, 0)[:, None], 1)[:, 0], 0.0)
    here = np.maximum(np.take_along_axis(rock_bin, b[:, None], 1)[:, 0], 1e-9)
    depth = (b + np.clip((0.5 - prev) / here, 0, 1)) * DZ
    return np.where(reached, depth, DMAX).astype(np.float32)


def per_query(prob, cls):
    return dict(brier=M.brier(prob, cls), log=M.log_score(prob, cls), acc=M.accuracy(prob, cls))


def _pm(values, projects, mask):
    m = mask & np.isfinite(values)
    if not m.any():
        return None
    _, pm = M.project_mean(values[m], projects[m])
    return float(pm.mean())


def summarize(pred, truth, projects, mask, half=None):
    """Metrics for one method on the queries in `mask`.

    pred: dict prob [Q,B,C], rock [Q] (capped point), spt [Q,B] (log(1+N)).
    truth: dict cls [Q,B], rock_y [Q], rock_known [Q], spt_val [Q,B], spt_flag [Q,B]."""
    if not mask.any():
        return dict(n_queries=0)
    prob, cls = pred['prob'][mask].astype(np.float32), truth['cls'][mask]
    pq = per_query(prob, cls)
    proj = projects[mask]
    out = dict(n_queries=int(mask.sum()), n_projects=int(len(np.unique(proj))))
    for k, v in pq.items():
        _, pm = M.project_mean(v, proj)
        out[k] = float(pm.mean())
    out['macro_f1'] = M.macro_f1(prob, cls)[0]
    out['macro_f1_groups'] = M.macro_f1(prob, cls, groups=True)[0]
    out['ece'] = M.ece(prob, cls)[0]
    tp, fp, fn = M.contact_counts(prob, cls)
    out['contact_f1'] = float(M.f1_from_counts(tp, fp, fn))
    ry, rk = truth['rock_y'][mask], truth['rock_known'][mask]
    rp = np.clip(pred['rock'][mask], 0, DMAX) if pred.get('rock') is not None else None
    if rp is not None:
        out['rock'] = M.rock_errors(rp, ry, rk)
        out['rock_interval'] = M.interval_metrics(rp, ry, rk, half)
    if pred.get('spt') is not None:
        se, m = M.spt_sq_errors(pred['spt'][mask].astype(np.float64), truth['spt_val'][mask],
                                truth['spt_flag'][mask])
        out['spt_rmse'] = float(np.sqrt(se.mean())) if len(se) else None
        out['spt_n'] = int(len(se))
    return out


def subsets(bracketed, nn_dist):
    """Boolean masks by support and by realised nearest-context spacing."""
    out = {'bracketed': bracketed, 'one_sided': ~bracketed, 'all': np.ones_like(bracketed)}
    lab = M.spacing_bin(nn_dist)
    for b in np.unique(lab):
        out['spacing_' + b] = lab == b
    return out


def calibrate(pred, T):
    out = dict(pred)
    out['prob'] = M.temper(pred['prob'].astype(np.float32), T)
    return out


def fit_calibration(pred_cal, truth_cal):
    """Temperature (log score on calibration bins) and 90% split-conformal half-width for rock."""
    T = M.fit_temperature(pred_cal['prob'].astype(np.float32), truth_cal['cls'])
    half = None
    if pred_cal.get('rock') is not None:
        k = truth_cal['rock_known']
        err = np.abs(np.clip(pred_cal['rock'][k], 0, DMAX) - truth_cal['rock_y'][k])
        half = M.conformal_halfwidth(err, 0.9)
    return dict(temperature=T, rock_half=half)


def paired_skill_seeds(a_seeds, b, projects, reps=2000, seed=0, level=0.975, b_seeds=None):
    """Seed-sensitivity bootstrap: per draw, resample projects and (with replacement) the seeds of A
    (and of B when b_seeds is given), using the mean of the resampled seeds' per-query losses.
    a_seeds: [S, Q]; b: [Q] (fixed comparator) or b_seeds: [S_b, Q]."""
    b_all = b_seeds if b_seeds is not None else b[None, :]
    ok = np.isfinite(a_seeds).all(0) & np.isfinite(b_all).all(0)
    up, inv = np.unique(projects[ok], return_inverse=True)
    n = np.bincount(inv)
    pa = np.stack([np.bincount(inv, weights=a[ok]) / n for a in a_seeds])     # [S, P]
    pb = np.stack([np.bincount(inv, weights=x[ok]) / n for x in b_all])       # [S_b, P]
    Sa, Sb = pa.shape[0], pb.shape[0]
    rng = np.random.default_rng(seed)
    skills = np.empty(reps)
    for r in range(reps):
        d = rng.integers(0, len(up), len(up))
        sa = rng.integers(0, Sa, Sa)
        sb = rng.integers(0, Sb, Sb) if Sb > 1 else np.zeros(1, int)
        skills[r] = 1 - pa[sa][:, d].mean() / pb[sb][:, d].mean()
    lo, hi = np.quantile(skills, [(1 - level) / 2, 1 - (1 - level) / 2])
    return dict(lo=float(lo), hi=float(hi), level=level, reps=reps, seeds_a=Sa, seeds_b=Sb)


def hypothesis(a, b, projects, mask, level=0.975, reps=2000, seed=0, a_seeds=None, b_seeds=None):
    """Paired project bootstrap of Brier skill of A over B on the queries in mask."""
    res = M.paired_skill(a[mask], b[mask], projects[mask], reps=reps, seed=seed, level=level)
    res['supported'] = bool(res['lo'] > 0)
    if a_seeds is not None:
        res['seed_sensitivity'] = paired_skill_seeds(
            a_seeds[:, mask], b[mask], projects[mask], reps=reps, seed=seed + 1, level=level,
            b_seeds=None if b_seeds is None else b_seeds[:, mask])
    return res


__all__ = ['rock_median', 'per_query', 'summarize', 'subsets', 'calibrate', 'fit_calibration',
           'hypothesis', 'paired_skill_seeds', 'SUPPORTS', 'NBIN']
