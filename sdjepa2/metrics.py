"""Scores, calibration and paired project bootstrap (protocol section 6). numpy only."""
import numpy as np

from .common import DMAX, GROUP_OF, NCLASS, DZ

EPS = 1e-4


def _obs(cls):
    return cls >= 0


def brier(prob, cls):
    """Per-query multiclass Brier score averaged over observed bins; NaN if none observed."""
    y = np.zeros_like(prob)
    obs = _obs(cls)
    idx = np.nonzero(obs)
    y[idx + (cls[obs].astype(np.int64),)] = 1.0
    per_bin = ((prob - y) ** 2).sum(-1)
    n = obs.sum(1)
    return np.where(n > 0, (per_bin * obs).sum(1) / np.maximum(n, 1), np.nan)


def log_score(prob, cls):
    obs = _obs(cls)
    p_true = np.take_along_axis(prob, np.maximum(cls, 0)[..., None].astype(np.int64), -1)[..., 0]
    nll = -np.log(np.maximum(p_true, EPS))
    n = obs.sum(1)
    return np.where(n > 0, (nll * obs).sum(1) / np.maximum(n, 1), np.nan)


def accuracy(prob, cls):
    obs = _obs(cls)
    hit = (prob.argmax(-1) == cls) & obs
    n = obs.sum(1)
    return np.where(n > 0, hit.sum(1) / np.maximum(n, 1), np.nan)


def macro_f1(prob, cls, groups=False):
    obs = _obs(cls)
    t = cls[obs].astype(np.int64)
    p = prob.argmax(-1)[obs]
    if groups:
        t, p = GROUP_OF[t], GROUP_OF[p]
    k = int(max(t.max(initial=0), p.max(initial=0))) + 1
    cm = np.bincount(t * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    f1 = 2 * tp / np.maximum(cm.sum(0) + support, 1)
    present = support > 0
    return float(f1[present].mean()), {int(c): float(f1[c]) for c in np.flatnonzero(present)}


def ece(prob, cls, n_bins=15):
    obs = _obs(cls)
    conf = prob.max(-1)[obs]
    hit = (prob.argmax(-1) == cls)[obs]
    edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    total = 0.0
    rel = []
    for b in range(n_bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(hit[m].mean() - conf[m].mean())
            rel.append((float(edges[b]), float(conf[m].mean()), float(hit[m].mean()), int(m.sum())))
    return float(total), rel


def contacts(col):
    """Bin indices b where the class changes between observed bins b-1 and b."""
    c = np.asarray(col)
    ok = (c[1:] >= 0) & (c[:-1] >= 0) & (c[1:] != c[:-1])
    return np.flatnonzero(ok) + 1


def contact_counts(prob, cls, tol_bins=2):
    """Greedy matching of predicted and true contacts within +/- tol_bins; returns tp, fp, fn."""
    pred = prob.argmax(-1)
    tp = fp = fn = 0
    for q in range(cls.shape[0]):
        obs = cls[q] >= 0
        if obs.sum() < 2:
            continue
        pc = pred[q].copy()
        pc[~obs] = -1
        tc, pcs = contacts(cls[q]), contacts(pc)
        used = np.zeros(len(pcs), bool)
        for b in tc:
            d = np.abs(pcs - b)
            d[used] = 10 ** 6
            if len(d) and d.min() <= tol_bins:
                used[int(np.argmin(d))] = True
                tp += 1
            else:
                fn += 1
        fp += int((~used).sum())
    return tp, fp, fn


def f1_from_counts(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def rock40(rock, rock_obs, term):
    """Depth to rock capped at 40 m and whether that capped value is known.

    Known if rock was found (any depth; >= 40 m maps to 40) or the log reaches 40 m without rock.
    Unknown (right-censored above 40 m) if the log stops shallower than 40 m without rock."""
    cap = float(DMAX)
    y = np.where(rock_obs, np.minimum(rock, cap), cap).astype(np.float32)
    known = rock_obs | (term >= cap)
    return y, known


def rock_errors(pred, truth, observed):
    """Point errors on observed depths to rock."""
    m = observed & np.isfinite(pred) & np.isfinite(truth)
    e = pred[m] - truth[m]
    return dict(n=int(m.sum()), mae=float(np.abs(e).mean()) if m.any() else None,
                rmse=float(np.sqrt((e ** 2).mean())) if m.any() else None,
                bias=float(e.mean()) if m.any() else None)


def false_rock_rate(pred, term, observed):
    """Among censored queries (no rock above the termination), fraction predicted shallower."""
    m = ~observed & np.isfinite(term)
    if not m.any():
        return None
    p = np.where(np.isfinite(pred), pred, np.inf)
    return float((p[m] < term[m]).mean())


def spt_sq_errors(pred, val, flag):
    m = (flag == 1) & np.isfinite(pred) & np.isfinite(val)
    return ((pred - val) ** 2)[m], m


def project_mean(values, projects):
    """Mean over queries within each project; returns (unique projects, per-project mean)."""
    ok = np.isfinite(values)
    up, inv = np.unique(projects[ok], return_inverse=True)
    s = np.bincount(inv, weights=values[ok])
    n = np.bincount(inv)
    return up, s / n


def paired_skill(a, b, projects, reps=2000, seed=0, level=0.95):
    """Skill 1 - mean_A / mean_B on project means with a paired project bootstrap.

    a, b: per-query losses (lower is better) for the same queries."""
    ok = np.isfinite(a) & np.isfinite(b)
    up, pa = project_mean(a[ok], projects[ok])
    _, pb = project_mean(b[ok], projects[ok])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(up), (reps, len(up)))
    ma, mb = pa[draws].mean(1), pb[draws].mean(1)
    skill = 1 - ma / mb
    lo, hi = np.quantile(skill, [(1 - level) / 2, 1 - (1 - level) / 2])
    return dict(skill=float(1 - pa.mean() / pb.mean()), lo=float(lo), hi=float(hi),
                mean_a=float(pa.mean()), mean_b=float(pb.mean()), projects=int(len(up)),
                queries=int(ok.sum()), level=level, reps=reps,
                diff=float(pa.mean() - pb.mean()),
                better_projects=int((pa < pb).sum()), worse_projects=int((pa > pb).sum()))


# ----------------------------------------------------------------------------- calibration
def temper(prob, T):
    logp = np.log(np.maximum(prob, EPS)) / T
    logp -= logp.max(-1, keepdims=True)
    e = np.exp(logp)
    return (e / e.sum(-1, keepdims=True)).astype(np.float32)


def fit_temperature(prob, cls, grid=None):
    """Temperature minimising mean log score over observed bins of the calibration split."""
    grid = np.exp(np.linspace(np.log(0.2), np.log(5.0), 61)) if grid is None else grid
    obs = _obs(cls)
    best, best_t = np.inf, 1.0
    for T in grid:
        p = temper(prob, T)
        p_true = np.take_along_axis(p, np.maximum(cls, 0)[..., None].astype(np.int64), -1)[..., 0]
        nll = -np.log(np.maximum(p_true, EPS))[obs].mean()
        if nll < best:
            best, best_t = nll, float(T)
    return best_t


def conformal_halfwidth(abs_err, level=0.9):
    """Split-conformal half-width: the ceil((n+1) level)-th smallest absolute calibration error."""
    e = np.sort(abs_err[np.isfinite(abs_err)])
    n = len(e)
    if n == 0:
        return None
    r = int(np.ceil((n + 1) * level))
    return float(e[min(r, n) - 1]) if r <= n else None


def interval_metrics(pred, truth, observed, half):
    m = observed & np.isfinite(pred) & np.isfinite(truth)
    if half is None or not m.any():
        return dict(coverage=None, width=None, n=int(m.sum()))
    lo = np.maximum(pred[m] - half, 0.0)
    hi = np.minimum(pred[m] + half, DMAX)          # the target is capped at 40 m
    return dict(coverage=float(((truth[m] >= lo) & (truth[m] <= hi)).mean()),
                width=float((hi - lo).mean()), n=int(m.sum()))


def spacing_bin(d):
    edges = np.array([0, 25, 50, 100, 200, np.inf])
    labels = np.array(['0-25', '25-50', '50-100', '100-200', '>200', 'none'])
    idx = np.where(np.isfinite(d), np.clip(np.digitize(d, edges) - 1, 0, 4), 5)
    return labels[idx]


def depth_of_bin(b):
    return b * DZ


__all__ = [n for n in dir() if not n.startswith('_')] + ['NCLASS']
