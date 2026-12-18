"""Conventional comparators (protocol section 4), numpy only.

Every method receives the same context set per query: `ctx` [Q, K] atlas indices (-1 padding) and
distances `dist` [Q, K], plus signed along-axis offsets `side` [Q, K] for the layer-correlation
method. Outputs per query: class probabilities [Q, NBIN, NCLASS], a depth-to-rock point prediction
[Q] (and a standard deviation where the method has one), and SPT log(1+N) [Q, NBIN].
"""
import numpy as np
from scipy.optimize import least_squares

from .common import NBIN, NCLASS, ROCK_IDX, STIFFNESS, DZ

BANDS = (0, 10, 20, 40, 80)          # bin edges of depth bands: 0-5, 5-10, 10-20, 20-40 m
LAG_EDGES = np.array([1, 10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000.0])


# ----------------------------------------------------------------------------- context gathering
def gather(arr, ctx, fill):
    """arr[ctx] with `fill` where ctx < 0."""
    out = arr[np.maximum(ctx, 0)]
    mask = (ctx < 0).reshape(ctx.shape + (1,) * (out.ndim - ctx.ndim))
    return np.where(mask, fill, out)


def onehot(cls):
    """[..., NBIN] int (-1 unobserved) -> [..., NBIN, NCLASS] float32, zeros where unobserved."""
    oh = np.zeros(cls.shape + (NCLASS,), np.float32)
    valid = cls >= 0
    idx = np.nonzero(valid)
    oh[idx + (cls[valid].astype(np.int64),)] = 1.0
    return oh


def class_prior(cls_train, alpha=1.0):
    """Training class frequency per depth bin with add-alpha smoothing, [NBIN, NCLASS]."""
    counts = onehot(cls_train).sum(0) + alpha
    return (counts / counts.sum(1, keepdims=True)).astype(np.float32)


def mix(prob, prior, eps):
    return ((1 - eps) * prob + eps * prior).astype(np.float32)


# ----------------------------------------------------------------------------- simple methods
def depth_prior(Q, prior):
    return np.broadcast_to(prior, (Q, NBIN, NCLASS)).astype(np.float32).copy()


def nearest(ctx_cls, prior, eps):
    """Class of the closest context hole that observes each bin."""
    obs = ctx_cls >= 0                                         # [Q, K, B]
    first = np.argmax(obs, axis=1)                             # [Q, B]
    has = obs.any(1)
    picked = np.take_along_axis(ctx_cls, first[:, None, :], 1)[:, 0, :]
    prob = onehot(np.where(has, picked, -1))
    prob[~has] = np.broadcast_to(prior, prob.shape)[~has]
    return mix(prob, prior, eps)


def idw_weights(dist, power, m):
    w = np.where(np.isfinite(dist), 1.0 / np.maximum(dist, 1.0) ** power, 0.0)
    w[:, m:] = 0.0
    return w.astype(np.float64)


def idw_classes(ctx_cls, dist, prior, power, m, eps):
    w = idw_weights(dist, power, m)                            # [Q, K]
    oh = onehot(ctx_cls)                                       # [Q, K, B, C]
    num = np.einsum('qk,qkbc->qbc', w, oh)
    den = num.sum(-1, keepdims=True)
    prob = np.where(den > 0, num / np.maximum(den, 1e-300), prior[None])
    return mix(prob, prior, eps)


def idw_scalar(values, observed, dist, power, m, fallback):
    """IDW of one value per context hole (e.g. depth to rock) over holes where `observed`."""
    w = idw_weights(dist, power, m) * observed
    den = w.sum(1)
    est = (w * np.nan_to_num(values)).sum(1) / np.maximum(den, 1e-300)
    return np.where(den > 0, est, fallback)


def spt_profile(ctx_val, dist, power, m, fallback, window=2):
    """IDW of log(1+N) per bin; each context hole contributes its test nearest in depth (+/- window)."""
    Q, K, B = ctx_val.shape
    best = np.full((Q, K, B), np.nan)
    gap = np.full((Q, K, B), np.inf)
    for off in range(-window, window + 1):
        shifted = np.full_like(ctx_val, np.nan)
        if off >= 0:
            shifted[..., :B - off] = ctx_val[..., off:]
        else:
            shifted[..., -off:] = ctx_val[..., :B + off]
        better = np.isfinite(shifted) & (abs(off) < gap)
        best = np.where(better, shifted, best)
        gap = np.where(better, abs(off), gap)
    w = idw_weights(dist, power, m)[:, :, None] * np.isfinite(best)
    den = w.sum(1)
    est = (w * np.nan_to_num(best)).sum(1) / np.maximum(den, 1e-300)
    return np.where(den > 0, est, fallback[None, :]).astype(np.float32)


# ----------------------------------------------------------------------------- variograms
def _exp_gamma(h, nugget, psill, a):
    return nugget + psill * (1.0 - np.exp(-3.0 * h / a))


def fit_exponential(lag_mid, gamma, counts, var):
    ok = counts > 0
    if ok.sum() < 3:
        return dict(nugget=float(var) * 0.5, psill=float(var) * 0.5, range=300.0, n_pairs=int(counts.sum()))
    h, g, w = lag_mid[ok], gamma[ok], np.sqrt(counts[ok])
    x0 = [g[0] * 0.5, max(g[-1] - g[0] * 0.5, 1e-6), 300.0]
    res = least_squares(lambda p: w * (_exp_gamma(h, *p) - g), x0,
                        bounds=([0, 1e-9, 10.0], [np.inf, np.inf, 20000.0]))
    nug, ps, a = res.x
    return dict(nugget=float(nug), psill=float(ps), range=float(a), n_pairs=int(counts.sum()),
                lags=h.tolist(), gamma=g.tolist())


def pair_sample(nbr_idx, nbr_dist, anchors):
    """Pairs (i, j, h) from precomputed training neighbour lists of anchor holes."""
    i = np.repeat(anchors, nbr_idx.shape[1])
    j = nbr_idx[anchors].reshape(-1)
    h = nbr_dist[anchors].reshape(-1)
    ok = (j >= 0) & np.isfinite(h) & (h >= LAG_EDGES[0]) & (h < LAG_EDGES[-1])
    return i[ok], j[ok].astype(np.int64), h[ok].astype(np.float64)


def indicator_variograms(cls, pi, pj, h):
    """Experimental + fitted exponential indicator variograms per (band, class)."""
    lag = np.digitize(h, LAG_EDGES) - 1
    mid = 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:])
    out = {}
    for b in range(len(BANDS) - 1):
        a, z = BANDS[b], BANDS[b + 1]
        ci, cj = cls[pi, a:z], cls[pj, a:z]
        both = (ci >= 0) & (cj >= 0)
        for c in range(NCLASS):
            d2 = ((ci == c) != (cj == c)) & both                # (I_i - I_j)^2
            num = np.bincount(lag, weights=d2.sum(1), minlength=len(mid))[:len(mid)]
            cnt = np.bincount(lag, weights=both.sum(1), minlength=len(mid))[:len(mid)]
            gamma = 0.5 * num / np.maximum(cnt, 1)
            pc = (cls[:, a:z] == c).sum() / max((cls[:, a:z] >= 0).sum(), 1)
            out[(b, c)] = fit_exponential(mid, gamma, cnt, pc * (1 - pc) + 1e-6)
    return out


def scalar_variogram(values, observed, pi, pj, h):
    ok = observed[pi] & observed[pj]
    lag = np.digitize(h[ok], LAG_EDGES) - 1
    mid = 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:])
    d2 = (values[pi[ok]] - values[pj[ok]]) ** 2
    num = np.bincount(lag, weights=d2, minlength=len(mid))[:len(mid)]
    cnt = np.bincount(lag, minlength=len(mid))[:len(mid)].astype(float)
    return fit_exponential(mid, 0.5 * num / np.maximum(cnt, 1), cnt, float(np.var(values[observed])))


# ----------------------------------------------------------------------------- ordinary kriging
def _cov(h, v):
    """Exponential covariance from a fitted semivariogram (nugget only at h = 0)."""
    sill = v['nugget'] + v['psill']
    c = v['psill'] * np.exp(-3.0 * h / v['range'])
    return np.where(h <= 1e-9, sill, c)


def ok_weights(C, c0, mask):
    """Batched ordinary kriging weights. C [..., K, K], c0 [..., K], mask [..., K] bool.

    Masked neighbours get zero weight. Returns (weights [..., K], variance [...]) where the variance
    excludes the sill term (add sill to get the kriging error variance)."""
    K = C.shape[-1]
    m = mask.astype(C.dtype)
    A = np.zeros(C.shape[:-2] + (K + 1, K + 1), C.dtype)
    eye = np.eye(K, dtype=C.dtype)
    jitter = 1e-6 * np.abs(np.diagonal(C, axis1=-2, axis2=-1)).mean(-1)[..., None, None]
    A[..., :K, :K] = C * m[..., :, None] * m[..., None, :] + eye * (1 - m)[..., None, :] + eye * jitter
    A[..., :K, K] = m
    A[..., K, :K] = m
    A[..., K, K] = (m.sum(-1) == 0).astype(C.dtype)      # no neighbour: trivial solvable system
    rhs = np.zeros(C.shape[:-2] + (K + 1,), C.dtype)
    rhs[..., :K] = c0 * m
    rhs[..., K] = 1.0
    sol = np.linalg.solve(A, rhs[..., None])[..., 0]
    lam, mu = sol[..., :K], sol[..., K]
    reduction = (lam * c0 * m).sum(-1) + mu
    return lam * m, reduction


def _pairwise(xy_ctx):
    d = xy_ctx[:, :, None, :] - xy_ctx[:, None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def indicator_kriging(ctx_cls, ctx_xy, q_xy, prior, vgrams, eps, chunk=256):
    """Ordinary indicator kriging per class and depth band; clipped and renormalised.

    Within a query the set of context holes observing a bin changes only at their termination
    depths, so systems are solved once per (query, observation pattern, band, class)."""
    Q, K, B = ctx_cls.shape
    if K > 30:
        raise ValueError('pattern keys assume K <= 30')
    bits = (1 << np.arange(K)).astype(np.int64)
    out = np.empty((Q, B, NCLASS), np.float32)
    for a in range(0, Q, chunk):
        sl = slice(a, a + chunk)
        cc = ctx_cls[sl]
        n = cc.shape[0]
        H = _pairwise(ctx_xy[sl])                                  # [n, K, K]
        h0 = np.sqrt(((ctx_xy[sl] - q_xy[sl][:, None, :]) ** 2).sum(-1))
        oh = onehot(cc)                                            # [n, K, B, C]
        est = np.zeros((n, B, NCLASS))
        any_obs = (cc >= 0).any(1)                                 # [n, B]
        for bi in range(len(BANDS) - 1):
            lo, hi = BANDS[bi], BANDS[bi + 1]
            obsT = (cc[:, :, lo:hi] >= 0).transpose(0, 2, 1)       # [n, nb, K]
            pattern = (obsT * bits).sum(-1)                        # [n, nb]
            key = (np.arange(n)[:, None] << K) + pattern
            uniq, first, inv = np.unique(key.reshape(-1), return_index=True, return_inverse=True)
            gq = uniq >> K
            gmask = obsT.reshape(-1, K)[first]                     # [G, K]
            for c in range(NCLASS):
                v = vgrams[(bi, c)]
                lam, _ = ok_weights(_cov(H[gq], v), _cov(h0[gq], v), gmask)       # [G, K]
                lam_rows = lam[inv.reshape(-1)].reshape(n, hi - lo, K)
                est[:, lo:hi, c] = np.einsum('nbk,nkb->nb', lam_rows, oh[:, :, lo:hi, c])
        est = np.clip(est, 0.0, 1.0)
        tot = est.sum(-1, keepdims=True)
        prob = np.where((tot > 0) & any_obs[..., None], est / np.maximum(tot, 1e-12), prior[None])
        out[sl] = mix(prob, prior, eps)
    return out


def ordinary_kriging_scalar(values, observed, ctx_xy, q_xy, vgram, fallback_mean, fallback_sd):
    """OK of one value per hole; returns (mean, sd) with the kriging error variance."""
    H = _pairwise(ctx_xy)
    h0 = np.sqrt(((ctx_xy - q_xy[:, None, :]) ** 2).sum(-1))
    mask = observed & np.isfinite(values)
    lam, red = ok_weights(_cov(H, vgram), _cov(h0, vgram), mask)
    mean = (lam * np.nan_to_num(values)).sum(1)
    sill = vgram['nugget'] + vgram['psill']
    var = np.maximum(sill - red, 1e-9)
    has = mask.any(1)
    return np.where(has, mean, fallback_mean), np.where(has, np.sqrt(var), fallback_sd)


# ----------------------------------------------------------------------------- layer correlation
def runs(col):
    """Layer runs of a binned column, deepest run extended to the bottom, shallowest to the top.
    Returns list of (class, thickness_in_bins)."""
    obs = np.flatnonzero(col >= 0)
    if len(obs) == 0:
        return []
    c = col[obs[0]:obs[-1] + 1].copy()
    # Fill internal gaps (should not occur in QC'd logs) with the class above.
    for i in range(1, len(c)):
        if c[i] < 0:
            c[i] = c[i - 1]
    edges = np.flatnonzero(np.diff(c)) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(c)]
    out = [[int(c[s]), float(e - s)] for s, e in zip(starts, ends)]
    out[0][1] += obs[0]                      # extend the shallowest unit to the collar
    out[-1][1] += NBIN - 1 - obs[-1]          # extend the deepest unit to 40 m
    return [tuple(r) for r in out]


def align(ra, rb, match=3.0, gap=-1.0):
    """Needleman-Wunsch alignment of two layer sequences; substitution scored by stiffness distance."""
    m, n = len(ra), len(rb)
    S = np.zeros((m + 1, n + 1))
    S[:, 0] = gap * np.arange(m + 1)
    S[0, :] = gap * np.arange(n + 1)
    T = np.zeros((m + 1, n + 1), np.int8)       # 0 diag, 1 up (gap in b), 2 left (gap in a)
    T[1:, 0], T[0, 1:] = 1, 2
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            ca, cb = ra[i - 1][0], rb[j - 1][0]
            sub = match if ca == cb else 1.0 - abs(STIFFNESS[ca] - STIFFNESS[cb])
            choices = (S[i - 1, j - 1] + sub, S[i - 1, j] + gap, S[i, j - 1] + gap)
            k = int(np.argmax(choices))
            S[i, j], T[i, j] = choices[k], k
    i, j, path = m, n, []
    while i > 0 or j > 0:
        k = T[i, j]
        if k == 0:
            path.append((i - 1, j - 1)); i -= 1; j -= 1
        elif k == 1:
            path.append((i - 1, None)); i -= 1
        else:
            path.append((None, j - 1)); j -= 1
    return path[::-1]


def correlate(col_a, col_b, t):
    """Interpolated class column at fractional distance t from A towards B (t in [0, 1])."""
    ra, rb = runs(col_a), runs(col_b)
    if not ra and not rb:
        return np.full(NBIN, -1, np.int64)
    if not ra:
        ra = rb
    if not rb:
        rb = ra
    layers = []
    for ia, ib in align(ra, rb):
        tha = ra[ia][1] if ia is not None else 0.0
        thb = rb[ib][1] if ib is not None else 0.0
        if ia is not None and ib is not None:
            cls = ra[ia][0] if (ra[ia][0] == rb[ib][0] or t < 0.5) else rb[ib][0]
        else:
            cls = ra[ia][0] if ia is not None else rb[ib][0]
        layers.append((cls, (1 - t) * tha + t * thb))
    cum = np.cumsum([th for _, th in layers])
    centre = np.arange(NBIN) + 0.5
    pos = np.searchsorted(cum, centre, side='right')
    pos = np.minimum(pos, len(layers) - 1)
    return np.array([layers[p][0] for p in pos], np.int64)


def layer_correlation(ctx_cls, dist, side, ctx_rock, ctx_known):
    """Rule-based correlation of the two flanking holes (an algorithmic proxy for manual practice).

    Flanks: nearest context hole on each side along the query's project axis; if a side is empty,
    the two nearest holes. `ctx_rock`/`ctx_known`: capped (40 m) depth to rock of context holes and
    whether it is known. Returns (onehot [Q, B, C] of the correlated column, rock [Q] (NaN if
    neither flank knows it), two_sided [Q] bool). Mixing with IDW is done by the caller."""
    Q, K, B = ctx_cls.shape
    oh = np.zeros((Q, B, NCLASS), np.float32)
    rock = np.full(Q, np.nan)
    two = np.zeros(Q, bool)
    for q in range(Q):
        valid = np.flatnonzero(np.isfinite(dist[q]) & (ctx_cls[q] >= 0).any(1))
        if len(valid) == 0:
            continue
        left = [k for k in valid if side[q, k] < 0]
        right = [k for k in valid if side[q, k] > 0]
        if left and right:
            a, b = left[0], right[0]
            two[q] = True
        elif len(valid) >= 2:
            a, b = valid[0], valid[1]
        else:
            a = b = valid[0]
        da, db = float(dist[q, a]), float(dist[q, b])
        t = 0.0 if a == b else da / max(da + db, 1e-9)
        col = correlate(ctx_cls[q, a], ctx_cls[q, b], t)
        oh[q] = onehot(col[None])[0]
        ka, kb = ctx_known[q, a], ctx_known[q, b]
        if ka and kb:
            rock[q] = (1 - t) * ctx_rock[q, a] + t * ctx_rock[q, b]
        elif ka or kb:
            rock[q] = ctx_rock[q, a] if ka else ctx_rock[q, b]
    return oh, rock, two


def rock_from_profile(prob):
    """Depth (m) of the first bin whose rock probability exceeds 0.5; NaN if none (deeper than 40 m)."""
    p_rock = prob[..., list(ROCK_IDX)].sum(-1)
    hit = p_rock > 0.5
    first = np.argmax(hit, axis=-1)
    return np.where(hit.any(-1), first * DZ, np.nan)
