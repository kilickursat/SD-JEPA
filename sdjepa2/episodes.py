"""Splits, label-blind query selection and context neighbourhoods (protocol sections 3 and 5).

The atlas is the array of all boreholes in a stage (development cohort, plus the test pool in the
`test` stage). A context hole for query q must be (a) a training-role hole or a hole of q's own
project, (b) not q itself, (c) at least MIN_SEP metres from q and (d) within R_CONTEXT. These rules
are identical for every method; thinning radii are applied afterwards by `thin`.
"""
import numpy as np
from scipy.spatial import cKDTree

from .common import (BRACKET_RADIUS, K_CANDIDATES, K_CONTEXT, MAX_QUERIES_PER_PROJECT, MIN_SEP,
                     R_CONTEXT, ROLE_FRACTIONS)


def assign_roles(project_ids, seed):
    """Random project-level roles 0 train, 1 val, 2 cal, 3 devtest. Returns per-site role array."""
    uniq = np.unique(project_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    cut = np.round(np.cumsum(ROLE_FRACTIONS) * len(uniq)).astype(int)
    role_of = np.zeros(len(uniq), np.int8)
    role_of[perm[cut[0]:cut[1]]] = 1
    role_of[perm[cut[1]:cut[2]]] = 2
    role_of[perm[cut[2]:]] = 3
    pos = np.searchsorted(uniq, project_ids)
    return role_of[pos]


def project_groups(project_ids):
    """Dict project -> np.array of atlas indices, deterministic order."""
    order = np.argsort(project_ids, kind='stable')
    pid = project_ids[order]
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1, len(pid)]
    return {pid[a]: order[a:b] for a, b in zip(starts[:-1], starts[1:])}


def chainage(xy):
    """Signed position along the principal axis of a set of collars (label-blind)."""
    c = xy - xy.mean(0)
    if len(xy) < 2 or not np.any(c):
        return np.zeros(len(xy)), np.array([1.0, 0.0])
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    axis = vt[0]
    if axis[0] < 0 or (axis[0] == 0 and axis[1] < 0):    # fixed orientation for reproducibility
        axis = -axis
    return c @ axis, axis


def select_queries(xy, project_ids, eligible, min_holes=3, cap=MAX_QUERIES_PER_PROJECT):
    """Choose up to `cap` queries per eligible project by evenly spaced ranks along its axis.

    Returns (query_index, bracketed, axis_x, axis_y). Uses coordinates only.
    """
    q_idx, brk, ax_x, ax_y = [], [], [], []
    for pid, members in project_groups(project_ids).items():
        if not eligible[members[0]] or len(members) < min_holes:
            continue
        s, axis = chainage(xy[members])
        order = np.argsort(s, kind='stable')
        ranks = np.unique(np.round(np.linspace(0, len(members) - 1, min(cap, len(members)))).astype(int))
        for r in ranks:
            i = order[r]
            d = np.hypot(*(xy[members] - xy[members[i]]).T)
            near = (d <= BRACKET_RADIUS) & (d >= MIN_SEP)
            left = np.any(near & (s < s[i]))
            right = np.any(near & (s > s[i]))
            q_idx.append(members[i])
            brk.append(left and right)
            ax_x.append(axis[0])
            ax_y.append(axis[1])
    return (np.asarray(q_idx, np.int64), np.asarray(brk, bool), np.asarray(ax_x), np.asarray(ax_y))


def neighbours(xy, project_ids, role, queries, k=K_CANDIDATES, radius=R_CONTEXT):
    """Nearest admissible context candidates for each query.

    Admissible: role == 0 (training) or same project as the query; never the query itself; at least
    MIN_SEP away; within `radius`. Returns idx [Q, k] int32 (-1 padded) and dist [Q, k] float32,
    sorted by distance.
    """
    train = np.flatnonzero(role == 0)
    tree = cKDTree(xy[train])
    groups = project_groups(project_ids)
    Q = len(queries)
    out_i = np.full((Q, k), -1, np.int32)
    out_d = np.full((Q, k), np.inf, np.float32)
    dd, ii = tree.query(xy[queries], k=min(k + 2, len(train)), distance_upper_bound=radius)
    if dd.ndim == 1:
        dd, ii = dd[:, None], ii[:, None]
    for row, q in enumerate(queries):
        ok = np.isfinite(dd[row])
        cand = train[ii[row][ok]]
        dist = dd[row][ok]
        own = groups[project_ids[q]]                  # own-project holes are always admissible
        od = np.hypot(*(xy[own] - xy[q]).T)
        keep = od <= radius
        cand = np.concatenate([cand, own[keep]])
        dist = np.concatenate([dist, od[keep]])
        cand, first = np.unique(cand, return_index=True)
        dist = dist[first]
        keep = (cand != q) & (dist >= MIN_SEP)
        cand, dist = cand[keep], dist[keep]
        order = np.argsort(dist, kind='stable')[:k]
        out_i[row, :len(order)] = cand[order]
        out_d[row, :len(order)] = dist[order]
    return out_i, out_d


def thin(idx, dist, radius, k=K_CONTEXT):
    """Keep the first k candidates farther than `radius` (and MIN_SEP). Shapes [Q, k]."""
    ok = (idx >= 0) & np.isfinite(dist) & (dist >= MIN_SEP)
    if radius > 0:
        ok &= dist > radius
    rank = np.cumsum(ok, axis=1) - 1
    sel = ok & (rank < k)
    Q = idx.shape[0]
    out_i = np.full((Q, k), -1, np.int32)
    out_d = np.full((Q, k), np.inf, np.float32)
    rows, cols = np.nonzero(sel)
    out_i[rows, rank[rows, cols]] = idx[rows, cols]
    out_d[rows, rank[rows, cols]] = dist[rows, cols]
    return out_i, out_d


def sides(xy, queries, ctx_idx, axis_x, axis_y):
    """Signed along-axis offset of each context hole relative to its query (NaN for padding)."""
    ax = np.stack([axis_x, axis_y], 1)[:, None, :]
    rel = xy[np.maximum(ctx_idx, 0)] - xy[queries][:, None, :]
    s = (rel * ax).sum(-1)
    return np.where(ctx_idx >= 0, s, np.nan)


def nearest_distance(dist):
    d = dist[:, 0].astype(float)
    return np.where(np.isfinite(d), d, np.nan)
