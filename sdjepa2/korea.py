"""KoreaGeoTechDB cohorts and depth-binned logs (protocol sections 2.1-2.4).

Development cohort D: STRE exactly O or C. Fresh test pool T: projects with no raw site coded exactly
O or C, whose sites carry G and/or E (never W). Until the one-time `test` stage, only identifiers,
codes, coordinates and layer-row presence of T are read; layer and SPT values of T sites are never
stored, summarised or returned by `build_cohorts` (the CSV reader streams and discards them).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (CENTRES, DUPLICATE_RADIUS, DZ, LTYPES, NBIN, ROCK, SPT_CAP, sha256_file)

SITE_COLS = ['STID', 'PJID', 'LONK', 'LATK', 'STRE', 'LREC', 'SREC', 'VREC', 'BBOT', 'BRDPG', 'YEAR']
SENTINEL = -999
CHUNK = 500_000


def verified_paths(raw, schema):
    """Check every raw CSV against the audited SHA-256 values; return {table: path}."""
    raw = Path(raw)
    manifest = json.loads((raw / 'manifest.json').read_text())
    pinned = {item['file']: item['sha256'] for item in manifest['files']}
    if pinned != schema['sha256']:
        raise ValueError('raw inventory differs from the audited release')
    paths = {}
    for name, digest in pinned.items():
        if sha256_file(raw / name) != digest:
            raise ValueError(f'unexpected hash for {name}')
        paths[name.split('_')[1]] = raw / name
    return paths


def _read(path, cols, **kw):
    return pd.read_csv(path, encoding='utf-8-sig', dtype=str, usecols=cols, keep_default_na=False, **kw)


def _num(s):
    v = pd.to_numeric(s, errors='coerce')
    return v.where(v != SENTINEL)


def _codes(stre):
    return stre.fillna('').str.replace(' ', '').str.split(';').map(frozenset)


def _to_crs(x, y, src, dst):
    from pyproj import Transformer
    return Transformer.from_crs(src, dst, always_xy=True).transform(x, y)


def _child_ids(path):
    ids = set()
    for chunk in _read(path, ['STID'], chunksize=CHUNK):
        ids.update(chunk['STID'].unique())
    return ids


def build_cohorts(paths, schema):
    """Return (dev_sites, test_sites, report). Coordinates in EPSG:5179 metres.

    dev_sites: DataFrame site_id, project_id, x, y, year, brdpg, bbot.
    test_sites: DataFrame site_id, project_id, x, y, year, stre, dist_dev  (no outcome fields).
    """
    site = _read(paths['site'], SITE_COLS)
    if site['STID'].duplicated().any() or site['STID'].isin(['', str(SENTINEL)]).any():
        raise ValueError('invalid site keys')
    projects = set(_read(paths['project'], ['PJID'])['PJID'])
    codes = _codes(site['STRE'])
    exact_oc = site['STRE'].isin(['O', 'C'])

    common = pd.Series(True, index=site.index)
    presence = {}
    for table, col in (('layer', 'LREC'), ('spt', 'SREC'), ('vs', 'VREC')):
        present = site['STID'].isin(_child_ids(paths[table]))
        errors = _num(site[col])
        if not errors.isna().equals(~present):
            raise ValueError(f'unexpected sentinel pattern for {col}')
        presence[table] = int(present.sum())
        common &= errors.eq(0) if table == 'layer' else (errors.eq(0) | ~present)
    common &= site['PJID'].isin(projects)
    x, y = _num(site['LONK']).to_numpy(), _num(site['LATK']).to_numpy()
    lon, lat = _to_crs(x, y, schema['source_crs'], 'EPSG:4326')
    inside = (lon >= 124) & (lon <= 132) & (lat >= 32) & (lat <= 40)
    common &= inside & np.isfinite(x) & np.isfinite(y)

    dev_mask = common & exact_oc
    has_w = codes.map(lambda c: 'W' in c)
    has_ge = codes.map(lambda c: bool({'G', 'E'} & c))
    oc_projects = set(site.loc[exact_oc, 'PJID'])
    test_mask = common & has_ge & ~has_w & ~site['PJID'].isin(oc_projects)

    cand = site.loc[dev_mask | test_mask, ['LONK', 'LATK']]
    repeated = cand.duplicated(['LONK', 'LATK'], keep=False)
    drop_coincident = set(cand.index[repeated])
    dev_mask &= ~site.index.isin(drop_coincident)
    test_mask &= ~site.index.isin(drop_coincident)

    ax, ay = _to_crs(x, y, schema['source_crs'], 'EPSG:5179')
    site = site.assign(x=ax, y=ay)
    dev = site.loc[dev_mask].copy()
    test = site.loc[test_mask].copy()

    from scipy.spatial import cKDTree
    tree = cKDTree(dev[['x', 'y']].to_numpy())
    dist, _ = tree.query(test[['x', 'y']].to_numpy(), k=1)
    test['dist_dev'] = dist
    n_dup = int((dist <= DUPLICATE_RADIUS).sum())
    test = test.loc[dist > DUPLICATE_RADIUS]
    size = test.groupby('PJID')['STID'].transform('size')
    n_small = int((size < 3).sum())
    test = test.loc[size >= 3]

    out_dev = pd.DataFrame(dict(site_id=dev['STID'].to_numpy(), project_id=dev['PJID'].to_numpy(),
                                x=dev['x'].to_numpy(), y=dev['y'].to_numpy(),
                                year=_num(dev['YEAR']).to_numpy(), brdpg=_num(dev['BRDPG']).to_numpy(),
                                bbot=_num(dev['BBOT']).to_numpy()))
    out_test = pd.DataFrame(dict(site_id=test['STID'].to_numpy(), project_id=test['PJID'].to_numpy(),
                                 x=test['x'].to_numpy(), y=test['y'].to_numpy(),
                                 year=_num(test['YEAR']).to_numpy(), stre=test['STRE'].to_numpy(),
                                 dist_dev=test['dist_dev'].to_numpy()))
    report = dict(
        raw_sites=len(site), child_presence=presence, common_rule=int(common.sum()),
        dev_sites=len(out_dev), dev_projects=int(out_dev.project_id.nunique()),
        coincident_removed=len(drop_coincident),
        test_candidates_before_duplicates=int(len(test) + n_dup + n_small),
        test_removed_within_5m_of_dev=n_dup, test_removed_small_projects=n_small,
        test_sites=len(out_test), test_projects=int(out_test.project_id.nunique()),
        test_stre_counts=out_test.stre.value_counts().to_dict(),
        test_project_size_quantiles=out_test.groupby('project_id').size().quantile(
            [0, .25, .5, .75, .9, 1]).to_dict(),
        test_dist_dev_quantiles_m=pd.Series(out_test.dist_dev).quantile(
            [.05, .25, .5, .75, .95]).to_dict(),
        year_dev_quantiles=pd.Series(out_dev.year).quantile([.1, .5, .9]).to_dict(),
        year_test_quantiles=pd.Series(out_test.year).quantile([.1, .5, .9]).to_dict(),
        crs='EPSG:5179', source_crs=schema['source_crs'])
    return out_dev, out_test, report


def _bin_range(top, bot):
    """First and one-past-last bins whose centres lie in [top, bot)."""
    lo = np.ceil(top / DZ - 0.5 - 1e-9).astype(np.int64)
    hi = np.ceil(bot / DZ - 0.5 - 1e-9).astype(np.int64)
    return np.clip(lo, 0, NBIN), np.clip(hi, 0, NBIN)


def layer_logs(paths, site_ids):
    """Depth-binned material classes and depth to rock for the given sites (in that order).

    Returns dict: cls [n, NBIN] int8 (-1 unobserved), term [n] deepest layer bottom (m),
    rock [n] top of first SR/MR/HR layer or the termination if none, rock_obs [n] bool,
    first_top [n] top of the shallowest layer, conflicts (int, bins assigned twice).
    """
    site_ids = np.asarray(site_ids)
    index = pd.Series(np.arange(len(site_ids)), index=site_ids)
    if index.index.duplicated().any():
        raise ValueError('duplicate site ids')
    frames = []
    for chunk in _read(paths['layer'], ['STID', 'LTOP', 'LBOT', 'LTYP'], chunksize=CHUNK):
        chunk = chunk.loc[chunk['STID'].isin(index.index)]
        if len(chunk):
            frames.append(chunk)
    rows = pd.concat(frames, ignore_index=True)
    top, bot = _num(rows['LTOP']).to_numpy(float), _num(rows['LBOT']).to_numpy(float)
    unknown = set(rows['LTYP']) - set(LTYPES)
    if unknown:
        raise ValueError(f'unknown LTYP codes {sorted(unknown)}')
    if not (np.isfinite(top) & np.isfinite(bot) & (bot > top) & (top >= 0)).all():
        raise ValueError('invalid layer depths in a cohort that should have none')
    k = rows['LTYP'].map({c: i for i, c in enumerate(LTYPES)}).to_numpy(np.int8)
    s = index.loc[rows['STID']].to_numpy()
    order = np.lexsort((top, s))
    s, top, bot, k = s[order], top[order], bot[order], k[order]
    rock_type = rows['LTYP'].to_numpy()[order]

    n = len(site_ids)
    cls = np.full((n, NBIN), -1, np.int8)
    lo, hi = _bin_range(top, bot)
    length = np.maximum(hi - lo, 0)
    rep_site = np.repeat(s, length)
    rep_bin = np.repeat(lo, length) + (np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length))
    rep_cls = np.repeat(k, length)
    flat = rep_site * NBIN + rep_bin
    conflicts = int(len(flat) - len(np.unique(flat)))
    cls.reshape(-1)[flat] = rep_cls

    term = np.full(n, np.nan)
    np.fmax.at(term, s, bot)
    first_top = np.full(n, np.inf)
    np.minimum.at(first_top, s, top)
    rock = np.full(n, np.inf)
    is_rock = np.isin(rock_type, ROCK)
    np.minimum.at(rock, s[is_rock], top[is_rock])
    rock_obs = np.isfinite(rock)
    rock = np.where(rock_obs, rock, term)
    missing = int(np.isnan(term).sum())
    if missing:
        raise ValueError(f'{missing} sites without layer rows')
    # Bins below the termination are unobserved by construction; bins above the first layer too.
    return dict(cls=cls, term=term.astype(np.float32), rock=rock.astype(np.float32), rock_obs=rock_obs,
                first_top=first_top.astype(np.float32), conflicts=conflicts)


def spt_logs(paths, site_ids):
    """Per-bin SPT: value log(1+N) and flag 0 none, 1 exact (normal test), 2 refusal (>= 50)."""
    site_ids = np.asarray(site_ids)
    index = pd.Series(np.arange(len(site_ids)), index=site_ids)
    frames = []
    for chunk in _read(paths['spt'], ['STID', 'DEPTH', 'N', 'PEN', 'SRE'], chunksize=CHUNK):
        chunk = chunk.loc[chunk['STID'].isin(index.index)]
        if len(chunk):
            frames.append(chunk)
    n = len(site_ids)
    val = np.full((n, NBIN), np.nan, np.float32)
    flag = np.zeros((n, NBIN), np.int8)
    if not frames:
        return dict(val=val, flag=flag, counts={})
    rows = pd.concat(frames, ignore_index=True)
    depth, blows, pen = _num(rows['DEPTH']).to_numpy(float), _num(rows['N']).to_numpy(float), \
        _num(rows['PEN']).to_numpy(float)
    codes = _codes(rows['SRE'])
    bad = codes.map(lambda c: bool({'M', 'N', 'U', 'IR'} & c)).to_numpy()
    pr = codes.map(lambda c: 'PR' in c).to_numpy()
    clean = codes.map(lambda c: c == frozenset({'O'})).to_numpy()
    ok = ~bad & np.isfinite(depth) & np.isfinite(blows) & (depth >= 0) & (depth < NBIN * DZ)
    exact = ok & clean & (pen == 30) & (blows > 0) & (blows < SPT_CAP)
    refusal = ok & (blows >= SPT_CAP)             # N >= 50 (any penetration) is censored at 50
    use = exact | refusal
    s = index.loc[rows['STID']].to_numpy()[use]
    b = np.floor(depth[use] / DZ).astype(np.int64)
    v = np.where(exact[use], np.log1p(blows[use]), np.log1p(SPT_CAP)).astype(np.float32)
    f = np.where(exact[use], 1, 2).astype(np.int8)
    order = np.lexsort((depth[use], b, s))           # by site, bin, then depth
    key = s[order] * NBIN + b[order]
    _, first = np.unique(key, return_index=True)     # shallowest test in each (site, bin)
    pick = order[first]
    val[s[pick], b[pick]] = v[pick]
    flag[s[pick], b[pick]] = f[pick]
    counts = dict(rows=int(len(rows)), exact=int(exact.sum()), refusal=int(refusal.sum()),
                  push_ignored=int((ok & (blows == 0)).sum()), pr_flagged=int(pr.sum()),
                  other_ignored=int((ok & ~use).sum()), flagged_error=int(bad.sum()))
    return dict(val=val, flag=flag, counts=counts)


def rock_agreement(rock, rock_obs, brdpg):
    """Compare layer-derived depth to rock with the source BRDPG (development cohort only)."""
    both = rock_obs & np.isfinite(brdpg)
    diff = np.abs(rock - brdpg)
    return dict(both=int(both.sum()), within_5cm=int((both & (diff <= 0.05)).sum()),
                layer_rock_only=int((rock_obs & ~np.isfinite(brdpg)).sum()),
                brdpg_only=int((~rock_obs & np.isfinite(brdpg)).sum()),
                median_abs_diff=float(np.median(diff[both])) if both.any() else None)


def observed_fraction(cls):
    return float((cls >= 0).mean())


__all__ = ['verified_paths', 'build_cohorts', 'layer_logs', 'spt_logs', 'rock_agreement', 'CENTRES']
