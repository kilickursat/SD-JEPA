"""Project-disjoint virtual gaps. Runs only inside the private Modal volume."""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .data import TARGETS, checksum, save_json
from .geo import xy, blocks
from .cv_base import episodes


def sha(p):
    return checksum(p, 'sha256')


def checked(p, digest):
    if sha(p) != digest:
        raise ValueError(f'Changed input {p.name}')


def read_inputs(base, c):
    src = base/'runs'/c['parent']
    checked(src/'artifacts.json', c['parent_manifest'])
    inv = json.loads((src/'artifacts.json').read_text())
    for filename in ('partition.csv', 'partition.json', 'lines.csv.gz', 'frozen.json', 'config.json'):
        checked(src/filename, inv[filename])
    prev = json.loads((src/'frozen.json').read_text())['partition']
    table = base/'runs'/c['pilot']/'prepared/sites.csv'
    checked(table, prev['cohort_sha256'])
    ids = {'site_id':str, 'project_id':str}
    ledger = pd.read_csv(src/'partition.csv', dtype=ids)
    rows = ledger.fold.to_numpy() >= 0
    assert rows.sum() == prev['development_sites']
    # Skip excluded rows at the CSV parser. Do not load reserve observations.
    d = pd.read_csv(table, dtype=ids, skiprows=(np.flatnonzero(~rows)+1).tolist())
    assert d.site_id.equals(ledger.site_id[rows].reset_index(drop=True))
    assert d.project_id.equals(ledger.project_id[rows].reset_index(drop=True))
    lines = pd.read_csv(src/'lines.csv.gz', dtype={'site_id':str, 'project':str})
    assert lines.site_id.is_unique and d.site_id.is_unique
    return d, lines, prev


def flank_indices(s, center, length, c, transverse=None):
    delta = s-center
    edge = length/2+c['buffer_m']
    ok = np.abs(delta) <= edge+c['flank_m']
    if transverse is not None:
        ok &= np.abs(transverse) <= c['half_width_m']
    ids = []
    for sign in (-1, 1):
        f = np.flatnonzero(ok & (sign*delta > edge))
        ids.append(f[np.argsort(abs(delta[f]), kind='stable')[:c['k']//2]])
    return ids


def choose_windows(d, lines, c, assign_roles=True):
    # Only positions, identifiers and prior development membership may enter.
    rng = np.random.default_rng(c['split_seed'])
    z = lines.merge(d[['site_id','project_id','x','y']].reset_index(), on='site_id', validate='1:1')
    assert (z.project_id == z.project).all()
    groups = list(z.groupby('project', sort=True))
    centers, chosen = [], []
    for key in rng.permutation(len(groups)):
        project, part = groups[key]
        part = part.sort_values('s_m', kind='stable')
        s, t, idx = part.s_m.to_numpy(), part.offset_m.to_numpy(), part['index'].to_numpy()
        if len(s)<2 or np.ptp(s)<1.e-6:
            continue
        # Recover the unit axis from signed along- and cross-axis differences.
        h, v = s[-1]-s[0], t[-1]-t[0]
        displacement = xy(part)[-1]-xy(part)[0]
        axis = np.array([[h,v],[-v,h]]) @ displacement / (h*h+v*v)
        normal = np.array([-axis[1],axis[0]])
        projections = xy(part)-t[:,None]*normal
        assert np.allclose(projections-projections[0],(s-s[0])[:,None]*axis,atol=1e-4,rtol=0)
        assert abs(np.linalg.norm(axis)-1)<1.e-5
        g = int(rng.integers(len(c['gaps_m'])))
        length = c['gaps_m'][g]
        best = -1
        for j in rng.permutation(len(s)):
            sides = flank_indices(s, s[j], length, c)
            n = sum(bool(len(side)) for side in sides)
            if n > best:
                best, focus, flanks = n, j, sides
            if n == 2:
                break
        point = projections[focus]
        if centers and np.linalg.norm(np.array(centers)-point,axis=1).min() < c['center_spacing_m']:
            continue
        centers.append(point)
        delta = s-s[focus]
        queries = idx[abs(delta)<=length/2]
        support = idx[np.concatenate(flanks)]
        chosen.append(dict(project=project, g=g, center=point, queries=queries, support=support,
                           s=dict(zip(idx,delta)), offset=dict(zip(idx,t)), geometric_sides=best,
                           buffer=idx[(abs(delta)>length/2)&(abs(delta)<=length/2+c['buffer_m'])]))
    if not assign_roles:
        return chosen
    for g in range(len(c['gaps_m'])):
        orders = rng.permutation([i for i,m in enumerate(chosen) if m['g']==g])
        cut = int(round(len(orders)*c['validation_fraction']))
        assert 0 < cut < len(orders)
        for j,k in enumerate(orders):
            chosen[k]['role'] = 1 if j<cut else 2
    return chosen


def training_contexts(d, tr, ix, c, geometry_only=False):
    for _,part in d[tr].groupby('project_id',sort=True):
        if len(part)<2:
            continue
        points = xy(part)
        ids = part.index.to_numpy()
        centered = points-points.mean(0)
        axis = np.linalg.svd(centered, full_matrices=False)[2][0]
        s = centered @ axis
        off = centered @ np.array([-axis[1],axis[0]])
        queries = range(len(part)) if geometry_only else np.flatnonzero(part.BRDPG.notna().to_numpy())
        for j in queries:
            for g,length in enumerate(c['gaps_m']):
                ctx = np.concatenate(flank_indices(s, s[j], length, c, off-off[j]))
                if not len(ctx) or (not geometry_only and not np.isfinite(part.BRDPG.to_numpy()[ctx]).any()):
                    continue
                ctx = ctx[np.argsort(np.linalg.norm(points[ctx]-points[j],axis=1),kind='stable')]
                ix[ids[j],g,:len(ctx)] = ids[ctx]


def query_metadata(m, i, pos, values, c):
    j = m['support']
    j = j[np.argsort(np.linalg.norm(pos[j]-pos[i], axis=1),kind='stable')]
    valid = j[np.isfinite(values[j,0])]
    s = m['s']
    left = [r for r in valid if s[r]<0]
    right = [r for r in valid if s[r]>0]
    both = bool(left and right)
    along = euclid = near = near_axis = np.nan
    if both:
        lo, hi = max(left,key=s.get), min(right,key=s.get)
        along = s[hi]-s[lo]
        euclid = np.linalg.norm(pos[hi]-pos[lo])
    if len(valid):
        near = np.linalg.norm(pos[valid[0]]-pos[i])
        near_axis = min(abs(s[a]-s[i]) for a in valid)
    n_sides = int(bool(left))+int(bool(right))
    return j, dict(i=i,g=m['g'],role=m['role'],project=m['project'],
                   gap_m=c['gaps_m'][m['g']],chainage_relative_m=s[i],offset_m=m['offset'][i],
                   cluster=blocks(m['center'][None,:],c['bootstrap_block_m'])[0],
                   geom_sides=m['geometric_sides'],sides=n_sides,observed=bool(np.isfinite(values[i,0])),
                   support_n=len(j),bedrock_n=len(valid),nearest_m=near,nearest_along_m=near_axis,
                   along_span_m=along,euclidean_span_m=euclid)


def validate_windows(windows, tr, pos, c):
    centers = np.stack([m['center'] for m in windows])
    assert cKDTree(centers).query(centers, k=2)[0][:,1].min() >= c['center_spacing_m']
    assert cKDTree(centers).query(pos[tr])[0].min() >= c['train_exclusion_m']
    used = set()
    for m in windows:
        half = c['gaps_m'][m['g']]/2
        edge = half+c['buffer_m']
        for name in ('queries','buffer','support'):
            idx = m[name]
            assert not used.intersection(idx) and not tr[idx].any()
            used.update(idx)
            s = np.array([abs(m['s'][j]) for j in idx])
            if name=='queries':
                assert len(idx) and (s<=half).all()
            if name=='support':
                assert ((s>edge)&(s<=edge+c['flank_m'])).all()
            if name=='buffer':
                assert ((s>half)&(s<=edge)).all()
            assert (np.linalg.norm(pos[idx]-m['center'],axis=1)<c['center_spacing_m']/2).all()


def prepare(root, base, c):
    d,lines,prev = read_inputs(base,c)
    pos = xy(d)
    windows = choose_windows(d[['site_id','project_id','x','y']],lines,c)
    tree = cKDTree(np.stack([m['center'] for m in windows]))
    tr = (~d.project_id.isin(lines.project).to_numpy()) & (tree.query(pos)[0]>=c['train_exclusion_m'])
    validate_windows(windows,tr,pos,c)
    val = d[TARGETS].to_numpy(dtype=np.float32)
    mu = np.nanmean(val[tr],0)
    sd = np.nanstd(val[tr],0)
    assert np.isfinite(mu).all() and (sd>0).all()
    ix = np.full((len(d),len(c['gaps_m']),c['k']),-1,np.int32)
    roles = np.where(tr,0,3)
    training_contexts(d,tr,ix,c)
    meta, masks = [], []
    for m in windows:
        for kind in ['support','buffer','queries']:
            for r in m[kind]:
                masks.append(dict(i=r,project=m['project'],kind=kind,g=m['g'],role=m['role'],
                                  s=m['s'][r], offset=m['offset'][r],cx=m['center'][0],cy=m['center'][1]))
        for i in m['queries']:
            j, row = query_metadata(m,i,pos,val,c)
            row['paired'] = row['observed'] and row['bedrock_n']>0
            meta.append(row)
            if row['paired']:
                roles[i] = m['role']
                ix[i,m['g'],:len(j)] = j
    masks = pd.DataFrame(masks)
    meta = pd.DataFrame(meta).sort_values(['i','g'])
    assert not masks.i.duplicated().any()
    assert not set(d.project_id[tr]) & set(masks.project)
    a = dict(ix=ix,split=roles,pos=pos,mu=mu,sd=sd)
    for role in range(3):
        i,g=episodes(a,c,role)
        ctx=ix[i,g]
        assert (roles[ctx[ctx>=0]]==(0 if role==0 else 3)).all()
        assert (np.isfinite(val[ctx,0]) & (ctx>=0)).any(1).all()
        if role>0:
            info=meta[(meta.role==role)&meta.paired]
            assert np.array_equal(i,info.i) and np.array_equal(g,info.g)
            assert set(ctx[ctx>=0]).issubset(masks[(masks.role==role)&(masks.kind=='support')].i)
    np.savez(root/'truth.npz',i=i,g=g,bedrock=val[i,0])
    keep = tr | (roles==1)
    keep[masks.loc[masks.kind=='support','i'].to_numpy()] = True
    val[~keep]=np.nan
    assert np.isnan(val[roles==2]).all()
    np.savez(root/'episodes.npz',**a,values=val)
    d[['site_id','project_id']].assign(split=roles).to_csv(root/'sites.csv',index=False)
    masks.to_csv(root/'masks.csv',index=False)
    meta.to_csv(root/'queries.csv',index=False)
    coverage = meta.groupby(['role','gap_m','sides']).agg(projects=('project','nunique'),
                  sites=('i','size'),observed=('observed','sum'),paired=('paired','sum')).reset_index()
    coverage.to_csv(root/'coverage.csv',index=False)
    counts = dict(line_projects=int(lines.project.nunique()),training_sites=int(tr.sum()),
                  training_projects=int(d.project_id[tr].nunique()),windows=len(windows),
                  paired_episodes=[len(episodes(a,c,r)[0]) for r in range(3)],
                  validation_windows=sum(m['role']==1 for m in windows),
                  test_windows=sum(m['role']==2 for m in windows),buffer_holes=int((masks.kind=='buffer').sum()),
                  fixed_support_holes=int((masks.kind=='support').sum()),coverage=coverage.to_dict('records'))
    return dict(counts=counts, input=prev, fold=0, sha256=sha(root/'episodes.npz'),sites_sha256=sha(root/'sites.csv'))
