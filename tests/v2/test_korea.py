"""Cohort rules and log binning on a tiny synthetic copy of the KoreaGeoTechDB layout."""
import numpy as np
import pandas as pd

from sdjepa2 import korea as KR
from sdjepa2.common import NBIN, SPT_CAP

X0, Y0 = 200000.0, 550000.0


def _write(tmp, name, rows, cols):
    p = tmp / f'{name}.csv'
    pd.DataFrame(rows, columns=cols).to_csv(p, index=False)
    return p


def _world(tmp):
    sites = []

    def site(stid, pj, dx, stre, layers=True, spt=False, dy=0.0):
        sites.append(dict(STID=stid, PJID=pj, LONK=X0 + dx, LATK=Y0 + dy, STRE=stre,
                          LREC=0 if layers else -999, SREC=0 if spt else -999, VREC=-999,
                          BBOT=20, BRDPG=12, YEAR=2015))
    site('D1', 'PA', 0, 'O', spt=True)
    site('D2', 'PA', 30, 'C')
    site('D3', 'PA', 60, 'O')
    site('D4', 'PA', 90, 'W')                       # wrong coordinates: never used
    site('DX', 'PA', 120, 'O', layers=False)         # no layers
    site('DC1', 'PA', 500, 'O')                      # exactly coincident pair: both removed
    site('DC2', 'PA', 500, 'O')
    for i, code in enumerate(['G', 'G', 'G', 'E;G']):
        site(f'T{i}', 'PB', 10000 + 40 * i, code)
    site('T9', 'PB', 10200, 'W;G')                   # W excluded from the test pool
    site('C1', 'PC', 20000, 'G')                     # project with two sites: too small
    site('C2', 'PC', 20040, 'G')
    site('U1', 'PD', 2, 'G')                         # within 5 m of D1: possible re-registration
    site('U2', 'PD', 3000, 'G')
    site('U3', 'PD', 3040, 'G')
    site('M1', 'PE', 40000, 'O')                     # mixed project: its G sites are not test sites
    site('M2', 'PE', 40040, 'G')
    site('M3', 'PE', 40080, 'G')
    site('M4', 'PE', 40120, 'G')
    cols = list(sites[0])
    layer_rows = []
    for s in sites:
        if s['LREC'] == 0:
            layer_rows += [(s['STID'], 0, 1, 'F'), (s['STID'], 1, 6.3, 'AS'), (s['STID'], 6.3, 12, 'WR'),
                           (s['STID'], 12, 20, 'SR')]
    spt_rows = [('D1', 1.5, 10, 30, 'O'), ('D1', 1.7, 12, 30, 'O'), ('D1', 3.0, 50, 10, 'PR'),
                ('D1', 4.5, 0, 30, 'O'), ('D1', 6.0, 20, 30, 'M'), ('D1', 7.5, 25, 25, 'O')]
    paths = dict(site=_write(tmp, 'site', [list(s.values()) for s in sites], cols),
                 project=_write(tmp, 'project', [[p] for p in ['PA', 'PB', 'PC', 'PD', 'PE']], ['PJID']),
                 layer=_write(tmp, 'layer', layer_rows, ['STID', 'LTOP', 'LBOT', 'LTYP']),
                 spt=_write(tmp, 'spt', spt_rows, ['STID', 'DEPTH', 'N', 'PEN', 'SRE']),
                 vs=_write(tmp, 'vs', [], ['STID']))
    return paths


def test_cohorts(tmp_path):
    paths = _world(tmp_path)
    dev, test, rep = KR.build_cohorts(paths, {'source_crs': 'EPSG:5186'})
    assert sorted(dev.site_id) == ['D1', 'D2', 'D3', 'M1']
    assert sorted(test.site_id) == ['T0', 'T1', 'T2', 'T3']
    assert rep['test_removed_within_5m_of_dev'] == 1 and rep['coincident_removed'] == 2
    assert set(test.columns) == {'site_id', 'project_id', 'x', 'y', 'year', 'stre', 'dist_dev'}
    assert np.allclose(np.diff(np.sort(dev.x[dev.project_id == 'PA'])), 30, atol=0.5)


def test_layer_and_spt_logs(tmp_path):
    paths = _world(tmp_path)
    logs = KR.layer_logs(paths, np.array(['D1', 'D2']))
    c = logs['cls'][0]
    assert (c[:2] == 0).all() and (c[2:13] == 1).all() and (c[13:24] == 4).all() and (c[24:40] == 5).all()
    assert (c[40:] == -1).all() and logs['term'][0] == 20 and logs['rock'][0] == 12 and logs['rock_obs'][0]
    spt = KR.spt_logs(paths, np.array(['D1', 'D2']))
    v, f = spt['val'][0], spt['flag'][0]
    assert f[3] == 1 and np.isclose(v[3], np.log1p(10))
    assert f[6] == 2 and np.isclose(v[6], np.log1p(SPT_CAP))
    assert f.sum() == 3 and (spt['flag'][1] == 0).all() and len(f) == NBIN
