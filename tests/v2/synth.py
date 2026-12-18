"""Small synthetic layered world for tests (no real data)."""
import numpy as np

from sdjepa2.common import CENTRES, NBIN, SPT_CAP, save_npz
from sdjepa2.episodes import select_queries


def _holes(n_proj, per, seed, prefix, x0=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_proj):
        cx, cy = x0 + rng.uniform(0, 6000), rng.uniform(0, 6000)
        ang = rng.uniform(0, np.pi)
        for i in range(per):
            s = i * rng.uniform(20, 60)
            rows.append((f'{prefix}P{p:03d}', cx + s * np.cos(ang) + rng.normal(0, 3),
                         cy + s * np.sin(ang) + rng.normal(0, 3)))
    return rows, rng


def logs_at(xy, rng, soil_class):
    n = len(xy)
    cls = np.full((n, NBIN), -1, np.int8)
    spt_val = np.full((n, NBIN), np.nan, np.float32)
    spt_flag = np.zeros((n, NBIN), np.int8)
    term = rng.uniform(8, 45, n).astype(np.float32)
    z_soil = 3 + 4 * np.sin(xy[:, 0] / 1500) + 2 * np.cos(xy[:, 1] / 1100) + 3
    z_rock = z_soil + 3 + 2 * np.sin(xy[:, 1] / 900) + 2
    for i in range(n):
        c = np.where(CENTRES < 1.0, 0, np.where(CENTRES < z_soil[i], soil_class[i],
                                                 np.where(CENTRES < z_rock[i], 4, 5)))
        obs = CENTRES < term[i]
        cls[i, obs] = c[obs]
        for b in range(2, NBIN, 3):
            if obs[b]:
                n_blows = 4 + 2.5 * CENTRES[b]
                if n_blows >= SPT_CAP:
                    spt_val[i, b], spt_flag[i, b] = np.log1p(SPT_CAP), 2
                else:
                    spt_val[i, b], spt_flag[i, b] = np.log1p(round(n_blows)), 1
    rock_obs = z_rock < term
    rock = np.where(rock_obs, z_rock, term).astype(np.float32)
    return dict(cls=cls, term=term, rock=rock, rock_obs=rock_obs, first_top=np.zeros(n, np.float32),
                conflicts=0), dict(val=spt_val, flag=spt_flag, counts={})


def make_world(folder, n_dev=60, per=8, n_test=8, seed=0):
    """Writes folder/cohort/{dev.npz,test_manifest.npz}; returns test logs (cls/SPT dicts)."""
    rows, rng = _holes(n_dev, per, seed, 'D')
    pid = np.array([r[0] for r in rows])
    xy = np.array([[r[1], r[2]] for r in rows])
    soil = np.where(np.char.endswith(pid, '0') | np.char.endswith(pid, '5'), 3, 1)
    logs, spt = logs_at(xy, rng, soil)
    n = len(pid)
    save_npz(f'{folder}/cohort/dev.npz', site_id=np.array([f'D{i:05d}' for i in range(n)]), project_id=pid,
             xy=xy, year=np.full(n, 2010.0), brdpg=np.where(logs['rock_obs'], logs['rock'], np.nan),
             cls=logs['cls'], term=logs['term'], rock=logs['rock'], rock_obs=logs['rock_obs'],
             first_top=logs['first_top'], spt_val=spt['val'].astype(np.float16), spt_flag=spt['flag'])
    trows, rng2 = _holes(n_test, per, seed + 1, 'T')
    # one isolated test project far from every development hole (no D context within 1 km)
    trows += [('TPISO', 50000.0 + 40 * i, 50000.0) for i in range(4)]
    tpid = np.array([r[0] for r in trows])
    txy = np.array([[r[1], r[2]] for r in trows])
    t_logs, t_spt = logs_at(txy, rng2, np.full(len(tpid), 1))
    q, b, ax, ay = select_queries(txy, tpid, np.ones(len(tpid), bool))
    save_npz(f'{folder}/cohort/test_manifest.npz', site_id=np.array([f'T{i:05d}' for i in range(len(tpid))]),
             project_id=tpid, xy=txy, stre=np.array(['G'] * len(tpid)), dist_dev=np.full(len(tpid), 100.0),
             year=np.full(len(tpid), 2012.0), query=q, bracketed=b, axis_x=ax, axis_y=ay)
    return t_logs, t_spt


def small_cfg(cfg):
    cfg = dict(cfg)
    cfg['baselines'] = dict(cfg['baselines'], anchors=200, eps=[0.0, 0.05], idw_power=[1, 2], idw_m=[4, 16],
                            rock_m=[1, 4], gc_alpha=[0.25, 0.5])
    cfg['train'] = dict(cfg['train'], d=32, heads=2, enc_layers=1, pred_layers=1, rank=2, batch=8, steps=6,
                        epoch_steps=3, warmup=2, eval_batch=64, val_radii=[0, 100], jepa_pre_frac=0.34)
    cfg['lrs'] = [0.001]
    cfg['seeds'] = [0, 1]
    cfg['bootstrap'] = dict(cfg['bootstrap'], reps=50)
    return cfg
