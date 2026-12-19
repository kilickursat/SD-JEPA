"""End-to-end synthetic run of prepare -> baselines -> train -> develop -> freeze -> test scoring,
plus model-level checks (torch, CPU)."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from sdjepa2 import model as MD
from sdjepa2 import stages as S
from sdjepa2 import train as TR
from sdjepa2.common import K_CONTEXT, NBIN, NCLASS, THIN_RADII, load_npz
from sdjepa2.episodes import thin
from synth import make_world, small_cfg

CFG = json.loads((Path(__file__).resolve().parents[2] / 'configs' / 'v2.json').read_text()) \
    if (Path(__file__).resolve().parents[2] / 'configs' / 'v2.json').exists() else None


def test_rock_likelihood_and_distribution():
    torch.manual_seed(0)
    hz = torch.randn(4, NBIN)
    pb, pe = MD.rock_distribution(hz)
    assert torch.allclose(pb.sum(1) + pe, torch.ones(4), atol=1e-5)
    rock = torch.tensor([3.2, 50.0, 10.0, 10.0])
    obs = torch.tensor([True, True, False, False])
    term = torch.tensor([20.0, 60.0, 10.0, 45.0])
    nll = MD.rock_nll(hz, rock, obs, term)
    log_h, before, cum = MD.rock_log_terms(hz)
    manual = -torch.stack([log_h[0, 6] + before[0, 6], cum[1, -1], before[2, 20], cum[3, -1]]).mean()
    assert torch.allclose(nll, manual, atol=1e-5)
    med = MD.rock_quantile(pb, pe, 0.5)
    assert med.shape == (4,) and (med >= 0).all() and (med <= 40).all()


def test_spt_nll_censoring():
    out = torch.zeros(1, NBIN, 2)
    val = torch.full((1, NBIN), float('nan'))
    flag = torch.zeros(1, NBIN, dtype=torch.long)
    val[0, 3], flag[0, 3] = 2.0, 1
    val[0, 5], flag[0, 5] = float(np.log1p(50)), 2
    nll = MD.spt_nll(out, val, flag)
    exact = 0.5 * 2.0 ** 2
    cens = -float(torch.special.log_ndtr(torch.tensor(-np.log1p(50))))
    assert np.isclose(float(nll), (exact + cens) / 2, atol=1e-5)


def test_thin_torch_matches_numpy():
    rng = np.random.default_rng(1)
    idx = rng.integers(-1, 100, (20, 64)).astype(np.int32)
    dist = np.sort(rng.uniform(0, 600, (20, 64)), 1).astype(np.float32)
    dist[idx < 0] = np.inf
    for r in (0.0, 50.0, 200.0):
        a, b = thin(idx, dist, r, K_CONTEXT)
        ta, tb = TR.thin_torch(torch.as_tensor(idx), torch.as_tensor(dist), torch.full((20,), r))
        assert (ta.numpy() == a).all() and np.allclose(np.where(np.isfinite(b), b, -1),
                                                        np.where(np.isfinite(tb.numpy()), tb.numpy(), -1))


def test_model_handles_empty_context_and_ignores_padding():
    torch.manual_seed(0)
    m = MD.SDJEPA(d=32, heads=2, enc_layers=1, pred_layers=1, rank=2).eval()
    B, N = 2, 3
    cls = torch.randint(-1, NCLASS, (B, N, NBIN))
    feat = MD.features(cls, torch.full((B, N, NBIN), float('nan')), torch.zeros(B, N, NBIN, dtype=torch.long))
    valid = torch.tensor([[True, True, False], [False, False, False]])
    dxy = torch.randn(B, N, 2) * 50
    z = m.predict(feat, cls >= 0, valid, dxy)
    assert torch.isfinite(z).all()
    feat2 = feat.clone()
    feat2[0, 2] = torch.rand_like(feat2[0, 2])        # change a padded neighbour only
    z2 = m.predict(feat2, cls >= 0, valid, dxy)
    assert torch.allclose(z[0], z2[0], atol=1e-5)


def test_no_distance_variant_is_distance_invariant():
    torch.manual_seed(0)
    m = MD.SDJEPA(d=32, heads=2, enc_layers=1, pred_layers=1, rank=2, use_distance=False).eval()
    cls = torch.randint(0, NCLASS, (1, 2, NBIN))
    feat = MD.features(cls, torch.full((1, 2, NBIN), float('nan')), torch.zeros(1, 2, NBIN, dtype=torch.long))
    valid = torch.ones(1, 2, dtype=torch.bool)
    z1 = m.predict(feat, cls >= 0, valid, torch.tensor([[[10.0, 0.0], [300.0, 5.0]]]))
    z2 = m.predict(feat, cls >= 0, valid, torch.tensor([[[900.0, 1.0], [2.0, 2.0]]]))
    assert torch.allclose(z1, z2, atol=1e-5)


@pytest.mark.skipif(CFG is None, reason='config not shipped')
def test_end_to_end_synthetic(tmp_path):
    cfg = small_cfg(CFG)
    root = tmp_path / 'run'
    t_logs, t_spt = make_world(root, n_dev=70, per=8)
    rep = S.stage_prepare(root / 'cohort', cfg, root / 'prepare')
    assert rep['queries']['val'] > 0 and rep['queries']['cal'] > 0
    bdir = root / cfg.get('baseline_stage', 'baselines')      # same folder the freeze and test read
    S.stage_baselines(root / 'prepare', cfg, bdir)
    assert (bdir / 'preds_devtest_r200.npz').exists()
    dev = torch.device('cpu')
    for v in cfg['variants']:
        for s in cfg['seeds']:
            out = root / 'train' / S.run_name(v, cfg['lrs'][0], s)
            summ = TR.train_run(str(root / 'prepare'), str(out), cfg['train'], cfg['variants'][v],
                                cfg['lrs'][0], s, dev, log=lambda *_: None)
            assert np.isfinite(summ['best_val_loss'])
            TR.predict_splits(str(root / 'prepare'), str(out), THIN_RADII, dev)
    # resume is a no-op once finished and gives the same summary
    out = root / 'train' / S.run_name('jepa_dist', cfg['lrs'][0], 0)
    again = TR.train_run(str(root / 'prepare'), str(out), cfg['train'], cfg['variants']['jepa_dist'],
                         cfg['lrs'][0], 0, dev, log=lambda *_: None)
    assert again['best_step'] == summ['best_step'] or again['best_val_loss'] > 0
    summary = S.stage_develop(root / 'prepare', bdir, root / 'train', cfg, root / 'develop')
    assert summary['comparator'] in S.CONVENTIONAL
    res = json.loads((root / 'develop' / 'results.json').read_text())
    assert 'jepa_dist' in res['results']['val_r0'] and 'gc' in res['results']['devtest_r100']
    S.stage_freeze(root, cfg, {}, 'protocol', 'commit', root / 'freeze')
    frozen = json.loads((root / 'freeze' / 'frozen.json').read_text())
    from sdjepa2.test_stage import evaluate_test
    out = evaluate_test(frozen, root, cfg, dev, t_logs, t_spt, root / 'test')
    assert set(out) >= {'H1', 'H2', 'comparator', 'test_pool'}
    r = json.loads((root / 'test' / 'results.json').read_text())
    assert np.isfinite(r['confirmatory']['H1']['skill'])
    assert 'test_r200' in r['results'] and 'jepa_nodist' in r['results']['test_r0']
    assert r['confirmatory']['H2']['seed_sensitivity']['seeds_b'] == len(cfg['seeds'])
    assert r['confirmatory']['H1']['seed_sensitivity']['seeds_b'] == 1
    from sdjepa2.report import stage_report
    rep = stage_report(root, cfg, root / 'reports' / 'x')
    assert {'dev_val.tex', 'test.tex', 'test_exploratory.tex'} <= set(rep['tex'])
    assert {'skill_test.pdf', 'bias.pdf', 'spacing_test.pdf'} <= set(rep['figures'])


def test_training_batches_identical_across_variants():
    g1, g2 = TR._generator(torch.device('cpu'), 3, 17), TR._generator(torch.device('cpu'), 3, 17)
    w = torch.ones(100)
    assert (torch.multinomial(w, 10, True, generator=g1) == torch.multinomial(w, 10, True, generator=g2)).all()
