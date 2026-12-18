"""The one-time confirmatory test (protocol sections 2.2, 6 and 7). Requires torch.

Reads the frozen decisions, verifies checkpoint hashes, reads the test-pool layer and SPT logs for
the first time, predicts every method under the frozen settings and scores them.
"""
from pathlib import Path

import numpy as np

from . import korea as KR
from .common import THIN_RADII, load_npz, save_json, save_npz, sha256_file
from .stages import (combined_atlas, conventional, context_np, hole_arrays, load_vgrams, neural_from_npz,
                     score_test)


def run_test(frozen, raw, schema, root, cfg, device, out):
    root = Path(root)
    for path, digest in frozen['checkpoints'].items():
        if sha256_file(path) != digest:
            raise ValueError(f'checkpoint changed after freeze: {path}')
    cohort = root / 'cohort'
    if sha256_file(cohort / 'test_manifest.npz') != frozen['test_manifest_sha256']:
        raise ValueError('test manifest changed after freeze')
    tm_ids = np.load(cohort / 'test_manifest.npz', allow_pickle=False)['site_id']
    paths = KR.verified_paths(raw, schema)
    t_logs = KR.layer_logs(paths, tm_ids)      # first read of test-pool outcomes
    t_spt = KR.spt_logs(paths, tm_ids)
    return evaluate_test(frozen, root, cfg, device, t_logs, t_spt, out)


def evaluate_test(frozen, root, cfg, device, t_logs, t_spt, out):
    from .stages import ensemble_raw
    from .train import Atlas, load_model, predict
    root, out = Path(root), Path(out)
    cohort, prep = root / 'cohort', root / 'prepare'
    base = root / frozen['config'].get('baseline_stage', 'baselines')
    tm_ids = np.load(cohort / 'test_manifest.npz', allow_pickle=False)['site_id']
    atlas, qd = combined_atlas(prep, cohort, t_logs, t_spt)
    aux = hole_arrays(atlas)
    priors = load_npz(prep / 'prior.npz')
    vgrams = load_vgrams(base)
    params = frozen['baseline_params']
    atlas_t = Atlas(atlas, device)
    models = {}
    for v, info in frozen['selection']['neural'].items():
        models[v] = [load_model(str(Path(run) / 'best.pt'), device)[0] for run in info['runs']]
    preds_by_r, seeds_by_r = {}, {}
    for r in THIN_RADII:
        c = context_np(atlas, aux, qd, r)
        preds, meta = conventional(c, priors, params, vgrams)
        seeds = {}
        for v, ms in models.items():
            raw_preds = [predict(m, atlas_t, qd['q'], qd['cand_idx'], qd['cand_dist'], r) for m in ms]
            seeds[v] = [neural_from_npz(p) for p in raw_preds]
            preds[v] = ensemble_raw(raw_preds)
        preds_by_r[r], seeds_by_r[r] = (preds, meta), seeds
    results, perq = score_test(atlas, qd, preds_by_r, seeds_by_r, frozen, cfg)
    t_report = dict(test_sites=int(len(tm_ids)), test_queries=int(len(qd['q'])),
                    bracketed=int(qd['bracketed'].sum()), layer_conflict_bins=t_logs['conflicts'],
                    rock_found_fraction=float(t_logs['rock_obs'].mean()), spt=t_spt['counts'])
    results['test_pool'] = t_report
    save_npz(out / 'per_query_brier.npz', **perq,
             project=qd['project'], bracketed=qd['bracketed'], dist_dev=qd['dist_dev'])
    save_json(out / 'results.json', results)
    conf = results['confirmatory']
    return dict(H1={k: conf['H1'][k] for k in ('skill', 'lo', 'hi', 'supported', 'mean_a', 'mean_b', 'projects')},
                H2={k: conf['H2'][k] for k in ('skill', 'lo', 'hi', 'supported', 'mean_a', 'mean_b', 'projects')},
                comparator=results['comparator'], test_pool=t_report)
