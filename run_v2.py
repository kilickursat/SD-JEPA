#!/usr/bin/env python
"""Controller for the SD-JEPA v2 pipeline on Modal (sends source and config only).

    python run_v2.py preflight
    python run_v2.py cohort | prepare | baselines | develop | freeze | test | report
    python run_v2.py smoke_gpu
    python run_v2.py train --variants jepa_dist,sup_dist --lrs 0.0003,0.001 --seeds 0

Before every call: profile/workspace identity, clean pushed git tree, and the budget guard
(docs/BUDGET.md): reported spend of apps named sdjepa-v2 since the cap was approved, plus the
worst case of calls not yet visible in billing, plus the worst case of this call (timeout x rate),
must stay below the warning level (USD 8) unless --over-warn-approved, and never above USD 10.
Every call is appended to docs/v2/ledger.jsonl.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / 'docs/v2/ledger.jsonl'
CONFIG = ROOT / 'configs/v2.json'
PROFILE, WORKSPACE, ENVIRONMENT = 'qwen35-9b', 'qwen35-9b', 'main'
APP_PREFIX = 'sdjepa-v2'
CAP_START = '2026-12-18'
RATES = dict(cpu=0.0473, mem_gib=0.008, L4=0.74)
UPSTREAM = {'prepare': ['cohort'], 'baselines': ['prepare'], 'develop': ['prepare', 'baselines'],
            'freeze': ['cohort', 'prepare', 'baselines', 'develop'], 'test': ['freeze'],
            'report': ['develop'], 'train': ['prepare']}
OPTIONAL_UPSTREAM = {'report': ['test']}

os.environ.setdefault('MODAL_SERVER_URL', 'https://api.modal.com')
if Path('/root/.ccr/ca-bundle.crt').exists():
    os.environ.setdefault('MODAL_EXTRA_CA_CERT_FILE', '/root/.ccr/ca-bundle.crt')


def sh(*cmd):
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def identity():
    prof = sh('modal', 'profile', 'current')
    if prof != PROFILE:
        raise SystemExit(f'active Modal profile is {prof!r}, expected {PROFILE!r}; not switching silently')
    if os.environ.get('MODAL_ENVIRONMENT', ENVIRONMENT) != ENVIRONMENT:
        raise SystemExit('MODAL_ENVIRONMENT differs from main')
    return dict(profile=prof, workspace=WORKSPACE, environment=ENVIRONMENT)


def git_state():
    dirty = [l for l in sh('git', 'status', '--porcelain').splitlines()
             if l.split(None, 1)[1] not in ('docs/v2/ledger.jsonl', 'docs/BUDGET.md')]
    if dirty:
        raise SystemExit('git tree not clean: commit first')
    commit = sh('git', 'rev-parse', 'HEAD')
    branch = sh('git', 'rev-parse', '--abbrev-ref', 'HEAD')
    remote = sh('git', 'ls-remote', 'origin', branch).split()
    if not remote or remote[0] != commit:
        raise SystemExit('HEAD is not pushed to origin: push first')
    return commit


def worst_case(res, n=1):
    gpu = RATES.get(res['gpu'], 0.0) if res['gpu'] else 0.0
    hourly = res['cpu'] * RATES['cpu'] + res['memory'] / 1024 * RATES['mem_gib'] + gpu
    return round(n * hourly * res['timeout'] / 3600, 4)


def ledger():
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]


def append(entry):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open('a') as f:
        f.write(json.dumps(entry, sort_keys=True) + '\n')


def reported_spend():
    out = sh('modal', 'billing', 'report', '--start', CAP_START, '-r', 'h', '--json')
    rows = json.loads(out) if out else []
    mine = [r for r in rows if r['description'].startswith(APP_PREFIX)]
    last = max((r['interval_start'] for r in rows), default=None)
    return round(sum(float(r['cost']) for r in mine), 4), last


def _hourly(e):
    """Hourly cost of all containers of a ledger call (worst case = hourly x timeout)."""
    import v2_modal as V
    timeout = V.RESOURCES[e['stage']]['timeout']
    return e.get('hourly_usd') or e.get('worst_case_usd', 0.0) * 3600 / timeout


def budget(cfg, this_call):
    """Reported spend + an upper bound of unreported spend + worst case of this call.

    Unreported spend: for every call overlapping the period after the last reported full hour,
    its container-hours in that period (finished calls) or its full worst case (calls still
    running or without an end record), at the controller's rates, plus 10%."""
    spent, last = reported_spend()
    cutoff = datetime.fromisoformat(CAP_START).replace(tzinfo=timezone.utc)
    if last:
        cutoff = max(cutoff, datetime.fromisoformat(last).replace(tzinfo=timezone.utc) + timedelta(hours=1))
    entries = ledger()
    ends = {}
    for e in entries:
        if e.get('event') in ('done', 'error'):
            ends.setdefault((e['stage'], e['utc_start']), e['utc_end'])
    pending = 0.0
    for e in entries:
        if e.get('event') != 'start':
            continue
        start = datetime.fromisoformat(e['utc_start'])
        end = ends.get((e['stage'], e['utc_start']))
        if end is None:
            pending += e.get('worst_case_usd', 0.0)
            continue
        end = datetime.fromisoformat(end)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        overlap = (end - max(start, cutoff)).total_seconds()
        if overlap > 0:
            pending += 1.1 * _hourly(e) * overlap / 3600
    total = spent + pending + this_call
    return dict(reported_usd=spent, reported_through=last, unreported_bound_usd=round(pending, 4),
                this_call_worst_usd=this_call, projected_worst_usd=round(total, 4))


def folder(cfg, stage):
    return cfg.get('baseline_stage', 'baselines') if stage == 'baselines' else stage


def upstream_digests(run_id, stage, cfg):
    """Latest sealed digest of each upstream stage, keyed by its Volume folder name."""
    digests = {}
    for up in UPSTREAM.get(stage, []):
        found = [e for e in ledger() if e.get('run_id') == run_id and e.get('stage') == up and e.get('digest')
                 and e.get('folder', up) == folder(cfg, up)]
        if not found:
            raise SystemExit(f'no sealed {up} stage for {run_id} in the ledger')
        digests[folder(cfg, up)] = found[-1]['digest']
    for up in OPTIONAL_UPSTREAM.get(stage, []):
        found = [e for e in ledger() if e.get('run_id') == run_id and e.get('stage') == up and e.get('digest')]
        if found:
            digests[up] = found[-1]['digest']
    return digests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage')
    ap.add_argument('--variants', default='')
    ap.add_argument('--lrs', default='')
    ap.add_argument('--seeds', default='')
    ap.add_argument('--restart-reason', default=None)
    ap.add_argument('--over-warn-approved', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--path', default='')
    ap.add_argument('--jobs', default='', help='variant:lr:seed,...')
    a = ap.parse_args()
    cfg = json.loads(CONFIG.read_text())
    run_id = cfg['run_id']
    ident = identity()
    commit = git_state()
    import v2_modal as V
    res = V.RESOURCES[a.stage]
    jobs = [None]
    if a.stage == 'train':
        if a.jobs:
            jobs = [(v, float(lr), int(s)) for v, lr, s in (j.split(':') for j in a.jobs.split(','))]
        else:
            jobs = [(v, float(lr), int(s)) for v in a.variants.split(',') for lr in a.lrs.split(',')
                    for s in a.seeds.split(',')]
    wc = worst_case(res, len(jobs))
    b = budget(cfg, wc)
    print(json.dumps(dict(stage=a.stage, run_id=run_id, commit=commit, jobs=len(jobs), **b), indent=2))
    if b['projected_worst_usd'] > cfg['budget_usd']:
        raise SystemExit('refused: projected worst case exceeds the USD 10 cap')
    if b['projected_worst_usd'] > cfg['budget_warn_usd'] and not a.over_warn_approved:
        raise SystemExit('stopped: projected worst case exceeds USD 8; ask the author first')
    if a.dry_run:
        return
    up = upstream_digests(run_id, a.stage, cfg)
    entry = dict(stage=a.stage, folder=folder(cfg, a.stage), run_id=run_id, commit=commit, utc_start=now(),
                 worst_case_usd=wc, hourly_usd=round(wc * 3600 / res['timeout'], 5),
                 budget=b, identity=ident, upstream=up, jobs=[list(j) for j in jobs if j])
    append(dict(entry, event='start'))
    import modal
    fn = getattr(V, a.stage)
    result = None
    try:
        with modal.enable_output(), V.app.run(environment_name=ENVIRONMENT, detach=True):
            if a.stage == 'preflight':
                result = fn.remote(commit)
            elif a.stage == 'cohort':
                result = fn.remote(run_id, commit)
            elif a.stage == 'smoke_gpu':
                result = fn.remote(commit, cfg)
            elif a.stage == 'train':
                calls = [fn.spawn(run_id, commit, cfg, up, v, lr, s) for v, lr, s in jobs]
                result = [c.get() for c in calls]
            elif a.stage == 'inspect':
                result = fn.remote(run_id, a.path)
            elif a.stage == 'test':
                result = fn.remote(run_id, commit, cfg, up, a.restart_reason)
            elif a.stage == 'paper':
                import base64
                src = ROOT / 'paper/v2'
                files = {str(f.relative_to(src)): base64.b64encode(f.read_bytes()).decode()
                         for f in sorted(src.rglob('*')) if f.is_file() and f.suffix in ('.tex', '.pdf', '.bib')
                         and f.name != 'main.pdf'}
                result = fn.remote(files)
            else:
                result = fn.remote(run_id, commit, cfg, up)
    except Exception as exc:
        append(dict(entry, event='error', utc_end=now(), error=repr(exc)[:2000]))
        raise
    if result is None:
        append(dict(entry, event='error', utc_end=now(), error='no result returned (connection lost)'))
        raise SystemExit('no result returned; see the Modal dashboard and the ledger')
    done = dict(entry, event='done', utc_end=now())
    if a.stage == 'inspect':
        out = ROOT / 'docs/v2/inspect' / a.path.replace('/', '__')
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        result = dict(saved=str(out.relative_to(ROOT)))
    if a.stage == 'report':
        import base64
        payload = result.pop('payload')
        dest = ROOT / 'paper/v2'
        (dest / 'figures').mkdir(parents=True, exist_ok=True)
        (dest / 'RESULTS.md').write_text(payload['markdown'] + '\n')
        for k, v in payload['tex'].items():
            (dest / k).write_text(v + '\n')
        for k, v in payload['figures'].items():
            (dest / 'figures' / k).write_bytes(base64.b64decode(v))
        result['written_to'] = 'paper/v2'
    if a.stage == 'paper':
        import base64
        pdf = result.pop('pdf')
        if pdf:
            (ROOT / 'paper/v2/main.pdf').write_bytes(base64.b64decode(pdf))
        result['written_to'] = 'paper/v2/main.pdf' if pdf else None
    done['result'] = result
    if isinstance(result, dict) and 'digest' in result:
        done['digest'] = result['digest']
    append(done)
    print(json.dumps(result, indent=2, default=str)[:6000])


if __name__ == '__main__':
    sys.exit(main())
