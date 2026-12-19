"""Modal functions for the SD-JEPA v2 pipeline (docs/v2/PROTOCOL.md section 7).

Workspace qwen35-9b, environment main, Volume sd-jepa-geodata-ai-data. Every stage writes into a
hidden attempt folder and is renamed to its final name only after sealing (SHA-256 manifest), so a
failed attempt never blocks a retry and a sealed stage is never overwritten. The controller
(run_v2.py) checks the budget before every call and appends to docs/v2/ledger.jsonl.
"""
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

volume = modal.Volume.from_name('sd-jepa-geodata-ai-data', create_if_missing=False)
SRC = Path(__file__).resolve().parent
BASE = Path('/vol/sdjepa/v2')
RAW = Path('/vol/sdjepa/sources/19777659/raw')
image = (modal.Image.debian_slim(python_version='3.11')
         .apt_install('libgomp1')
         .pip_install('numpy==1.26.4', 'pandas==2.2.3', 'scipy==1.14.1', 'pyproj==3.7.0',
                      'requests==2.32.3', 'torch==2.5.1', 'pytest==8.3.4', 'matplotlib==3.9.3')
         .add_local_file(SRC / 'configs/schema.json', '/root/configs/schema.json')
         .add_local_file(SRC / 'configs/v2.json', '/root/configs/v2.json')
         .add_local_file(SRC / 'docs/v2/PROTOCOL.md', '/root/docs/v2/PROTOCOL.md')
         .add_local_dir(SRC / 'tests/v2', '/root/tests/v2')
         .add_local_python_source('sdjepa2'))
ENV = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
app = modal.App('sdjepa-v2', tags={'project': 'sdjepa-v2'})

# Resources and timeouts used by the controller's worst-case cost estimate (keep in sync: RESOURCES).
RESOURCES = {
    'preflight': dict(cpu=2, memory=4096, gpu=None, timeout=600),
    'cohort': dict(cpu=2, memory=16384, gpu=None, timeout=1800),
    'prepare': dict(cpu=2, memory=16384, gpu=None, timeout=1800),
    'baselines': dict(cpu=4, memory=16384, gpu=None, timeout=3600),
    'smoke_gpu': dict(cpu=2, memory=8192, gpu='L4', timeout=600),
    'train': dict(cpu=2, memory=16384, gpu='L4', timeout=1800, max_containers=8),
    'develop': dict(cpu=2, memory=32768, gpu=None, timeout=2400),
    'freeze': dict(cpu=1, memory=4096, gpu=None, timeout=600),
    'test': dict(cpu=4, memory=32768, gpu='L4', timeout=3600),
    'report': dict(cpu=1, memory=8192, gpu=None, timeout=900),
    'inspect': dict(cpu=1, memory=2048, gpu=None, timeout=120),
    'paper': dict(cpu=1, memory=2048, gpu=None, timeout=600),
}

# LaTeX toolchain for compiling the preprint (no Volume access, no data).
tex_image = (modal.Image.debian_slim(python_version='3.11')
             .apt_install('texlive-latex-base', 'texlive-latex-recommended', 'texlive-latex-extra',
                          'texlive-fonts-recommended', 'texlive-pictures', 'lmodern'))


def _opts(name, **extra):
    r = RESOURCES[name]
    o = dict(image=image, volumes={'/vol': volume}, cpu=(r['cpu'], r['cpu']), memory=(r['memory'], r['memory']),
             timeout=r['timeout'], max_containers=r.get('max_containers', 1), retries=0, scaledown_window=5,
             startup_timeout=600,
             env=dict(ENV, OMP_NUM_THREADS=str(r['cpu']), OPENBLAS_NUM_THREADS=str(r['cpu'])))
    if r['gpu']:
        o['gpu'] = r['gpu']
    o.update(extra)
    return o


def _now():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def _root(run_id):
    if not re.fullmatch(r'v2-\d{8}[a-z]?', run_id):
        raise ValueError('invalid run id')
    volume.reload()
    return BASE / run_id


def _plain(obj):
    """JSON round trip so that results unpickle without numpy/torch on the controller."""
    from sdjepa2.common import _default
    return json.loads(json.dumps(obj, default=_default))


def _versions():
    import numpy, pandas, scipy, pyproj
    v = dict(python=sys.version.split()[0], numpy=numpy.__version__, pandas=pandas.__version__,
             scipy=scipy.__version__, pyproj=pyproj.__version__)
    try:
        import torch
        v['torch'] = str(torch.__version__)
        v['cuda'] = str(torch.version.cuda)
        if torch.cuda.is_available():
            v['gpu'] = torch.cuda.get_device_name(0)
    except Exception:          # torch is in the image; CPU stages simply record what exists
        pass
    return v


def _begin(root, stage):
    final = root / stage
    if (final / 'manifest.json').exists():
        raise FileExistsError(f'{final} is sealed')
    attempt = root / f'.{stage}.attempt-{_now()}'
    attempt.mkdir(parents=True)
    return attempt, final, time.time()


def _finish(attempt, final, summary, commit, upstream, t0):
    from sdjepa2.common import seal
    meta = dict(stage=final.name, code_commit=commit, upstream=upstream, utc_end=_now(),
                seconds=round(time.time() - t0, 1), versions=_versions(),
                function_call_id=modal.current_function_call_id())
    digest = seal(attempt, summary, meta)
    os.rename(attempt, final)
    volume.commit()
    return _plain(dict(digest=digest, summary=summary, seconds=meta['seconds'], versions=meta['versions'],
                       function_call_id=meta['function_call_id']))


def _check(root, upstream):
    from sdjepa2.common import verify
    for stage, digest in upstream.items():
        verify(root / stage, digest)


def _schema():
    return json.loads(Path('/root/configs/schema.json').read_text())


@app.function(**_opts('preflight'))
def preflight(commit):
    t0 = time.time()
    res = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '/root/tests/v2'],
                         cwd='/root', capture_output=True, text=True)
    out = BASE / 'preflight' / f'{commit[:12]}-{_now()}.txt'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res.stdout + res.stderr)
    volume.commit()
    tail = (res.stdout + res.stderr).strip().splitlines()[-60:]
    return _plain(dict(returncode=res.returncode, tail=tail, log=str(out), seconds=round(time.time() - t0, 1),
                       versions=_versions(), function_call_id=modal.current_function_call_id()))


@app.function(**_opts('cohort'))
def cohort(run_id, commit):
    from sdjepa2.stages import stage_cohort
    root = _root(run_id)
    attempt, final, t0 = _begin(root, 'cohort')
    summary = stage_cohort(RAW, _schema(), attempt)
    return _finish(attempt, final, summary, commit, {}, t0)


@app.function(**_opts('prepare'))
def prepare(run_id, commit, cfg, upstream):
    from sdjepa2.stages import stage_prepare
    root = _root(run_id)
    _check(root, upstream)
    attempt, final, t0 = _begin(root, 'prepare')
    summary = stage_prepare(root / 'cohort', cfg, attempt)
    return _finish(attempt, final, summary, commit, upstream, t0)


@app.function(**_opts('baselines'))
def baselines(run_id, commit, cfg, upstream):
    from sdjepa2.stages import stage_baselines
    root = _root(run_id)
    _check(root, upstream)
    attempt, final, t0 = _begin(root, cfg.get('baseline_stage', 'baselines'))
    summary = stage_baselines(root / 'prepare', cfg, attempt)
    return _finish(attempt, final, summary, commit, upstream, t0)


@app.function(**_opts('smoke_gpu'))
def smoke_gpu(commit, cfg):
    import torch
    from sdjepa2.train import throughput
    dev = torch.device('cuda')
    res = dict(throughput=throughput(cfg['train'], dev), versions=_versions(), commit=commit)
    out = BASE / 'smoke' / f'{commit[:12]}-{_now()}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    volume.commit()
    return _plain(res)


@app.function(**_opts('train'))
def train(run_id, commit, cfg, upstream, variant, lr, seed):
    """One training run; resumes from its last per-epoch checkpoint if a previous call stopped."""
    import torch
    from sdjepa2.common import save_json, sha256_file, THIN_RADII
    from sdjepa2.stages import run_name
    from sdjepa2.train import predict_splits, train_run
    root = _root(run_id)
    _check(root, upstream)
    name = run_name(variant, lr, seed)
    out = root / 'train' / name
    if (out / 'done.json').exists():
        return json.loads((out / 'done.json').read_text())  # already plain JSON
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = torch.device('cuda')
    summary = train_run(str(root / 'prepare'), str(out), cfg['train'], cfg['variants'][variant], lr, seed, dev,
                        commit_fn=volume.commit)
    predict_splits(str(root / 'prepare'), str(out), THIN_RADII, dev)
    done = dict(summary, run=name, code_commit=commit, upstream=upstream, versions=_versions(),
                seconds_total=round(time.time() - t0, 1), utc_end=_now(),
                best_sha256=sha256_file(out / 'best.pt'), function_call_id=modal.current_function_call_id())
    save_json(out / 'done.json', done)
    volume.commit()
    return _plain(done)


@app.function(**_opts('develop'))
def develop(run_id, commit, cfg, upstream):
    from sdjepa2.stages import stage_develop
    root = _root(run_id)
    _check(root, upstream)
    attempt, final, t0 = _begin(root, 'develop')
    summary = stage_develop(root / 'prepare', root / cfg.get('baseline_stage', 'baselines'), root / 'train', cfg,
                            attempt)
    return _finish(attempt, final, summary, commit, upstream, t0)


@app.function(**_opts('freeze'))
def freeze(run_id, commit, cfg, upstream):
    from sdjepa2.common import sha256_file
    from sdjepa2.stages import stage_freeze
    root = _root(run_id)
    _check(root, upstream)
    attempt, final, t0 = _begin(root, 'freeze')
    protocol_sha = sha256_file('/root/docs/v2/PROTOCOL.md')
    summary = stage_freeze(root, cfg, upstream, protocol_sha, commit, attempt)
    return _finish(attempt, final, summary, commit, upstream, t0)


@app.function(**_opts('test'))
def test(run_id, commit, cfg, upstream, restart_reason=None):
    """The one-time confirmatory test. Refuses to run twice unless a documented restart reason is
    given for an attempt that produced no results."""
    import torch
    from sdjepa2.common import save_json
    from sdjepa2.test_stage import run_test
    root = _root(run_id)
    _check(root, upstream)
    previous = sorted(root.glob('.test.attempt-*'))
    if previous:
        if restart_reason is None or any((p / 'results.json').exists() for p in previous):
            raise RuntimeError('test already attempted; see ledger')
    frozen = json.loads((root / 'freeze' / 'frozen.json').read_text())
    if frozen['code_commit'] != commit:
        raise RuntimeError('code revision differs from the frozen revision')
    _check(root, frozen['upstream'])          # every sealed stage the freeze relied on is unchanged
    attempt, final, t0 = _begin(root, 'test')
    save_json(attempt / 'started.json', dict(utc=_now(), previous=[p.name for p in previous],
                                             restart_reason=restart_reason))
    volume.commit()
    summary = run_test(frozen, RAW, _schema(), root, cfg, torch.device('cuda'), attempt)
    return _finish(attempt, final, summary, commit, upstream, t0)


@app.function(**_opts('report'))
def report(run_id, commit, cfg, upstream):
    """Tables and figures; may be rerun (each attempt sealed under reports/<utc>)."""
    from sdjepa2.report import stage_report
    root = _root(run_id)
    _check(root, upstream)
    attempt, final, t0 = _begin(root / 'reports', _now())
    summary = stage_report(root, cfg, attempt)
    res = _finish(attempt, final, dict(files=sorted(summary['tex']) + sorted(summary['figures'])), commit,
                  upstream, t0)
    res['payload'] = summary
    return res


@app.function(**_opts('inspect'))
def inspect(run_id, relpath):
    """Return a small JSON file of a sealed development stage (never test outputs)."""
    root = _root(run_id)
    p = (root / relpath).resolve()
    if root.resolve() not in p.parents or relpath.split('/')[0] in ('test',) or '.test.' in relpath:
        raise PermissionError('not inspectable')
    if p.suffix != '.json' or p.stat().st_size > 2_000_000:
        raise ValueError('only small JSON files')
    return json.loads(p.read_text())


@app.function(image=tex_image, cpu=(1, 1), memory=(2048, 2048), timeout=RESOURCES['paper']['timeout'],
              max_containers=1, retries=0, scaledown_window=5)
def paper(files, main='main.tex'):
    """Compile the preprint: files maps relative path -> base64 bytes. Returns the PDF and log tail."""
    import base64
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for rel, b64 in files.items():
            dest = (tmp / rel).resolve()
            if tmp.resolve() not in dest.parents:
                raise ValueError(f'bad path {rel}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(base64.b64decode(b64))
        logs = []
        for _ in range(3):
            r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', main], cwd=tmp,
                               capture_output=True, text=True)
            logs.append(r.stdout[-4000:])
            if r.returncode != 0:
                break
        pdf = tmp / main.replace('.tex', '.pdf')
        log = (tmp / main.replace('.tex', '.log')).read_text(errors='replace') if (tmp / main.replace('.tex', '.log')).exists() else ''
        warnings = [l for l in log.splitlines() if 'Warning' in l or 'undefined' in l.lower()][:80]
        return dict(ok=r.returncode == 0 and pdf.exists(),
                    pdf=base64.b64encode(pdf.read_bytes()).decode() if pdf.exists() else None,
                    tail=logs[-1][-3000:], warnings=warnings,
                    pages=len(re.findall(rb'/Type\s*/Page[^s]', pdf.read_bytes())) if pdf.exists() else 0)
