"""Phase 3 remote CPU and L40S entrypoints."""
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import modal

app = modal.App('sd-jepa-geodata-ai-validation')
volume = modal.Volume.from_name('sd-jepa-geodata-ai-data',create_if_missing=False)
source = Path('/vol/sdjepa/sources/19777659')
base = Path('/vol/sdjepa')
src = Path(__file__).resolve().parent
image = (modal.Image.debian_slim(python_version='3.11')
         .apt_install('libgomp1')
         .pip_install('numpy==1.26.4','pandas==2.2.3','scipy==1.14.1','pyproj==3.7.0',
                      'requests==2.32.3','torch==2.5.1','pytest==8.3.4','matplotlib==3.9.3')
         .add_local_python_source('sdjepa')
         .add_local_file(src/'configs/schema.json','/root/configs/schema.json')
         .add_local_file(src/'configs/pilot.json','/root/configs/pilot.json')
         .add_local_file(src/'tests/test_pipeline.py','/root/tests/test_pipeline.py')
         .add_local_file(src/'configs/smoke.json','/root/configs/smoke.json'))
options = dict(image=image,volumes={'/vol':volume},cpu=(2,2),memory=(8192,8192),
               max_containers=1,retries=0,scaledown_window=5,timeout=1800,startup_timeout=300,
               env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})

opts=dict(options,image=image.add_local_file(src/'tests/test_geo.py','/root/tests/test_geo.py'))
def path(name):
    if not re.fullmatch(r'cv-[a-z0-9-]{1,40}',name):raise ValueError('Invalid ID')
    volume.reload()
    return base/'runs'/name

@app.function(**opts)
def prepare(name,cfg,revision):
    import importlib.metadata as md
    import subprocess
    from sdjepa.geo import setup
    from sdjepa.data import save_json,checksum
    root=path(name)
    root.mkdir(exist_ok=False)
    save_json(root/'config.json',cfg)
    save_json(root/'environment.json',dict(revision=revision,utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version,packages={d.name:d.version for d in md.distributions()}))
    r=subprocess.run([sys.executable,'-m','pytest','-q','/root/tests'],cwd='/root',capture_output=True,text=True)
    (root/'tests.txt').write_text(r.stdout+r.stderr)
    print(r.stdout,r.stderr,flush=True); r.check_returncode()
    doc=setup(root,base,cfg)
    doc['config_sha256']=checksum(root/'config.json','sha256')
    save_json(root/'frozen.json',doc)
    volume.commit()
    return checksum(root/'frozen.json','sha256')
