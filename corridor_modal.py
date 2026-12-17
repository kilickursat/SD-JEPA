"""Short-lived, single-writer development stages on the existing Modal Volume."""
from datetime import datetime, timezone
import json
import re
import subprocess
import sys
import time
from pathlib import Path
import modal
from phase3_modal import base, image, volume, options

app = modal.App('sd-jepa-corridors')
src = Path(__file__).resolve().parent
for test in sorted((src/'tests').glob('test_*.py')):
    if test.name != 'test_pipeline.py':
        image = image.add_local_file(test,'/root/tests/'+test.name)
opts = dict(options,image=image,timeout=600)

def now():
    return datetime.now(timezone.utc).isoformat()

def path(run):
    if not re.fullmatch(r'gap-[a-f0-9]{14}',run):
        raise ValueError('Invalid run ID')
    volume.reload()
    return base/'runs'/run

def tests(folder):
    res = subprocess.run([sys.executable,'-m','pytest','-q','/root/tests'],cwd='/root',
                         capture_output=True,text=True)
    print(res.stdout,res.stderr,flush=True)
    res.check_returncode()
    (folder/'tests.txt').write_text(res.stdout+res.stderr)

def seal(folder,rev,info):
    from sdjepa.corridor import sha,save_json
    files={str(f.relative_to(folder)):sha(f) for f in sorted(folder.rglob('*')) if f.is_file()}
    save_json(folder/'manifest.json',dict(revision=rev,utc=now(),files=files,summary=info))
    volume.commit()
    return dict(digest=sha(folder/'manifest.json'),files=len(files),summary=info)

def load(folder,digest):
    from sdjepa.corridor import checked
    p=folder/'manifest.json'
    checked(p,digest)
    doc=json.loads(p.read_text())
    for f,h in doc['files'].items():
        checked(folder/f,h)
    return doc

def stage(run,prev,digest,name,rev):
    root=path(run)
    doc=load(root/prev,digest)
    if prev!='prepare':
        freeze=load(root/'prepare',doc['summary']['freeze'])
    else:
        freeze=doc
    out=root/(name+'-'+rev[:10])
    out.mkdir()
    return root,doc,freeze,out,json.loads((root/'prepare'/'config.json').read_text())

@app.function(**opts)
def prepare(run,c,rev):
    import importlib.metadata as md
    from sdjepa.corridor import prepare as setup,save_json
    root=path(run)
    root.mkdir()
    folder=root/'prepare'
    folder.mkdir()
    save_json(folder/'config.json',c)
    save_json(folder/'environment.json',dict(start=now(),python=sys.version,
                packages={d.name:d.version for d in md.distributions()}))
    tests(folder)
    info=setup(folder,base,c)
    if min(info['counts']['paired_episodes'])<10:
        raise ValueError(info['counts'])
    return seal(folder,rev,info)
