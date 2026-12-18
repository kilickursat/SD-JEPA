"""Render PyVista scenes on Modal using only an existing sealed presentation export."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile
import modal

app=modal.App("sd-jepa-world")
volume=modal.Volume.from_name('sd-jepa-geodata-ai-data',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.11')
       .apt_install('libegl1','libgl1','libgl1-mesa-dri','libxrender1','libxt6','libopengl0','libegl-mesa0')
       .pip_install('numpy==1.26.4','matplotlib==3.9.3','pyvista==0.46.4','vtk==9.5.2',
                    'nest_asyncio==1.6.0','trame','trame-vtk','trame-vuetify','trame-client')
       .add_local_file('sdjepa/world_pyvista.py','/root/world_pyvista.py')
       .add_local_file('sdjepa/world_terrain.py','/root/world_terrain.py')
       .add_local_file('sdjepa/world_strata.py','/root/world_strata.py')
       .add_local_file('configs/schema.json','/root/schema.json')
       .add_local_file('paper/atlas/viewer.html','/root/viewer.html'))

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

@app.function(image=image,cpu=(2,2),memory=(8192,8192),max_containers=1,retries=0,timeout=420,
              scaledown_window=5,volumes={'/vol':volume},
              env={'PYVISTA_OFF_SCREEN':'true','LIBGL_ALWAYS_SOFTWARE':'1','MPLBACKEND':'Agg',
                   'VTK_DEFAULT_OPENGL_WINDOW':'vtkEGLRenderWindow','LP_NUM_THREADS':'2','OMP_NUM_THREADS':'1'})
def scenes(run,prev,digest,rev):
    import importlib.metadata as md
    from world_pyvista import build
    assert re.fullmatch(r'world-[0-9a-f]{14}',run) and re.fullmatch(r'render-[0-9a-f]{10}',prev)
    volume.reload()
    base=Path('/vol/sdjepa/runs')/run
    src=base/prev
    assert checksum(src/'manifest.json')==digest
    atlas=src/'graphics/atlas.html'
    assert checksum(atlas)==json.loads((src/'manifest.json').read_text())['files']['graphics/atlas.html']
    out=base/('pyvista-'+rev[:10])
    out.mkdir()
    (out/'versions.json').write_text(json.dumps({d.name:d.version for d in md.distributions()},indent=2))
    info=build(atlas,Path('/root/viewer.html'),out,base,json.loads((src/'manifest.json').read_text()))
    with zipfile.ZipFile(out/'pyvista.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.name!='pyvista.zip':z.write(f,'PyVista/'+f.name)
    with zipfile.ZipFile(out/'pyvista.zip') as z:assert not z.testzip()
    files={p.name:checksum(p) for p in sorted(out.iterdir())}
    doc=dict(revision=rev,utc=dt.datetime.now(dt.timezone.utc).isoformat(),files=files,
             summary=dict(chain={prev:digest},**info))
    (out/'manifest.json').write_text(json.dumps(doc,indent=2))
    volume.commit()
    return dict(digest=checksum(out/'manifest.json'),files=len(files),summary=doc['summary'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--previous',required=True)
    parser.add_argument('--digest',required=True)
    args=parser.parse_args()
    assert modal.Workspace.from_context().hydrate().name=='qwen35-9b'
    assert modal.Environment.from_context().hydrate().name=='main'
    paths=['run_pyvista.py','sdjepa/world_pyvista.py','sdjepa/world_terrain.py','sdjepa/world_strata.py','configs/schema.json','paper/atlas/viewer.html']
    assert not subprocess.check_output(['git','status','--porcelain','--',*paths])
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    with modal.enable_output(),app.run(environment_name='main'):
        receipt=scenes.remote(args.run,args.previous,args.digest,rev)
        print('RECEIPT',json.dumps(dict(run=args.run,revision=rev,stage='pyvista',**receipt)),flush=True)
