import json, os, re
from pathlib import Path
import modal

APP='sd-jepa-geodata-ai'
VOLUME='sd-jepa-geodata-ai-data'
BASE=Path('/vol/sdjepa')
image=(modal.Image.debian_slim(python_version='3.11').pip_install('numpy==1.26.4','pandas==2.2.3','scipy==1.14.1','pyproj==3.7.0','requests==2.32.3','torch==2.5.1','pytest==8.3.4','matplotlib==3.9.3').add_local_python_source('sdjepa'))
app=modal.App(APP); vol=modal.Volume.from_name(VOLUME,create_if_missing=True)

def root(run_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',run_id):raise ValueError('Invalid run id')
    p=BASE/'runs'/run_id;p.mkdir(parents=True,exist_ok=True);return p

@app.function(image=image,volumes={'/vol':vol},cpu=2,memory=4096,timeout=3600,max_containers=1)
def download():
    from sdjepa.data import acquire
    result=acquire(BASE);vol.commit();return result

@app.function(image=image,volumes={'/vol':vol},cpu=4,memory=8192,timeout=3600,max_containers=1)
def prepare_run(run_id,cfg,schema,synthetic=False):
    from sdjepa.data import prepare,synthetic as make_synthetic,save_json,checksum
    from sdjepa.split import build
    import shutil
    p=root(run_id); config=p/'config.json'
    if config.exists():raise RuntimeError('Run exists. Use new run ID; existing split is immutable.')
    if synthetic:make_synthetic(p)
    else:
        # Prepare from shared raw Volume files; only derived run data copied.
        prepare(BASE,schema); shutil.copytree(BASE/'prepared',p/'prepared')
    result=build(p,cfg);save_json(config,{'config':cfg,'schema':schema,'synthetic':synthetic,'episodes_sha256':checksum(p/'splits/episodes.npz','sha256')});vol.commit();return result

@app.function(image=image,volumes={'/vol':vol},cpu=4,memory=8192,timeout=7200,max_containers=1,env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
def cpu_baselines(run_id):
    from sdjepa.benchmark import baseline
    p=root(run_id); result=baseline(p,json.loads((p/'config.json').read_text())['config']);vol.commit();return result

@app.function(image=image,volumes={'/vol':vol},gpu='L4',cpu=4,memory=8192,timeout=7200,max_containers=1)
def gpu_train(run_id,mode):
    from sdjepa.train import train
    p=root(run_id);return train(p,json.loads((p/'config.json').read_text())['config'],mode,vol.commit)

@app.function(image=image,volumes={'/vol':vol},cpu=2,memory=4096,timeout=1800,max_containers=1)
def evaluate_run(run_id):
    from sdjepa.evaluate import evaluate
    from sdjepa.figures import render
    p=root(run_id);result=evaluate(p,json.loads((p/'config.json').read_text())['config']);render(p);vol.commit();return result

@app.local_entrypoint()
def main(stage:str='audit',run_id:str='pilot-001',config:str='configs/pilot.json',schema:str='configs/schema.json',mode:str='sdjepa',synthetic:bool=False):
    # Only dispatch/config parsing on controller; all project data and compute on Modal.
    if stage=='audit':print(download.remote())
    elif stage=='prepare':print(prepare_run.remote(run_id,json.loads(Path(config).read_text()),json.loads(Path(schema).read_text()),synthetic))
    elif stage=='baseline':print(cpu_baselines.remote(run_id))
    elif stage=='train':print(gpu_train.remote(run_id,mode))
    elif stage=='evaluate':print(evaluate_run.remote(run_id))
    else:raise ValueError('stage: audit|prepare|baseline|train|evaluate')
