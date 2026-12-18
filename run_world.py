"""Controller. No training or data access outside Modal."""
import argparse
import json
import subprocess
import uuid
from pathlib import Path
import modal
import world_modal as jobs

def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['audit','snapshot','prepare','check','fit','freeze','score','verify','render'])
    parser.add_argument('--run')
    parser.add_argument('--previous')
    parser.add_argument('--digest')
    a=parser.parse_args()
    workspace=modal.Workspace.from_context().hydrate().name
    env=modal.Environment.from_context().hydrate().name
    if (workspace,env)!=('qwen35-9b','main'):
        raise SystemExit('Workspace mismatch')
    if git('status','--porcelain'):
        raise SystemExit('Clean checkout required')
    rev=git('rev-parse','HEAD')
    if a.stage=='audit':
        name='world-'+uuid.uuid4().hex[:14]
        args=(name,json.loads(Path('configs/world.json').read_text()),rev)
    else:
        name=a.run
        if not (a.digest and a.previous and name):
            raise SystemExit('Prior stage and SHA-256 required')
        args=(name,a.previous,a.digest,rev)
    print(workspace,env,name,rev,flush=True)
    with modal.enable_output(), jobs.app.run(environment_name=env):
        result=getattr(jobs,a.stage).remote(*args)
        print('RECEIPT',json.dumps(dict(run=name,revision=rev,stage=a.stage,**result)),flush=True)
