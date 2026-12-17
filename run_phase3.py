import argparse, subprocess, json, uuid
from pathlib import Path
import modal
import phase3_modal as jobs

def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','baselines','check_fit','fit','score','verify'])
    parser.add_argument('--run')
    parser.add_argument('--digest')
    args=parser.parse_args()
    workspace=modal.Workspace.from_context().hydrate().name
    env=modal.Environment.from_context().hydrate().name
    if (workspace,env)!=('qwen35-9b','main'):raise SystemExit('Active profile mismatch')
    if git('status','--porcelain'):raise SystemExit('Commit the code before launching')
    rev=git('rev-parse','HEAD')
    name=args.run or 'cv-'+uuid.uuid4().hex[:14]
    print(workspace,env,name,rev,flush=True)
    if args.stage!='prepare' and not (args.digest and args.run):
        raise SystemExit('Missing run ID or freeze digest')
    with modal.enable_output(),jobs.app.run(environment_name=env):
        if args.stage=='prepare':
            print(jobs.prepare.remote(name,json.loads(Path('configs/phase3.json').read_text()),rev))
        else:
            print(getattr(jobs,args.stage).remote(name,args.digest,rev))
