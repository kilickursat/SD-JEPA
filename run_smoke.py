"""Controller: inspect identity and source, dispatch four sequential functions."""
import argparse
import subprocess
import uuid
from datetime import datetime, timezone
import modal
from smoke_modal import app, prepare, neural, score, verify


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace',required=True)
    parser.add_argument('--environment',required=True)
    args = parser.parse_args()
    workspace = modal.Workspace.from_context().hydrate().name
    env = modal.Environment.from_context().hydrate().name
    if (workspace,env)!=(args.workspace,args.environment):
        raise SystemExit(f'Active target mismatch: {workspace}/{env}')
    if git('status','--porcelain'):
        raise SystemExit('Commit changes before running')
    revision = git('rev-parse','HEAD')
    name = 'smoke-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
    print(workspace,env,name,revision,flush=True)
    with modal.enable_output(), app.run(environment_name=env):
        cpu = prepare.remote(name,revision)
        print(cpu,flush=True)
        print(neural.remote(name,cpu['sha256']),flush=True)
        summary, digest = score.remote(name,cpu['sha256'])
        print(summary,digest,flush=True)
        print(verify.remote(name,digest),flush=True)
