"""Controller: inspect identity and source, dispatch four sequential functions."""
import argparse
import subprocess
import uuid
from datetime import datetime, timezone
import modal
from smoke_modal import app, prepare, neural, score, verify, regression


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace',required=True)
    parser.add_argument('--environment',required=True)
    parser.add_argument('--score-existing', nargs=2, metavar=('RUN_ID','CONFIG_SHA256'),
                        help='Continue only after completed GPU output and before evaluation')
    parser.add_argument('--tests-only',action='store_true')
    args = parser.parse_args()
    workspace = modal.Workspace.from_context().hydrate().name
    env = modal.Environment.from_context().hydrate().name
    if (workspace,env)!=(args.workspace,args.environment):
        raise SystemExit(f'Active target mismatch: {workspace}/{env}')
    if git('status','--porcelain'):
        raise SystemExit('Commit changes before running')
    revision = git('rev-parse','HEAD')
    name = 'smoke-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
    if args.score_existing:
        name, digest = args.score_existing
    print(workspace,env,name,revision,flush=True)
    with modal.enable_output(), app.run(environment_name=env):
        if args.tests_only:
            print(regression.remote(revision))
        if not args.tests_only and not args.score_existing:
            cpu = prepare.remote(name,revision)
            print(cpu,flush=True)
            digest = cpu['sha256']
            print(neural.remote(name,digest),flush=True)
        if not args.tests_only:
            summary, manifest = score.remote(name,digest)
            print(summary,manifest,flush=True)
            print(verify.remote(name,manifest),flush=True)
