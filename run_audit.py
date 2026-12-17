import modal
import argparse
import audit_modal
from run_smoke import git

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['download','profile','validate','intervals'])
    parser.add_argument('--workspace',required=True)
    parser.add_argument('--environment',required=True)
    args=parser.parse_args()
    if modal.Workspace.from_context().hydrate().name!=args.workspace or modal.Environment.from_context().hydrate().name!=args.environment:
        raise SystemExit('Active account mismatch')
    if git('status','--porcelain'):
        raise SystemExit('Commit changes first')
    revision=git('rev-parse','HEAD')
    print(args.workspace,args.environment,revision)
    with modal.enable_output(), audit_modal.app.run(environment_name=args.environment):
        print(getattr(audit_modal,args.stage).remote(revision))
