"""Check the customer's actual selected route after Direct verifies the local work directory."""
import json
import sys
from types import SimpleNamespace


def require_dhi(args, plan, checks):
    """A saved DHI choice cannot become a full graph by passing a flag."""
    if plan['route']!='dhi':
        return
    check=SimpleNamespace(kit=args.kit,selected_dhi=True,allow_full_graph=False,
                          plan=args.plan and not getattr(args,'prepare_only',False))
    checks.preflight(check,plan)


def verify(args, tuning, recipe, checks):
    if recipe['study']!='direct':
        return
    report=json.loads((tuning/'report.json').read_bytes())
    details=json.loads((tuning/'batch/report.json').read_bytes())
    selected=report['selection']
    if (recipe['route']!=selected.get('route') or selected!=details.get('selection')
            or not report.get('model_id') or details.get('model_id')!=report['model_id']):
        raise ValueError('Resident route, model or local tuning reports differ. Recheck the selected service.')
    if recipe['route']=='dhi':
        # Customer runs start the direct host. The portable calibration kit is
        # used only by the named and verified packaged deployments.
        require_dhi(args,dict(route='dhi',host='2026.12.28-next3a'),checks)
        return
    failed=any(step['route']=='dhi' and step.get('exit_code') not in (None,0)
               for step in details.get('trials',[]))
    if not failed:
        return
    if recipe['route']=='full-graph':
        # A normally winning full-graph trial needs no override. If DHI
        # crashed, recheck both records and require deliberate acceptance.
        local=SimpleNamespace(allow_full_graph=args.allow_full_graph,tuning=tuning)
        checked=checks.resolved(local,dict(route='dhi'),report,details)
        if not checked.get('fallback') or checked['route']!=recipe['route']:
            raise ValueError('Unverified full-graph fallback')
    else:
        print('A DHI candidate failed. Selected',recipe['route'],checks.cause(tuning),file=sys.stderr)
