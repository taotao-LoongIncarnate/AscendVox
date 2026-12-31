"""Direct deployment guards. Resident and model validation still run in the original kit."""
import json
from pathlib import Path
import re
import subprocess
import sys

import check_dhi_abi as abi


def load_error(path):
    """Extract library and ABI identifiers only. A plan can leave the host."""
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 131072))
            tail = stream.read(131072).decode('utf-8', 'replace')
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        version = re.search(r"\b((?:GLIBCXX|GLIBC|CXXABI)_\d+(?:\.\d+)+)['\x60]?\s+not found\b", line)
        detail = next((s for s in ('undefined symbol', 'cannot open shared object file',
                                    'wrong ELF class') if s in line), None)
        if version:
            detail = version.group(1) + ' not found'
        if detail:
            library = next((s for s in (*abi.SYMBOLS, 'decode64.so') if s in line), 'native library')
            return f'{library} {detail}'
    return None


def cause(tuning):
    for file in ('batch/dhi/inference.log', 'batch/dhi.log', 'batch/full-graph.log', 'batch/ordinary.log'):
        why = load_error(tuning/file)
        if why:
            return f'{why} [{file}]'
    return 'Inspect batch/report.json and the tuning log in your local work directory'


def preflight(args, plan):
    if args.plan:
        return
    if plan['route'] != 'dhi':
        return
    if not args.kit:
        raise ValueError('Pass --kit pointing to the prepared dev2 kit.')
    here = Path(__file__).resolve().parent/'dhi'/'arm64'
    host = plan.get('local_host') or plan.get('host')
    if host == '2026.12.31-dhi-focal':
        if not here.is_dir():
            raise ValueError('The selected DHI host needs the compatible arm64 folder. Reinstall in a new directory.')
        options = dict(portable=here)
    else:
        # An explicit stock route still starts Direct RC3, even if the
        # compatible extension also exists in this directory.
        options = dict(kit=args.kit)
    if plan.get('compatibility_transfer'):
        print('Using the compatible DHI calibration host for NaijaVox. '
              'Use --stock-dhi with an original host to request the unmodified path. '
              'Remeasure locally. Published stock performance does not apply.',file=sys.stderr)
    result = abi.check(**options)
    if not result['ok']:
        msg = abi.explain(result)
        if getattr(args,'selected_dhi',False):
            raise ValueError(msg+' The local selection requires DHI. No service started. '
                             'Repair the loader or tune a new directory for an eligible alternative.')
        if not args.allow_full_graph:
            raise ValueError(msg+' Use --allow-full-graph only if a locally verified full-graph worker is acceptable.')
        # A failed loader check does not turn an untested worker into a fallback.
        print(msg+' Only an eligible full-graph selection may be used as a fallback.', file=sys.stderr)
        compiled = abi.vector_probe(args.kit)
        if not compiled['ok']:
            raise ValueError(abi.vector_error(compiled)+' No fallback started.')


def resolved(args, plan, report, details):
    saved = details.get('selection')
    if (not saved or saved != report.get('selection')
            or not report.get('model_id') or details.get('model_id') != report['model_id']
            or report.get('status') != 'selected' or details.get('status') != 'selected'
            or saved.get('eligible') is not True or saved.get('exit_code') != 0
            or saved not in details.get('trials', [])):
        raise ValueError('Inconsistent or ineligible tuning reports. Use a fresh --work directory.')
    failed = [r['route'] for r in details['trials'] if r.get('exit_code') not in (None, 0)]
    if failed:
        print(f'Tuning failed for {", ".join(failed)}. '+cause(args.tuning), file=sys.stderr)
        plan = dict(plan, failed_trials=failed)
    if saved['route'] == plan['route']:
        return plan
    why = f"Requested {plan['route']}, local tuning selected {saved['route']}. "
    if plan['route'] == 'dhi':
        why += cause(args.tuning)+'. '
    if (not args.allow_full_graph or plan['route'] != 'dhi' or saved['route'] != 'full-graph'
            or type(saved.get('batch_size')) is not int or saved['batch_size'] < 1):
        raise ValueError(why+'No fallback started. Check the local trials and use a fresh --work for remeasurement.')
    print(why+'Explicit full-graph fallback. The DHI benchmark does not apply.', file=sys.stderr)
    return dict(plan, route='full-graph', requested_route='dhi', width=saved['batch_size'],
                tail='exact', fallback=True, fallback_reason=why.strip(), historical_performance_applies=False)


def nonselection(tuning, summary):
    info = tuning/'report.json'
    reason = summary.get('reason') or summary.get('status')
    if (tuning/'batch').is_dir():
        return f'No local batch selection ({reason}). '+cause(tuning)
    stages = []
    for kind in ('native', 'short'):
        path = tuning/kind/'report.json'
        if not path.is_file():
            continue
        import live_review
        stages.extend(live_review.issues(path,summary))
    hints = ' / '.join(stages[:6])
    return (f'No local live preset selected ({reason}). {hints} '
            f'This does not establish capacity or an inference failure. Review per-lane and window latency, '
            f'actual failures and WER in {info} and {tuning.with_suffix(".log")}. '
            'Use a fresh --work directory to remeasure.')


def launch_tuning(command, tuning):
    run = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=sys.stderr)
    if run.returncode == 0:
        return
    info = tuning/'report.json'
    if info.is_file():
        summary = json.loads(info.read_bytes())
        if summary.get('status') != 'selected':
            raise ValueError(nonselection(tuning, summary))
    detail = cause(tuning) if (tuning/'batch').is_dir() else f'Check {tuning} for stage logs.'
    raise ValueError(f'Tuning exited {run.returncode}. Inspect {tuning.with_suffix(".log")}. '+detail)
