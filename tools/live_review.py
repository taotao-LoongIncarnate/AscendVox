"""Explain unsuccessful native and general Direct live trials. Never change selection."""
import json


def counts(folder, variant, model, trial):
    """Use a matching local summary only. It is optional on older releases."""
    idx=trial.get('input')
    if not (variant in ('fitted','graded') and type(idx) is int and idx>0 and model):
        return ''
    path=folder/variant/f'run-{idx:03}.json'
    if not path.is_file():
        return ''
    try:
        data=json.loads(path.read_bytes())
    except (ValueError,OSError):
        return ''
    if not (isinstance(data,dict) and data.get('model_id')==model and
            all(test in trial and data.get(test)==trial[test] for test in ('lanes','seed','batch_size'))
            and data.get('batch_wait_ms')==trial.get('wait_ms') and
            type(data.get('events')) is int and type(data.get('failed')) is int and
            0<=data['failed']<=data['events'] and data['events']>0 and
            data.get('clock_and_counts') and data.get('dedicated_counts_verified')):
        return ''
    return f", failed {data['failed']} of {data['events']} requests"


def issues(file, summary):
    report=json.loads(file.read_bytes())
    if report.get('model_id') and report['model_id']!=summary.get('model_id'):
        return ['Model identity differs between tuning and detailed report.']
    failed=[]
    pending=[]
    for arm in report.get('trials',[]):
        if arm.get('excluded'):
            failed.append('screen checks '+', '.join(map(str,arm['excluded'])))
        # Native trials are flat. General graphs group per-seed tests by variant.
        for trial in arm.get('tests',[arm]):
            if trial.get('passed',trial.get('accepted')) is not False:
                continue
            causes=trial.get('reasons') or []
            where=f"{trial.get('lanes','?')} lanes, seed {trial.get('seed','?')}"
            if trial.get('awaiting_confirmation') and set(causes)=={'missing_seeds'}:
                pending.append(where+', awaiting confirmation')
                continue
            reasons=','.join(map(str,causes)) or 'review'
            if 'stream_miss' in causes:
                reasons+=' (逐连接检查未通过，请核对各连接样本数与尾延迟)'
            note=counts(file.parent,arm.get('variant'),report.get('model_id'),trial)
            failed.append(f"{where}, checks {reasons}{note}")
    return failed or pending
