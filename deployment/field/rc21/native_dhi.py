#!/usr/bin/env python3
"""RC2.1 Direct. Run a registered Large-v3 DHI WAV batch in one fresh process.

bash ascendvox.sh direct python -- ./native_dhi.py --help
No service, external reference, manual graph configuration or labels required.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

APP = 'ee5a06221b86c1ad5958473de37f17712c769d4de3680a13f8bf8ef344438fb6'
KIT = '8e33804a100414143b174cabf282f49a492235c960ce23966f254bf745ff1194'
HEX = r'[0-9a-f]{64}'
MODEL = 'lv3-' + HEX
ROLES = dict(warm=16, fc1=20, parity=8)


class Invalid(Exception):
    pass


def check(ok, message):
    if not ok:
        raise Invalid(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--registered', type=Path, help='existing Direct registration directory')
    g.add_argument('--model', type=Path, help='merged local Large-v3 export to register in Direct')
    p.add_argument('--expect-id', help='full lv3-... model ID, required for --registered')
    p.add_argument('--languages', nargs='+', help='--model only, e.g. en ha ig pcm yo')
    p.add_argument('--expect-sha256', help='--model only, original single weight file SHA256')
    p.add_argument('--calibration-manifest', type=Path, required=True, help='at least 44 distinct calibration WAVs')
    p.add_argument('--manifest', type=Path, required=True, help='one JSONL order, at least 10 WAVs')
    p.add_argument('--repeat-orders', type=int, choices=range(1,6), default=1, help='total passes including the first')
    p.add_argument('--run', type=Path, required=True, help='new private output folder')
    p.add_argument('--check', action='store_true', help='register and prepare input files without DHI inference')
    a = p.parse_args(argv)
    if a.registered and (not a.expect_id or a.languages or a.expect_sha256):
        p.error('use --registered DIR --expect-id ID. Source options require --model.')
    if a.expect_id is not None and not re.fullmatch(MODEL, a.expect_id):
        p.error('expected the full registered Large-v3 ID')
    if a.expect_sha256 is not None and not re.fullmatch(HEX, a.expect_sha256):
        p.error('expected the original lowercase SHA256')
    if a.languages and (len(set(a.languages)) != len(a.languages) or
                        not all(re.fullmatch('[a-z]{2,3}', x) for x in a.languages)):
        p.error('use distinct language codes separated by spaces')
    return a


def direct():
    # Direct checked the kit, installation and idle device before exec. Retain
    # the existing lock in the worker too, including a long calibration pass.
    base = Path(sys.prefix).resolve().parent
    registry = base.parent.parent/'models'
    app = base/'app'
    check(sys.version_info[:2] == (3,11) and sys.flags.safe_path and sys.dont_write_bytecode and __debug__
          and Path(sys.executable) == base/'python/bin/python' and sys.prefix != sys.base_prefix
          and os.environ.get('PYTHONPATH') == str(app) and os.environ.get('WHISPER_REGISTRY') == str(registry)
          and os.environ.get('ASCENDVOX_RELEASE_SHA256') == KIT and sha(app/'SHA256SUMS') == APP,
          'Use the verified RC2.1 launcher: bash ascendvox.sh direct python -- ./native_dhi.py ...')
    target = (registry.parent/'control.lock').stat()
    for name in os.listdir('/proc/self/fd'):
        try:
            if os.path.samestat(os.fstat(int(name)), target):
                return app, registry, int(name)
        except OSError:  # the directory descriptor has been closed
            pass
    raise Invalid('No Direct control lock. Start with ascendvox.sh direct python.')


def paths(a, app, registry):
    for name in ('registered','model','calibration_manifest','manifest'):
        value = getattr(a, name)
        if value:
            path = value.expanduser().absolute()
            check(path == path.resolve(strict=True), name+' must be a local path without links')
            setattr(a, name, path)
    if a.registered:
        check(a.registered.name == a.expect_id, 'registration directory and --expect-id disagree')
    check(a.manifest.is_file() and a.calibration_manifest.is_file(), 'expected two JSONL files')
    out = a.run.expanduser().absolute()
    check(out == out.resolve() and not out.is_symlink() and not out.exists()
          and not any(out.is_relative_to(p) for p in (app.parent.parent,registry,a.model or a.registered)),
          'Choose a new --run outside installations and models.')
    out.mkdir(mode=0o700, parents=True)
    return out


def bind(source, target, languages, *, jobs):
    """Freeze the order and PCM hashes. Feed only audio metadata to the CLI."""
    from offline.ingest import ingest, header
    rows, tasks = ingest(source, languages)
    seen = set()
    batch = []
    for row in rows:
        check(row['error'] == 'not_submitted', f'{target.name} line {row["index"]+1}: {row["error"]}')
    with target.open('x', encoding='utf-8') as dest:
        for row, path in tasks:
            where = f'{target.name} line {row["index"]+1}'
            rid = row['request_id']
            check(path.suffix.lower() == '.wav' and path.is_file(), where+': expected WAV')
            check(rid not in seen, where+': duplicate request_id')
            seen.add(rid)
            try:
                n, audio = header(path, True)
            except (ValueError, OSError, EOFError):
                raise Invalid(where+': bad PCM data') from None
            pin = hashlib.sha256(audio).hexdigest()
            check(row['samples'] == n and row.get('pcm_sha256', pin) == pin, where+': PCM changed')
            data = dict(request_id=rid, language=row['language'], pcm_sha256=pin, samples=n)
            batch.append(data)
            print(json.dumps(dict(data,path=str(path)), sort_keys=True), file=dest)
    check(len(batch) >= (10 if jobs else 44), 'need 10 or more batch WAVs and at least 44 calibration WAVs')
    return batch


def inspect_results(folder, plan, batch, suppressed):
    """Check native DHI execution and complete order accounting. No accuracy claim."""
    s = read(folder/'summary.json')
    ready = read(folder/'performance-ready.json')
    fit = read(folder/'performance-calibration.json')
    loaded = read(folder/'loaded.json')
    meta = read(folder/'metadata.json')
    selected = ready['selected']
    check(s['backend'] == 'DHI registered 910B3' and s['new_calibration'] and s['stopped_cleanly']
          and ready['native_ready'] and ready['profile'] == fit['profile'] == 'fast'
          and ready['route'] == selected['policy'] == 'DHI' and selected['frame_bands'] == plan['frames']
          and selected['full_width'] == 200 and selected['rank'] == 32
          and meta['runtime']['code_sha256'] == APP and loaded['device'] == 'npu' and loaded['dtype'] == 'float16'
          and s['model'] == loaded['model_id'] == ready['model_id'] == fit['model_id'] == plan['model_id']
          and s['weights_sha256'] == ready['weights_sha256'] == fit['weights_sha256'] == plan['weights_sha256']
          and s['source_calibration'] == ready['calibration_inputs'] == fit['inputs'] == plan['calibration']
          and s['calibration_key'] == ready['calibration_key'] == fit['calibration_key']
          and meta['execution_plan']['graph_key'] == ready['graph_key'] == fit['graph_key'] == plan['graph_key']
          and len(s['orders']) == plan['orders'], 'DHI identity, graph or shutdown mismatch')
    orders = []
    first = []
    last = s['ready_ns']
    duration = sum(r['samples'] for r in batch)/16000
    for i, order in enumerate(s['orders']):
        prefix = folder/'outputs'/f'{i:03d}'
        engine = order['engine807']
        check(engine['choice'] == 'DHI' and engine['order_calls'] > 0 and order['policy'] == 'trim'
              and engine['encoder_fc1']['calibration'] == fit['parameters']['fc1']['sha256']
              and engine == read(prefix.with_suffix('.engine.json'))
              and {k:v for k,v in order.items() if k!='engine807'} == read(prefix.with_suffix('.trace.json')),
              f'order {i}: calibrated execution evidence mismatch')
        path = prefix.with_suffix('.jsonl')
        changed = 0
        with path.open('rb') as f:
            for k, (line, item) in enumerate(zip(f, batch, strict=True)):
                row = json.loads(line)
                check(row['index'] == k and all(row[key] == v for key,v in item.items()),
                      f'order {i} line {k+1}: ID, language, frame count or PCM mismatch')
                check(row['ok'] and row['eos'] and row['error'] is None and row['text'].strip()
                      and isinstance(row['tokens'],list) and row['tokens']
                      and all(type(t) is int and 0<=t<50257 and t not in suppressed for t in row['tokens']),
                      f'order {i} line {k+1}: failed, empty or invalid output')
                pin = hashlib.sha256(json.dumps([row['tokens'],row['text']]).encode()).digest()
                if i == 0:
                    first.append(pin)
                else:
                    changed += int(pin != first[k])
        elapsed = (order['finish']-order['begin'])/1e9
        check(order['count'] == len(batch) and not order['failed'] and not order['empty']
              and s['start_ns'] <= last <= order['begin'] < order['finish'] <= s['end_ns']
              and math.isclose(duration,order['valid_audio_s']) and math.isclose(elapsed,order['elapsed_s'])
              and math.isclose(duration/elapsed, order['complete_x']), f'order {i}: timing or row count mismatch')
        last = order['finish']
        orders.append(dict(index=i, processing_s=elapsed, processing_x=duration/elapsed,
                           changed_text_or_tokens=changed, fc1_calls=engine['order_calls'],
                           output='dhi/outputs/'+path.name, output_sha256=sha(path)))
    cold = (s['orders'][0]['finish']-s['start_ns'])/1e9
    check(math.isclose(cold,s['orders'][0]['cold_s']) and math.isclose(duration/cold,s['orders'][0]['cold_x']),
          'first order timing mismatch')
    warm = orders[1:]
    return dict(summary_sha256=sha(folder/'summary.json'), probe_sha256=loaded['probe_sha256'],
                calibration_key=s['calibration_key'], audio_s=duration, orders=orders,
                startup_s=(s['ready_ns']-s['start_ns'])/1e9,
                cold_first_order_s=cold, cold_first_order_x=duration/cold,
                warm_x=len(warm)*duration/sum(r['processing_s'] for r in warm) if warm else None)


def run(a, out, state, app, registry, lock_fd):
    env = dict(os.environ, PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH'])
    for key in ('ORDER805','MANIFEST','LABELS','FRONT17_MODE','ENC_ATTN','ENC_CONV','W5_WAIT_MS',
                'F_ATTN','F_FFN','S_ATTN','S_FFN','WHISPER_PREFILL','FRONT17_DEPTH','FRONT17_SYNC'):
        env.pop(key, None)

    def mark(stage):
        state['stage'] = stage
        save(out/'status.json', state)
        print(stage, file=sys.stderr, flush=True)

    def invoke(name, argv):
        mark(name)
        log = out/(name+'.log')
        with log.open('xb') as sink:
            proc = subprocess.run([sys.executable,'-Bu',app/'asr.py',*argv], cwd=out, env=env,
                                  pass_fds=(lock_fd,), stdin=subprocess.DEVNULL, stdout=sink,
                                  stderr=subprocess.STDOUT)
        check(proc.returncode == 0, f'{name} returned {proc.returncode}. See {log.name}.')
        if name != 'inference':
            for line in reversed(log.read_bytes().splitlines()):
                if line.startswith(b'{'):
                    return json.loads(line)
            raise Invalid('Missing CLI receipt in '+log.name)

    reg = a.registered
    if a.model:
        args = ['register','--source',a.model,'--registry',registry]
        if a.languages:
            args.extend(['--languages',*a.languages])
        if a.expect_sha256:
            args.extend(['--expect-sha256',a.expect_sha256])
        if a.expect_id:
            args.extend(['--expect-id',a.expect_id])
        result = invoke('register',args)
        reg = Path(result['root'])
        check(reg == registry/result['model_id'] and reg.name == result['model_id']
              and (not a.languages or sorted(a.languages)==result['languages'])
              and (not a.expect_id or a.expect_id == reg.name)
              and (not a.expect_sha256 or result['verified_source_sha256'] == a.expect_sha256),
              'registration receipt mismatch')
    check(re.fullmatch(MODEL, reg.name), 'DHI requires a compatible merged Large-v3 model.')
    state.update(registered=str(reg),model_id=reg.name)
    mark('bind_inputs')
    from models.whisper.operators import blockers
    card = read(reg/'model.json')
    check(card['model_id']==reg.name, 'model ID mismatch')
    reasons = blockers(card,'fast','910B3')
    check(not reasons, 'DHI unavailable: '+', '.join(reasons))
    langs = sorted(card['spec']['prompts'])
    inputs, jobs = out/'calibration-input.jsonl', out/'order.jsonl'
    candidates = bind(a.calibration_manifest,inputs,langs,jobs=False)
    batch = bind(a.manifest,jobs,langs,jobs=True)
    state.update(rows=len(batch), weights_sha256=card['files']['model.safetensors'], order_sha256=sha(jobs),
                 languages=dict(Counter(d['language'] for d in batch)), unique_pcm=len({r['pcm_sha256'] for r in batch}))
    cal = out/'calibration'
    ident = ['--registered',reg,'--expect-id',reg.name]
    data = invoke('calibration',['prepare-calibration',*ident,'--manifest',inputs,'--run',cal])
    from live812.calibration812 import load
    actual = load(cal/'manifest.jsonl',tuple(langs))
    used = {(x.lang,hashlib.sha256(x.pcm).hexdigest()) for group in
            (actual.parity,actual.warm,actual.fc1) for x in group}
    check(data['prepared_for']==reg.name and data['roles']==ROLES and len(used)==44
          and data['sha256']==actual.digest and used <= {(r['language'],r['pcm_sha256']) for r in candidates},
          'changed calibration inputs')
    used_pcm = {h for _,h in used}
    state.update(calibration_sha256=actual.digest, calibration_overlap_rows=sum(
        r['pcm_sha256'] in used_pcm for r in batch))
    load.cache_clear()
    del actual, candidates
    target = out/'dhi'
    args = ['offline',*ident,'--device','910B3','--offline-policy','fast','--calibration',cal,'--run',target]
    for _ in range(a.repeat_orders):
        args.extend(['--manifest',jobs])
    plan = invoke('files_only', [*args,'--check'])
    check(plan['check']=='files_only' and plan['device_verified'] is plan['calibrated'] is False
          and plan['orders']==a.repeat_orders and plan['profile']=='fast' and plan['route']=='DHI'
          and plan['model_id']==reg.name and plan['weights_sha256']==state['weights_sha256']
          and plan['languages']==langs and plan['frames']==[672,1056,1500]
          and plan['calibration']==data['sha256'] and not target.exists(), 'unexpected native preflight')
    state.update(graph_key=plan['graph_key'])
    save(out/'plan.json',plan)
    if a.check:
        mark('preflight_only')
        return
    start = time.monotonic()
    invoke('inference',args)
    state['worker_wall_s'] = time.monotonic()-start
    mark('verify_outputs')
    check(sha(jobs)==state['order_sha256'],'order changed during execution')
    state.update(inspect_results(target,plan,batch,set(card['spec']['suppress'])))
    mark('completed')


def main(argv=None):
    os.umask(0o077)
    start = time.monotonic()
    a = parse(argv)
    out = None
    state = dict(stage='direct',release='2026.12.26-rc2.1', app_sha256=APP, script_sha256=sha(Path(__file__)),
                 route='DHI', repeat_orders=a.repeat_orders, check_only=a.check, quality_approved=False)
    try:
        app, registry, lock_fd = direct()
        out = paths(a,app,registry)
        state['run'] = str(out)
        run(a,out,state,app,registry,lock_fd)
        state['script_wall_s'] = time.monotonic()-start
        save(out/'result.json',state)
    except (Exception,KeyboardInterrupt) as err:
        state.update(failure=str(err) if isinstance(err,Invalid) else type(err).__name__)
        if out is not None:
            save(out/'status.json',state)
            if not isinstance(err,Invalid):
                import traceback
                with (out/'error.log').open('x') as log:
                    traceback.print_exc(file=log)
        print(json.dumps(state,sort_keys=True))
        return 1
    print(json.dumps(state,sort_keys=True,allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
