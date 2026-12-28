#!/usr/bin/env python3
"""Keep the RC2.1 registered Large-v3 DHI process warm between local WAV orders.

Use: bash ascendvox.sh direct python -- ./native_dhi_queue.py --help
After the first --manifest, send one absolute UTF-8 manifest path per line on stdin.
Read stdout continuously for JSON acknowledgements. Close stdin to finish.
"""
from __future__ import annotations

import os
import sys
import time
import argparse

# Same clock boundary as asr.py. The optional controller measures launch too.
CLOCK = time.monotonic_ns
START = CLOCK()

import hashlib
import json
from pathlib import Path
import select
import signal
import traceback

APP = 'ee5a06221b86c1ad5958473de37f17712c769d4de3680a13f8bf8ef344438fb6'
KIT = '8e33804a100414143b174cabf282f49a492235c960ce23966f254bf745ff1194'


class Invalid(Exception):
    """A short, public diagnostic code. Never include input data."""


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def line(data):
    return (json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(',', ':'))+'\n').encode()


def direct():
    # Keep the launcher lock throughout this process. No subprocess or second owner.
    base = Path(sys.prefix).resolve().parent
    app = base/'app'
    registry = base.parent.parent/'models'
    check(__debug__ and sys.version_info[:2] == (3, 11) and sys.flags.safe_path
          and sys.dont_write_bytecode and sys.prefix != sys.base_prefix
          and Path(sys.executable)==base/'python/bin/python'
          and os.environ.get('PYTHONPATH') == str(app)
          and os.environ.get('WHISPER_REGISTRY') == str(registry)
          and os.environ.get('ASCENDVOX_RELEASE_SHA256') == KIT
          and sha(app/'SHA256SUMS') == APP, 'use_rc21_direct_python')
    lock = (registry.parent/'control.lock').stat()
    for name in os.listdir('/proc/self/fd'):
        try:
            if os.path.samestat(os.fstat(int(name)), lock):
                return app
        except OSError:
            pass
    raise Invalid('missing_direct_control_lock')


def arguments():
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--registered', type=Path, required=True, help='existing registered model folder')
    p.add_argument('--expect-id', required=True, help='full registered Large-v3 model ID')
    p.add_argument('--calibration', type=Path, required=True, help='prepared startup WAV folder')
    p.add_argument('--manifest', type=Path, required=True, help='first JSONL order, at least ten WAVs')
    p.add_argument('--run', type=Path, required=True, help='new private session folder')
    p.add_argument('--idle-seconds', type=int, default=300,
                   help='positive maximum wait after each acknowledgement, default 300')
    a = p.parse_args()
    if a.idle_seconds < 1:
        p.error('--idle-seconds must be positive')
    return a


class Session:
    def __init__(self, args, events, channel):
        self.args = args
        self.events = events
        self.channel = channel
        self.live = args.run/'dhi'
        self.sent = 0
        self.receipts = []
        self.wait_ns = 0
        self.startup = {}
        self.stop = self.broken = 0
        self.reason = None
        self.ready = None
        self.partial = bytearray()

    def request_stop(self, sig, _frame):
        self.stop = sig

    def notify(self, event, **fields):
        packet = line(dict(event=event, **fields))
        self.events.write(packet)
        self.events.flush()
        if self.broken:
            return
        # Hold an authoritative local copy even if the producer stops reading.
        try:
            output = select.poll()
            output.register(self.channel, select.POLLOUT)
            if not output.poll(2000) or os.write(self.channel, packet) != len(packet):
                self.broken = 1
        except OSError:
            self.broken = 1

    def next_path(self):
        since = CLOCK()
        deadline = since + self.args.idle_seconds*10**9
        poll = select.poll()
        poll.register(0, select.POLLIN)
        try:
            while not self.stop and not self.broken:
                if b'\n' in self.partial:
                    raw, _, rest = self.partial.partition(b'\n')
                    self.partial = rest
                    check(0 < len(raw) <= 4096, 'invalid_manifest_line')
                    try:
                        name = raw.removesuffix(b'\r').decode('utf-8')
                    except UnicodeDecodeError:
                        raise Invalid('invalid_manifest_utf8') from None
                    check(name.startswith('/') and '\x00' not in name, 'absolute_manifest_required')
                    return Path(name)
                check(len(self.partial) <= 4096, 'invalid_manifest_line')
                remaining = deadline - CLOCK()
                if remaining <= 0:
                    check(not self.partial, 'partial_manifest_timeout')
                    self.reason = 'idle'
                    return None
                if not poll.poll(min(200, 1 + remaining//10**6)):
                    continue
                chunk = os.read(0, 4096)
                if not chunk:
                    check(not self.partial, 'unterminated_manifest_line')
                    self.reason = 'eof'
                    return None
                self.partial.extend(chunk)
        finally:
            self.wait_ns += CLOCK()-since
        return None

    def commit(self, idx, path, pin):
        # The native worker finishes all three files before requesting
        # another manifest. Report failed rows without calling them complete.
        base = self.live/'outputs'/f'{idx:03d}'
        trace = read(base.with_suffix('.trace.json'))
        engine = read(base.with_suffix('.engine.json'))
        check(sha(path)==pin, 'manifest_changed')
        count, failed = trace['count'], trace['failed']
        check(engine['choice']=='DHI' and count>0 and 0<=failed<=count
              and trace['begin']<trace['finish']
              and (trace['finish']-trace['begin'])/1e9==trace['elapsed_s'],
              'native_receipt_mismatch')
        # Invalid WAV rows can leave only B1 fallback work. Keep such orders
        # visible and unsuccessful, including all non-empty partial output.
        calls = engine['order_calls']
        ok = failed==0 and trace['empty']==0 and calls>0
        receipt = dict(index=idx, manifest_sha256=pin, output_sha256=sha(base.with_suffix('.jsonl')),
                       count=count, failed=failed, empty=trace['empty'], fc1_calls=calls,
                       processing_s=trace['elapsed_s'], complete_x=trace['complete_x'] if ok else None,
                       state='complete' if ok else 'incomplete')
        if idx==0:
            receipt['cold_s'] = trace['cold_s']
        self.receipts.append(receipt)
        self.notify('order', **receipt)

    def reject(self, exc):
        self.reason = str(exc) if isinstance(exc, Invalid) else 'manifest_input_error'
        self.notify('rejected', index=self.sent, reason=self.reason)

    def orders(self, first, owner):
        from fast807 import eligible
        self.ready = ready = read(self.live/'performance-ready.json')
        check(ready['native_ready'] is True and ready['profile']=='fast' and ready['route']=='DHI'
              and ready['model_id']==self.args.expect_id==owner.key
              and ready['weights_sha256']==owner.sha and ready['calibration_inputs']==owner.data.digest
              and ready['calibration_key']==owner.result['calibration_key'], 'owner_mismatch')
        self.notify('ready', route='DHI', calibration_key=ready['calibration_key'])
        path = first
        while path is not None:
            if self.broken or self.stop:
                break
            try:
                check(path.is_file(), 'missing_manifest')
                path = path.resolve(strict=True)
                pin = sha(path)
                check(self.sent or pin==self.first_pin, 'first_manifest_changed')
                check(eligible([path], owner.key, owner.langs), 'need_ten_registered_wavs')
            except (Invalid, OSError) as exc:
                self.reject(exc)
                return
            if self.stop:
                break
            idx = self.sent
            self.sent += 1
            self.notify('accepted', index=idx, manifest_sha256=pin)
            yield path
            self.commit(idx, path, pin)
            try:
                path = self.next_path()
            except (Invalid, OSError) as exc:
                self.reject(exc)
                return

    def timed(self, name, fn):
        # Observe existing call boundaries. No extra synchronization.
        def observe(*args, **kwargs):
            begin = CLOCK()
            result = fn(*args, **kwargs)
            self.startup[name] = (CLOCK()-begin)/1e9
            return result
        return observe

    def invoke(self):
        import model_cli
        import registered_rank as rank
        original = rank.run_registered
        args = self.args
        self.first_pin = sha(args.manifest)

        def stream(batch, bound, initial, started):
            check(list(initial)==[args.manifest] and bound.run==self.live and started==START,
                  'unexpected_owner_request')
            boot = batch.boot39
            with rank._bindings(boot, device=self.timed('device', boot.device),
                                warm=self.timed('warm', boot.warm)), rank._bindings(
                                    bound.ctx, load_model=self.timed('load_model', bound.ctx.load_model)):
                return original(batch, bound, self.orders(args.manifest, bound), started)

        # Supply an iterable to the isolated native loop. Preserve the original
        # construction, model checks, per-order clock and final sync.
        argv = ['offline', '--registered', str(args.registered), '--expect-id', args.expect_id,
                '--calibration', str(args.calibration), '--offline-policy', 'fast',
                '--manifest', str(args.manifest), '--run', str(self.live)]
        with rank._bindings(rank, run_registered=stream), rank._bindings(
                model_cli, verify=self.timed('verify', model_cli.verify)):
            return model_cli.cli(argv, START)

    def complete(self, rc):
        summary = read(self.live/'summary.json')
        check(rc in (0, 2) and summary['stopped_cleanly'] is True and self.ready
              and summary['model']==self.args.expect_id and summary['start_ns']==START
              and summary['calibration_key']==self.ready['calibration_key']
              and len(summary['orders'])==self.sent==len(self.receipts), 'unfinished_session')
        for actual, expected in zip(summary['orders'], self.receipts, strict=True):
            check(actual['elapsed_s']==expected['processing_s'] and actual['count']==expected['count']
                  and actual['failed']==expected['failed'] and actual['empty']==expected['empty']
                  and actual['engine807']['order_calls']==expected['fc1_calls'], 'order_mismatch')
        fit = read(self.live/'performance-calibration.json')
        self.startup['fit'] = fit['elapsed_s']
        self.startup['remaining'] = summary['ready_s']-sum(self.startup.values())
        return dict(startup_s=summary['ready_s'], startup_parts_s=self.startup,
                    through_exit_s=(summary['end_ns']-START)/1e9,
                    native_exit=rc, summary_sha256=sha(self.live/'summary.json'))

    def run(self):
        timing = {}
        try:
            timing = self.complete(self.invoke())
            code = 2 if timing['native_exit'] or any(o['state']!='complete' for o in self.receipts) else 0
            if self.stop:
                code, self.reason = 128+int(self.stop), 'signal'
            elif self.broken:
                code, self.reason = 1, 'output_disconnected'
            elif self.reason not in ('eof','idle'):
                code = 1
                check(self.reason, 'unexpected_return')
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            code = 1
            self.reason = str(exc) if isinstance(exc, Invalid) else 'worker_or_input_error'
        result = dict(exit_code=code, reason=self.reason, submitted=self.sent, reported=len(self.receipts),
                      incomplete_orders=sum(o['state']!='complete' for o in self.receipts),
                      stdin_wait_s=self.wait_ns/1e9, quality_approved=False, **timing)
        # The final local receipt is authoritative even after the reader closes.
        with (self.args.run/'result.json').open('xb') as out:
            out.write(line(result))
        self.notify('exit', **result)
        return code


def main():
    args = arguments()
    os.umask(0o077)
    try:
        app = direct()
        for key in ('registered','calibration','manifest'):
            setattr(args,key,getattr(args,key).resolve(strict=True))
        check(args.manifest.is_file() and args.registered.name==args.expect_id, 'check_input_paths_and_id')
        check(not args.run.is_symlink(), 'fresh_session_required')
        args.run = args.run.resolve()
        check(not any(args.run.is_relative_to(p) for p in (args.registered,args.calibration,app.parent)),
              'separate_session_required')
        args.run.mkdir(mode=0o700,parents=True,exist_ok=False)
        channel = os.dup(1)
        with (args.run/'worker.log').open('xb') as log, (args.run/'events.jsonl').open('xb') as events:
            # Capture native diagnostics, including C extensions, away from the protocol.
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            session = Session(args, events, channel)
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, session.request_stop)
            return session.run()
    except (Invalid, OSError) as exc:
        reason = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
        print('DHI startup failed:', reason, file=sys.stderr)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
