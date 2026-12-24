"""Offline runner for the unmodified 730 direct engine. No HTTP server or evaluation data."""
import time
CLOCK = time.monotonic_ns
START = CLOCK()
import argparse
import gc
import json
import os
from pathlib import Path
from queue import SimpleQueue, Empty
import threading
import traceback
import wave

COMPILATION = "730/direct"
RANK = {"en": 0, "pcm": 0, "ha": 1, "ig": 2, "yo": 2}
LIMITS = ((580-6)*320, (980-6)*320, 480000)
POLICIES = ("serial", "fifo", "ranked", "duration")


def write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def header(path, fetch=False):
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as src:
            if (src.getnchannels(), src.getsampwidth(), src.getframerate(), src.getcomptype()) != (1, 2, 16000, "NONE"):
                raise ValueError("wav_format")
            n = src.getnframes()
            pcm = src.readframes(n+1) if fetch and n <= 480000 else None
    elif path.suffix.lower() == ".pcm":
        size = path.stat().st_size
        if size % 2:
            raise ValueError("partial_sample")
        n = size // 2
        pcm = path.read_bytes() if fetch and n <= 480000 else None
    else:
        raise ValueError("unsupported_extension")
    if not 1 <= n <= 480000:
        raise ValueError("outside_1_to_480000_samples")
    if fetch and len(pcm) != n*2:
        raise ValueError("truncated_audio")
    return n, pcm


def ingest(manifest, languages):
    rows, tasks = [], []
    with manifest.open("rb") as f:
        for i, line in enumerate(f):
            r = dict(index=i, request_id=None, language=None, samples=0, ok=False,
                     error="not_submitted", text="", tokens=[], eos=False)
            rows.append(r)
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("invalid_row")
                rid, lang, name = (item[k] for k in ("request_id", "language", "path"))
                if not all(isinstance(v, str) and v for v in (rid, lang, name)):
                    raise ValueError("invalid_fields")
                r.update(request_id=rid, language=lang)
                path = manifest.parent / name
                r["samples"] = header(path)[0]
                if lang not in languages:
                    raise ValueError("unsupported_language")
                tasks.append((r, path))
            except (OSError, EOFError, KeyError, TypeError, wave.Error, ValueError) as exc:
                r["error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    if not rows:
        raise ValueError("empty_order")
    return rows, tasks


def plan(tasks, policy):
    if policy not in POLICIES:
        raise ValueError(policy)
    def priority(t):
        row = t[0]
        n = row["samples"]
        band = sum(n > b for b in LIMITS)
        return -band, -RANK.get(row["language"], 0), -n
    if policy == "ranked":
        return sorted(tasks, key=priority)
    if policy == "duration":
        return sorted(tasks, key=lambda t: -t[0]["samples"])
    return tasks


def execute(broker, tasks, depth, halt):
    """One owner ingress, five shared workers; sustained fill, no admission timer."""
    tasks = iter(tasks)
    pending, done, records = {}, SimpleQueue(), []
    exhausted = False
    while not exhausted or pending:
        while not exhausted and len(pending) < depth:
            if halt.is_set():
                exhausted = True
                break
            try:
                row, path = next(tasks)
            except StopIteration:
                exhausted = True
                break
            try:
                n, pcm = header(path, True)
                if n != row["samples"]:
                    raise ValueError("length_changed")
            except (OSError, EOFError, ValueError, wave.Error) as exc:
                row["error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
                continue
            submitted = CLOCK()
            status, fut = broker.owners[0].submit(pcm, row["language"], row["request_id"])
            if status:
                row["error"] = fut
                continue
            pending[fut] = (row, submitted)
            fut.add_done_callback(done.put)
        if not pending:
            break
        try:
            fut = done.get(timeout=.5)
        except Empty:
            if halt.is_set():
                for row, _ in pending.values():
                    row["error"] = "owner_stopped"
                break
            continue
        row, sent = pending.pop(fut)
        code, why, value, accepted, start, end = fut.result()
        row.update(value)
        row.update(ok=code == 200 and row["eos"] and why is None, error=why)
        records.append([row["index"], sent, accepted, start, end, CLOCK(), code])
    return records


def process(broker, cfg, manifest, policy, outputs, idx, halt, start_ns):
    begin = CLOCK()
    rows, tasks = ingest(manifest, cfg["languages"])
    tasks = plan(tasks, policy)
    scheduled = CLOCK()
    prepared = broker.prep.count
    depth = 1 if policy == "serial" else 7
    trace = execute(broker, tasks, depth, halt)
    last = CLOCK()
    with (outputs / ("%03d.jsonl" % idx)).open("x", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    finish = CLOCK()
    seconds = (finish - begin)/1e9
    success = [r for r in rows if r["ok"]]
    failed = len(rows)-len(success)
    effective = sum(r["samples"] for r in success)/16000
    result = dict(number=idx, policy=policy, count=len(rows), failed=failed, depth=depth,
                  sample_count=sum(r["samples"] for r in rows), success_samples=sum(r["samples"] for r in success),
                  tokens=sum(len(r["tokens"]) for r in success), empty=sum(not r["text"].strip() for r in success),
                  no_eos=sum(r["error"] == "no_eos" for r in rows),
                  begin=begin, scheduled=scheduled, last_received=last, finish=finish, elapsed_s=seconds,
                  prepared_ahead=broker.prep.count-prepared, all_complete=not failed,
                  valid_audio_s=effective, effective_x=effective/seconds, complete_x=effective/seconds if not failed else None)
    if idx == 0:
        cold = (finish-start_ns)/1e9
        result.update(cold_s=cold, cold_x=effective/cold if not failed else None)
    write(outputs / ("%03d.trace.json" % idx), dict(fields=["index","submit","accepted","start","end","collect","code"],
                                                   rows=trace, summary=result))
    print("ORDER", idx, policy, len(rows), "errors", failed, "x", round(effective/seconds, 3), flush=True)
    return result


def run_orders(orders, model, weights, root, start_ns=START):
    """Single-process CLI lifecycle. All model/graph construction belongs to serve275."""
    import serve275 as service
    orders = [(Path(path).resolve(strict=True), policy) for path, policy in orders]
    if not orders or any(policy not in POLICIES for _, policy in orders):
        raise ValueError("orders")
    report = dict(engine=COMPILATION, model=model, start_ns=start_ns, orders=[], stopped_cleanly=False,
                  quality_approved=False, research_only=True)
    def offline(web, cfg, run, load, ports, active, producer, halt, *, nd=False, prime=False):
        from router191 import Broker
        from prime337 import prime as warm
        from profile616 import setup_worker
        from ahead649 import Front
        from policy730 import evidence730
        import torch
        if nd or active != 5 or not prime:
            raise RuntimeError("direct profile")
        owners = [web.Owner(cfg) for _ in range(2)]
        for i, o in enumerate(owners):
            o.lane = i
        broker = Broker(owners)
        broker.history, broker.events = service.Tally(), service.Tally()
        stages = [threading.Event() for _ in range(active)]
        errors, workers = [], []
        def worker(i, lane):
            try:
                with lane.serve() as live:
                    if live.metadata["mode"] != cfg["mode"] or not set(cfg["languages"]) <= set(live.metadata["languages"]):
                        raise RuntimeError("model profile mismatch")
                    setup_worker(live._engine)
                    orig = live._engine.fe
                    live._engine.fe = Front(orig.orig)
                    if i == 0:
                        broker.prep.front = orig
                        broker.prep.enabled = True
                    stages[i].set()
                    broker.work(i, live, web, halt)
            except BaseException as exc:
                traceback.print_exc()
                errors.append(type(exc).__name__)
            finally:
                halt.set()
                stages[i].set()
        outputs = run / "outputs"
        outputs.mkdir()
        frozen = False
        report["load_begin"] = CLOCK()
        try:
            with load() as (lanes, diag):
                slots = [l.backend._slot for l in lanes]
                setattr(broker, "rows"+producer, slots)
                setattr(broker, "switches"+producer, [])
                for s in slots:
                    setattr(s, "audit"+producer, service.Tally())
                try:
                    for i, lane in enumerate(lanes):
                        t = threading.Thread(target=worker, args=(i, lane), name=f"offline{i}")
                        t.start()
                        workers.append(t)
                        if not stages[i].wait(90) or halt.is_set():
                            raise RuntimeError("worker setup failed")
                    broker.switch("offline", "fifth", "F")
                    report["direct"] = evidence730(lanes)
                    report["priming"] = warm(broker, active)
                    for s in slots:
                        s.mix389 = True
                    gc.collect(2)
                    gc.freeze()
                    frozen = True
                    for o in owners:
                        o.accepting = True
                    import model_runtime
                    if model_runtime.is_registered(model): report.update(model_runtime.get(model).evidence())
                    report["ready_ns"] = CLOCK()
                    print("OFFLINE_READY", model, flush=True)
                    for i, (path, policy) in enumerate(orders):
                        if halt.is_set():
                            break
                        report["orders"].append(process(broker, cfg, path, policy, outputs, i, halt, start_ns))
                    report["memory_bytes"] = dict(allocated=torch.npu.memory_allocated(),
                        reserved=torch.npu.memory_reserved(), peak_allocated=torch.npu.max_memory_allocated(),
                        peak_reserved=torch.npu.max_memory_reserved(), free=torch.npu.mem_get_info()[0])
                finally:
                    try:
                        drained = service.drain(broker, 35)
                    finally:
                        broker.retire()
                        for t in workers:
                            t.join()
                        if frozen:
                            gc.unfreeze()
                    report.update(errors=errors, broker_failed=broker.failed, drained=drained,
                                  handled=broker.history.n, by_slot=[getattr(s,"audit"+producer).n for s in slots])
                if not drained or errors or broker.failed or len(report["orders"]) != len(orders):
                    raise RuntimeError("offline incomplete")
            web.save(run / "engine.json", diag)
            report["stopped_cleanly"] = True
        finally:
            report["exit_ns"] = CLOCK()
            write(run / "summary.json", report)

    options = argparse.Namespace(model=model, weights=Path(weights), run=Path(root), mode="joint",
        profile="ready", encoder_fc1="direct", encoder_scratch="reuse", active=5, prime_workers=True,
        prepare_queued=True, reserve_next=True, startup="slim", pipeline=None, reduction=None,
        encoder=None, late_nd=False, ports=[0, 0])
    original = service.joint
    try:
        service.joint = offline
        service.main(options)
    finally:
        service.joint = original
    return 0 if report["stopped_cleanly"] and all(not r["failed"] for r in report["orders"]) else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("naijavox","large-v3"), default="naijavox")
    p.add_argument("--weights", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--policy", choices=POLICIES, default="ranked")
    a = p.parse_args()
    raise SystemExit(run_orders([(a.manifest,a.policy)], a.model, a.weights, a.run))
