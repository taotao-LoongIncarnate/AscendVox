"""Measure independent recording clocks across one or two dedicated local eager processes.

This diagnostic never starts a listener, selects an accelerator or reports certified capacity.
Run drains the listed fresh owners. Review checks the archived results without any socket access.
"""
import argparse
from contextlib import closing
import http.client
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import replay_online as client
import audit_online_tail as audit
from model_shape import canonical, digest, emit, identity, load, require
from whisper_eval.plan import new_dir

SCHEMA = "whisper-owner-pool-screen-v1"
WAITING_PCM = "least-active-waiting-pcm"
ROUTING = ("lane", "paired-lane", "least-active", WAITING_PCM)


def routes(owners, count, device):
    require(1 <= len(owners) <= 2 and type(count) is int and 2 <= count <= 128
            and count % (2 * len(owners)) == 0, "use an equal number of clients per listener")
    ports = [p for o in owners for p in o["ports"]]
    require(len(set(ports)) == len(ports) == 2*len(owners) and
            all(type(p) is int and 1 <= p <= 65535 for p in ports), "listener ports overlap")
    if device == "910B3":
        require(len({o["pid"] for o in owners}) == len(owners)
                and all("warmup" in o for o in owners), "expected distinct warmed device processes")
    for o in owners:
        require(all(identity(o[k]) == identity(owners[0][k]) for k in
                    ("model","mode","bound_model","execution_plan","languages","queue_capacity",
                     "queue_timeout_ms","batch_size","batch_wait_ms"))
                and ("warmup" in o) == ("warmup" in owners[0])
                and o["mode"] == "eager" and o["execution_plan"]["device"] == device
                and "batch_trace" not in o["execution_plan"],
                "different owner settings or model")
    return [(k//2) % len(owners) for k in range(count)]


class Router:
    """Choose at dispatch using only previously sent, as-yet-unreturned calls."""
    def __init__(self, owners, plan, events):
        self.owners = owners
        self.events = events
        self.fixed = plan["owner_by_lane"]
        self.dynamic = plan["routing"] in ("least-active", WAITING_PCM)
        self.pcm = plan["routing"] == WAITING_PCM
        self.lock = threading.Lock()
        self.active = [0,0]
        self.open = {}
        for event in events:
            event["owner_index"] = self.fixed[event["lane"]]

    def lighter_queue(self, preferred):
        # A width-one owner may already be executing its oldest pending call.
        # Dict insertion order is the dispatch order under the same lock.
        seen = [False, False]
        samples = [0, 0]
        for index, target in self.open.items():
            if seen[target]:
                samples[target] += self.events[index]["samples"]
            seen[target] = True
        other = 1 - preferred
        return other if samples[other] < samples[preferred] else preferred

    def start(self, index, epoch, clock):
        with self.lock:
            event = self.events[index]
            preferred = self.fixed[event["lane"]]
            other = 1 - preferred
            require(index not in self.open, "request already in flight")
            target = other if self.dynamic and self.active[other] < self.active[preferred] else preferred
            if self.pcm and self.active[0] == self.active[1] > 1:
                target = self.lighter_queue(preferred)
            self.open[index] = event["owner_index"] = target
            self.active[target] += 1
            return target,clock()-epoch

    def finish(self, index, epoch, clock):
        with self.lock:
            target = self.open.pop(index)
            self.active[target] -= 1
            return self.owners[target],clock()-epoch


def check_routes(plan, events):
    """Replay routing from observed send/response clocks, never from future audio lengths."""
    policy = plan.get("routing", "lane")
    require(policy in ROUTING, "unrecognized routing")
    dynamic = policy in ("least-active", WAITING_PCM)
    waiting = [[], []] if policy == WAITING_PCM else None
    timeline = []
    for index,event in enumerate(events):
        owner = event["owner_index"]
        preferred = plan["owner_by_lane"][event["lane"]]
        require(type(owner) is int and owner in (0,1), "invalid owner")
        if not dynamic or event["sent_ms"] is None:
            require(owner == preferred, "changed owner assignment")
        else:
            require(event["end_ms"] is not None and event["end_ms"] > event["sent_ms"],
                    "incomplete routing receipt")
            timeline.extend(((event["sent_ms"],1,index),(event["end_ms"],-1,index)))
    pending = [0,0]
    previous = None
    for timestamp,change,index in sorted(timeline):
        require(timestamp!=previous, "cannot reconstruct simultaneous routing clocks")
        previous = timestamp
        event = events[index]
        owner = event["owner_index"]
        if change==1:
            a,b = pending
            expected = plan["owner_by_lane"][event["lane"]] if a==b else int(a>b)
            if waiting is not None:
                if a == b > 1:
                    left, right = (sum(events[k]["samples"] for k in queue[1:]) for queue in waiting)
                    if left != right:
                        expected = int(left > right)
                require(type(event["samples"]) is int and event["samples"] > 0, "invalid PCM length")
                waiting[owner].append(index)
            require(owner == expected, "different routing decision")
        elif waiting is not None:
            waiting[owner].remove(index)
        pending[owner] += change
        require(pending[owner]>=0, "owner completion before request")
    require(pending==[0,0], "routing did not drain")


def serial_binding(root, size, device, build):
    """Bind the exact single-row reference, even when other executions decode identically."""
    files = audit.reference_files(root)
    require(all(f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(root.resolve())
                for f in files), "incomplete serial reference")
    reference = load(root / "summary.json")
    meta = load(root / "metadata.json")
    plan = meta["execution_plan"]
    require(len(reference["orders"]) == 1 and type(reference["calls"]) is int
            and reference["calls"] == size and identity(reference["physical_widths"]) == identity({"1": size})
            and identity(reference["orders"][0]["count"]) == identity(size)
            and plan["engine"] == "eager" and plan["device"] == device
            and type(plan.get("batch_size", 1)) is int and plan.get("batch_size", 1) == 1
            and plan["graph_key"] == identity({k:v for k,v in plan.items() if k != "graph_key"})
            and meta["runtime"]["code_sha256"] == build["build_sha256"],
            "expected one serial eager order from the same runtime and device")
    return identity([digest(f) for f in files])


def condition(args, owners, stage):
    require(type(args.deadline_ms) is int and 1 <= args.deadline_ms <= 86400000, "invalid deadline")
    by_lane = routes(owners, args.clients, args.device)
    model = args.expect_id
    require(client.SAFE_ID.fullmatch(model) and owners[0]["model"] == model,
            "different registration")
    pin = digest(args.manifest)
    languages = owners[0]["languages"]
    signed = client.inputs(args.manifest, languages)
    rows, tasks = client.ingest(args.manifest, languages)
    require(len({r[1] for r in signed}) == len(signed) == len(rows) == len(tasks)
            and len({r[-1] for r in signed}) == len(signed)
            and all(tuple(row[k] for k in ("index","request_id","language","samples")) == ref[:4]
                    for (row, _), ref in zip(tasks, signed, strict=True)), "different input order or repeated PCM")
    build = audit.recorded(stage)
    serial = serial_binding(args.reference, len(signed), args.device, build)
    baseline, cal = client.reference(args.reference, owners[0], signed)
    require(cal is None and pin == digest(args.manifest), "use a pinned uncalibrated reference and input")
    events = client.audio_schedule(signed, args.clients, args.audio_seconds, args.window_seconds,
                                   "independent", args.arrival_seed)
    require(serial == serial_binding(args.reference, len(signed), args.device, build),
            "changed reference during validation")
    runner = stage / "tools/probe_whisper_pool.py"
    require(runner.is_file() and not runner.is_symlink(), "missing measured pool tool")
    plan = dict(schema=SCHEMA, model=model, device=args.device, driver="threads",
                builds=build, runner_sha256=digest(runner), ordered_owners=[identity(o) for o in owners],
                execution_plan_sha256=identity(owners[0]["execution_plan"]), owner_by_lane=by_lane,
                serial_sha256=serial, reference_sha256=identity(baseline), validation_digest=identity(signed), manifest_sha256=pin,
                clients=args.clients, audio_seconds=args.audio_seconds, window_seconds=args.window_seconds,
                deadline_ms=args.deadline_ms, planned=len(events),
                **client.arrival_binding(events, "independent", args.arrival_seed))
    policy=getattr(args,"routing","lane")
    require(policy in ROUTING, "unrecognized routing")
    if policy!="lane":
        require(len(owners)==2, "two independent owners required")
        if policy == WAITING_PCM:
            require(all(type(o["batch_size"]) is int and o["batch_size"] == 1 for o in owners),
                    "waiting PCM requires width-one owners")
            require(0 < runner.stat().st_size <= 4 << 20 and WAITING_PCM.encode() in runner.read_bytes(),
                    "measurement build lacks waiting PCM routing")
        plan.update(routing=policy,connections_per_lane=2)
    return plan, signed, tasks, baseline, events


def group(events, index):
    return [e for e in events if e["owner_index"] == index]


def result(plan, events, owners):
    windows = client.audio_windows(events, plan["clients"], plan["audio_seconds"],
                                   plan["window_seconds"], plan["deadline_ms"])
    total = client.metrics(events)
    parts = []
    for i, data in enumerate(owners):
        rows = group(events, i)
        parts.append(dict(counts=client.metrics(rows), execution=data,
                          listeners=[client.metrics([e for e in rows if e["side"] == s]) for s in (0,1)]))
    return dict(schema=SCHEMA, plan_sha256=identity(plan), events_sha256=identity(events),
                diagnostics_only=True, physical_isolation_verified=False, capacity_claim=False,
                total=total, owners=parts, audio_clock=windows, matches_all_checks=(
                    total["failed"] == 0 and windows["passed"] and
                    all(not e.get("changed",True) for e in events)),
                late=sum(e["error"] is None and e["end_ms"]-e["due_ms"] > plan["deadline_ms"] for e in events),
                changed=sum(e.get("changed",False) for e in events))


def run(args):
    require(args.stop and client.SAFE_ID.fullmatch(args.expect_id), "check dedicated owners, --stop and model")
    owners = [client.owner(d, args.expect_id, args.device, "eager") for d in args.owner]
    plan, signed, tasks, baseline, events = condition(args, owners, ROOT)
    out = new_dir(args.output, args.manifest, args.reference, *args.owner)
    # Only assume responsibility after checking all owners and the proposed run.
    try:
        emit(out / "plan.json", plan)
        by_lane = plan["owner_by_lane"]
        router=Router(owners,plan,events) if "routing" in plan else None
        signatures = client.replay(owners[0], signed, tasks, events, args.clients, 60,
                                   lane_owners=[owners[k] for k in by_lane],routing=router)
        for event, signature in zip(events, signatures, strict=True):
            if router is None:
                event["owner_index"]=by_lane[event["lane"]]
            event["signature"]=signature
            if event["error"] is None:
                require(signature is not None, "missing reply signature")
                event["changed"] = signature != baseline[event["index"]]
        check_routes(plan,events)
        # Keep work off the measured path, including the trace write.
        client.audio_windows(events, args.clients, args.audio_seconds, args.window_seconds, args.deadline_ms)
        with (out / "events.jsonl").open("xb") as f:
            for event in events:
                f.write(canonical(event) + b"\n")
    finally:
        details = close_owners(args, owners, events)
    require(digest(args.manifest) == plan["manifest_sha256"]
            and client.inputs(args.manifest, owners[0]["languages"]) == signed
            and serial_binding(args.reference, len(signed), args.device, plan["builds"]) == plan["serial_sha256"],
            "changed input or reference")
    summary = result(plan, events, details)
    emit(out / "summary.json", summary)
    return summary


def close_owners(args, owners, events):
    """Verify health first. An earlier failure must not leave other dedicated owners running."""
    errors, details = [], []
    for i, (d, ready) in enumerate(zip(args.owner, owners, strict=True)):
        try:
            require(client.owner(d, args.expect_id, args.device, "eager") == ready, "changed service")
            for port in ready["ports"]:
                with closing(http.client.HTTPConnection(client.HOST, port, timeout=30)) as conn:
                    client.health(conn, ready, 30)
        except Exception as exc:
            errors.append((i, "health", type(exc).__name__))
    for i, (d, ready) in enumerate(zip(args.owner, owners, strict=True)):
        try:
            require(client.owner(d, args.expect_id, args.device, "eager") == ready,
                    "will not stop a different owner")
            item = dict(accounting="matched")
            rows = [e for e in events if e.get("owner_index") == i]
            widths, _ = client.drain(d, ready, rows, 120, details=item)
            item["drain"]["verified_ms"] = (time.monotonic_ns()-item["drain"]["stop_ns"])/1e6
            item.update(physical_widths=widths, final_sha256=digest(d/"exit.json"))
            details.append(item)
        except Exception as exc:
            errors.append((i, "drain", type(exc).__name__))
    require(not errors, f"owner lifecycle checks failed {errors}")
    return details


def owner_review(folder, ready, result_item, events, build, key, reference):
    """Reconcile one owner's part of a common clock with its own complete lifecycle."""
    plan = dict(schema=1, model_id=key, device=ready["execution_plan"]["device"], engine="eager",
                owner_pid=ready["pid"], driver="threads", traffic="continuous_audio",
                reference=True, stop=True, interval_ms=0, repeats=None, calibration_sha256=None,
                reference_calibration_sha256=None, build_sha256=build["build_sha256"],
                tool_sha256=build["tool_sha256"], cache_key=ready["bound_model"]["cache_key"],
                eager_frontend=ready["execution_plan"]["eager_frontend"], require_prefetch=False,
                configured_width=ready["batch_size"], queue_capacity=ready["queue_capacity"],
                batch_wait_ms=ready["batch_wait_ms"], queue_timeout_ms=ready["queue_timeout_ms"])
    if "warmup" in ready:
        plan.update(warmup=ready["warmup"], startup_ms=(ready["ready_ns"]-ready["start_ns"])/1e6)
    _, final, _ = audit.binding(folder, plan, result_item, key, build)
    require(result_item["final_sha256"] == digest(folder/"exit.json")
            and identity(result_item["frontend"]) == identity(final["frontend"]), "changed service shutdown")
    audit.check_physical_timing(final, events, result_item, pool=True)
    counts = final["counts"]
    client.reconcile(counts, events)
    widths = {k[6:]: n for k, n in counts.items() if k.startswith("batch_") and n}
    require(identity(widths) == identity(final["physical_widths"]) == identity(result_item["physical_widths"])
            and set(widths) <= {str(i+1) for i in range(ready["batch_size"])}
            and sum(widths.values()) == counts.get("batches", 0)
            and sum(int(w)*n for w,n in widths.items()) == counts.get("backend_rows", 0)
            == final["calls"] == counts.get("200", 0) + counts.get("422", 0), "changed physical batch work")
    if plan["eager_frontend"].endswith("prefetch"):
        require(result_item["prefetch"] == {k[9:]:v for k,v in counts.items() if k.startswith("prefetch_")},
                "prefetch changed")
    proof = "different" if any(e.get("changed") for e in events) else "matched_delivered"
    return audit.service_work(final, events, reference, proof)


def review(args):
    path = args.replay
    owners = [load(folder / "ready.json") for folder in args.owner]
    plan, _, _, baseline, schedule = condition(args, owners, args.recorded_stage)
    require(identity(load(path / "plan.json")) == identity(plan), "wrong schedule or build")
    events = audit.read_events(path / "events.jsonl", schedule)
    check_routes(plan,events)
    for event in events:
        sig = event["signature"]
        require((event["error"] is not None and sig is None) or
                (event["error"] is None and audit.HASH.fullmatch(sig)
                 and event["changed"] == (sig != baseline[event["index"]])), "changed reply or failure")
    summary = load(path / "summary.json")
    details = [item["execution"] for item in summary["owners"]]
    observed = identity(events)
    recomputed = result(plan, events, details)
    require(observed == identity(events) and identity(recomputed) == identity(summary),
            "changed window, event, trace or result")
    work = [owner_review(folder, ready, item, group(events, i), plan["builds"], args.expect_id, args.reference)
            for i,(folder,ready,item) in enumerate(zip(args.owner,owners,details,strict=True))]
    end_ms = max(e["end_ms"] or 0 for e in events)
    require(min(row["drain"]["stop_ns"] for row in details) - max(o["ready_ns"] for o in owners) >= end_ms*1e6,
            "no common service lifetime")
    out = new_dir(args.output, path, args.manifest, args.reference, args.recorded_stage, *args.owner)
    emit(out / "review.json", dict(summary_sha256=identity(recomputed), owner_work=work, **recomputed))
    return recomputed


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "review"):
        p = mode.add_parser(name, allow_abbrev=False)
        p.add_argument("--owner", action="append", type=Path, required=True)
        p.add_argument("--routing",choices=ROUTING,default="lane",
                       help="fixed or least outstanding, optionally breaking ties by estimated waiting PCM at width 1")
        p.add_argument("--device", choices=("cpu", "910B3"), required=True)
        p.add_argument("--expect-id", required=True)
        for option in ("manifest", "reference", "output"):
            p.add_argument("--" + option, type=Path, required=True)
        for flag in ("clients","audio-seconds","window-seconds","deadline-ms","arrival-seed"):
            p.add_argument("--" + flag, type=int, required=True)
        if name == "run":
            p.add_argument("--stop", action="store_true", required=True,
                           help="drain all the named dedicated owners after replay")
        else:
            p.add_argument("--replay", type=Path, required=True)
            p.add_argument("--recorded-stage", type=Path, default=ROOT)
    args = ap.parse_args()
    if not sys.flags.isolated or not __debug__ or sys.version_info < (3,11):
        ap.error("use isolated Python 3.11+ with assertions enabled")
    os.umask(0o077)
    try:
        require(1 <= len(args.owner) <= 2 and all(p.resolve(strict=True) == p.absolute() for p in args.owner),
                "use one or two dedicated local owners")
        result = run(args) if args.command == "run" else review(args)
    except audit.BAD_INPUT + (http.client.HTTPException, threading.BrokenBarrierError):
        ap.error("check only dedicated owners, the build, manifest, reference, timing and receipts")
    print(canonical(dict(passed=result["matches_all_checks"], changed=result["changed"],
                         late=result["late"], requests=result["total"]["planned"],
                         delivered=result["total"]["successful"], owners=len(args.owner))).decode())
    return 0 if result["matches_all_checks"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
