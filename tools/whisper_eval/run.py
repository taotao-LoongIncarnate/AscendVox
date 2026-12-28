"""Parent clock covers isolated interpreter startup through process exit."""
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import uuid

from . import sdk_greedy
from .plan import HASH, digest, emit, identity, load, new_dir, read_plan, require

WORKER = Path(__file__).with_name("worker.py")
RECEIPT_SCHEMA = "whisper-sdk-receipt-v2"


def tool_fingerprint(folder=WORKER.parent):
    require(folder.is_dir() and not folder.is_symlink(), "expected a local benchmark package")
    files = sorted(folder.glob("*.py"))
    require(WORKER.name in {p.name for p in files} and all(p.is_file() and not p.is_symlink() for p in files),
            "expected unmodified tools/whisper_eval sources")
    return identity({p.name: digest(p) for p in files})


def client_digest(app):
    benchmarks = (app if (app / "core").is_dir() else app.parent) / "benchmarks"
    sources = [app / "performance_check.py", benchmarks / "replay.py"]
    transport = benchmarks / "transport.py"
    if transport.exists():
        sources.append(transport)
    return identity({src.name: digest(src) for src in sources})


def check_request(request, plan):
    require(request["plan_id"] == plan["plan_id"], "different workload or acceptance policy")
    require(HASH.fullmatch(request["tool_sha256"]) and request["run_id"]
            and request["deployment"] in ("native", "container", "passthrough", "unknown"),
            "missing harness digest, run ID or deployment scope")
    if plan["workload"]["kind"] == "online":
        require(HASH.fullmatch(request["client_sha256"]), "missing replay client fingerprint")
    sdk_greedy.validate(request, plan)
    provider, device = request["provider"], request["device"]
    compute = request["compute_type"]
    workers, threads = request["workers"], request["cpu_threads"]
    require(type(threads) is int and 1 <= threads <= 256 and type(workers) is int and 1 <= workers <= 64,
            "use 1..256 CPU threads and 1..64 workers")
    if "cpu_fp32" in plan:
        require(provider in ("ascendvox", "faster-whisper") and device == "cpu" and compute == "float32"
                and workers == 1 and threads == plan["cpu_fp32"]["threads"],
                "use the frozen FP32 CPU profile with a single owner and matching threads")
    elif provider == "ascendvox":
        require(device in ("cpu", "npu") and workers == 1
                and (compute == "float16" or (device == "npu" and compute == "float32")),
                "AscendVox arm needs one owner, FP16 compute or an explicit NPU FP32 diagnostic")
    else:
        allowed = {"cpu": ("float32", "int8_float32"), "cuda": ("float16", "float32", "int8_float16")}
        require(provider == "faster-whisper" and plan["conversion"] and compute in allowed.get(device, ()),
                "upstream arm requires frozen conversion and supported CPU/CUDA compute type")


def delivery_status(plan, complete, replay=None):
    """Compute delivery separately from worker exit and subsequent quality review."""
    work = plan["workload"]
    planned = work["planned"]
    if work["kind"] == "online":
        completed = complete["completed"]
        require(type(complete["active"]) is int and complete["active"] == 0
                and type(completed) is int and 0 <= completed <= planned, "undrained service")
        require(replay["planned"] == replay["requests"] == planned
                and type(replay["timing_pass"]) is bool, "invalid replay totals")
        counts = list(replay["failures"].values())
        require(all(type(n) is int and n > 0 for n in counts) and sum(counts) <= planned,
                "invalid replay failure counts")
        delivered = not counts and completed == planned and replay["owner_check"] == "ok"
        require(delivered or not replay["timing_pass"], "incomplete replay passed timing")
        extra = dict(timing_pass=replay["timing_pass"])
    else:
        counts = [order["failed"] for order in complete["orders"]]
        require(len(counts) == work["orders"]
                and all(type(n) is int and 0 <= n <= len(plan["clips"]) for n in counts),
                "invalid order failure counts")
        delivered = not any(counts)
        extra = {}
    return dict(worker_completed=True, failed=sum(counts), all_delivered=delivered,
                success=delivered and extra.get("timing_pass", True), **extra)


def run(args):
    plan = read_plan(args.plan)
    work = plan["workload"]
    require(args.timeout_s > work.get("seconds", 0), "timeout must allow model startup and the entire replay")
    upstream = args.provider == "faster-whisper"
    default = "float32" if "cpu_fp32" in plan or (upstream and args.device == "cpu") else "float16"
    threads = args.cpu_threads if args.cpu_threads is not None else plan.get("cpu_fp32", {}).get("threads", 4)
    request = dict(plan_id=plan["plan_id"], run_id=uuid.uuid4().hex, provider=args.provider, device=args.device,
                   compute_type=args.compute_type or default, workers=args.workers, cpu_threads=threads,
                   deployment=args.deployment, timeout_s=args.timeout_s,
                   tool_sha256=tool_fingerprint(), receipt_schema=RECEIPT_SCHEMA)
    if work["kind"] == "online":
        request["client_sha256"] = client_digest(args.app)
    sdk_greedy.bind(args, request)
    check_request(request, plan)
    if not upstream:
        require(args.model.name == plan["origin"]["model_id"], "different registration requested")
    require(args.model.is_dir() and not args.model.is_symlink(), "give a local model directory, without aliases")
    out = new_dir(args.output, args.model, args.plan, args.app)
    emit(out / "request.json", request)
    cmd = [sys.executable, "-I", "-B", str(WORKER), str(args.model.absolute()), str(args.manifest.absolute()),
           str(args.plan.absolute()), str(out), "" if upstream else str(args.app), str(args.app)]
    start = time.monotonic_ns()
    receipt = dict(start_ns=start, request_sha256=identity(request), receipt_schema=RECEIPT_SCHEMA,
                   worker_completed=False, all_delivered=None, success=False, planned=work["planned"], failed=None)
    deadline = time.monotonic() + args.timeout_s
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE,
                              env=dict(os.environ, OMP_NUM_THREADS=str(threads),
                                       OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))) as process:
            watchdog = threading.Timer(max(0, deadline - time.monotonic()), process.kill)
            watchdog.daemon = True
            watchdog.start()
            try:
                if work["kind"] == "online":
                    from .online import drive
                    drive(plan, request, args.manifest, process, deadline, out)
                process.stdin.close()
                receipt["returncode"] = process.wait(timeout=max(0, deadline - time.monotonic()))
            finally:
                watchdog.cancel()
                if process.poll() is None:
                    process.kill()
                    process.wait()
        receipt["exit_ns"] = time.monotonic_ns()
        require(receipt["returncode"] == 0, "worker failed, no comparable measurement")
        require(tool_fingerprint() == request["tool_sha256"], "benchmark code changed during measurement")
        complete = load(out / "completed.json")
        require(complete["request_sha256"] == receipt["request_sha256"], "different worker request")
        receipt["completion_sha256"] = identity(complete)
        replay = None
        if work["kind"] == "online":
            require(client_digest(args.app) == request["client_sha256"], "replay code changed during measurement")
            replay = load(out / "replay.json")
            receipt["replay_sha256"] = identity(replay)
        receipt.update(delivery_status(plan, complete, replay))
    except subprocess.TimeoutExpired as exc:
        raise ValueError("worker timed out") from exc
    finally:
        receipt.setdefault("exit_ns", time.monotonic_ns())
        emit(out / "receipt.json", receipt)
    return dict(run_id=request["run_id"], plan_id=plan["plan_id"], device=args.device, provider=args.provider,
                planned=work["planned"], failed=not receipt["success"], success=receipt["success"],
                worker_completed=receipt["worker_completed"], worker_returncode=receipt["returncode"],
                all_delivered=receipt["all_delivered"], timing_pass=receipt.get("timing_pass"),
                failures=receipt["failed"], process_seconds=(receipt["exit_ns"] - start) / 1e9)
