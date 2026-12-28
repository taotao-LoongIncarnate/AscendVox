"""Prepare, run or independently review one pinned, two-listener Whisper 910B3 smoke test.

Use the authenticated, unpacked validation bundle. Only 'run' starts local inference.
A passing run is bounded to these recordings and clocks. It is not a capacity claim.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools"))
import accept_whisper as bundle
import audit_online_capacity as capacity
import audit_online_quality as quality
import audit_online_stability as stability
import audit_online_tail as tail
import replay_online as replay
from model_registry import registration_path
from model_shape import decode, digest, emit, identity, load, require
from verify_model import check_hardware
from whisper_eval.plan import labels, new_dir, records

SCHEMA = "whisper-online-release-v1"
LIMITS = dict(max_error_percent=12., max_delta_pp=.5)
ROUTE = dict(device="910B3", engine="eager", dtype="float16", eager_frontend="npu-dft", batch_size=1)
POLICY = dict(**ROUTE, queue_capacity=48, batch_wait_ms=0, warmup=True, eos_interval=4,
              encoder_attention="fused-nd", decoder_mode="prefill-graph", window_seconds=30,
              arrival_pattern="independent", deadline_ms=200, **LIMITS)
SCOPE = dict(stable_capacity_verified=False, production_approved=False, hardware_exclusivity_verified=False,
             label_truth_verified=False, token_text_decoding_verified=False)
PLAN = "plan.json"
RECEIPT = "measurement.json"


def plan(args, key, clients, seconds, seed, metric):
    """Use the exact replay clocks, including the first full window and each whole tail recording."""
    inventory = bundle.check_bundle(ROOT)
    require(replay.SAFE_ID.fullmatch(key) and metric in quality.METRICS and type(seconds) is int
            and 30 <= seconds <= 300000 and seconds % 30 == 0, "check model ID, metric and horizon")
    opts = dict(clients=clients, seconds=[seconds], arrival_seeds=[seed],
                window_seconds=POLICY["window_seconds"], arrival_pattern=POLICY["arrival_pattern"])
    info = capacity.coverage(SimpleNamespace(manifest=args.manifest, **opts))
    if info["combined_seconds"] > seconds:
        raise bundle.ValidationError(f"full main-window coverage requires at least {info['combined_seconds']} seconds")
    languages = sorted({r["language"] for r in records(args.manifest)})
    signed = replay.inputs(args.manifest, languages)
    pin, refs = labels(args.labels, [dict(request_id=r[1], language=r[2]) for r in signed])
    require(pin and refs and identity(signed) == info["validation_digest"]
            and digest(args.manifest) == info["manifest_sha256"], "missing labels or changed recordings")
    cells = list(capacity.conditions(signed, opts, []))
    return dict(schema=SCHEMA, model_id=key, policy=dict(POLICY), metric=metric, options=opts, cells=cells,
                minimum_seconds=info["combined_seconds"], recordings=len(signed),
                manifest_sha256=info["manifest_sha256"], validation_digest=identity(signed),
                labels_sha256=pin, app_sha256=digest(ROOT / "app/SHA256SUMS"), bundle_sha256=inventory)


def frozen(args):
    path = args.session / PLAN
    require(tail.HASH.fullmatch(args.plan_sha256) and path.is_file() and not path.is_symlink()
            and digest(path) == args.plan_sha256, "wrong plan digest")
    previous = load(path)
    opts = previous["options"]
    actual = plan(args, previous["model_id"], opts["clients"], opts["seconds"][0],
                  opts["arrival_seeds"][0], previous["metric"])
    require(identity(previous) == identity(actual) and digest(path) == args.plan_sha256,
            "different kit, labels, PCM, policy or recording schedule")
    return actual


def schedule_args(args, p, root):
    return SimpleNamespace(expect_id=p["model_id"], manifest=args.manifest, labels=args.labels,
                           reference=root / "reference", recorded_stage=ROOT, metric=p["metric"],
                           min_seconds=p["options"]["seconds"][0], deadline_ms=POLICY["deadline_ms"],
                           trial=[root / f"c{n}" for n in p["options"]["clients"]],
                           alternative=[], replica_alternative=[], require_reply_proof=True,
                           require_client_counts=True, batch_attribution=False, risk_target_percent=None, **LIMITS)


def check_route(meta, p, *, online):
    spec = meta["execution_plan"]
    check_hardware(meta["runtime"], ROUTE["device"])
    require(meta["runtime"]["code_sha256"] == p["app_sha256"] and spec["model_id"] == meta["model"] == p["model_id"]
            and type(spec["batch_request"]) is int and spec["batch_request"] == 1
            and identity({k: spec[k] for k in ROUTE}) == identity(ROUTE) and "batch_trace" not in spec,
            "unexpected model, hardware or measurement mode")
    if online:
        require(spec["encoder_trial"]["mode"] == POLICY["encoder_attention"]
                and spec["decoder_trial"]["mode"] == POLICY["decoder_mode"]
                and spec["eos_interval"] == POLICY["eos_interval"] and spec["online_warmup"],
                "unconfirmed graph configuration")
    else:
        require(not set(spec).intersection(("encoder_trial", "decoder_trial", "eos_interval", "online_warmup")),
                "expected unoptimized single-row reference")


def reference(a, p):
    opts = dict(expect_id=a.expect_id, metric=a.metric, max_error_percent=LIMITS["max_error_percent"],
                max_clip_percent=None, cer_languages=None)
    _, counted, source = capacity.references(a, opts, tail.recorded(ROOT))
    check_route(load(a.reference / "metadata.json"), p, online=False)
    require(counted and all(source[k] == p[k] for k in
            ("manifest_sha256", "validation_digest", "labels_sha256", "recordings")), "different serial inputs")
    return source


def commands(a, reg, trial, cell):
    app = [sys.executable, "-Bsu", ROOT / "app/asr.py"]
    target = ["--expect-id", a.expect_id, "--device", ROUTE["device"], "--engine", "eager"]
    common = ["--registered", reg, *target, "--batch-size", "1"]
    offline = [*app, "offline", *common, "--offline-policy", "general",
               "--manifest", a.manifest, "--run", a.reference]
    owner = [*app, "online", *common, "--profile", "general", "--ports", "0", "0", "--run", trial / "live",
             "--queue-capacity", "48", "--batch-wait-ms", "0", "--warmup", "--encoder-attention", "fused-nd",
             "--decoder-mode", "prefill-graph", "--eos-interval", "4"]
    client = [sys.executable, "-IBS", ROOT / "tools/replay_online.py", *target, "--owner", trial / "live",
              "--output", trial / "replay", "--manifest", a.manifest, "--reference", a.reference,
              "--quality-labels", a.labels, "--clients", str(cell["clients"]), "--arrival-pattern", "independent",
              "--arrival-seed", str(cell["arrival_seed"]), "--window-seconds", "30", "--deadline-ms", "200",
              "--audio-seconds", str(cell["seconds"]), "--stop"]
    return [*app, "doctor", "--target", "--resources", "--npu"], offline, owner, client


def environment():
    # The bundled venv provides the pinned wheels and CANN .pth entries.
    require(sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 11)
            and sys.platform == "linux" and platform.machine() == "aarch64", "use the ARM64 CPython 3.11 venv")
    env = dict(os.environ)
    for name in ("PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE"):
        env.pop(name, None)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", ASCENDVOX_EAGER_FRONTEND="npu-dft")
    return env


def doctor_result(root, p):
    """The child can emit vendor diagnostics before the final JSON record."""
    with (root / "doctor.log").open("rb") as stream:
        result, = (decode(row) for row in stream if row.startswith(b'{"ok":'))
    require(result["ok"] is True and result["integrity"] == p["app_sha256"]
            and result["cpu"] == "aarch64" and result["system"] == "linux"
            and result["python"].startswith("3.11.") and result["npu"]["device"] == "npu",
            "unconfirmed device check")
    check_hardware(result, ROUTE["device"])


def drain(owner, live):
    """Signal only the owner created by this invocation, including client startup failures."""
    try:
        if owner.poll() is None and live.is_dir() and not live.is_symlink():
            (live / "STOP").touch(exist_ok=False)
    except FileExistsError:
        pass
    finally:
        try:
            code = owner.wait(timeout=180)
        except subprocess.TimeoutExpired:
            owner.terminate()
            try:
                owner.wait(timeout=30)
            except subprocess.TimeoutExpired:
                owner.kill()
                owner.wait()
            raise
    return code


class Session:
    def __init__(self, args, p):
        self.env = environment()
        self.reg = registration_path(args.registered, p["model_id"])
        self.p = p
        self.root = new_dir(args.session / "measurements", self.reg)
        self.a = schedule_args(args, p, self.root)
        self.steps = {}
        self.phase = "doctor"

    def step(self, name, command, timeout):
        self.phase = name
        print(f"Running {name}", file=sys.stderr, flush=True)
        with (self.root / (name + ".log")).open("xb") as log:
            result = subprocess.run(command, env=self.env, cwd=self.root, timeout=timeout, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
        self.steps[name] = result.returncode
        return result.returncode

    def trial(self, trial, cell, owner_command, client_command):
        trial.mkdir(mode=0o700)
        name = trial.name
        live = trial / "live"
        self.phase = name + "-owner"
        print(f"Starting {self.phase}", file=sys.stderr, flush=True)
        with (self.root / (self.phase + ".log")).open("xb") as log:
            owner = subprocess.Popen(owner_command, env=self.env, cwd=trial, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 600
                while not (live / "ready.json").is_file():
                    require(owner.poll() is None and time.monotonic() < deadline, "owner not ready")
                    time.sleep(.1)
                # The replay subprocess verifies the full deployment and its own pinned frontend.
                ready = load(live / "ready.json")
                require(owner.poll() is None and owner.pid == ready["pid"], "unrelated owner")
                check_route(load(live / "metadata.json"), self.p, online=True)
                rc = self.step(name + "-client", client_command, cell["seconds"] + 600)
            finally:
                self.steps[name + "-owner"] = drain(owner, live)
            require(self.steps[name + "-owner"] == 0 and rc in (0, 2)
                    and (trial / "replay/summary.json").is_file(), "no completed replay or clean owner exit")

    def run(self):
        a = self.a
        for i, (trial, cell) in enumerate(zip(a.trial, self.p["cells"], strict=True)):
            doctor, offline, owner, client = commands(a, self.reg, trial, cell)
            if i == 0:
                require(self.step("doctor", doctor, 300) == 0, "hardware check failed")
                doctor_result(self.root, self.p)
                require(self.step("offline", offline, 3600) == 0, "serial reference failed")
                reference(a, self.p)
            self.trial(trial, cell, owner, client)
        self.phase = "record"
        return receipt(self.root, a, self.steps)


def receipt(root, a, steps):
    require({x.name for x in root.iterdir() if re.fullmatch(r"c[0-9]+", x.name)}
            == {t.name for t in a.trial}, "different trial inventory")
    keys = {"doctor", "offline"} | {f"{t.name}-{k}" for t in a.trial for k in ("client", "owner")}
    require(steps.keys() == keys and all(type(code) is int and (code == 0 or (name.endswith("-client") and code == 2))
            for name, code in steps.items()), "incomplete execution steps")
    logs = {name: digest(root / (name + ".log")) for name in keys}
    archives = {}
    for trial in a.trial:
        files = ["live/metadata.json", "live/loaded.json", "live/ready.json", "live/exit.json",
                 "replay/plan.json", "replay/summary.json", "replay/events.jsonl", "replay/reply-counts.jsonl"]
        archives[trial.name] = identity([digest(trial / name) for name in files])
    return dict(codes=steps, log_sha256=logs, trials=archives,
                reference_sha256=identity([digest(p) for p in tail.reference_files(a.reference)]))


def check_cell(p, cell, trial, previous, source, t, q, s, client_code):
    live = trial / "live"
    meta = load(live / "metadata.json")
    ready = load(live / "ready.json")
    final = load(live / "exit.json")
    replay_plan = load(trial / "replay/plan.json")
    check_route(meta, p, online=True)
    require(ready["start_ns"] >= previous and identity(meta["runtime"]) == source["runtime_sha256"]
            and replay_plan["reference_digest"] == source["reference_digest"]
            and replay_plan["validation_digest"] == p["validation_digest"]
            and replay_plan["require_width"] is None and replay_plan["require_prefetch"] is False,
            "overlapping owners or changed runtime, serial or workload")
    return final["exit_ns"], summarize_cell(p, cell, t, q, s, client_code)


def summarize_cell(p, cell, t, q, s, client_code):
    """Cross-check the raw replay exit and the independently reconstructed tail, quality and stability."""
    scored = {k: v for k, v in q.items() if k not in ("trial", *replay.ARRIVAL_FIELDS)}
    require(t["status"] == q["strict_status"] == s["strict_status"]
            and t["trace_sha256"] == q["trace_sha256"] == s["trace_sha256"]
            and t["input_set_sha256"] == q["input_set_sha256"] == s["input_set_sha256"]
            and q["labels_sha256"] == p["labels_sha256"] and q["labels_bound_at_capture"] is True
            and q["reply_evidence"] == "per_reply" and not q.get("diagnostic_only")
            and identity(s["quality"]) == identity(scored),
            "missing measured replies or different review inputs")
    require(all(t[k] == cell[k] for k in ("clients", *replay.ARRIVAL_FIELDS))
            and t["requested_seconds"] == cell["seconds"] and t["tail_requests"] == cell["tail"]
            and [x["planned"] for x in t["diagnostics"]["listeners"]] == cell["listener_requests"]
            and t["configured_width"] == 1 and t["queue_capacity"] == 48 and t["batch_wait_ms"] == 0
            and t["window_seconds"] == 30 and t["eos_interval"] == 4
            and t["total_windows"] == cell["seconds"] // 30
            and t["diagnostics"]["total"]["planned"] == q["scheduled"] == cell["planned"],
            "different clock, queue or request counts")
    require(client_code == (0 if q["strict_recorded_pass"] else 2),
            "replay process disagrees with service traces")
    status = s["status"]
    independent = q["independently_recomputed"]
    scores = {k: independent[k][p["metric"]] for k in ("request_exposure", "recording_average")}
    if status == stability.PASS:
        require(t["status"] == stability.PASS and q["status"] == "met_protocol"
                and q["quality_status"] == "met_quality_limits" and not q["evidence_gaps"]
                and not q["late_delivery"] and not q["signature_changes"] and not t["diagnostics"]["total"]["missed"]
                and quality.verdict(SimpleNamespace(metric=p["metric"], **LIMITS), independent) == "met_quality_limits"
                and not q["retention_limited"] and independent["complete"]
                and identity(q["client_counts"]) == identity(independent)
                and q["verified_matches"] == {"serial": cell["planned"]} and q["delivered"] == cell["planned"]
                and t["physical_widths"] == {"1": cell["planned"]} and t["serial_steps_checked"]
                and t["passed_windows"] == t["total_windows"] and not t["issues"] and not client_code,
                "incomplete success evidence")
    return dict(clients=cell["clients"], status=status, replay_code=client_code,
            planned=cell["planned"], delivered=q["delivered"], changed=q["signature_changes"],
            listener_requests=cell["listener_requests"], tail=cell["tail"], late=q["late_delivery"],
            missed=t["diagnostics"]["total"]["missed"], maximum_ms=t["diagnostics"]["total"]["max_delivered_ms"],
            passed_windows=t["passed_windows"], total_windows=t["total_windows"], quality_status=q["quality_status"],
            strict_status=q["strict_status"], evidence_gaps=q["evidence_gaps"], trace_sha256=t["trace_sha256"],
            error_percent={k: v["full_percent"] for k, v in scores.items()},
            delta_pp={k: v["full_delta_pp"] for k, v in scores.items()})


def review(args, p, output):
    root = args.session / "measurements"
    a = schedule_args(args, p, root)
    require(not root.is_symlink() and root.is_dir() and not any(f.is_symlink() for f in root.rglob("*")),
            "expected a private measurement directory without links")
    snapshot = load(root / RECEIPT)
    evidence = snapshot["evidence"]
    require(snapshot["plan_sha256"] == args.plan_sha256
            and identity(receipt(root, a, evidence["codes"])) == identity(evidence), "incomplete measurement")
    doctor_result(root, p)
    source = reference(a, p)
    require(source["reference_sha256"] == evidence["reference_sha256"], "serial reference changed")
    output = new_dir(output, root)
    audits, codes = {}, {}
    for tool, name in ((tail, "tail"), (quality, "quality"), (stability, "stability")):
        result = tool.audit(SimpleNamespace(**vars(a), output=output / name))
        audits[name] = result
        codes[name] = result["exit_code"]
    results = []
    previous = load(a.reference / "summary.json")["exit_ns"]
    for i, (cell, trial) in enumerate(zip(p["cells"], a.trial, strict=True)):
        require(all(v["trials"][i]["status"] != "invalid_evidence" for v in audits.values()),
                "invalid audit evidence")
        row = output / "tail" / f"trial-{i+1:03}.json"
        require(digest(row) == audits["tail"]["trials"][i]["report_sha256"], "different tail audit")
        previous, item = check_cell(p, cell, trial, previous, source, load(row),
                                    audits["quality"]["trials"][i], audits["stability"]["trials"][i],
                                    evidence["codes"][trial.name + "-client"])
        results.append(item)
    require(identity(snapshot) == identity(load(root / RECEIPT))
            and identity(receipt(root, a, evidence["codes"])) == identity(evidence)
            and identity(frozen(args)) == identity(p), "measurement changed during review")
    code = 2 if 2 in codes.values() else 3 if 3 in codes.values() else 0
    require((not code) == all(x["status"] == stability.PASS for x in results), "inconsistent verdict")
    return dict(schema=SCHEMA, status="failed" if code == 2 else "insufficient_evidence" if code else "met_protocol",
                ok=not code, exit_code=code, plan_sha256=args.plan_sha256, measurement_sha256=digest(root / RECEIPT),
                bundle_sha256=p["bundle_sha256"], app_sha256=p["app_sha256"], model_id=p["model_id"],
                recordings=p["recordings"], metric=p["metric"], review_codes=codes, trials=results, **SCOPE)


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare, run, audit = (commands.add_parser(name, allow_abbrev=False) for name in ("prepare", "run", "review"))
    for sub in (prepare, run, audit):
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--labels", type=Path, required=True)
    for sub in (run, audit):
        sub.add_argument("--session", type=Path, required=True, help="private directory created by prepare")
        sub.add_argument("--plan-sha256", required=True, help="trusted SHA256 from prepare")
    for sub in (prepare, audit):
        sub.add_argument("--output", type=Path, required=True, help="new private output directory")
    prepare.add_argument("--expect-id", required=True)
    prepare.add_argument("--clients", nargs="+", type=int, default=[8], help="ascending, distinct even counts, 2..128")
    prepare.add_argument("--seconds", type=int, default=300, help="main horizon, multiple of 30")
    prepare.add_argument("--seed", type=int, default=17)
    prepare.add_argument("--metric", choices=quality.METRICS, default="wer")
    run.add_argument("--registered", type=Path, required=True)
    args = parser.parse_args(argv)
    if not __debug__ or not sys.flags.isolated or sys.version_info < (3, 11):
        parser.error("use Python 3.11+ with -I -B and assertions enabled")
    return args


def main(argv=None):
    os.umask(0o077)
    args = parse(argv)
    phase = "inputs"
    session = None
    try:
        for name in ("manifest", "labels", "session"):
            path = getattr(args, name, None)
            if path is not None:
                require(not path.is_symlink(), "expected an ordinary path")
                setattr(args, name, path.resolve(strict=True))
        if args.action == "prepare":
            phase = "prepare"
            p = plan(args, args.expect_id, args.clients, args.seconds, args.seed, args.metric)
            dest = new_dir(args.output)
            emit(dest / PLAN, p)
            response = dict(schema=SCHEMA, status="prepared", inference_performed=False, exit_code=0,
                            plan_sha256=digest(dest / PLAN), recordings=p["recordings"],
                            bundle_sha256=p["bundle_sha256"], app_sha256=p["app_sha256"],
                            minimum_seconds=p["minimum_seconds"], cells=p["cells"], **SCOPE)
        else:
            phase = "plan"
            p = frozen(args)
            dest = args.output if args.action == "review" else args.session / "review"
            if args.action == "run":
                phase = "environment"
                require(not dest.exists() and not dest.is_symlink(), "existing review")
                session = Session(args, p)
                phase = "measurement"
                data = session.run()
                emit(session.root / RECEIPT, dict(plan_sha256=args.plan_sha256, evidence=data))
            phase = "review"
            response = review(args, p, dest)
        emit(dest / "result.json", response)
    except (bundle.ValidationError, *tail.BAD_INPUT, subprocess.SubprocessError, RuntimeError) as error:
        if session and phase == "measurement":
            phase = session.phase
        response = dict(schema=SCHEMA, status="invalid_or_incomplete", phase=phase, ok=False,
                        exit_code=2, **SCOPE)
        if isinstance(error, bundle.ValidationError):
            response["reason"] = str(error)
        if session:
            response["completed_steps"] = session.steps
            emit(session.root / "failure.json", response)
    print(json.dumps(response, sort_keys=True, allow_nan=False))
    return response["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
