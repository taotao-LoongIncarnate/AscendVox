#!/usr/bin/env python3
"""Find a short-speech configuration with an installed AscendVox DirectKit."""
import argparse
from copy import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time
import wave


class Incomplete(Exception):
    pass


class DirectUnavailable(Incomplete):
    """A known Direct startup failure, safe to return without copying private logs."""
    def __init__(self, stage, reason, action):
        self.receipt = dict(event="tuning", status="incomplete", stage=stage, reason=reason, action=action)
        super().__init__(f"{stage} ({reason}). {action}")


def startup_error(label, log):
    with log.open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size-2048))
        tail = f.read().decode(errors="replace").rstrip()
    if tail.endswith("安装至少需要 3 GiB 可写空间，模型与结果另计。"):
        return DirectUnavailable(label, "install_space",
            "Direct needs 3 GiB free for installation, plus weights and results. "
            "首次安装时运行盘至少留 3 GiB，权重和结果另计。可用 ASCENDVOX_HOME 选择运行盘。")
    if tail.endswith(("设备仍在忙或显存占用已达 20%。", "本目录有命令正在执行。请等待该命令完成。")):
        return DirectUnavailable(label, "resource_busy",
            "Wait for the other operation to finish. 请等已有任务完成后再试。")
    return None


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--launcher", type=Path, default=Path(__file__).resolve().with_name("ascendvox.sh"),
                   help="trusted ascendvox.sh beside its DirectKit.tar")
    p.add_argument("--registered", type=Path, required=True)
    p.add_argument("--expect-id", required=True)
    p.add_argument("--manifest", type=Path, required=True, help="2 to 4 second clips")
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="fresh private results directory")
    grid_arguments(p)
    p.add_argument("--plan", action="store_true", help="print schedule only, no files or NPU needed")
    a = p.parse_args(argv)
    return validate_grid(p,a)


def grid_arguments(p, *, from_csv=False):
    p.add_argument("--lanes", type=int, nargs="+", required=True, help="loads to try in ascending order")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[8])
    p.add_argument("--wait-ms", type=int, nargs="+", default=[1])
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--queue-capacity", type=int, default=48)
    p.add_argument("--seconds", type=int, default=300)
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--confirm-seed", type=int, action="append", default=[], metavar="N",
                   help="replay contenders on an additional seed before recommending. Repeatable")
    p.add_argument("--short-repeat-guard", action="store_true")
    if from_csv:
        p.set_defaults(preview_boost_ms=None, calibration_manifest=None)
    else:
        p.add_argument("--preview-boost-ms", type=int, choices=range(1, 25), metavar="1..24")
    p.add_argument("--early-eos", choices=("dispatch", "shadow"))
    route = p.add_mutually_exclusive_group()
    if not from_csv:
        route.add_argument("--calibration-manifest", type=Path,
                       help="fit on the first four independent short clips once before measuring")
    route.add_argument("--short-profile", type=Path)
    p.add_argument("--calibration-selection", choices=("first", "representative"), default=None,
                   help="select four recordings by order or acoustic coverage for the new fit")
    p.add_argument("--short-frames", type=int, choices=(256, 288),
                   help="fit 256 or 288 encoder positions, only when fitting a new profile")
    p.add_argument("--short-profile-sha256")
    p.add_argument("--max-wer", type=float, required=True, help="absolute WER limit in percent")
    p.add_argument("--max-wer-rise-pp", type=float, required=True, help="allowed increase over B1")
    p.add_argument("--baseline-run", type=Path, help="also cap WER rise vs the B1 from this labelled benchmark")
    p.add_argument("--min-p95-headroom-pct", type=float, default=0, help="keep this much of each P95 limit unused")
    p.add_argument("--all-on-time", action="store_true", help="require no late first or final response")
    p.add_argument("--include", type=Path, action="append", default=[], metavar="RUN",
                   help="also consider a matching benchmark-short run, repeatable")


def validate_grid(p, a):
    if a.confirm_seed and (len({a.seed, *a.confirm_seed}) != 1 + len(a.confirm_seed)
                           or min(a.seed, *a.confirm_seed) < 0):
        p.error("use distinct nonnegative initial and confirmation seeds")
    if a.lanes != sorted(set(a.lanes)):
        p.error("give strictly increasing loads")
    ports = 2 * a.workers
    caps = (64, 128, 192, 256)
    mode = getattr(a, "direct_mode", None)
    extended = mode in ("direct-capacity","direct-pcm16","direct-pinned","direct-queue")
    tiny = extended or mode in ("direct-tiny","direct-select",*FAMILY_MODES)
    if tiny or mode == "direct-wide":
        caps += (288, 320, 384, 448, 512)
    if extended:
        caps += tuple(range(544, 1025, 32))
    maximum = caps[-1]*ports if ports == 4 else 128
    if any(n < ports or n % ports or n > maximum for n in a.lanes):
        p.error(f"split streams equally between ports, up to {maximum} streams")
    if not (90 <= a.seconds <= 1800 and a.seconds % 30 == 0):
        p.error("use a multiple of 30 from 90 to 1800 seconds for enough final replies per stream")
    if not all(math.isfinite(v) and v >= 0 for v in (a.max_wer, a.max_wer_rise_pp)):
        p.error("both quality limits must be finite and nonnegative")
    if not 0 <= a.min_p95_headroom_pct < 100:
        p.error("P95 headroom must be at least zero and below 100 percent")
    extra = (80,96,112,128) if extended else (80,96) if tiny else ()
    if mode == "direct-queue":
        extra += (144,160,192)
    if not (20 <= a.queue_capacity <= 64 or a.queue_capacity in extra):
        p.error("queue capacity must be between 20 and 64" + (" or "+"/".join(map(str,extra)) if extra else ""))
    for items, low, label in [(a.wait_ms, 0, "wait"), (a.batch_sizes, 2 if a.early_eos or a.preview_boost_ms else 1, "batch size")]:
        high = 32 if tiny and label == "batch size" else 20
        if len(items) != len(set(items)) or any(v < low or v > high for v in items):
            p.error(f"use distinct {label} values from {low} to {high}")
    if (a.short_profile is None) != (a.short_profile_sha256 is None):
        p.error("give the short profile and its SHA256 together")
    if a.calibration_selection is not None and a.calibration_manifest is None:
        p.error("--calibration-selection needs --calibration-manifest.")
    if a.short_frames is not None and a.calibration_manifest is None:
        p.error("--short-frames selects a new fit. Use it with --calibration-manifest.")
    a.connections = next(cap for cap in caps if a.lanes[-1] <= cap * ports)
    return a


def common(a, seed=None):
    cmd = ["--registered", a.registered.resolve(), "--expect-id", a.expect_id,
           "--manifest", a.manifest.resolve(), "--references", a.references.resolve(),
           "--workers", str(a.workers), "--queue-capacity", str(a.queue_capacity),
           "--connections-per-port", str(a.connections), "--seconds", str(a.seconds),
           "--seed", str(a.seed if seed is None else seed)]
    if a.short_profile is not None:
        cmd.extend(["--short-profile", a.short_profile.resolve(), "--short-profile-sha256", a.short_profile_sha256])
    if a.short_repeat_guard:
        cmd.append("--short-repeat-guard")
    if a.preview_boost_ms:
        cmd.extend(["--preview-boost-ms", str(a.preview_boost_ms)])
    if a.early_eos:
        cmd.extend(["--early-eos", a.early_eos])
    return cmd


REVIEWER = Path(__file__).resolve().with_name("recommend_short.py")
FAMILY_METADATA = runpy.run_path(str(REVIEWER)) if REVIEWER.is_file() else {}
FAMILY_MODES = tuple(item[2] for item in FAMILY_METADATA.get("FAMILY_GRAPHS", {}).values())


def idle_for_retry(info):
    # The process table clears before the previous owner's counters on some
    # drivers. Wait for both. Direct still validates the card before launch.
    if info.count(b"No running processes found") != 1:
        return False
    loads = re.findall(rb"^\|\s*\d+(?:\s+\d+)?\s*\|\s*[\da-fA-F:]+[.]\d+\s*\|"
                       rb"\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*\|\s*$", info, re.M)
    if len(loads) != 1:
        return False
    compute, used, total = map(int, loads[0])
    return compute == 0 and 5*used < total


def run_direct(argv, receipt, log, *, start_new_session=False):
    """Retry only a preflight refusal. A previous owner may still be auditing after drain."""
    def call():
        with log.open("xb") as err:
            if receipt is None:
                return subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=err,stderr=subprocess.STDOUT)
            with receipt.open("xb") as out:
                return subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                                      start_new_session=start_new_session)
    result = call()
    if result.returncode != 2 or (receipt is not None and receipt.stat().st_size):
        return result
    message = log.read_text(errors="replace")
    locked = message.rstrip().endswith("AscendVox 未完成。本目录有命令正在执行。请等待该命令完成。")
    if "物理卡 " in message or not (locked or "AscendVox 未完成。设备仍在忙或显存占用已达 20%。" in message):
        return result
    print("Waiting up to 90 s for an idle card / 设备忙，等待空闲后重试启动一次",file=sys.stderr,flush=True)
    until = time.monotonic()+90
    while time.monotonic()<until:
        try:
            if locked:
                import fcntl
                path = Path(os.environ.get("ASCENDVOX_HOME",Path.home()/".local/share/ascendvox"))/"control.lock"
                with path.open("rb") as fd:
                    try:
                        fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(3)
                        continue
            info = subprocess.check_output(["npu-smi","info"],stderr=subprocess.DEVNULL,timeout=10)
        except (OSError,subprocess.SubprocessError):
            return result
        if idle_for_retry(info):
            log.rename(log.with_suffix(".busy.log"))
            if receipt is not None:
                receipt.unlink()  # empty file from this preflight
            return call()
        time.sleep(3)
    return result


def invoke(a, label, cmd):
    receipt = a.out / (label + ".json")
    log = a.out / (label + ".log")
    # Resume hits never enter invoke. Learn only from fresh Direct calls in this arm.
    sources = getattr(a, "_serial_sources", None) if cmd[0] == "benchmark-short" else None
    if sources is not None:
        seed = int(cmd[cmd.index("--seed")+1])
        prior = sources.get(seed)
        if prior:
            cmd = [*cmd, "--serial-source", prior[0], "--serial-sha256", prior[1]]
    # Hold no DirectKit lock here. Each invocation owns and releases its own lock.
    # Cross-seed selection runs on the host so earlier kits can be replayed
    # without updating their measured runtime or the card-side launcher.
    budgets = getattr(a,"prompt_budgets",None)
    if cmd[0] == "recommend-short" and (budgets or a.confirm_seed or getattr(a,"direct_mode",None)
                                         in ("direct-capacity","direct-pcm16","direct-pinned","direct-queue","direct-turbo-pcm",
                                             "direct-distil-pcm",*FAMILY_MODES)):
        argv = [sys.executable, "-IBS", REVIEWER, *cmd[1:]]
        if budgets:
            argv.extend(["--prompt-budgets",json.dumps(budgets)])
    else:
        argv = ["bash", a.launcher.resolve(), getattr(a, "direct_mode", "direct"), *cmd]
    r = run_direct(argv, receipt, log)
    try:
        if r.returncode in (0, 1):
            obj = json.loads(receipt.read_bytes())
            if isinstance(obj, dict):
                if sources is not None and (prior or "serial_reference" in obj):
                    ref = obj.get("serial_reference")
                    if not isinstance(ref,dict) or ref.get("reused") is not bool(prior):
                        raise Incomplete("unexpected serial reference receipt")
                    source, pin = ref.get("source"), ref.get("sha256")
                    if (not isinstance(pin,str) or len(pin) != 64 or
                            (prior and (source,pin) != prior) or (not prior and source != obj.get("run"))):
                        raise Incomplete("different serial reference")
                    sources[seed] = source, pin
                return r.returncode, obj
    except (UnicodeError, ValueError):
        pass
    if r.returncode == 2 and log.is_file():
        failure = startup_error(label, log)
        if failure:
            raise failure
    raise Incomplete(f"{label} stopped (exit {r.returncode}). See its private log at {log}.")


def fingerprints(manifest, limit=None):
    with manifest.open("rb") as f:
        for line in itertools.islice(f, limit):
            path = manifest.parent / json.loads(line)["path"]
            with wave.open(str(path), "rb") as wav:
                if wav.getparams()[:3] != (1, 2, 16000) or wav.getnframes() > 64000:
                    raise Incomplete("Use short mono PCM16 WAV at 16 kHz.")
                yield hashlib.sha256(wav.readframes(wav.getnframes())).digest()


def prepare(a, call):
    selecting = a.calibration_selection == "representative"
    fitting = set(fingerprints(a.calibration_manifest, None if selecting else 4))
    if len(fitting) < 4 or fitting.intersection(fingerprints(a.manifest)):
        raise Incomplete("Set aside four different calibration recordings outside the evaluation set.")
    print("Fitting four calibration clips", file=sys.stderr, flush=True)
    options = ["--short-frames", "256"] if a.short_frames == 256 else []
    if selecting:
        options += ["--calibration-selection", "representative"]
    code, rec = call(a, "fit", ["prepare-short", *options, "--registered", a.registered.resolve(),
                               "--expect-id", a.expect_id, "--manifest", a.calibration_manifest.resolve()])
    if (code or rec["model_id"] != a.expect_id or rec["teacher_rows"] != 4
            or rec.get("short_frames", 288) != (a.short_frames or 288)
            or (selecting and rec.get("calibration_selection", {}).get("method") != "representative")):
        raise Incomplete("unexpected fit receipt")
    a.short_profile = Path(rec["short_profile"])
    a.short_profile_sha256 = rec["short_profile_sha256"]


def search(a, call=invoke, *, strategy=None):
    if a.confirm_seed and not REVIEWER.is_file():
        raise Incomplete("keep the matching recommend_short.py beside sweep_short.py for confirmation")
    if a.calibration_manifest:
        prepare(a, call)
    a = copy(a)
    a._serial_sources = {}  # Each search and confirmation seed gets a new B1.
    runs = [p.resolve() for p in a.include]
    select = ["recommend-short", "--json", "--max-wer", str(a.max_wer),
              "--max-wer-rise-pp", str(a.max_wer_rise_pp)]
    if a.all_on_time:
        select.append("--all-on-time")
    if a.baseline_run:
        select.extend(["--baseline-run", a.baseline_run.resolve()])
    if a.min_p95_headroom_pct:
        select.extend(["--min-p95-headroom-pct", str(a.min_p95_headroom_pct)])
    if a.confirm_seed:
        select.extend(["--require-seeds", ",".join(map(str, [a.seed, *a.confirm_seed]))])
    steps = []
    queue_mode = getattr(a,"direct_mode",None) == "direct-queue"
    if queue_mode:
        graph_mode = runpy.run_path(str(REVIEWER))["graph_mode"]

    def measure(batch, wait, n, seed):
        i = len(steps) + 1
        queue = f" Q{a.queue_capacity}" if queue_mode else ""
        print(f"[{i}] B{batch}{queue}, wait {wait} ms, {n} streams, seed {seed}", file=sys.stderr, flush=True)
        rc, run = call(a, f"run-{i:03}", ["benchmark-short", *common(a,seed), "--batch-size", str(batch),
                           "--batch-wait-ms", str(wait), "--lanes", str(n)])
        if (run["ok"] is not (rc == 0) or run["model_id"] != a.expect_id or
                [run[k] for k in ("lanes", "workers", "batch_size", "batch_wait_ms", "seconds", "seed")]
                != [n, a.workers, batch, wait, a.seconds, seed] or not Path(run["run"]).is_absolute()):
            raise Incomplete("unexpected benchmark receipt")
        runs.append(Path(run["run"]))
        code, review = call(a, f"compare-{i:03}", [*select, *runs])
        if review["incomplete"] or review["duplicate_inputs"] or len(review["groups"]) != 1:
            raise Incomplete("inputs differ or are incomplete. Check the latest comparison.")
        group = review["groups"][0]
        row = group["runs"][-1]
        if (row["input"] != len(runs) or row["lanes"] != n or
                (group["suggestion"] is None) != (code == 1)):
            raise Incomplete("unexpected comparison receipt")
        reasons = row["excluded"]
        step = dict(batch_size=batch, wait_ms=wait, lanes=n, input=row["input"],
                    accepted=not reasons, reasons=reasons)
        if queue_mode:
            cfg = row["config"]
            if (graph_mode(cfg) != a.direct_mode or cfg["queue_capacity"] != a.queue_capacity
                    or cfg["connections_per_port"] != a.connections):
                raise Incomplete("different graph, queue or listener capacity in replay")
            step.update(queue_capacity=a.queue_capacity, rejected_429=row["rejected_429"])
        if a.confirm_seed:
            if row["seed"] != seed or group["required_seeds"] != sorted([a.seed,*a.confirm_seed]):
                raise Incomplete("unexpected confirmation receipt")
            step.update(seed=seed, awaiting_confirmation=reasons==["missing_seeds"])
        steps.append(step)
        if reasons and not step.get("awaiting_confirmation"):
            print("  excluded: " + ", ".join(reasons), file=sys.stderr, flush=True)
        return review

    if strategy is not None:
        review = strategy(a, measure, steps)
    else:
        for batch, wait in itertools.product(a.batch_sizes, a.wait_ms):
            for n in a.lanes:
                review = measure(batch,wait,n,a.seed)
                if not steps[-1]["accepted"] and not steps[-1].get("awaiting_confirmation"):
                    break
    if a.confirm_seed and strategy is None:
        # A prior run may count, but it must never launch a configuration
        # outside the operator's grid. Only replay our own first-pass settings.
        initial = {s["input"]:s for s in steps}
        tested = set()
        while True:
            target = next(((initial[i],item["missing_seeds"]) for item in review["groups"][0]["pending"]
                           for i in item["inputs"] if i in initial),None)
            if target is None:
                break
            s,missing = target
            seed = next((x for x in a.confirm_seed if x in missing), None)
            if seed is None or (s["input"],seed) in tested:
                raise Incomplete("replay did not confirm the same setting")
            tested.add((s["input"],seed))
            review = measure(s["batch_size"],s["wait_ms"],s["lanes"],seed)
    group = review["groups"][0]
    return dict(schema="ascendvox-short-search-1", tested=steps, comparison=review,
                suggestion=group["suggestion"])


def schedule(a):
    total = len(a.batch_sizes) * len(a.wait_ms) * len(a.lanes) * (1 + len(a.confirm_seed))
    return dict(lanes=a.lanes, batch_sizes=a.batch_sizes, wait_ms=a.wait_ms,
                seed=a.seed, confirm_seeds=a.confirm_seed, prepare=bool(a.calibration_manifest),
                connections_per_port=a.connections, max_trials=total,
                max_replay_seconds=total * a.seconds,
                excludes="setup, serial verification, drain and review")


def main(argv=None):
    os.umask(0o077)
    a = parse(argv)
    if a.plan:
        print(json.dumps(schedule(a)))
        return 0
    try:
        if not a.launcher.is_file():
            raise Incomplete("supply --launcher pointing to the verified ascendvox.sh")
        a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        result = search(a)
        save(a.out / "report.json", result)
        print(json.dumps(result["suggestion"], ensure_ascii=False, allow_nan=False))
        return int(result["suggestion"] is None)
    except Incomplete as exc:
        print(str(exc), file=sys.stderr)
    except (OSError, KeyError, ValueError, IndexError, TypeError, wave.Error, EOFError) as exc:
        print(f"Search incomplete ({type(exc).__name__}). Use a fresh output directory and check the logs.",
              file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
