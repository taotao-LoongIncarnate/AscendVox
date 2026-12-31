"""One held-out WAV order, one registered Whisper model, fresh Direct processes.

The outer tool supplies absolute paths and calls execute(args). Use the host's
standard library, outside the Direct lock. Only Direct performs inference.
"""
from copy import copy
from pathlib import Path
import hashlib
import json
import math
import re
import runpy
import shlex
import time
import wave

SCORE = runpy.run_path(str(Path(__file__).with_name("regional_score.py")))
RATE = 16000
SHORT = ("short-graded", "short-fitted", "short-fitted-256")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def inspect_order(manifest):
    """Pin the samples actually used to compute the denominator. Keep no PCM."""
    clips, distinct = {}, {}
    for line, item in SCORE["rows"](manifest):
        rid, lang = item["request_id"], item.get("language")
        require(rid not in clips and isinstance(lang, str) and lang and isinstance(item.get("path"), str),
                f"Invalid order or duplicate request at line {line}")
        path = (manifest.parent / item["path"]).resolve(strict=True)
        require(path.suffix.lower() == ".wav" and path.is_file(), f"Expected WAV at line {line}")
        try:
            with wave.open(str(path), "rb") as wav:
                count = wav.getnframes()
                require(wav.getparams()[:3] == (1, 2, RATE) and wav.getcomptype() == "NONE"
                        and 0 < count <= 30 * RATE, f"Expected nonempty mono 16 kHz PCM16 up to 30 s at line {line}")
                pcm = wav.readframes(count + 1)
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"Invalid PCM16 WAV at line {line}") from exc
        pin = hashlib.sha256(pcm).hexdigest()
        require(len(pcm) == 2 * count and item.get("pcm_sha256", pin) == pin,
                f"Changed or truncated WAV at line {line}")
        clips[rid] = dict(request_id=rid, language=lang, samples=count, pcm_sha256=pin, path=str(path))
        if pcm != pcm[:2] * count:
            distinct[pin] = count
    require(clips, "Empty batch order")
    return clips, distinct


def references(source, clips):
    refs, seen = [], set()
    for line, row in SCORE["rows"](source):
        rid = row["request_id"]
        clip = clips.get(rid)
        require(clip and rid not in seen and row.get("language", clip["language"]) == clip["language"]
                and row.get("pcm_sha256", clip["pcm_sha256"]) == clip["pcm_sha256"]
                and isinstance(row.get("reference"), str) and SCORE["words"](row["reference"])
                and isinstance(row.get("group"), str) and row["group"].strip() and len(row["group"]) <= 96,
                f"Missing or mismatched reference at line {line}")
        if "critical_phrases" in row:
            SCORE["_phrases"](row, line)
        refs.append(dict(row, language=clip["language"], pcm_sha256=clip["pcm_sha256"]))
        seen.add(rid)
    require(len(refs) == len(clips), "One matching reference is required for every WAV")
    return refs


def calibration(a, clips):
    if not a.native or (a.expect_id and not a.expect_id.startswith("lv3-")):
        return None, "Needs a compatible full Large-v3 registration"
    if len(clips) < 10:
        return None, "DHI needs at least 10 recordings in the order"
    if not a.calibration_manifest:
        return None, "No separate DHI calibration order"
    rows, lengths = inspect_order(a.calibration_manifest)
    if any(c["pcm_sha256"] in lengths for c in clips.values()):
        return None, "Keep calibration speech separate from evaluation"
    if (len(lengths) < 44 or sum(32000 <= n <= 64000 for n in lengths.values()) < 16
            or sum(n > 64000 for n in lengths.values()) < 20):
        return None, "Need 44 different nonconstant calibration WAVs, including 16 at 2–4 s and 20 over 4 s"
    if not a.plan and not (a.native_dir / "native_dhi.py").is_file():
        return None, "Matching native DHI tool unavailable"
    return rows, None


def graph_width(count, ordinary):
    # Respect the memory-based Direct width. A slightly smaller exact divisor
    # avoids an extra graph capture for the partial final batch.
    limit = min(count, ordinary["batch_size"], 8 if ordinary["decoder_layers"] >= 24 else 16)
    return next((n for n in range(limit, limit * 4 // 5, -1) if count % n == 0), limit)


def short_width(count, depth, objective):
    """Favour an exact divisor on cold starts, full batches on a resident process."""
    limit = min(count, 32 if depth <= 6 else 16 if depth <= 12 else 8)
    floor = limit // 2 if objective == "cold" else limit * 9 // 10
    return next((n for n in range(limit, floor, -1) if count % n == 0), limit)


def fit_short(a, frames):
    """Fit once, outside all per-order timings. A failed fit excludes only that variant."""
    sweep = runpy.run_path(str(Path(__file__).with_name("sweep_short.py")))
    sub = copy(a)
    sub.out = a.out / f"calibrate-{frames}"
    sub.out.mkdir(mode=0o700)
    sub.calibration_manifest = a.short_fit_manifest
    sub.calibration_selection = "representative"
    sub.short_frames = frames
    before = time.monotonic_ns()
    try:
        sweep["prepare"](sub, sweep["invoke"])
        require(sub.short_profile.is_absolute() and sha(sub.short_profile) == sub.short_profile_sha256,
                "Missing short-window profile or wrong digest")
    except (sweep["Incomplete"], ValueError, KeyError, TypeError, OSError) as exc:
        reason = str(exc) if isinstance(exc, (sweep["Incomplete"], ValueError)) else "Invalid fit receipt"
        return dict(ready=False, reason=reason, wall_s=(time.monotonic_ns()-before)/1e9)
    return dict(ready=True, wall_s=(time.monotonic_ns()-before)/1e9, frames=sub.short_frames,
                short_profile=str(sub.short_profile), short_profile_sha256=sub.short_profile_sha256)


def command(a, route, width=None, *, multiple=False, arm=None):
    prefix = ["bash", str(a.launcher), "direct"]
    model = ["--registered", str(a.registered), "--expect-id", a.expect_id]
    if route in SHORT:
        flags = ["--short-repeat-guard"] if arm["repeat_guard"] else []
        if route != "short-graded":
            flags += ["--short-profile", arm["profile"], "--short-profile-sha256", arm["profile_sha256"]]
        if not multiple:
            return prefix + ["batch", *model, "--short-window", "--short-batch-size", str(width), *flags]
        if route == "short-graded":
            flags += ["--short-positions", "graded"]
        return prefix + ["app", "--frontend", "npu-dft", "--", "offline", "--device", "910B3", *model,
                         "--engine", "eager", "--batch-size", str(width), "--encoder-attention", "short-graph",
                         "--decoder-mode", "vector-graph", "--eos-interval", "4", *flags]
    if not multiple:
        if route == "ordinary":
            return prefix + ["batch", *model]
        if route == "dhi":
            return prefix + ["python", "--", str(a.native_dir / "native_dhi.py"), *model,
                             "--calibration-manifest", str(a.out / "calibration.jsonl")]
    base = ["--", "offline", "--device", "910B3", *model]
    if route == "dhi":
        return prefix + ["app", *base, "--offline-policy", "fast", "--calibration", str(a.out / "dhi/calibration")]
    trial = route != "ordinary"
    flags = ["--encoder-attention", "fused-graph", "--decoder-mode", "vector-graph"] if route == "full-graph" else []
    if trial:
        flags += ["--eos-interval", "4"]
    return prefix + ["app", "--frontend", "npu-dft" if trial else "full", *base, "--engine", "eager",
                     "--batch-size", str(width) if route == "full-graph" else "auto", *flags]


def launch(a, winner):
    """One command for a new order. For warm use, pass multiple actual orders."""
    route = winner["route"]
    multi = a.objective == "warm"
    flags = command(a, route, winner.get("batch_size"), multiple=multi, arm=winner)
    path = a.out / "run-batch.sh"
    with path.open("x", encoding="utf-8") as script:
        script.write("#!/usr/bin/env bash\nset -euo pipefail\numask 077\n")
        count = ">= 1" if multi else "== 1"
        usage = "one or more absolute order paths" if multi else "one absolute order path"
        script.write(f'(( $# {count} )) || {{ echo "Pass {usage}" >&2; exit 2; }}\n')
        script.write('args=()\nfor file in "$@"; do\n'
                     '  [[ "$file" = /* && -f "$file" ]] || { echo "Use absolute order paths" >&2; exit 2; }\n'
                     '  args+=(--manifest "$file")\ndone\n')
        if multi or route not in ("ordinary", *SHORT):
            script.write("root=$(mktemp -d -- " + shlex.quote(str(a.out / "order-XXXXXXXX")) + ")\n")
            script.write('echo "Run directory: $root/run" >&2\nargs+=(--run "$root/run")\n')
        script.write("exec " + shlex.join(flags) + ' "${args[@]}"\n')
    path.chmod(0o700)
    return str(path)


def predictions(path, clips):
    """Reject partial or reordered outputs. Compare text and tokens without retaining transcripts."""
    signature = []
    with path.open("rb") as stream:
        for i, (raw, clip) in enumerate(zip(stream, clips.values(), strict=True)):
            row = json.loads(raw)
            require(row["index"] == i and all(row[k] == clip[k] for k in
                    ("request_id", "language", "pcm_sha256", "samples")), "Output order or WAV identity changed")
            require(row["ok"] is True and row["eos"] is True and row["error"] is None
                    and isinstance(row["text"], str) and SCORE["words"](row["text"])
                    and isinstance(row["tokens"], list) and row["tokens"]
                    and all(type(t) is int and t >= 0 for t in row["tokens"]),
                    "Failed, empty or unfinished transcription")
            signature.append(hashlib.sha256(json.dumps([row["text"], row["tokens"]]).encode()).digest())
    return signature


def measure(folder, arm, clips, expected_id, repeats, window, receipt):
    """Reconcile Direct and native clocks on the same host monotonic timeline."""
    summary = read(folder / "summary.json")
    orders = summary["orders"]
    native = arm["route"] == "dhi"
    count, samples = len(clips), sum(row["samples"] for row in clips.values())
    seconds = samples / RATE
    start, ready = summary["start_ns"], summary["ready_ns"]
    end = summary["end_ns" if native else "exit_ns"]
    require(summary["model"] == expected_id and summary["stopped_cleanly"] is True and len(orders) == repeats
            and window[0] <= start <= ready <= end <= window[1], "Unexpected model, order count or lifecycle")
    if native:
        require(receipt["stage"] == "completed" and receipt["route"] == "DHI"
                and receipt["model_id"] == expected_id and receipt["rows"] == count
                and receipt["repeat_orders"] == repeats and receipt["calibration_overlap_rows"] == 0
                and receipt["summary_sha256"] == sha(folder / "summary.json")
                and summary["backend"] == "DHI registered 910B3" and summary["new_calibration"] is True
                and receipt["weights_sha256"] == summary["weights_sha256"]
                and receipt["calibration_key"] == summary["calibration_key"], "DHI receipt or calibration mismatch")
        arm.update(weights_sha256=summary["weights_sha256"], calibration_sha256=receipt["calibration_sha256"])
        pin = runpy.run_path(str(Path(__file__).with_name("dhi_fit.py")))["measured"](
            folder, receipt["calibration_key"])
        if pin is not None and pin["probe_sha256"] == receipt.get("probe_sha256"):
            arm["dhi_fit"] = pin
    else:
        plan = summary["execution_plan"]
        width = plan["batch_size"]
        short = arm["route"] in SHORT
        require(plan["model_id"] == expected_id and plan["device"] == "910B3" and plan["dtype"] == "float16"
                and summary["engine"] == "eager" and summary["calls"] == count * repeats
                and (short or ("short_window" not in plan and plan["context"]["encoder"] == 1500))
                and type(width) is int and 1 <= width <= 32, "Expected a complete 910B3 order")
        full, tail = divmod(count, width)
        physical = {str(width): full * repeats} if full else {}
        if tail:
            physical[str(tail)] = repeats
        require(summary["physical_widths"] == physical, "Missing or padded physical batch")
        if arm["route"] == "ordinary":
            require(receipt["ok"] is True and receipt["model_id"] == expected_id and receipt["count"] == count
                    and Path(receipt["output"]) == folder / "outputs/000.jsonl" and plan["batch_request"] == "auto"
                    and plan["eager_frontend"] == "full", "Ordinary batch receipt mismatch")
        elif arm["route"] == "full-dft":
            require(plan["eager_frontend"] == "npu-dft" and plan["eos_interval"] == 4
                    and plan["batch_request"] == "auto" and summary["decoder_work"]["interval"] == 4,
                    "Full-window DFT execution mismatch")
        else:
            expected = "short-graph" if short else "fused-graph"
            require(plan["eager_frontend"] == "npu-dft" and plan["eos_interval"] == 4
                    and width == arm["batch_size"] and plan["encoder_trial"]["mode"] == expected
                    and plan["decoder_trial"]["mode"] == "vector-graph"
                    and summary["encoder_work"]["graph"]["replays"] == physical
                    and summary["fixed_decoder"]["failed"] is False, "Graph execution mismatch")
            if short:
                window_plan = plan["short_window"]
                pin = arm.get("profile_sha256")
                method = "graded_5_2_v1" if arm["route"] == "short-graded" else "position_fit4_v1"
                guard = "periodic_suffix_20_v1" if arm["repeat_guard"] else None
                require(receipt["ok"] is True and receipt["short_window"] is True
                        and receipt["model_id"] == expected_id and receipt["count"] == count
                        and receipt["batch_size"] == width and receipt["physical_widths"] == physical
                        and Path(receipt["output"]) == folder / "outputs/000.jsonl"
                        and window_plan["method"] == method and plan.get("short_repeat_guard") == guard
                        and window_plan["rows"] == plan["context"]["encoder"] == arm["frames"]
                        and window_plan.get("profile_sha256") == receipt.get("short_profile_sha256") == pin
                        and bool(pin) == (method == "position_fit4_v1"), "Short-window execution mismatch")
        arm.update(weights_sha256=plan["weights_sha256"], decoder_layers=plan["graphs"]["decoder_layers"],
                   batch_size=width, physical_widths=physical, frontend=plan["eager_frontend"])
    elapsed, prior = [], ready
    for i, order in enumerate(orders):
        begin, finish = order["begin"], order["finish"]
        require(prior <= begin < finish <= end and order["count"] == count and order["failed"] == order["empty"] == 0
                and math.isclose(order["valid_audio_s"], seconds) and order["elapsed_s"] == (finish - begin) / 1e9,
                "Incomplete order, unexpected duration or invalid clock")
        path = folder / "outputs" / f"{i:03d}.jsonl"
        if native:
            require(order["engine807"]["choice"] == "DHI" and order["engine807"]["order_calls"] > 0
                    and receipt["orders"][i]["output_sha256"] == sha(path), "Missing calibrated DHI execution")
        else:
            require(order["all_complete"] is True and order["no_eos"] == 0 and order["number"] == i
                    and order["sample_count"] == order["success_samples"] == samples, "Incomplete eager order")
        outputs = predictions(path, clips)
        if i == 0:
            first = outputs
        else:
            require(first == outputs, "Repeat text or tokens changed")
        prior = finish
        elapsed.append((finish - begin) / 1e9)
    wall = (window[1] - window[0]) / 1e9
    arm.update(run=str(folder), output=str(folder / "outputs/000.jsonl"), audio_seconds=seconds,
               first_output_s=(orders[0]["finish"] - window[0]) / 1e9,
               order_elapsed_s=elapsed, command_wall_s=wall, engine_startup_s=(ready - start) / 1e9,
               engine_cold_s=(orders[0]["finish"] - start) / 1e9, all_orders_x=seconds * repeats / wall,
               cold_x=seconds / wall if repeats == 1 else None,
               warm_x=seconds * (repeats - 1) / sum(elapsed[1:]) if repeats > 1 else None)
    arm["speedup"] = arm["warm_x"] if repeats > 1 else arm["cold_x"]
    return first


def loader_failure(folder, route):
    """Only expose allowlisted library names and ABI versions from private logs."""
    files = [(route+".log", folder/(route+".log"))]
    if route == "dhi":
        files.insert(0, ("dhi/inference.log", folder/"dhi/inference.log"))
    for label, path in files:
        try:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 131072))
                lines = stream.read().decode("utf-8", "replace").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            match = re.search(r"\b((?:GLIBCXX|GLIBC|CXXABI)_\d+(?:\.\d+)+)"+r"['\x60]?\s+not found\b", line)
            if not match:
                continue
            library = next((x for x in ("bucket8.so", "sa.so", "libsmallln.so", "decode64.so")
                            if "/"+x in line), "native library")
            return dict(library=library, missing=match.group(1), log=label)



def failed_ordinary(a, clips):
    """Surface confirmed model loops without scoring a partial baseline or retrying customer audio."""
    here = Path(__file__).parent
    run = runpy.run_path(str(here/"tune_short.py"))["failed_run"](a.out/"ordinary.log")
    if not run:
        return
    pinned = [json.loads(row) for row in (run/"pinned.jsonl").read_text().splitlines()]
    if pinned != [{k:v for k,v in item.items() if k != "samples"} for item in clips.values()]:
        return
    diag = runpy.run_path(str(here/"recover_batch.py"))["diagnose"](run)
    if not diag["no_eos"]:
        return
    command = ["bash",str(a.launcher),"recover-batch","--batch",str(run)]
    diag.pop("details")
    diag["diagnose"] = shlex.join(command)
    if diag["retry_candidates"]:
        diag["retry"] = shlex.join(command + ["--retry","--registered",str(a.registered),
                                               "--out",str(a.out/"retry")])
        if (a.out/"labels.jsonl").is_file():
            diag["score"] = shlex.join(command + ["--score",str(a.out/"retry"),
                                                  "--manifest",str(a.out/"order.jsonl"),
                                                  "--references",str(a.out/"labels.jsonl")])
    return diag


def trial(a, arm, clips, repeats):
    route = arm["route"]
    argv = command(a, route, arm.get("batch_size"), arm=arm)
    # Only the paired host edition can persist a fit. Cold order scripts
    # and standalone native_dhi.py installations keep their original CLI.
    if route == "dhi" and a.native_dir == Path(__file__).resolve().parents[1] / "native":
        argv.append("--save-dhi-fit")
    folder = a.out / route
    if route in ("full-graph", "full-dft"):
        argv += ["--manifest", str(a.out / "order.jsonl")] * repeats
    else:
        argv += ["--manifest", str(a.out / "order.jsonl"), "--repeat-orders", str(repeats)]
    direct_batch = route in ("ordinary", *SHORT)
    if not direct_batch:
        argv += ["--run", str(folder)]
    stdout = a.out / (route + ".stdout")
    run_direct = runpy.run_path(str(Path(__file__).with_name("sweep_short.py")))["run_direct"]
    before = time.monotonic_ns()
    proc = run_direct(argv, stdout, a.out / (route + ".log"))
    after = time.monotonic_ns()
    arm.update(exit_code=proc.returncode, command_wall_s=(after - before) / 1e9)
    if proc.returncode:
        arm["reason"] = f"Direct exited {proc.returncode}, see private {route}.log and {route}.stdout"
        if route in ("dhi", "full-graph", *SHORT):
            failure = loader_failure(a.out, route)
            if failure:
                arm["loader_error"] = failure
                arm["reason"] = (f'{failure["library"]} requires {failure["missing"]}. '
                                 f'Check the build and runtime ABI. See private {failure["log"]}.')
        if route == "ordinary":
            try:
                diagnosis = failed_ordinary(a, clips)
                if diagnosis:
                    arm["recovery"] = diagnosis
                    arm["reason"] = f'{diagnosis["no_eos"]} unfinished decodes, {diagnosis["periodic_no_eos"]} periodic'
            except (OSError, ValueError, KeyError, TypeError):
                pass  # retain the original Direct failure
        return None
    try:
        receipt = None
        if direct_batch:
            receipt = read(stdout)
            folder = Path(receipt["run"])
        elif route == "dhi":
            receipt = read(folder / "result.json")
            folder /= "dhi"
        return measure(folder, arm, clips, a.expect_id, repeats, (before, after), receipt)
    except (OSError, KeyError, TypeError, IndexError, ValueError) as exc:
        arm["reason"] = str(exc) if type(exc) is ValueError else "Missing or malformed Direct evidence"
        return None


def evaluate(a, arm, baseline, labels):
    """No labels means exact equality to the full-window control, never a WER claim."""
    if arm["weights_sha256"] != baseline["weights_sha256"]:
        return "Different model weights"
    if not labels:
        if arm["changed_text_or_tokens"]:
            return "Unlabelled results differ from ordinary text or tokens"
        return None
    output = Path(arm["output"])
    arm["groups"] = groups = SCORE["score"](a.out / "labels.jsonl", output)["groups"]
    arm["languages"] = (SCORE["score"](a.out / "languages.jsonl", output)["groups"]
                        if (a.out / "languages.jsonl").exists() else groups)
    words = sum(row["words"] for row in groups.values())
    errors = sum(row["word_errors"] for row in groups.values())
    missed = sum(row.get("critical_missed", 0) for row in groups.values())
    arm.update(words=words, word_errors=errors, wer_percent=100 * errors / words, critical_missed=missed)
    return quality_reason(arm, baseline, a.max_wer, a.max_wer_rise_pp)


def quality_reason(arm, baseline, max_wer, rise):
    missed = arm["critical_missed"]
    if missed:
        return f"Missed {missed} critical phrase(s)"
    for field in ("groups", "languages"):
        for key, row in arm[field].items():
            if row["failed"] or row["missing"] or row["empty"]:
                return "Missing, failed or empty output"
            if max_wer is not None and row["wer_percent"] > max_wer:
                return f"{field} WER above {max_wer:g}%"
            delta = 100 * (row["word_errors"] - baseline[field][key]["word_errors"]) / row["words"]
            if delta > rise:
                return f"{field} WER rose by {delta:.3f} percentage points"
    return None


def choose(eligible, prefer_quality):
    fastest = max(eligible, key=lambda r: r["speedup"], default=None)
    if not fastest or not prefer_quality:
        return fastest, fastest
    # Timing jitter can hide real transcription differences on hot orders.
    best = min((r for r in eligible if r["speedup"] >= .99 * fastest["speedup"]),
               key=lambda r: (r["word_errors"], -r["speedup"]))
    return best, fastest


def rescore(report, rise):
    """Apply an explicit new group budget to existing measurements. Never replace the original receipt."""
    require(math.isfinite(rise) and rise >= 0 and report["references"],
            "reselection requires labelled trials and a nonnegative word error budget")
    trials = report["trials"]
    baseline = trials[0]
    require(baseline["route"] == "ordinary" and baseline["exit_code"] == 0, "no ordinary control")
    native_only = report["routes"] == ["ordinary", "dhi"]
    eligible = []
    for arm in trials:
        if native_only and arm is baseline:
            continue
        if (arm.get("exit_code") != 0 or "critical_missed" not in arm or "speedup" not in arm
                or arm.get("weights_sha256") != baseline["weights_sha256"]):
            continue
        if quality_reason(arm, baseline, report["max_wer"], rise) is None:
            eligible.append(arm)
    best, _ = choose(eligible, report["objective"] == "warm")
    require(best, "no measured route meets this quality budget")
    return best


def execute(a, *, trial=trial, launch=launch, timing=None):
    """Select among measured routes. Planning is read-only."""
    require(a.objective in ("cold", "warm") and all(math.isfinite(n) and n >= 0
            for n in (a.max_wer_rise_pp, a.max_wer) if n is not None), "Check objective and WER limits")
    clips, _ = inspect_order(a.manifest)
    labels = references(a.references, clips) if a.references else None
    fit, unavailable = calibration(a, clips)
    repeats = 4 if a.objective == "warm" else 1
    # Match the device's operator inspection when available. A custom
    # checkpoint can still try the device frontend without graph capture.
    candidate = "full-graph" if getattr(a, "full_graph", True) else "full-dft"
    explicit_native = getattr(a, "route", "auto") == "native"
    routes = ["ordinary"] + ([] if explicit_native else [candidate]) + (["dhi"] if fit else [])
    skipped = {"dhi": unavailable} if unavailable else {}
    if not explicit_native and getattr(a, "short_cfg", None):
        routes.append("short-graded")
        if a.short_fit_manifest:
            routes.append("short-fitted")
            if a.short_cfg["fit"] == 256 and not a.quick:
                routes.append("short-fitted-256")
        else:
            skipped["short-fitted"] = "Need four distinct independent 1–4 s calibration clips"
    if candidate == "full-dft":
        skipped["full-graph"] = "Registered model lacks eligible full-window fused attention"
    report = dict(schema="ascendvox-auto-batch-v1", model_id=a.expect_id, objective=a.objective,
                  status="planned", selection=None, launch_file=None, count=len(clips),
                  reason="No inference requested", audio_seconds=sum(c["samples"] for c in clips.values()) / RATE,
                  routes=routes, skipped=skipped, repeat_orders=repeats,
                  references=bool(labels), max_wer=a.max_wer, max_wer_rise_pp=a.max_wer_rise_pp,
                  quality_rule=("WER by group and language vs ordinary, and all critical phrases"
                                if labels else "Exact ordinary text and tokens only. Recognition quality unmeasured."),
                  speedup_unit="audio seconds per wall second",
                  timing=("One full Direct command through exit, excluding external input preparation and scoring"
                          if repeats == 1 else "Orders 2–4 audio divided by total processing time in one process, "
                          "excluding launcher, load, first order, inter-order idle and shutdown"),
                  trials=[])
    if timing:
        report["timing"] = timing
    if "short-graded" in routes:
        report["short_batch_size"] = short_width(len(clips), a.geometry["decoder_layers"], a.objective)
        report["short_input_seconds"] = [1, 4]
        report["short_calibration_in_timing"] = False
    if explicit_native and not fit:
        return dict(report, status="ineligible", reason=unavailable)
    if a.max_wer is not None and not labels:
        return dict(report, status="ineligible", reason="An absolute WER limit needs references")
    if a.plan:
        return report
    require(a.launcher.is_file() and a.expect_id and a.registered and a.registered.name == a.expect_id,
            "Expected a verified launcher and a matching registration")
    a.out.mkdir(mode=0o700)
    write_rows(a.out / "order.jsonl", clips.values())
    if fit:
        write_rows(a.out / "calibration.jsonl", fit.values())
    if labels:
        write_rows(a.out / "labels.jsonl", labels)
        if any(row["group"] != row["language"] for row in labels):
            write_rows(a.out / "languages.jsonl", (dict(row, group=row["language"]) for row in labels))
    for route in routes:
        arm = dict(route=route, eligible=False, wer_percent=None)
        report["trials"].append(arm)
        if route == "full-graph":
            arm["batch_size"] = graph_width(len(clips), baseline)
        if route in SHORT:
            compact = route == "short-fitted-256"
            arm.update(batch_size=report["short_batch_size"], repeat_guard=compact, frames=256 if compact else 288)
            if route != "short-graded":
                fit_info = arm["calibration"] = fit_short(a, arm["frames"])
                if not fit_info["ready"]:
                    arm["reason"] = fit_info["reason"]
                    continue
                arm.update(profile=fit_info["short_profile"], profile_sha256=fit_info["short_profile_sha256"])
        result = trial(a, arm, clips, repeats)
        if route == "ordinary":
            if result is None:
                report["skipped"].update({k: "No reliable ordinary baseline" for k in routes[1:]})
                if "recovery" in arm:
                    report["recovery"] = arm["recovery"]
                break
            baseline, control = arm, result
        if result is not None:
            arm["changed_text_or_tokens"] = sum(x != y for x, y in zip(control, result, strict=True))
            arm["reason"] = evaluate(a, arm, baseline, labels)
            arm["eligible"] = arm["reason"] is None
            if explicit_native and route == "ordinary":
                arm["reason"] = arm["reason"] or "Reference only. Native route requested"
                arm["eligible"] = False
    eligible = [r for r in report["trials"] if r["eligible"]]
    prefer_quality = bool(a.objective == "warm" and labels)
    best, fastest = choose(eligible, prefer_quality)
    if best:
        report["fastest_route"] = fastest["route"]
        if prefer_quality:
            report["quality_tie_pct"] = 1.0
        for arm in report["trials"]:
            if arm["eligible"]:
                arm["reason"] = ("Selected" if arm is best else "More word errors within the warm rate tolerance"
                                 if arm["speedup"] > best["speedup"] else "Lower rate or tied with an earlier route")
        best["relative_to_ordinary"] = best["speedup"] / baseline["speedup"]
        best["quality_assessed"] = bool(labels)
        reason = ("Fastest eligible measured route" if labels else
                  "Fastest output-equivalent route. Recognition quality unmeasured.")
        if best["route"] != report["fastest_route"]:
            reason = "Fewer word errors within 1% of the fastest eligible warm rate"
        report.update(status="selected", selection=best, launch_file=launch(a, best), reason=reason)
    else:
        reason = ("Ordinary baseline failed. " + report["trials"][0]["reason"]
                  if len(report["trials"]) == 1 else "No eligible route. Review trial failures or quality limits.")
        report.update(status="review", reason=reason)
    with (a.out / "report.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2), file=stream)
    return report
