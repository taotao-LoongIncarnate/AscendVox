#!/usr/bin/env python3
"""Compare local Direct routes and widths on one held-out order and recommend a quality-gated route."""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
import wave

KIT = Path(__file__).resolve().parents[1]
START = KIT / "start.sh"
SCORER = KIT / "tools/regional_score.py"
OBJECTIVES = {"hot": "hot_order_s", "call": "wall_s", "first-use": "one_call_including_fit_s",
              "steady": "steady_order_s"}
METHODS = {"ordinary": None, "graded": "graded_5_2_v1", "fitted": "position_fit4_v1"}


def require(valid, why):
    if not valid:
        raise ValueError(why)


def unique(items):
    obj = dict(items)
    require(len(items) == len(obj), "duplicate JSON key")
    return obj


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lines(path):
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=unique)
            rid = row.get("request_id") if isinstance(row, dict) else None
            require(isinstance(rid, str) and rid.strip() and rid not in seen, f"invalid or repeated ID at row {n}")
            seen.add(rid)
            yield rid, row


def pcm(path):
    require(path.is_file(), "missing local audio file")
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wav:
            require((wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype())
                    == (1, 16000, 2, "NONE"), "expected mono 16 kHz PCM16 WAV")
            n = wav.getnframes()
            require(16000 <= n <= 64000, "each clip must be 1–4 seconds long")
            data = wav.readframes(n + 1)
            require(len(data) == 2 * n, "truncated WAV or partial sample")
    else:
        require(path.suffix.lower() == ".pcm", "expected .wav or raw 16 kHz mono PCM16LE .pcm")
        with path.open("rb") as stream:
            data = stream.read(128001)
        require(32000 <= len(data) <= 128000 and not len(data) % 2, "invalid PCM length")
    return data


def acoustic_features(pcm):
    """Describe duration, log level, crest, zero crossings, activity and quiet margins."""
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    if not 16000 <= len(samples) <= 64000:
        raise ValueError("Expected 1 to 4 seconds of audio")
    blocks = [samples[i:i + 320] for i in range(0, len(samples), 320)]
    power = [sum(x * x for x in row) / len(row) for row in blocks]
    rms = math.sqrt(sum(power) / len(power))
    if not rms:
        return None
    active = [i for i, p in enumerate(power) if p >= max(power) / 1000]
    rate = sum((x < 0) != (y < 0) for x, y in zip(samples, samples[1:])) / len(samples)
    return (len(samples) / 16000, math.log10(rms), math.log10(max(map(abs, samples)) / rms),
            rate, len(active) / len(power), active[0] / len(blocks),
            (len(blocks) - 1 - active[-1]) / len(blocks))


def medoids(features):
    """Greedy four-medoid search. Input order breaks ties and must be stable."""
    # Robust scale and bound individual coordinates. Emphasize duration and level.
    if len(features) < 4:
        raise ValueError("Need four distinct non-silent clips")
    scales = []
    for column in zip(*features):
        lo, _, hi = statistics.quantiles(column, n=4, method="inclusive")
        scales.append(max(hi - lo, .0001))
    weights = (2, 1, .5, 1, 1, .5, .5)

    def dist(a, b):
        return sum(w * min(4, abs(x - y) / z)
                   for w, x, y, z in zip(weights, a, b, scales))

    matrix = [[0.] * len(features) for _ in features]
    for i, a in enumerate(features):
        for j in range(i):
            matrix[i][j] = matrix[j][i] = dist(a, features[j])
    best = [math.inf] * len(features)
    chosen = []
    for _ in range(4):
        i = min((i for i in range(len(features)) if i not in chosen),
                key=lambda i: sum(map(min, matrix[i], best)))
        best = list(map(min, matrix[i], best))
        chosen.append(i)
    return sorted(chosen)


def recordings(source):
    for rid, row in lines(source):
        lang = row.get("language")
        require(isinstance(lang, str) and lang.strip() and isinstance(row.get("path"), str),
                "missing explicit language or path")
        path = source.parent / row["path"]
        audio = pcm(path)
        pin = hashlib.sha256(audio).hexdigest()
        require(str(row.get("pcm_sha256", pin)).lower() == pin, "manifest PCM digest mismatch")
        frozen = dict(request_id=rid, language=lang, path=str(path), pcm_sha256=pin)
        yield frozen, audio


def freeze(source, destination, train=False):
    clips = {}
    with destination.open("x", encoding="utf-8") as stream:
        for row, audio in recordings(source):
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            clips[row["request_id"]] = (row["pcm_sha256"], len(audio) // 2, row["language"])
            if train and len(clips) == 4:
                break
    require(clips, "empty manifest")
    return clips


def representative_order(source, destination, *, languages=None):
    """Select without labels. Bound the pairwise search independently of order size."""
    before = sha(source)
    pool, seen = {}, set()
    rows = active = 0
    for row, audio in recordings(source):
        rows += 1
        require(languages is None or row["language"] in languages, "unregistered language in calibration")
        pin = row["pcm_sha256"]
        if pin in seen:
            continue
        seen.add(pin)
        if not any(audio):
            continue
        active += 1
        # Retain a reproducible, order-independent sample, even on a large order.
        if len(pool) == 256:
            largest = max(pool)
            if pin >= largest:
                continue
            del pool[largest]
        pool[pin] = row, acoustic_features(audio)
    require(sha(source) == before, "calibration order changed during selection")
    keys = sorted(pool)
    selected = [keys[i] for i in medoids([pool[k][1] for k in keys])]
    with destination.open("x", encoding="utf-8") as stream:
        for pin in selected:
            stream.write(json.dumps(pool[pin][0], ensure_ascii=False) + "\n")
    stats = dict(method="representative", rows=rows, distinct=len(seen),
                 distinct_non_silent=active, candidates=len(pool),
                 selected_seconds=[pool[k][1][0] for k in selected])
    return selected, seen, stats


def prefix_order(valid, clips, tmp):
    """Send each shorter whole-second prefix, then the final exactly once."""
    submitted, finals = {}, {}
    order = tmp / "prefix-order.jsonl"
    with order.open("x", encoding="utf-8") as stream:
        for i, (rid, row) in enumerate(lines(valid)):
            pin, n, lang = clips[rid]
            data = pcm(Path(row["path"]))
            require(hashlib.sha256(data).hexdigest() == pin, "validation PCM changed before prefix extraction")
            for end in [*range(16000, n, 16000), n]:
                key = f"{i}-{end}"
                if end == n:
                    finals[key] = rid
                    path, digest = row["path"], pin
                else:
                    path = tmp / (key + ".pcm")
                    part = data[:2 * end]
                    path.write_bytes(part)
                    digest = hashlib.sha256(part).hexdigest()
                submitted[key] = (digest, end, lang)
                item = dict(request_id=key, language=lang, path=str(path), pcm_sha256=digest)
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return order, submitted, finals


def labels(source, destination, clips, words):
    with destination.open("x", encoding="utf-8") as stream:
        count = 0
        for rid, row in lines(source):
            require(rid in clips, "reference ID outside validation set")
            pin, _, lang = clips[rid]
            group, text = row.get("group", "all"), row.get("reference")
            require(isinstance(group, str) and group.strip() and len(group) <= 96, "invalid group name")
            require(isinstance(text, str) and words(text), "missing or empty reference")
            require(row.get("language", lang) == lang and str(row.get("pcm_sha256", pin)).lower() == pin,
                    "reference language or PCM digest mismatch")
            label = dict(request_id=rid, group=group, reference=text, pcm_sha256=pin)
            if "critical_phrases" in row:
                label["critical_phrases"] = row["critical_phrases"]
            stream.write(json.dumps(label) + "\n")
            count += 1
    require(count == len(clips), "one reference required for every validation ID")


def invoke(out, name, argv, model_id):
    start = time.monotonic()
    with (out / (name + ".stdout")).open("xb") as stdout, (out / (name + ".stderr")).open("xb") as stderr:
        result = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
    metrics = dict(wall_s=time.monotonic() - start, exit_code=result.returncode)
    if result.returncode == 0:
        try:
            receipt = load(out / (name + ".stdout"))
            if isinstance(receipt, dict) and receipt.get("ok") is True and receipt.get("model_id") == model_id:
                return metrics, receipt
        except ValueError:
            pass
    metrics["error"] = "Direct failed or returned an invalid receipt"
    return metrics, None


def failed_run(log_path):
    # On nonzero exit Direct withholds the success receipt. Only score the
    # matching, frozen order under this invocation's own private run directory.
    home = Path(os.environ.get("ASCENDVOX_HOME", "~/.local/share/ascendvox")).expanduser()
    log = log_path.read_text(errors="replace")
    found = re.findall(r"^物理卡 [0-9]+，运行记录保存在 (.+)$", log, re.MULTILINE)
    if len(found) == 1:
        run = Path(found[0])
        if (run.parent == home / "runs" and run.resolve() == run
                and re.fullmatch(r"[0-9]{8}-[0-9]{6}-batch-[a-z0-9_-]{8}", run.name)
                and (run / "pinned.jsonl").is_file()):
            return run


def recover_output(out, name, order):
    run = failed_run(out / (name + ".stderr"))
    if run and sha(run / "pinned.jsonl") == sha(order):
        return run / "batch/outputs/000.jsonl"


def steady_metrics(receipt, summary, output, digest, samples, window):
    """The native CLI and the Direct subprocess share the host monotonic clock."""
    start, ready, end = (summary[k] for k in ("start_ns", "ready_ns", "exit_ns"))
    orders = summary["orders"]
    require(all(type(t) is int for t in (start, ready, end)) and window[0] <= start <= ready <= end <= window[1]
            and receipt["repeat_orders"] == len(orders) == 4 and receipt["calls"] == summary["calls"]
            and receipt["output_sha256"] == digest, "invalid repeat lifecycle or first output")
    previous, elapsed, files = ready, [], []
    for i, order in enumerate(orders):
        file = output.with_name(f"{i:03d}.jsonl")
        begin, finish = order["begin"], order["finish"]
        require(type(begin) is type(finish) is int and previous <= begin < finish <= end
                and order["number"] == i and order["count"] == receipt["count"]
                and order["sample_count"] == order["success_samples"] == samples
                and order["all_complete"] is True and order["no_eos"] == order["failed"] == 0
                and order["elapsed_s"] == (finish - begin) / 1e9
                and file.resolve() == file and sha(file) == digest, "different, incomplete or mistimed repeat")
        elapsed.append(order["elapsed_s"])
        files.append(str(file))
        previous = finish
    first = orders[0]["finish"]
    require(receipt["outputs"] == files and receipt["order_elapsed_s"] == elapsed
            and receipt["load_s"] == (ready - start) / 1e9
            and receipt["cold_first_order_s"] == orders[0]["cold_s"] == (first - start) / 1e9,
            "repeat receipt mismatch")
    steady = statistics.median(elapsed[1:])
    return dict(repeat_orders=4, order_elapsed_s=elapsed, physical_widths=receipt["physical_widths"],
                first_order_s=elapsed[0], load_s=receipt["load_s"], cold_first_order_s=orders[0]["cold_s"],
                first_output_s=(first - window[0]) / 1e9, steady_order_s=steady,
                steady_audio_x=samples / 16000 / steady)


def measured(receipt, name, model_id, clips, pin, width=None, *, steady_window=None):
    folder = Path(receipt["run"])
    output = folder / "outputs/000.jsonl"
    summary = load(folder / "summary.json")
    plan = summary["execution_plan"]
    window = plan.get("short_window", {})
    repeats = 4 if steady_window else 1
    require(len(summary["orders"]) == repeats, "unexpected order count")
    order = summary["orders"][0]
    total = sum(n for _, n, _ in clips.values())
    elapsed = order["elapsed_s"]
    require(folder.resolve() == folder and output == Path(receipt["output"])
            and receipt["count"] == order["count"] == len(clips) and summary["calls"] == len(clips) * repeats
            and summary["model"] == plan["model_id"] == model_id and plan["device"] == "910B3"
            and summary["stopped_cleanly"] is True and order["all_complete"] is True
            and order["failed"] == order["no_eos"] == 0 and order["success_samples"] == order["sample_count"] == total
            and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0
            and math.isclose(elapsed, (order["finish"] - order["begin"]) / 1e9, abs_tol=1e-8),
            "incomplete batch or invalid timing")
    require(receipt["tuned"] is False and plan["engine"] == "eager" and receipt["batch_size"] == plan["batch_size"]
            and receipt["frontend"] == plan["eager_frontend"] == ("full" if name == "ordinary" else "npu-dft")
            and isinstance(window, dict) and receipt.get("short_window", False) is (name != "ordinary")
            and (name != "ordinary" or "short_window" not in plan)
            and window.get("method") == METHODS[name] and window.get("profile_sha256") == pin
            and receipt.get("short_profile_sha256") == pin, "execution plan mismatch")
    if width is not None or steady_window:
        if width is None:
            width = plan["batch_size"] if name == "ordinary" else min(8, len(clips))
        require(type(width) is int and width > 0, "invalid batch width")
        full, tail = divmod(len(clips), width)
        physical = {str(width): full * repeats} if full else {}
        if tail:
            physical[str(tail)] = repeats
        require(type(receipt["batch_size"]) is type(plan["batch_size"]) is int and receipt["batch_size"] == width
                and receipt["physical_widths"] == summary["physical_widths"] == physical
                and all(type(n) is int for data in (receipt, summary) for n in data["physical_widths"].values()),
                "actual width or unpadded tail mismatch")
    for i, ((key, (digest, n, language)), (rid, row)) in enumerate(zip(clips.items(), lines(output), strict=True)):
        require((row["index"], rid, row["pcm_sha256"], row["language"], row["samples"]) == (i, key, digest, language, n)
                and row["ok"] is True and row["eos"] is True and row["error"] is None,
                "prediction identity or completion mismatch")
    digest = sha(output)
    extra = steady_metrics(receipt, summary, output, digest, total, steady_window) if steady_window else {}
    return dict(hot_order_s=elapsed, hot_audio_x=total / 16000 / elapsed, batch_size=plan["batch_size"],
                method=window.get("method"), profile_sha256=pin, release_id=receipt["release_id"],
                run=str(folder), output_sha256=digest, summary_sha256=sha(folder / "summary.json"), **extra)


def separate_prefixes(output, filtered, submitted, finals):
    """Only complete clips have transcripts. Prefix silence can be legitimate."""
    pending = submitted.keys() - finals.keys()
    stats = dict(records=len(pending), failed=0, no_eos=0, empty=0)
    index = {key: i for i, key in enumerate(submitted)}
    with filtered.open("w", encoding="utf-8") as stream:
        for key, row in lines(output):
            require(key in index and row["index"] == index[key]
                    and (row["pcm_sha256"], row["samples"], row["language"]) == submitted[key],
                    "prefix order or PCM mismatch")
            ok = (row.get("ok") is True and row.get("eos") is True
                  and row.get("error") is None and isinstance(row.get("text"), str))
            if key in finals:
                row.update(request_id=finals[key], ok=ok)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                continue
            pending.remove(key)
            if not ok:
                stats["failed"] += 1
                stats["no_eos"] += int(row.get("error") == "no_eos" or
                                       (row.get("eos") is False and row.get("error") is None))
                stats.setdefault("first_failed", key)
            elif not row["text"].strip():
                stats["empty"] += 1
    if pending:
        stats["first_missing"] = min(pending, key=index.get)
    stats["missing"] = len(pending)
    stats["failed"] += len(pending)
    return stats


def grade(arm, output, refs, score, *, submitted=None, finals=None, language_refs=None):
    if finals is not None:
        count = len(submitted) - len(finals)
        arm["prefixes"] = dict(records=count, failed=count, missing=count, no_eos=0, empty=0)
    try:
        require(output and output.is_file() and output.resolve() == output, "no predictions")
        scored = output
        if finals is not None:
            scored = refs.with_name("finals.jsonl")
            arm["prefixes"] = separate_prefixes(output, scored, submitted, finals)
            if arm["prefixes"]["failed"]:
                arm.setdefault("error", "missing or failed prefix")
        result = score(refs, scored)
        arm["output"] = str(output)
    except (OSError, ValueError, TypeError, KeyError):
        arm.setdefault("error", "missing or untrusted predictions")
        arm["all_charged_as_missing"] = True
        scored = Path(os.devnull)
        result = score(refs, scored)
    arm["groups"] = result["groups"]
    if language_refs is not None:
        arm["languages"] = score(language_refs, scored)["groups"]
    for group in arm["groups"].values():
        # The scorer includes missing in failed, and failed in empty.
        group["failed_received"] = group["failed"] - group["missing"]
        group["empty_success"] = group["empty"] - group["failed"]
        if group["failed"] or group["empty"]:
            arm.setdefault("error", "missing, failed or empty output")


def exceeded(groups, baseline, limit):
    bad = []
    for key, row in groups.items():
        other = baseline[key]
        require(row["words"] == other["words"] and row["clips"] == other["clips"], "denominator mismatch")
        row["wer_delta_pp"] = 100 * (row["word_errors"] - other["word_errors"]) / row["words"]
        if row["wer_delta_pp"] > limit:
            bad.append(key)
    return bad


def choose(arms, limit, total_s, fit_s, objective="hot"):
    base = arms["ordinary"]
    for name, arm in arms.items():
        arm["over_limit"] = exceeded(arm["groups"], base["groups"], limit)
        if "languages" in arm:
            arm["over_language_limit"] = exceeded(arm["languages"], base["languages"], limit)
        # A complete ordinary transcription is still a WER baseline when
        # it misses a labelled amount. Only the matching routes may win.
        if any("critical_phrases" in g for g in arm["groups"].values()):
            arm["critical_missed"] = sum(g.get("critical_missed", 0) for g in arm["groups"].values())
        arm["eligible"] = (not arm["over_limit"] and not arm.get("over_language_limit")
                           and not arm.get("critical_missed") and "error" not in arm and "error" not in base)
        cost = fit_s if arm.get("route", name) == "fitted" else 0
        if objective == "steady" and "first_output_s" in arm:
            arm["first_output_including_fit_s"] = arm["first_output_s"] + cost
        if not arm["eligible"]:
            continue
        arm["one_call_including_fit_s"] = arm["wall_s"] + cost
        order = ("steady_orders", "steady_order_s") if objective == "steady" else ("hot_orders", "hot_order_s")
        for kind, metric in (order, ("direct_calls", "wall_s")):
            savings = base[metric] - arm[metric]
            arm[kind] = dict(saved_s=savings,
                             to_repay_fit=math.ceil(cost / savings) if savings > 0 else None,
                             to_repay_search=math.ceil(total_s / savings) if savings > 0 else None)
    return min((k for k in arms if arms[k]["eligible"]), key=lambda k: arms[k][OBJECTIVES[objective]], default=None)


def quality_choice(arms, fastest, objective, tolerance):
    """Compare complete finals once, within a relative cost window."""
    if fastest is None or tolerance == 0:
        return fastest
    metric = OBJECTIVES[objective]
    maximum = arms[fastest][metric] * (1 + tolerance / 100)
    def score(key):
        item = arms[key]
        return sum(g["word_errors"] for g in item["groups"].values()), item[metric]
    return min((k for k, a in arms.items() if a["eligible"] and a[metric] <= maximum), key=score)


def tune(args):
    started = time.monotonic()
    model, mid, out = args.registered, args.expect_id, args.output
    require(re.fullmatch(r"(wsp|lv3)-[a-f0-9]{64}", mid) and model.name == mid and (model / "model.json").is_file(),
            "use the registered model directory and its complete ID")
    require(math.isfinite(args.max_wer_increase_pp) and args.max_wer_increase_pp >= 0, "invalid WER limit")
    tolerance = args.quality_tie_percent
    if tolerance is None:
        tolerance = 1.0 if args.objective == "steady" else 0.0
    require(math.isfinite(tolerance) and 0 <= tolerance <= 100, "quality tie percent must be in 0..100")
    require(args.widths is None or all(1 <= n <= 32 for n in args.widths), "widths must be in 1..32")
    require(out.resolve() == out and not out.is_relative_to(KIT) and not out.is_relative_to(model),
            "choose a new private output directory outside DirectKit and the model")
    require(all(p.is_file() and p.resolve() == p for p in (SCORER, START)), "missing DirectKit tools")
    out.mkdir(mode=0o700, parents=True)
    train, valid = out / "calibration.jsonl", out / "validation.jsonl"
    selection = None
    if args.calibration_selection == "representative":
        calibration, training_audio, selection = representative_order(args.calibration_manifest, train)
    else:
        calibration = [v[0] for v in freeze(args.calibration_manifest, train, train=True).values()]
        training_audio = set(calibration)
    clips = freeze(args.manifest, valid)
    require(len(set(calibration)) == 4, "need four distinct calibration recordings in the first four rows")
    require(training_audio.isdisjoint(pin for pin, _, _ in clips.values()), "calibration and validation PCM overlap")
    combined = hashlib.sha256("".join(calibration).encode("ascii")).hexdigest()
    scorer = runpy.run_path(str(SCORER))
    args_model = ["--registered", str(model), "--expect-id", mid]
    prefix = ["bash", str(START)]
    batch = [*prefix, "batch", *args_model, "--manifest"]
    flags = {"ordinary": [], "graded": ["--short-window"]}
    arms = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        refs = Path(tmp) / "labels.jsonl"
        labels(args.references, refs, clips, scorer["words"])
        # Validate ordered critical values before spending any device time.
        scorer["score"](refs, Path(os.devnull))
        report = dict(schema="ascendvox-tune-short-v1", model_id=mid, calibration_sha256=combined,
                      order_sha256=sha(valid), normalized_labels_sha256=sha(refs), records=len(clips),
                      audio_s=sum(c[1] for c in clips.values()) / 16000, max_wer_increase_pp=args.max_wer_increase_pp,
                      arms=arms, selection_metric=OBJECTIVES[args.objective], scorer_sha256=sha(SCORER),
                      scope="Single local order per route. Check quality again on unseen speech. No capacity guarantee.")
        if selection:
            report["calibration_selection"] = selection
        order, submitted, finals = valid, clips, None
        submitted_s = report["audio_s"]
        if args.check_prefixes:
            order, submitted, finals = prefix_order(valid, clips, Path(tmp))
            require(training_audio.isdisjoint(pin for pin, _, _ in submitted.values()), "calibration PCM matches a prefix")
            submitted_s = sum(c[1] for c in submitted.values()) / 16000
            report["prefix_check"] = dict(submitted_records=len(submitted), prefix_records=len(submitted) - len(clips),
                                          submitted_audio_s=submitted_s, prefix_audio_s=submitted_s - report["audio_s"],
                                          submitted_order_sha256=sha(order))
            report["scope"] = ("Costs and speed cover the mixed order. WER and CER cover finals only. "
                               "This offline check does not measure online capacity.")
        repeats = 4 if args.objective == "steady" else 1
        if repeats > 1:
            report.update(repeat_orders=repeats, scope=(
                "Each candidate runs four identical orders in one process. Rank the median of orders 2–4. "
                "Score finals once. Speed includes any prefixes. This does not measure online capacity."))
        # The suggested command only submits finals. A prefix must not inflate its usable width.
        widths = [len(clips) if args.check_prefixes and len(clips) < 8 else None]
        language_refs = None
        if args.widths:
            widths = list(dict.fromkeys(min(n, len(clips)) for n in args.widths))
            report.update(requested_widths=args.widths, widths=widths)
            language_refs = Path(tmp) / "languages.jsonl"
            with language_refs.open("x", encoding="utf-8") as stream:
                for rid, label in lines(refs):
                    label["group"] = clips[rid][2]
                    stream.write(json.dumps(label, ensure_ascii=False) + "\n")
            report["language_labels_sha256"] = sha(language_refs)
        repeat_flags = ["--repeat-orders", str(repeats)] if repeats > 1 else []
        frames = getattr(args,"short_frames",288)
        options = ["--short-frames", "256"] if frames == 256 else []
        prep, receipt = invoke(out, "prepare", [*prefix, "prepare-short", *args_model, *options, "--manifest", str(train)], mid)
        report["prepare"] = prep
        if receipt:
            try:
                path, pin = Path(receipt["short_profile"]), receipt["short_profile_sha256"]
                require(path == Path(receipt["run"]) / "short-profile.json" and path.resolve() == path and sha(path) == pin
                        and receipt["teacher_rows"] == 4 and receipt["calibration_sha256"] == combined, "invalid fit")
                profile = load(path)
                require(receipt.get("short_frames", 288) == frames
                        and (frames == 288 or profile.get("schema") == "whisper-c256-v1"),
                        "wrong number of fitted positions")
                prep["short_frames"] = frames
                require(profile["model_id"] == mid and profile["method"] == METHODS["fitted"]
                        and profile["teacher_rows"] == 4 and profile["calibration_sha256"] == combined, "wrong fit")
                prep.update(short_profile=str(path), short_profile_sha256=pin, release_id=receipt["release_id"])
                flags["fitted"] = ["--short-window", "--short-profile", str(path), "--short-profile-sha256", pin]
            except (OSError, KeyError, ValueError, TypeError):
                prep["error"] = "profile identity mismatch"
        candidates = [("ordinary", "ordinary", None)]
        for width in widths:
            for route in ("graded", "fitted"):
                candidates.append((f"{route}-b{width}" if args.widths else route, route, width))
        commands = {}
        for name, route, width in candidates:
            output = None
            arm = dict(error="no verified calibration", wall_s=None, exit_code=None)
            if route in flags:
                commands[name] = flags[route] + (["--short-batch-size", str(width)] if width is not None else [])
                begin = time.monotonic_ns() if repeats > 1 else None
                arm, result = invoke(out, name, [*batch, str(order), *commands[name], *repeat_flags], mid)
                window = (begin, time.monotonic_ns()) if repeats > 1 else None
                try:
                    if result is None:
                        output = recover_output(out, name, order)
                    else:
                        output = Path(result["output"])
                        digest = prep["short_profile_sha256"] if route == "fitted" else None
                        arm.update(measured(result, route, mid, submitted, digest, width, steady_window=window))
                        if route == "fitted":
                            require(result.get("short_frames",288) == frames, "fitted positions changed")
                            arm["short_frames"] = frames
                        if width is not None:
                            arm["physical_widths"] = result["physical_widths"]
                        if route != "ordinary":
                            require(arm["release_id"] == arms["ordinary"].get("release_id"), "Direct release changed")
                        if route == "fitted":
                            require(arm["release_id"] == prep["release_id"], "fit from another release")
                        arm["wall_audio_x"] = submitted_s * repeats / arm["wall_s"]
                except (OSError, KeyError, ValueError, TypeError):
                    arm["error"] = "unverified order, plan or receipt"
            if args.widths:
                arm.update(route=route, width=width)
            grade(arm, output, refs, scorer["score"], submitted=submitted, finals=finals, language_refs=language_refs)
            require(sha(valid) == report["order_sha256"] and sha(refs) == report["normalized_labels_sha256"]
                    and (language_refs is None or sha(language_refs) == report["language_labels_sha256"])
                    and (finals is None or sha(order) == report["prefix_check"]["submitted_order_sha256"]),
                    "frozen inputs changed")
            arms[name] = arm
    report["total_wall_s"] = time.monotonic() - started
    fastest = choose(arms, args.max_wer_increase_pp, report["total_wall_s"], prep["wall_s"], args.objective)
    winner = quality_choice(arms, fastest, args.objective, tolerance)
    report.update(fastest=fastest, quality_tie_percent=tolerance)
    report.update(selected=winner, reuse_command=shlex.join([*batch, str(valid), *commands[winner]]) if winner else None)
    if winner and arms[winner].get("route", winner) == "fitted":
        require(sha(Path(prep["short_profile"])) == prep["short_profile_sha256"], "fit changed during search")
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(dict(report=str(out / "report.json"), report_sha256=sha(out / "report.json"),
                          fastest=fastest, quality_tie_percent=tolerance, selected=winner,
                          reuse_command=report["reuse_command"])))
    return 0 if winner else 1


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for option in ("registered", "calibration-manifest", "manifest", "references", "output"):
        cli.add_argument("--" + option, type=lambda path: Path(path).expanduser().absolute(), required=True)
    cli.add_argument("--expect-id", required=True)
    cli.add_argument("--calibration-selection", choices=("first", "representative"), default="first",
                     help="use the first four rows or select four distinct recordings by acoustic coverage")
    cli.add_argument("--short-frames", type=int, choices=(288,256), default=288,
                     help="positions for the fitted arm, graded always uses 288")
    cli.add_argument("--check-prefixes", action="store_true",
                     help="also require completion of whole-second previews before each final")
    cli.add_argument("--widths", nargs="+", metavar="N", type=int, action="extend",
                     help="compare short batch widths 1..32, also gate each language by WER")
    cli.add_argument("--objective", choices=tuple(OBJECTIVES), default="hot",
                     help="compare one order, a Direct call, first use with fit, or the median of orders 2–4 (steady)")
    cli.add_argument("--quality-tie-percent", type=float, metavar="PERCENT",
                     help="prefer fewer word errors within this percent of the fastest eligible time "
                          "(1 for steady, 0 otherwise, range 0..100)")
    cli.add_argument("--max-wer-increase-pp", type=float, default=0.5, help="per-group WER increase in percentage points")
    try:
        return tune(cli.parse_args())
    except (OSError, ValueError, TypeError, KeyError, EOFError, wave.Error, OverflowError) as exc:
        print(f"Cannot tune. {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
