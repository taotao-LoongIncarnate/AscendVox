"""Bounded Direct short144 search. The outer customer launcher owns registration.

The only device operations are invocations of the reviewed field client. A passing
screen is provisional until all requested independent seeds pass on the same model,
inputs, variant and concurrency. The generated service command is never started here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shlex
import wave


VARIANTS = ("pipe20-vec40-wide16", "pipe20-vec40")
C256 = "pipe20-vec40-wide16-c256"
C256_SERVER_PIN = "269e158f62e295d3f4732ba4dbe13b5eb2ed6d001219adbdcb79ebbf6a7dfeef"
SERVER = "serve_short144.py"
CLIENT = "native_short144_b3.py"
SERVER_PIN = "9ec54ec579efb2b526b10b1fc0be0ed3debc3d518c399b9992afda6b9f97b4cb"
SCHEMA = "ascendvox-live-search-v2"


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _response(status, reason, **extra):
    return {"status": status, "reason": reason, "selection": None, "launch_file": None, **extra}


DEFAULT_LANES = (32, 64, 96, 112, 128, 136, 144, 152, 156, 160)
UPPER_LANES = (164, 168, 172, 176)


def _plan(a):
    lanes = list(DEFAULT_LANES if a.lanes is None else a.lanes)
    geometry = getattr(a,"native_positions",288)
    _check(geometry in (None,256,288), "unsupported Large-v3 position count")
    variants = (C256,*VARIANTS) if geometry is None else ((C256,) if geometry==256 else VARIANTS)
    headroom = getattr(a,"min_p95_headroom_pct",0)
    _check(0 <= headroom < 100, "invalid P95 margin")
    seeds = [a.seed, *a.confirm_seed]
    _check(lanes and all(type(k) is int and 2 <= k <= 256 and k % 2 == 0 for k in lanes)
           and lanes == sorted(set(lanes)), "need increasing even live stream counts from 2 to 256")
    _check(type(a.seconds) is int and 30 <= a.seconds <= 3600 and not a.seconds % 30,
           "live replay duration must be a multiple of 30 seconds from 30 to 3600")
    _check(all(type(k) is int and k >= 0 for k in seeds) and len(set(seeds)) == len(seeds),
           "use distinct nonnegative live screening and confirmation seeds")
    _check(a.max_wer_rise_pp is not None and all(
        v is None or type(v) in (int, float) and math.isfinite(v) and v >= 0
        for v in (a.max_wer, a.max_wer_rise_pp)), "invalid live quality limit")
    # Test the highest requested capacity first. A miss leaves at most n-1
    # lower points to bisect. No unmeasured point is returned as a success.
    screen = len(variants) * (1 + (len(lanes) - 1).bit_length())
    confirm = len(a.confirm_seed)
    # At most one step down. Reuse a passing lower trial when possible.
    fallback = len(variants) + confirm if len(lanes) > 1 and confirm else 0
    bound = screen + confirm + fallback
    shared = getattr(a, "shared_owner", False)
    if shared:
        confirm *= len(variants)
        fallback = len(variants) + confirm if len(lanes)>1 and confirm else 0
        bound = screen + confirm + fallback
    growth = {}
    anchor = getattr(a, "expand_after", None)
    if a.lanes is None and shared and variants[0] == C256 and a.confirm_seed:
        anchor = DEFAULT_LANES[-1]
        lanes.extend(UPPER_LANES)
    if anchor is not None:
        _check(shared and anchor == DEFAULT_LANES[-1] and a.confirm_seed
               and lanes == [*DEFAULT_LANES, *UPPER_LANES],
               "unexpected native expansion plan")
        # At most four complete loads (the anchor and three upper probes).
        # Only one path runs: the ordinary search or this confirmed C256 branch.
        upper = len(UPPER_LANES).bit_length() if C256 in variants else 0
        growth = dict(expand_after=anchor, expand_variant=C256,
                      max_expansion_trials=upper*len(seeds), first_trial=anchor)
        bound = max(bound, (upper+1)*len(seeds))
        confirm = max(confirm, (upper+1)*len(a.confirm_seed))
    return dict(schema=SCHEMA, lanes=lanes, seconds=a.seconds, seed=a.seed, **growth,
                confirm_seed=list(a.confirm_seed), variants=list(variants),
                max_wer=a.max_wer, max_wer_rise_pp=a.max_wer_rise_pp, min_p95_headroom_pct=headroom,
                quality_scopes=["overall", "language", "group"], online_critical_phrases_available=False,
                max_trials=bound, max_screen_trials=screen, max_confirmation_trials=confirm,
                max_stepdown_trials=fallback, interrupted_retries=0 if shared else 1,
                max_starts_with_retry=len(variants) if shared else bound + 1,
                strategy="shared_owner" if shared else "highest_then_bisect", stepdown="best_lower_screen_or_next_lower"
                if fallback else None)


def _metric(value):
    return value if type(value) in (float, int) and math.isfinite(value) and value >= 0 else None


def _slices(values, ceiling, tolerance):
    scores = {}
    for key, counts in sorted(values.items()):
        total = counts["reference_words"]
        wer = 100 * counts["errors_equal_clip"] / total
        baseline = 100 * counts["native_errors"] / total
        rise = wer - baseline
        scores[key] = dict(clips=counts["clips"], reference_words=total,
                           wer_percent=wer, native_wer_percent=baseline, wer_rise_pp=rise,
                           passed=rise <= tolerance + 1e-9 and (ceiling is None or wer <= ceiling + 1e-9))
    return scores


def p95_headroom(lanes, windows):
    """Unused percent of the tighter first/final limit over streams and timed windows."""
    ratios = []
    for name, ms in lanes["worst_observed_p95_ms"].items():
        if name in ("first","first_nonempty","final") and _metric(ms) is not None:
            ratios.append(ms/(200 if name=="final" else 120))
    for window in windows:
        for name, limit in (("first",120),("final",200)):
            ms = _metric(window[name]["p95_ms"])
            if ms is not None:
                ratios.append(ms/limit)
    return 100 - max(ratios,default=1)*100


def assess(result, *, max_wer=None, max_wer_rise_pp=.5, grouped=None, headroom=0):
    """Grade an official completed receipt. Authenticity and input binding are checked separately."""
    r = result
    reasons = []
    lanes = r["lanes"]
    summary = r["lane_summary"]
    worst = summary["worst_observed_p95_ms"]
    visible = r["visible_first"]
    head = [_metric(item["p95_ms"]) for item in (r["first"], r["first_nonempty"], visible)]
    worst_heads = [_metric(worst[key]) for key in ("first", "first_nonempty")]
    first = None if None in head else max(head)
    worst_first = None if None in worst_heads else max(worst_heads)
    final = _metric(r["final"]["p95_ms"])
    worst_final = _metric(worst["final"])
    if not (r["stage"] == "completed" and r["check_only"] is False
            and r.get("simulation", False) is False and r["reference_device"] == "npu"
            and r["kernel_verified"] is r["accelerated_replays_observed"] is True
            and r["owner_check"] == r["accounting_check"] == "ok"
            and r["backend_drain_checked"] is r["drained"] is True
            and r["service_exit"] == r["failed_requests"] == 0
            and r["planned"] == r["requests"] == r["reused"] > 0):
        reasons.append("execution")
    if not (r["timing_pass"] is r["visible_windows_pass"] is True
            and r["replay_exit"] == r["audit_exit"] == 0
            and r["paired_pass"] == r["paired_total"] == r["seconds"] // 30 > 0):
        reasons.append("windows")
    if not (visible["passed"] is True and not r["first_without_observed_text"]
            and visible["missing"] == 0 and visible["observed"] == visible["planned"]
            == r["first"]["n"] == r["first_nonempty"]["n"] > 0
            and first is not None and first <= 120 and final is not None and final <= 200):
        reasons.append("latency")
    if not (summary["p95_pass"] == summary["total"] == lanes
            and summary["incomplete"] == summary["under_20"] == 0
            and worst_first is not None and worst_first <= 120
            and worst_final is not None and worst_final <= 200):
        reasons.append("lanes")
    unused = p95_headroom(summary,r.get("windows",[]))
    if headroom and unused + 1e-9 < headroom:
        reasons.append("insufficient_p95_headroom")

    # Same weighting as the audited word error rate. Sum the B1 errors and
    # unique reference words across languages, never average percentages.
    quality = r.get("quality") or {}
    wer = _metric((quality.get("wer") or {}).get("percent"))
    groups = list((r.get("quality_by_language") or {}).values())
    native = rise = None
    slices = {}
    complete = (groups and wer is not None and quality.get("clips_without_success") == 0
                and quality.get("planned_finals") == quality.get("valid_finals") == r["final"]["n"] > 0
                and quality.get("unique_inputs") == r["unique_inputs"] > 0
                and all(type(g.get("reference_words")) is int and g["reference_words"] > 0
                        and _metric(g.get("errors_equal_clip")) is not None
                        and type(g.get("native_errors")) is int and g["native_errors"] >= 0 for g in groups))
    if complete:
        units = sum(g["reference_words"] for g in groups)
        complete = (units == quality["wer"]["reference_units"]
                    and sum(g["clips"] for g in groups) == r["unique_inputs"]
                    and sum(g["finals"] for g in groups) == r["final"]["n"])
    if complete:
        native = 100 * sum(g["native_errors"] for g in groups) / units
        rise = wer - native
        if rise > max_wer_rise_pp + 1e-9:
            reasons.append("relative_wer")
        if max_wer is not None and wer > max_wer + 1e-9:
            reasons.append("absolute_wer")
        for name, values in (("language", r["quality_by_language"]), ("group", grouped)):
            if values is None:
                continue
            _check(values and sum(g["reference_words"] for g in values.values()) == units
                   and math.isclose(100 * sum(g["errors_equal_clip"] for g in values.values()) / units,
                                    wer, abs_tol=1e-7)
                   and math.isclose(100 * sum(g["native_errors"] for g in values.values()) / units,
                                    native, abs_tol=1e-7), "live quality totals disagree")
            slices[name] = _slices(values, max_wer, max_wer_rise_pp)
            if not all(item["passed"] for item in slices[name].values()):
                reasons.append(name + "_wer")
    else:
        reasons.append("missing_quality")
    return dict(lanes=lanes, variant=r["variant"], seed=r["seed"], seconds=r["seconds"],
                passed=not reasons, reasons=reasons, wer_percent=wer, native_wer_percent=native,
                wer_rise_pp=rise, absolute_wer_checked=max_wer is not None,
                first_p95_ms=first, final_p95_ms=final, worst_first_p95_ms=worst_first,
                worst_final_p95_ms=worst_final, lanes_pass=summary["p95_pass"],
                paired_pass=r["paired_pass"], paired_total=r["paired_total"],
                requests=r["requests"], failed_requests=r["failed_requests"], quality_by=slices,
                late_first=r["first"].get("over"), late_final=r["final"].get("over"),
                p95_headroom_pct=unused)


def search(plan, probe):
    """Finite capacity search, with all the measurements supplied by probe."""
    lanes = plan["lanes"]
    trials = []

    def measure(n, variant, seed):
        trial = probe(n, variant, seed)
        _check((trial["lanes"], trial["variant"], trial["seed"]) == (n, variant, seed),
               "unexpected live trial")
        trials.append(trial)
        return trial

    best = None
    passing = []
    lo, hi = -1, len(lanes)
    i = hi - 1
    while hi - lo > 1:
        for variant in plan["variants"]:
            sample = measure(lanes[i], variant, plan["seed"])
            if sample["passed"]:
                lo, best = i, sample
                passing.append(sample)
                break
        else:
            hi = i
        i = (lo + hi) // 2
    if not best:
        return _response("review", "no_passing_trial", trials=trials)
    def confirm(sample):
        checked = [sample]
        for seed in plan["confirm_seed"]:
            replay = measure(sample["lanes"], sample["variant"], seed)
            if not replay["passed"]:
                return []
            checked.append(replay)
        return checked

    winners = confirm(best)
    failed_at = []
    if not winners:
        failed_at.append(best["lanes"])
        lower = passing[-2] if len(passing) > 1 else None
        if lower is None and lo > 0:
            for variant in plan["variants"]:
                sample = measure(lanes[lo - 1], variant, plan["seed"])
                if sample["passed"]:
                    lower = sample
                    break
        if lower is not None:
            best = lower
            winners = confirm(best)
            if not winners:
                failed_at.append(best["lanes"])
        if not winners:
            return _response("review", "confirmation_failed", trials=trials, failed_confirmation_lanes=failed_at)
    selection = recommendation(winners)
    reason = "confirmed_after_stepdown" if failed_at else "confirmed" if len(winners) > 1 else "single_trial"
    return _response("selected", reason, selection=selection, trials=trials,
                     failed_confirmation_lanes=failed_at)


def recommendation(winners):
    best = winners[0]
    keys = ("wer_percent", "wer_rise_pp", "first_p95_ms", "final_p95_ms",
            "worst_first_p95_ms", "worst_final_p95_ms")
    selection = {k: max(t[k] for t in winners) for k in keys}
    selection.update(lanes=best["lanes"], variant=best["variant"],
                     p95_headroom_pct=min(t["p95_headroom_pct"] for t in winners),
                     native_wer_percent=best["native_wer_percent"], seconds=best["seconds"],
                     absolute_wer_checked=best["absolute_wer_checked"], confirmed=len(winners) > 1,
                     seeds=[t["seed"] for t in winners], aggregation="worst_per_metric")
    if all(t.get("late_first") is not None and t.get("late_final") is not None for t in winners):
        selection["replay_counts"] = [
            dict(seed=t["seed"], requests=t["requests"], failed=t["failed_requests"],
                 late_first=t["late_first"], late_final=t["late_final"],
                 paired_pass=t["paired_pass"], paired_total=t["paired_total"]) for t in winners]
    return selection


class _Ineligible(ValueError):
    pass


def _eligible(ok, reason):
    if not ok:
        raise _Ineligible(reason)


def _field(directory):
    server = directory / SERVER
    _check(not server.is_symlink() and _sha(server) in (SERVER_PIN,C256_SERVER_PIN),
           "use the matching Direct Live kit")
    # This checks the native client digest and imports its original release
    # pairing, model validation and result helpers, without its device entry.
    return runpy.run_path(str(server))["helper"]()


def _lines(path):
    with path.open("rb") as stream:
        for line in stream:
            item = json.loads(line)
            _check(isinstance(item, dict), "invalid live input row")
            yield item


def _orders(a, languages):
    """Project a voice_table order to the three fields accepted by freeze."""
    labels = {}
    for row in _lines(a.references):
        rid = row["request_id"]
        _check(rid not in labels and isinstance(row["reference"], str) and row["reference"].strip(),
               "duplicate or empty live reference")
        labels[rid] = row
    order, pins, references = [], [], []
    for row in _lines(a.manifest):
        rid, lang = row["request_id"], row["language"]
        label = labels.pop(rid, None)
        _check(label is not None and label.get("language", lang) == lang, "unmatched live reference")
        _eligible(lang in languages, "unsupported_live_language")
        path = (a.manifest.parent / row["path"]).resolve(strict=True)
        _eligible(path.suffix.lower() == ".wav", "short144_requires_wav")
        with wave.open(str(path), "rb") as audio:
            n = audio.getnframes()
            _eligible((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000)
                      and 32000 <= n <= 64000, "short144_requires_2_to_4_seconds_mono_pcm16_16k")
            pcm = audio.readframes(n + 1)
        digest = hashlib.sha256(pcm).hexdigest()
        _check(len(pcm) == n * 2 and row.get("pcm_sha256", digest) == label.get("pcm_sha256", digest) == digest,
               "live PCM digest mismatch")
        group = label.get("group", lang)
        _check(isinstance(group, str) and group.strip() and len(group) <= 96, "invalid live reference group")
        references.append((group, label["reference"], "critical_phrases" in label))
        pins.append((lang, n, digest))
        order.append(dict(request_id=rid, language=lang, path=str(path)))
    _eligible(order and len({key[2] for key in pins}) == len(order), "need_distinct_live_recordings")
    _check(not labels, "unused live references")
    # The existing prepare-calibration command owns role selection and
    # disjointness checks. Include the local sources in resume identity.
    fit = []
    for row in _lines(a.calibration_manifest):
        _eligible(row["language"] in languages, "unsupported_calibration_language")
        fit.append(_sha(a.calibration_manifest.parent / row["path"]))
    _eligible(len(fit) >= 44, "need_44_calibration_recordings")
    return order, pins, fit, references


def _scorers(lib, app, inventory):
    # Reuse the exact scheduled arrival order and word normalizer run by Direct.
    files = lib.checked_files(app, "SHA256SUMS", inventory)
    def module(name):
        _check(name in files, "missing verified live evaluation module")
        return runpy.run_path(str(app / name))
    return module("benchmarks/replay.py")["schedule"], module("evaluation/wer.py")


def _group_counts(lib, folder, native, inputs, result, *, app=None):
    """Average errors within recording before grouping. No user text leaves this function."""
    order, pins, refs = inputs
    if all(group == row["language"] for row, (group, _, _) in zip(order, refs, strict=True)):
        return result["quality_by_language"]
    schedule, evaluation = _scorers(lib, app or folder / "app", result["app_sha256"])
    events = schedule([n for _, n, _ in pins], result["lanes"], result["seconds"], result["seed"])
    _check(lib.digest(json.dumps(events, ensure_ascii=False, sort_keys=True).encode()) == result["schedule_sha256"]
           and len(events) == result["requests"], "live schedule changed")
    errors = [Counter() for _ in order]
    for i, (event, row) in enumerate(zip(events, _lines(folder / "replay/events.jsonl"), strict=True)):
        _check(row["i"] == i and row["error"] is None, "missing live group evidence")
        if event[-1]:
            stats = errors[event[4]]
            _check(stats.get("units", row["ref_words"]) == row["ref_words"], "changed reference count")
            stats["units"] = row["ref_words"]
            stats.update(count=1, errors=row["errors"])
    words, distance = evaluation["words"], evaluation["distance"]
    groups = defaultdict(Counter)
    outputs = _lines(native / "outputs/000.jsonl")
    for sample, pin, reference, stats, b1 in zip(order, pins, refs, errors, outputs, strict=True):
        group, text, _ = reference
        ref = words(text)
        _check(b1["ok"] is b1["eos"] is True and sample["request_id"] == b1["request_id"]
               and pin == (b1["language"], b1["samples"], b1["pcm_sha256"])
               and stats["count"] > 0 and stats["units"] == len(ref) > 0, "unmatched live group reference")
        groups[group].update(clips=1, reference_words=len(ref), native_errors=distance(ref, words(b1["text"])),
                             errors_equal_clip=stats["errors"] / stats["count"])
    return groups


def _verify(lib, folder, code, key, binding):
    """Check a completed run before grading it or reusing a completed trial."""
    result = lib.read(folder / "result.json")
    _check(code in (0, 2) and result["replay_exit"] == result["audit_exit"] == code
           and (result["lanes"], result["variant"], result["seed"]) == key
           and result["seconds"] == binding["seconds"] and result["stage"] == "completed"
           and result["script_sha256"] == binding["client"] and result["route"] == lib.ROUTE
           and result["model_id"] == binding["model_id"] and result["weights_sha256"] == binding["weights"]
           and result["unique_inputs"] == binding["count"], "unexpected native trial identity")
    base = lib.identify(result["base_app_sha256"], result["validation_sha256"], result["direct_sha256"])
    recipe = lib.recipe(base, key[1])
    _check(result["release"] == base.name and result["app_sha256"] == recipe["app"]
           and result["sources_sha256"] == recipe["sources"], "wrong native variant")
    if key[1] == C256:
        proof = result["c256"]
        _check(proof["frames"] == 256 and proof["guarded_at_exit"] == 24 and proof["observed"]
               and (result["failed_requests"] or
                    (proof["trace_verified"] and proof["trace_rows"] == result["requests"])),
               "incomplete C256 device or replay evidence")
    replay = folder / "replay/replay.json"
    audit = folder / "audit/review.json"
    _check(_sha(replay) == result["replay_sha256"] and _sha(audit) == result["audit_sha256"]
           and _sha(folder / "replay/events.jsonl") == result["trace_sha256"], "live evidence changed")
    raw, checked = lib.read(replay), lib.read(audit)
    _check(raw["simulation"] is False and raw["reported_card"] == "910B3"
           and raw["labels_sha256"] == binding["references"] and raw["native"] is True
           and raw["inputs_sha256"] == binding["inputs"]
           and raw["calibration_inputs"] == result["calibration_sha256"]
           and all(raw[k] == result[k] for k in ("model_id", "weights_sha256", "native_sha256", "lanes",
                   "seconds", "seed", "schedule_sha256", "trace_sha256", "requests", "first", "final",
                   "first_nonempty", "paired_pass", "paired_total", "timing_pass"))
           and checked["quality"]["overall"] == result["quality"]
           and checked["visible_first"] == result["visible_first"]
           and checked["visible_pass"] == result["visible_windows_pass"]
           and checked["invocation"]["native_sha256"] == result["native_sha256"]
           and raw["by_language"] == result["quality_by_language"], "invalid or simulated live evidence")
    return dict(result, windows=raw.get("windows",[]))


def _command(a, order, folder, key, native):
    lanes, variant, seed = key
    argv = ["bash", str(a.launcher), "direct", "python", "--", str(a.native_dir / CLIENT),
            "--registered", str(a.registered), "--expect-id", a.expect_id,
            "--calibration-manifest", str(a.calibration_manifest),
            "--manifest", str(order), "--references", str(a.references),
            "--variant", variant, "--lanes", str(lanes), "--seconds", str(a.seconds),
            "--seed", str(seed), "--run", str(folder)]
    if native is not None:
        argv.extend(["--native-run", str(native)])
    return argv


def _invoke(argv, log):
    run_direct = runpy.run_path(str(Path(__file__).with_name("sweep_short.py")))["run_direct"]
    outcome = run_direct(argv, None, log)
    if outcome.returncode not in (0, 2):
        raise RuntimeError(f"Direct live trial failed, exit {outcome.returncode}, see {log.name}")
    return outcome.returncode


def _launch_file(a, choice, folder):
    """Foreground launcher. Every invocation gets a fresh private run."""
    path = a.out / "launch.sh"
    command = shlex.join(["bash", str(a.launcher), "direct", "python", "--",
                          str(a.native_dir / SERVER), "--registered", str(a.registered),
                          "--expect-id", a.expect_id, "--variant", choice["variant"],
                          "--calibration", str(folder / "calibration")])
    if (folder/"app/live812/built812.json").is_file():
        command += " --reuse-build " + shlex.quote(str(folder))
    content = """#!/usr/bin/env bash
set -euo pipefail
umask 077
ports=()
if (( $# == 2 )); then
    ports=(--ports "$1" "$2")
elif (( $# != 0 )); then
    echo 'Usage: launch.sh [PORT_A PORT_B]' >&2
    exit 2
fi
"""
    content += "work=$(mktemp -d -- " + shlex.quote(str(a.out / "serve.XXXXXXXX")) + ")\n"
    content += 'exec ' + command + ' --run "$work/run" "${ports[@]}"\n'
    if path.exists():
        _check(not path.is_symlink() and path.read_text() == content, "unexpected live launch file")
    else:
        with path.open("x", encoding="utf-8") as out:
            out.write(content)
    path.chmod(0o700)
    return str(path)


def _run(a, plan, lib, binding, inputs):
    """The journal is append-only per invocation, even if Direct exits early."""
    order, _, refs = inputs
    journal = a.out / "trials.json"
    manifest = a.out / "replay-order.jsonl"
    identity = lib.identity(dict(plan=plan, inputs=binding))
    if journal.is_file():
        state = lib.read(journal)
        _check(state["identity"] == identity, "live inputs or settings changed, use a new output directory")
    else:
        _check(not any(a.out.iterdir()), "use a new private live output directory")
        state = dict(identity=identity, plan=plan, attempts=[])
        lib.save(journal, state)
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in order)
    if manifest.exists():
        _check(not manifest.is_symlink() and manifest.read_text() == payload, "changed private replay order")
    else:
        with manifest.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    attempts = state["attempts"]
    native = None
    anchor = None
    starts = 0

    def probe(n, variant, seed):
        nonlocal native, anchor, starts
        key = n, variant, seed
        use = next(((i, row) for i, row in enumerate(attempts)
                    if tuple(row["key"]) == key and "sha256" in row), None)
        if use is None:
            incomplete = sum("sha256" not in x for x in attempts)
            if incomplete > plan["interrupted_retries"] or len(attempts) >= plan["max_trials"] + plan["interrupted_retries"]:
                raise RuntimeError("live start budget exhausted, inspect the private logs")
            index, record = len(attempts), dict(key=key)
            attempts.append(record)
            lib.save(journal, state)
        else:
            index, record = use
        folder = a.out / f"trial-{index+1:02d}"
        receipt = folder / "result.json"
        if use is None:
            log = folder.with_suffix(".log")
            code = _invoke(_command(a, manifest, folder, key, native), log)
            starts += 1
            if not receipt.is_file():
                raise RuntimeError(f"missing live trial result, inspect {log.name}")
        else:
            code = record["exit_code"]
            _check(_sha(receipt) == record["sha256"], "changed native trial receipt")
        result = _verify(lib, folder, code, key, binding)
        prepared = lib.read(folder / "calibration/calibration_data.json")
        _check(prepared["prepared_for"] == a.expect_id and prepared["sha256"] == result["calibration_sha256"],
               "wrong live calibration")
        paired = (result["release"], result["direct_sha256"], result["native_sha256"],
                  result["calibration_sha256"])
        if native is None:
            native = folder / "native"
            anchor = paired
            _check(_sha(native / "outputs/000.jsonl") == result["native_sha256"], "changed native reference")
        _check(anchor == paired, "live trials used different releases, references or calibration")
        grouped = None
        if not result["failed_requests"] and not (result.get("quality") or {}).get("clips_without_success", 1):
            grouped = _group_counts(lib, folder, native, inputs, result)
        score = assess(result, max_wer=plan["max_wer"], max_wer_rise_pp=plan["max_wer_rise_pp"],
                       grouped=grouped,headroom=plan["min_p95_headroom_pct"])
        if use is None:
            record.update(sha256=_sha(receipt), exit_code=code)
            lib.save(journal, state)
        return dict(score, directory=folder.name, resumed=use is not None)

    report = search(plan, probe)
    phrases = sum(requested for _, _, requested in refs)
    report.update(plan=plan, model_id=a.expect_id, launches=starts, total_attempts=len(attempts),
                  critical_phrases=dict(requested_clips=phrases, online_verified=False,
                      reason="online_transcripts_not_retained" if phrases else "not_requested"))
    if report["status"] == "selected":
        choice = report["selection"]
        choice.update(critical_phrases_requested=bool(phrases), critical_phrases_online_verified=False)
        winner = next(t for t in reversed(report["trials"])
                      if t["passed"] and t["lanes"] == choice["lanes"] and t["variant"] == choice["variant"])
        report["launch_file"] = _launch_file(a, choice, a.out / winner["directory"])
    lib.save(a.out / "report.json", report)
    return report


def execute(a):
    """Called with absolute paths by the outer launcher. Plan mode performs no I/O."""
    plan = _plan(a)
    if a.expect_id is not None and not re.fullmatch(r"lv3-[0-9a-f]{64}", a.expect_id):
        return _response("ineligible", "requires_full_large_v3", plan=plan)
    if a.plan:
        result = _response("planned", "no_device_run", plan=plan)
        if getattr(a, "resume_from", None):
            result["resume"] = dict(source=str(a.resume_from), reused=[], measured=[])
        return result
    if not a.expect_id:
        return _response("ineligible", "requires_registered_large_v3", plan=plan)
    if a.seconds < 60:
        return _response("ineligible", "insufficient_duration_for_20_responses_per_lane", plan=plan)
    lib = _field(a.native_dir)
    _check(C256 not in plan["variants"] or getattr(lib,"C256",None)==C256,
           "use the current Direct optimizer or select --native-positions 288")
    card = lib.read(a.registered / "model.json")
    _check(card["model_id"] == a.expect_id == a.registered.name, "wrong live registration")
    try:
        order, pins, fit, references = _orders(a, card["spec"]["prompts"])
    except _Ineligible as exc:
        return _response("ineligible", str(exc), plan=plan)
    except (wave.Error, EOFError):
        return _response("ineligible", "short144_requires_pcm16_wav", plan=plan)
    except KeyError as exc:
        raise ValueError("invalid live order or reference") from exc
    binding = dict(client=_sha(a.native_dir / CLIENT), server=_sha(a.native_dir / SERVER), launcher=_sha(a.launcher),
                   model_id=a.expect_id, weights=card["files"]["model.safetensors"], count=len(order),
                   seconds=a.seconds, order=lib.identity(order), inputs=lib.identity(pins), fit=lib.identity(fit),
                   manifest=_sha(a.manifest), references=_sha(a.references), calibration=_sha(a.calibration_manifest),
                   registration=_sha(a.registered / "model.json"))
    _check(a.out.is_absolute() and a.out == a.out.resolve() and ":" not in str(a.out)
           and not any(a.out.is_relative_to(path) for path in (a.registered, a.native_dir)),
           "unsafe live output directory")
    a.out.mkdir(mode=0o700, exist_ok=True)
    descriptor = os.open(a.out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if plan["strategy"] == "shared_owner":
            series = runpy.run_path(str(Path(__file__).with_name("native_series.py")))
            if getattr(a, "resume_from", None):
                resume = runpy.run_path(str(Path(__file__).with_name("resume_native.py")))
                return resume["launch"](a, plan, lib, binding, (order,pins,references), series)
            return series["launch"](a, plan, lib, binding, (order,pins,references))
        return _run(a, plan, lib, binding, (order, pins, references))
    except lib.Invalid as exc:
        raise ValueError(str(exc)) from exc
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid live evidence or search state") from exc
    finally:
        os.close(descriptor)
