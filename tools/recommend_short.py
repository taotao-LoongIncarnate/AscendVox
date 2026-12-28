#!/usr/bin/env python3
"""Compare local Direct benchmark-short runs. Report only. Never starts a service."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

# app/SHA256SUMS in Direct lab 3104347. Low-load comparisons can share
# the older kit's graph name, listener size and queue but not its runtime.
CAPACITY_RUNTIME = "05f2106c68b03a6b6112e3d86ec5578d1748faf54164392d9e2e067872d52976"
PCM16_RUNTIME = "11dbcfa37a9420b536af51cf063a2b31705ec7d273b685a2895bfc7eae88cbde"  # 774d33b
PINNED_RUNTIME = "8150a5ccd1a591981e0f1f6f6a7786cd120d4bdd2b56e29b0dba8e6d49ee8695"  # d74c72f and 23f2b5b
QUEUE_RUNTIME = "0dc6ef0c52a0f5a68118c2b8c670670892ab3b6d33dd0863d2c51523aeaffc28"  # edbef09
DISTIL_RUNTIME = "08ccb7f956032bfe5b86274d9dc8704d8597cc7c8d871f85668f9a05ba2fef53"  # e68f93f
FAMILY_RUNTIME = "ab88ef7c525b9c15e2a0b368438593c08d7a9056e90f8ca7182ac4238e838543"  # a40b69a
# Prefix, canonical Whisper family, heads, encoder layers, decoder layers.
FAMILY_LAYOUTS = {
    "tiny-multi": ("tiny", 6, 4, 4),
    "base": ("base.en", 8, 6, 6),
    "base-multi": ("base", 8, 6, 6),
    "small-en": ("small.en", 12, 12, 12),
    "small": ("small", 12, 12, 12),
    "medium-en": ("medium.en", 16, 24, 24),
    "medium": ("medium", 16, 24, 24),
    "distil-medium": ("distil-medium.en", 16, 24, 2),
}
FAMILY_GRAPHS = {
    tag+"-select-pcm16": (family, "av_select51864" if family.endswith(".en") else "av_select51865",
                          "direct-"+tag+"-pcm")
    for tag, (family, _, _, _) in FAMILY_LAYOUTS.items()
}
TURBO_PCM_RUNTIME = "585cf92bdc0cdb12c1c00d6439c5c1ccc9814d347e811f63cf15d6d46e5ab78c"


class Incomplete(ValueError):
    """Only constant, non-sensitive explanations may go into a report."""


def need(ok, reason="inconsistent run evidence"):
    if not ok:
        raise Incomplete(reason)


def identity(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def signature(value):
    need(type(value) is str and re.fullmatch("[a-f0-9]{64}", value), "missing evidence digest")
    return value


def number(value):
    need(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid measurement")
    return value


def optional_number(value):
    return None if value is None else number(value)


def count(value):
    need(type(value) is int and value >= 0, "invalid count")
    return value


def score(data, measured, total, nclips, labelled):
    q = data["overall"]
    need(q == measured and data["labels"] is labelled and q["clips"] == nclips
         and q.get("finals", 0) == total["final"]["n"]
         and q.get("different_from_native", 0) == total["serial_mismatch"], "quality totals differ")
    if not labelled:
        return None, None, "no_labels"
    if q.get("missing_clips", 0) or not q.get("reference_words"):
        return None, None, "incomplete_coverage"
    n = count(q["reference_words"])
    wer, native = number(q["wer_percent"]), number(q["native_wer_percent"])
    need(math.isclose(wer, 100*number(q["errors_equal_clip"])/n) and
         math.isclose(native, 100*count(q["native_errors"])/n), "WER arithmetic differs")
    # The client scores surviving finals. Never approve that score as complete.
    gap = "missing_finals" if total["final"]["n"] != total["final_planned"] else None
    return wer, wer-native, gap


def windows(rows, seconds, workers, physical):
    expected = {(t, s, i) for t in range(0, seconds, 30) for s in (0, 1)
                for i in (range(workers) if physical else [None])}
    success = 0
    for row in rows:
        key = row["start_s"], row["side"], row.get("owner")
        need(key in expected, "wrong window or port")
        expected.remove(key)
        ok = not row["failed"] and row["requests"] == row["valid"] == row["reused"] and all(
            row[k]["n"] and number(row[k]["p95_ms"]) <= lim for k, lim in (("first", 120), ("final", 200)))
        need(row["timing_pass"] is ok, "window P95 verdict differs")
        success += ok
    need(not expected, "missing 30-second windows")
    start = {row["start_s"] for row in rows if not row["timing_pass"]}
    return seconds//30 - len(start), success


def window_totals(summary, seconds, workers):
    paired, sides = windows(summary["windows"], seconds, workers, False)
    physical = summary["physical_windows"]
    # With one worker the two sides are the physical ports themselves.
    if workers == 1:
        need(not physical, "unexpected extra ports")
        return paired, seconds//30, sides, len(summary["windows"])
    _, ports = windows(physical, seconds, workers, True)
    return paired, seconds//30, ports, len(physical)


def supported_queue(cap, tiny, runtime):
    if 20 <= cap <= 64:
        return True
    return bool(tiny) and (cap in (80,96,112,128) or runtime == QUEUE_RUNTIME and cap in (144,160,192))


def settings(read, b, cfg, s):
    """Confirm the service arguments against actual startup plans, including fitted positions."""
    workers, size, wait = (count(b[k]) for k in ("workers", "batch_size", "batch_wait_ms"))
    engine = cfg["engine"]
    cap = count(engine["queue_capacity"])
    tiny = "tiny_graph" in engine
    key = "tiny_graph" if tiny else "turbo_graph"
    wide = cfg.get("wide_listener_limit")
    need(wide in (None, 132, 196, 260, 292, 324, 388, 452, 516, *range(548,1029,32)),
         "unsupported listener capacity")
    limit = wide-4 if wide else 64
    boost = engine.get("preview_boost_ms")
    need(b.get("preview_boost_ms") == boost and (boost is None or
         type(boost) is int and 1 <= boost <= 24 and size > 1 and b["preview_counts_verified"] is True),
         "first-preview policy differs")
    mode = engine.get("early_eos")
    profile, guard = b["short_profile_sha256"], b["short_repeat_guard"]
    if profile is not None:
        signature(profile)
    need(workers in (1, 2) and (not wide or workers == 2)
         and cfg.get("connections_per_port") == (limit if limit > 128 else None)
         and (cfg["driver"] == "threads" or limit > 128)
         and (cfg["driver"] == "quad-asyncio") == (limit > 256)
         and (limit <= 256 or b.get("port_clocks_verified") is True)
         and b.get("wide_listener_limit") == wide and b.get("connections_per_port", limit) == limit
         and 1 <= cfg["per_port"] <= limit and b["lanes"] == cfg["per_port"]*workers*2
         and 1 <= size <= (32 if tiny else 20) and wait <= 20 and type(guard) is bool
         and supported_queue(cap, tiny, cfg.get("runtime_sha256"))
         and (size, wait) == (engine["batch_size"], engine.get("batch_wait_ms", 0))
         and (mode is None or (mode in ("shadow","dispatch") and size >= 2)), "unsupported RC2 service options")
    early = b.get("early_eos")
    need((mode is None and early is None) or
         (early and early["mode"] == mode and early["verified"] is True), "unconfirmed early EOS")
    serial = read("batch/summary.json")
    ref = serial["execution_plan"]
    experiment = engine.get(key)
    pcm16 = cfg.get("runtime_sha256") == PCM16_RUNTIME
    pinned = cfg.get("runtime_sha256") in (PINNED_RUNTIME,QUEUE_RUNTIME)
    distil = cfg.get("runtime_sha256") == DISTIL_RUNTIME and experiment is not None
    family = FAMILY_GRAPHS.get((experiment or {}).get("mode"))
    if family or cfg.get("runtime_sha256") == FAMILY_RUNTIME:
        need(family and tiny and cfg.get("runtime_sha256") == FAMILY_RUNTIME
             and (experiment.get("family"), experiment.get("select")) == family[:2]
             and experiment.get("pcm16") is True and not (guard or boost or mode)
             and limit <= 512 and cap <= 96, "different family PCM16 graph, vocabulary or runtime")
    elif pinned or (experiment and experiment.get("mode") == "select-pcm16-pin"):
        need(pinned and tiny and experiment and experiment.get("mode") == "select-pcm16-pin"
             and experiment.get("family") == "tiny.en" and experiment.get("pcm16") is True
             and experiment.get("pinned_upload") is True, "different pinned PCM16 graph or runtime")
    elif distil or (experiment and experiment.get("mode") == "distil-select-pcm16"):
        need(distil and tiny and experiment.get("mode") == "distil-select-pcm16"
             and experiment.get("family") == "distil-small.en" and experiment.get("pcm16") is True
             and not boost and limit <= 256 and cap <= 64, "different Distil PCM16 graph or runtime")
    elif pcm16 or (experiment and experiment.get("mode") == "select-pcm16"):
        need(pcm16 and tiny and experiment and experiment.get("mode") == "select-pcm16"
             and experiment.get("pcm16") is True, "different PCM16 graph or runtime")
    elif limit > 512 or cap > 96:
        need(cfg.get("runtime_sha256") == CAPACITY_RUNTIME
             and tiny and experiment and experiment.get("mode") == "select-pcm", "different four-port Tiny.en build")
    if cfg.get("runtime_sha256") == TURBO_PCM_RUNTIME or (experiment and experiment.get("mode") == "both-pcm"):
        need(cfg.get("runtime_sha256") == TURBO_PCM_RUNTIME and not tiny and profile
             and experiment == dict(mode="both-pcm", block_limit=40, snapshot=True, pcm=True, repeat_guard=guard),
             "different Turbo PCM runtime or graph")
    if experiment is not None:
        modes = (("width", "fast", "pair", "pcm", "live", "live-pcm", "select-pcm", "select-pcm16", "select-pcm16-pin",
                  "distil-select-pcm16", *FAMILY_GRAPHS)
                 if tiny else ("aiv40", "snapshot", "both", "both-pcm"))
        if experiment["mode"] in ("select-pcm","select-pcm16","select-pcm16-pin","distil-select-pcm16"):
            need(experiment.get("select") == "av_select51864" and not guard, "different Tiny selection policy")
        need(experiment["mode"] in modes and experiment["repeat_guard"] is guard
             and b[key]["verified"] is True and b[key]["policy"] == experiment
             and (tiny or ref["short_window"]["rows"] == 256), "unconfirmed graph policy")
    need(ref.get(key) == experiment, "different serial graph policy")
    need(serial["stopped_cleanly"] is True and serial["model"] == b["model_id"]
         and ref["batch_size"] == 1 and ref["graph_key"] == cfg["reference_plan_sha256"]
         and serial["bound_model"]["device"] == "npu", "serial reference mismatch")
    need(len(cfg["ready_sha256"]) == len(s["shutdown"]) == workers, "wrong owner count")
    for i, receipt in enumerate(s["shutdown"]):
        folder = "live" if i == 0 else "live-2"
        ready = read(folder + "/ready.json")
        if limit > 256:
            closed = read(folder + "/exit.json", signature(receipt["exit_sha256"]))
            need(closed["peak_connections"] == receipt["peak_connections"]
                 and closed["pid"] == ready["pid"] and closed["ports"] == ready["ports"]
                 and closed["listener_transport"] == b["listener_transport"] == "asyncio-http-v1"
                 and closed["wide_listener_limit"] == wide, "four-port exit receipt differs")
        plan = ready["execution_plan"]
        if experiment is not None:
            exit_info = read(folder + "/exit.json", signature(receipt["exit_sha256"]))
            need(exit_info["fixed_decoder"][key] == receipt[key]
                 and receipt[key]["policy"] == experiment and exit_info["pid"] == ready["pid"],
                 "different Turbo decoder evidence")
            if pinned:
                counts = exit_info["physical_widths"]
                need(counts and exit_info["encoder_work"]["graph"]["pinned_uploads"] == counts,
                     "unverified pinned waveform uploads")
        window = plan["short_window"]
        need(receipt["verified"] is True and identity(ready) == cfg["ready_sha256"][i]
             and ready.get("wide_listener_limit") == wide and ready["model"] == b["model_id"]
             and (limit <= 256 or ready.get("listener_transport") == cfg.get("listener_transport") == "asyncio-http-v1")
             and plan["graph_key"] == cfg["eager_plan_sha256"]
             and ready["bound_model"]["device"] == "npu"
             and ready["bound_model"]["probe_sha256"] == serial["bound_model"]["probe_sha256"]
             and plan["device"] == "910B3" and plan["eos_interval"] == 4
             and plan["eager_frontend"] == "npu-dft" and plan["encoder_trial"]["mode"] == "short-graph"
             and plan["decoder_trial"]["mode"] == "vector-graph"
             and (plan["batch_size"],plan["queue_capacity"],plan.get("batch_wait_ms", 0)) == (size,cap,wait)
             and (ready["batch_size"],ready["queue_capacity"],ready["batch_wait_ms"]) == (size,cap,wait)
             and plan.get("preview_boost_ms") == boost
             and plan.get(key) == experiment
             and plan.get("early_eos") == mode and ref["short_window"] == window
             and plan.get("short_repeat_guard") == ref.get("short_repeat_guard") ==
             ("periodic_suffix_20_v1" if guard else None)
             and window.get("profile_sha256") == profile
             and window["method"] == ("position_fit4_v1" if profile else "graded_5_2_v1"),
             "actual service or serial settings differ")
    config = dict(workers=workers, batch_size=size, batch_wait_ms=wait, queue_capacity=cap,
                  connections_per_port=limit, fitted=bool(profile), repeat_guard=guard, early_eos=mode,
                  short_frames=count(window["rows"]))
    if boost:
        config["preview_boost_ms"] = boost
    if experiment is not None:
        config[key] = experiment["mode"]
        if ((config.get("tiny_graph") == "select-pcm" and cfg.get("runtime_sha256") == CAPACITY_RUNTIME)
                or pcm16 or pinned or distil or family or config.get("turbo_graph") == "both-pcm"):
            config["runtime_sha256"] = cfg["runtime_sha256"]
    return config, signature(serial["bound_model"]["cache_key"])


def language_scores(data, budgets):
    """Use the audited equal-recording scores, not request-weighted accuracy."""
    actual = data["by_prompt_language"]
    need(actual.keys() == budgets.keys(), "different prompt languages")
    rows = {}
    for language, limit in budgets.items():
        q = actual[language]
        words = count(q["reference_words"])
        need(words == limit["words"] > 0 and count(q["clips"]) == limit["clips"] > 0
             and not q.get("missing_clips",0), "incomplete prompt coverage")
        wer = 100 * number(q["errors_equal_clip"]) / words
        need(math.isclose(wer, number(q["wer_percent"])), "prompt WER arithmetic differs")
        rows[language] = dict(wer_percent=wer, limit=number(limit["limit"]))
    for key in ("clips","reference_words","finals","errors_equal_clip"):
        need(math.isclose(sum(number(v[key]) for v in actual.values()),number(data["overall"][key])),
             "prompt totals differ")
    return rows


def collect(path, index, *, prompt_budgets=None):
    # Resolve companions only from the supplied local run directory. Ignore embedded paths.
    folder = path if path.is_dir() else path.parent
    need(path.is_dir() or path.name == "benchmark.json", "supply a run directory or benchmark.json")

    def read(name, pin=None):
        try:
            raw = (folder/name).read_bytes()
            if pin is not None:
                need(sha256(raw).hexdigest() == pin, "summary digest differs")
            return json.loads(raw)
        except (OSError, json.JSONDecodeError, UnicodeError):
            raise Incomplete("missing or unreadable "+name) from None

    b, audit = read("benchmark.json"), read("audit.json")
    cfg = read("replay/plan.json")
    s = read("replay/summary.json", signature(audit["summary_sha256"]))
    t, lane = s["total"], audit["per_lane"]
    n, sec, seed = count(b["lanes"]), count(b["seconds"]), b["seed"]
    need(cfg == s["plan"] and cfg["schema"] == "eager-prefix-experiment-1" and cfg["rate"] == 16000
         and cfg["driver"] == b.get("driver","threads") and cfg["driver"] in ("threads","dual-threads","quad-asyncio")
         and type(seed) is int
         and 30 <= sec <= 1800 and not sec % 30 and 1 <= n <= 4096
         and (n,sec,seed,b["workers"]) == (cfg["lanes"],cfg["seconds"],cfg["seed"],cfg["owners"])
         and cfg["model_sha256"] == identity(b["model_id"])
         and cfg["reference_runtime_sha256"] == cfg["runtime_sha256"], "different model, runtime or workload")
    need(all(b[k] == v for k,v in audit.items()) and all(audit[k] is True for k in
         ("clock_and_counts","same_client","same_protocol_build","same_runtime_build","dedicated_counts_verified"))
         and audit["driver_failed"] is False and not s["driver_failure"] and s["dedicated_counts_verified"] is True
         and b["events"] == t["requests"] == s["trace"]["count"] and lane["lanes"] == n
         and all(b[k] == t[k] for k in ("first","first_nonempty","final","failed","serial_mismatch","queue","backend")),
         "unverified client, counts or timing")
    config, stack = settings(read,b,cfg,s)
    clips = len(cfg["samples"])
    labelled = cfg["labels_sha256"] is not None
    wer, delta, gap = score(s["quality"], b["quality"], t, clips, labelled)
    software = tuple(signature(cfg[k+"_sha256"]) for k in ("runtime","client","protocol"))
    corpus = (signature(cfg["input_sha256"]), signature(cfg["labels_sha256"]) if labelled else None,
              identity(cfg["samples"]))
    serial = (signature(cfg["reference_plan_sha256"]),stack,signature(s["quality"]["serial_sha256"]))
    group = (signature(cfg["model_sha256"]),software,corpus,serial,sec,seed)
    totals = window_totals(s,sec,config["workers"])
    paired, _, ports, _ = totals
    need(totals == (b["paired_pass"],b["paired_total"],b["physical_pass"],b["physical_total"]),
         "window counts differ")
    ok = paired == b["paired_total"] and ports == b["physical_total"] and not b["failed"]
    need(ok is b["window_targets_met"], "window pass flag differs")
    worst = {}
    low_n = False
    for k, limit in (("first",120),("first_nonempty",120),("final",200)):
        stat = lane[k]
        v = stat["worst_p95_ms"]
        worst[k] = number(v) if v is not None else None
        low_n |= bool(stat["under_20"])
        ok = ok and stat["p95_within_limit"] == n and not stat["with_missing"] and v is not None and v <= limit
    ok = ok and lane["timing_pass"] == lane["visible_timing_pass"] == n
    on_time = count(lane["all_on_time"])
    strict = ok and on_time == n
    need(ok is b["latency_targets_met"] and on_time <= n and b.get("all_on_time",strict) is strict
         and (not strict or not any(t[k]["over"] for k in worst)), "per-stream timing differs")
    counts = [(int(k),count(v)) for o in s["shutdown"] for k,v in o["widths"].items()]
    batches = sum(c for _,c in counts)
    size = config["batch_size"]
    peak = max(count(o["peak_queue"]) for o in s["shutdown"])
    need(peak<=config["queue_capacity"] and all(1<=w<=size for w,_ in counts), "inconsistent batch widths")
    worst_window = {k:max((number(w[k]["p95_ms"]) for domain in ("windows","physical_windows")
                         for w in s[domain] if w[k]["n"]),default=None) for k in ("first","final")}
    row = dict(input=index, lanes=n, config=config, events=count(b["events"]), failed=count(b["failed"]),
               late_first=count(t["first"]["over"]), late_final=count(t["final"]["over"]),
               empty_first_lanes=count(lane["with_empty_first"]), expired_previews=count(t["expired_previews"]),
               rejected_429=count(t["http"].get("429",0)), missing_finals=count(t["final_failed"]),
               paired_pass=paired, paired_total=sec//30, physical_pass=ports, physical_total=b["physical_total"],
               worst_lane_p95_ms=worst, worst_window_p95_ms=worst_window, p95_pass=ok, all_on_time_lanes=on_time, all_on_time=strict,
               under_20=low_n, wer_percent=wer, wer_rise_pp=delta, quality_gap=gap,
               serial_wer_percent=None if wer is None else b["quality"]["native_wer_percent"],
               queue_peak=peak, queue_p95_ms=optional_number(t["queue"]["p95_ms"]),
               backend_p95_ms=optional_number(t["backend"]["p95_ms"]),
               mean_width=sum(w*c for w,c in counts)/batches if batches else None,
               full_batch_pct=100*sum(c for w,c in counts if w==size)/batches if batches else None)
    if config["connections_per_port"] > 128:
        row["driver"] = cfg["driver"]
    if prompt_budgets and not gap:
        row["by_language"] = language_scores(s["quality"], prompt_budgets)
    info = dict(seconds=sec,seed=seed,clips=clips,build=cfg["runtime_sha256"][:12])
    return group, info, row, signature(s["trace"]["sha256"])


def graph_mode(config):
    """Restore the measured service even if the winning load is below an older kit's ceiling."""
    cap = config.get("connections_per_port",64)
    runtime = config.get("runtime_sha256")
    need(supported_queue(count(config["queue_capacity"]), config.get("tiny_graph"), runtime),
         "unsupported queue for this runtime")
    family = FAMILY_GRAPHS.get(config.get("tiny_graph"))
    if family or config.get("runtime_sha256") == FAMILY_RUNTIME:
        queue = config.get("queue_capacity",0)
        need(family and config.get("runtime_sha256") == FAMILY_RUNTIME
             and not any(config.get(k) for k in ("turbo_graph","repeat_guard","early_eos","preview_boost_ms"))
             and cap in (64,128,192,256,288,320,384,448,512) and (20 <= queue <= 64 or queue in (80,96))
             and (config.get("short_frames") == 288 or config.get("short_frames") == 256 and config.get("fitted")),
             "unsupported family PCM16 configuration")
        return family[2]
    if config.get("turbo_graph") == "both-pcm" or config.get("runtime_sha256") == TURBO_PCM_RUNTIME:
        need(config.get("turbo_graph") == "both-pcm" and config.get("runtime_sha256") == TURBO_PCM_RUNTIME
             and not config.get("tiny_graph") and config.get("short_frames") == 256 and config.get("fitted"),
             "unsupported Turbo PCM runtime or graph")
        return "direct-turbo-pcm"
    if config.get("runtime_sha256") == DISTIL_RUNTIME or config.get("tiny_graph") == "distil-select-pcm16":
        need(config.get("runtime_sha256") == DISTIL_RUNTIME and config.get("tiny_graph") == "distil-select-pcm16"
             and not config.get("turbo_graph") and not config.get("repeat_guard") and cap <= 256
             and config.get("short_frames") in (256,288) and config.get("queue_capacity",0) <= 64,
             "unsupported Distil PCM16 configuration")
        return "direct-distil-pcm"
    if runtime in (PINNED_RUNTIME,QUEUE_RUNTIME) or config.get("tiny_graph") == "select-pcm16-pin":
        need(runtime in (PINNED_RUNTIME,QUEUE_RUNTIME) and config.get("tiny_graph") == "select-pcm16-pin"
             and not config.get("turbo_graph") and (cap <= 512 or cap in range(544,1025,32)),
             "unsupported pinned PCM16 configuration")
        return "direct-queue" if runtime == QUEUE_RUNTIME else "direct-pinned"
    if config.get("runtime_sha256") == PCM16_RUNTIME or config.get("tiny_graph") == "select-pcm16":
        need(config.get("runtime_sha256") == PCM16_RUNTIME and config.get("tiny_graph") == "select-pcm16"
             and not config.get("turbo_graph") and (cap <= 512 or cap in range(544,1025,32)),
             "unsupported Tiny PCM16 configuration")
        return "direct-pcm16"
    if config.get("runtime_sha256") == CAPACITY_RUNTIME or cap > 512 or config.get("queue_capacity",0) > 96:
        need((cap <= 512 or cap in range(544,1025,32)) and config.get("tiny_graph") == "select-pcm"
             and not config.get("turbo_graph"), "unsupported high-capacity Tiny graph")
        return "direct-capacity"
    if config.get("tiny_graph"):
        modes = {"live-pcm":"direct-tiny", "select-pcm":"direct-select"}
        need(config["tiny_graph"] in modes and not config.get("turbo_graph"), "unsupported Tiny graph")
        return modes[config["tiny_graph"]]
    if config.get("turbo_graph"):
        need(config["turbo_graph"] == "both", "unsupported Turbo graph")
        return "direct-turbo"
    return None


def up(config):
    # Registry/model/profile values are local shell variables, never copied from evidence.
    c = config
    launcher = "bash ascendvox.sh direct"
    if c.get("tiny_graph"):
        launcher = "ASCENDVOX_TINY_GRAPH=" + c["tiny_graph"] + " bash start.sh"
    elif c.get("turbo_graph"):
        launcher = "ASCENDVOX_TURBO_GRAPH=" + c["turbo_graph"] + " bash start.sh"
    cmd = (launcher + ' up --registered "$REG" --expect-id "$ID" --short-window'
           f' --workers {c["workers"]} --batch-size {c["batch_size"]}'
           f' --batch-wait-ms {c["batch_wait_ms"]} --queue-capacity {c["queue_capacity"]}')
    if c["connections_per_port"] > 64:
        cmd += f' --connections-per-port {c["connections_per_port"]}'
    if c["fitted"]:
        cmd += ' --short-profile "$PROFILE" --short-profile-sha256 "$PROFILE_SHA256"'
    if c["repeat_guard"]:
        cmd += " --short-repeat-guard"
    if c.get("preview_boost_ms"):
        cmd += " --preview-boost-ms " + str(c["preview_boost_ms"])
    if c["early_eos"]:
        cmd += " --early-eos "+c["early_eos"]
    return cmd


def utilization(row):
    """Fraction of each timing budget used by the slowest stream or port window."""
    return max(ms / (200 if name == "final" else 120)
               for key in ("worst_lane_p95_ms", "worst_window_p95_ms")
               for name, ms in row[key].items())


def choose(group, max_wer, max_rise_pp, strict, headroom=0):
    rows = group["runs"]
    group["highest_p95_lanes"] = max((r["lanes"] for r in rows if r["p95_pass"]),default=None)
    group["highest_all_on_time_lanes"] = max((r["lanes"] for r in rows if r["all_on_time"]),default=None)
    levels = defaultdict(list)
    for r in rows:
        why = r["excluded"] = []
        if r["failed"]:
            why.append("request_failures")
        if r["paired_pass"] != r["paired_total"] or r["physical_pass"] != r["physical_total"]:
            why.append("window_miss")
        if not r["p95_pass"] and not why:
            why.append("stream_miss")
        if headroom and r["p95_pass"] and utilization(r)*100 > 100-headroom:
            why.append("insufficient_p95_headroom")
        if strict and not r["all_on_time"]:
            why.append("not_all_on_time")
        if r["under_20"]:
            why.append("under_20_per_stream")
        if r["quality_gap"]:
            why.append(r["quality_gap"])
        elif max_wer is None:
            why.append("no_WER_budget")
        else:
            if r["wer_percent"] > max_wer:
                why.append("WER_above_limit")
            if max_rise_pp is not None and r["wer_rise_pp"] > max_rise_pp:
                why.append("WER_rise_above_limit")
            if max_rise_pp is not None and r.get("baseline_rise_pp", 0) > max_rise_pp:
                why.append("baseline_WER_rise_above_limit")
            if any(q["wer_percent"] > q["limit"] + 1e-9 for q in r.get("by_language",{}).values()):
                why.append("language_wer")
        key = identity([r["config"], r.get("driver", "threads")])
        levels[key,r["lanes"]].append(r)
    # All repetitions of a setting at the same load must qualify. A failed
    # lower load on that setting needs a fresh comparison before promotion.
    choices = []
    pending = []
    blocked = set()
    for (setting,lanes), repeats in sorted(levels.items()):
        conflict = any(r["excluded"] for r in repeats)
        # Incomplete coverage at a lower load is not itself an observed failure.
        missing = []
        if group.get("required_seeds"):
            missing = sorted(set(group["required_seeds"]) - {r["seed"] for r in repeats})
            for r in repeats:
                r["missing_seeds"] = missing
                if missing:
                    r["excluded"].append("missing_seeds")
        if conflict or setting in blocked:
            for r in repeats:
                if not r["excluded"] or r["excluded"] == ["missing_seeds"]:
                    r["excluded"].append("repeat_disagrees" if conflict else "lower_load_failed")
            blocked.add(setting)
            continue
        peak = max(map(utilization,repeats))
        c = repeats[0]["config"]
        priority = (-lanes, not all(r["all_on_time"] for r in repeats), peak,
                    max(r["wer_percent"] for r in repeats), c["workers"], c["batch_size"], repeats[0]["input"])
        inputs = [r["input"] for r in repeats]
        if missing:
            pending.append((priority,dict(inputs=inputs,lanes=lanes,missing_seeds=missing)))
        else:
            choices.append((priority,dict(inputs=inputs,lanes=lanes,
                                          peak_p95_pct_of_limit=100*peak,up_template=up(c))))
    group["suggestion"] = None
    if group.get("required_seeds"):
        # More repeats can only worsen the worst latency, quality and all-on-time
        # rank. Omit settings already beaten by a fully qualified measurement.
        best = min(choices)[0] if choices else None
        group["pending"] = [candidate for rank,candidate in sorted(pending)
                            if best is None or rank < best]
    if choices:
        choices.sort()
        rank, winner = choices[0]
        if group.get("required_seeds"):
            picked = [r for r in rows if r["input"] in winner["inputs"]]
            winner["seeds"] = sorted({r["seed"] for r in picked})
            winner["worst_wer_percent"] = max(r["wer_percent"] for r in picked)
            winner["worst_lane_p95_ms"] = {k:max(r["worst_lane_p95_ms"][k] for r in picked)
                                           for k in picked[0]["worst_lane_p95_ms"]}
            winner["all_on_time"] = all(r["all_on_time"] for r in picked)
        winner["basis"] = "only eligible setting"
        if len(choices)>1:
            runner = choices[1][0]
            reasons = ("higher tested load", "all on time", "lower worst P95 relative to its limit",
                       "lower WER", "fewer workers", "smaller batch cap", "tie in input order")
            winner["basis"] = next(k for k,a,b in zip(reasons,rank,runner) if a != b)
        group["suggestion"] = winner


BAD_EVIDENCE = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError,
                AttributeError, RecursionError)


def compare(files, max_wer=None, max_rise_pp=None, strict=False, headroom=0, baseline=None, required_seeds=None,
            prompt_budgets=None):
    groups, errors, duplicate, seen = {}, [], [], set()
    if required_seeds is not None:
        need(len(required_seeds)>=2 and all(type(n) is int and n>=0 for n in required_seeds)
             and len(required_seeds)==len(set(required_seeds)), "specify distinct nonnegative seeds")
        required_seeds = sorted(required_seeds)
    if baseline is not None:
        try:
            base_key, _, base, _ = collect(baseline, 0)
            need(base["serial_wer_percent"] is not None and not base["quality_gap"],
                 "baseline needs complete labelled recordings")
        except BAD_EVIDENCE as e:
            reason = str(e) if isinstance(e, Incomplete) else "unsupported baseline evidence"
            return dict(max_wer=max_wer, max_wer_rise_pp=max_rise_pp, require_all_on_time=strict,
                        groups=[], duplicate_inputs=[], incomplete=[dict(input="baseline", reason=reason)])
    for index, path in enumerate(files,1):
        try:
            options = dict(prompt_budgets=prompt_budgets) if prompt_budgets else {}
            key, data, row, trace = collect(path,index,**options)
            if baseline is not None:
                # Check quality against a fixed B1 without pooling timing results.
                need(key[0] == base_key[0] and key[2] == base_key[2],
                     "baseline requires the same model, recordings and labels")
                if row["wer_percent"] is not None:
                    row["baseline_rise_pp"] = row["wer_percent"] - base["serial_wer_percent"]
        except BAD_EVIDENCE as e:
            # Do not echo a path, an arbitrary JSON value or exception text.
            errors.append(dict(input=index,reason=str(e) if isinstance(e,Incomplete) else "unsupported run evidence"))
            continue
        if trace in seen:
            duplicate.append(index)
            continue
        seen.add(trace)
        if required_seeds is not None:
            key = key[:-1]
            row["seed"] = data.pop("seed")
            data["required_seeds"] = required_seeds
        groups.setdefault(key,dict(**data,runs=[]))["runs"].append(row)
    # Local ordinal labels explain group splits without exposing customer identifiers.
    aliases = {k:{} for k in ("model","software","recordings","serial")}
    for key,group in groups.items():
        for part,(name,seen_values) in zip(key,aliases.items()):
            group[name] = seen_values.setdefault(part,len(seen_values)+1)
        choose(group,max_wer,max_rise_pp,strict,headroom)
    result = dict(max_wer=max_wer,max_wer_rise_pp=max_rise_pp,require_all_on_time=strict,
                groups=list(groups.values()),incomplete=errors,duplicate_inputs=duplicate)
    if baseline is not None:
        result["baseline"] = dict(serial_wer_percent=base["serial_wer_percent"],
                                  short_frames=base["config"]["short_frames"],
                                  fitted=base["config"]["fitted"])
    if headroom:
        result["min_p95_headroom_pct"] = headroom
    if required_seeds is not None:
        result["required_seeds"] = required_seeds
    return result


def fmt(v):
    return "-" if v is None else f"{v:.2f}"


def display(data):
    if data["max_wer"] is None:
        print("Timing review only. Set --max-wer to request a service configuration.")
    print("Measured runs only. Use the same build and workload. Input numbers follow argument order.")
    if data["max_wer"] is not None:
        limit = f'WER ≤ {data["max_wer"]:g}%'
        if data["max_wer_rise_pp"] is not None:
            limit += f', rise ≤ {data["max_wer_rise_pp"]:g} pp'
        print(limit+" | "+("all on time" if data["require_all_on_time"] else "P95")+" | times in ms")
    if "baseline" in data:
        ref = data["baseline"]
        print(f'Fixed B1 reference | {ref["short_frames"]} positions | WER {ref["serial_wer_percent"]:.3f}%')
    if data.get("min_p95_headroom_pct"):
        print(f'Minimum P95 headroom for recommendations {data["min_p95_headroom_pct"]:g}%')
    for i, g in enumerate(data["groups"],1):
        seeds = ("required seeds " + ",".join(map(str,g["required_seeds"]))
                 if "required_seeds" in g else "seed " + str(g["seed"]))
        print(f'\nGroup {i} | model {g["model"]}, software {g["software"]} ({g["build"]}), '
              f'recordings {g["recordings"]}, serial {g["serial"]} | {g["clips"]} clips '
              f'| {seeds} | {g["seconds"]} s')
        for r in g["runs"]:
            c = r["config"]
            if "seed" in r:
                print(f'  Seed {r["seed"]}' + (f' | missing {r["missing_seeds"]}' if r["missing_seeds"] else ""))
            quality = "-" if r["wer_percent"] is None else f'{r["wer_percent"]:.3f}% ({r["wer_rise_pp"]:+.3f} pp vs B1)'
            if "baseline_rise_pp" in r:
                quality += f' ({r["baseline_rise_pp"]:+.3f} pp vs fixed B1)'
            if r["quality_gap"]:
                quality += " [incomplete]"
            times = "/".join(fmt(x) for x in r["worst_lane_p95_ms"].values())
            print(f'  #{r["input"]}  {r["lanes"]} streams, {c["workers"]} workers, B{c["batch_size"]}'
                  f' | P95 {"pass" if r["p95_pass"] else "FAIL"} | all on time {r["all_on_time_lanes"]}/{r["lanes"]}'
                  f' | WER {quality}')
            mode = ("fitted" if c["fitted"] else "graded") + f' {c["short_frames"]}'
            if "driver" in r:
                mode += ", " + r["driver"]
            if c["repeat_guard"]:
                mode += ", repeat guard"
            if c.get("preview_boost_ms"):
                mode += f', preview priority {c["preview_boost_ms"]} ms'
            if c.get("tiny_graph"):
                mode += ", Tiny graph " + c["tiny_graph"]
            if c.get("turbo_graph"):
                mode += ", Turbo graph " + c["turbo_graph"]
            if c["early_eos"]:
                mode += ", early "+c["early_eos"]
            print(f'    {mode}, wait {c["batch_wait_ms"]} ms, cap {c["connections_per_port"]}/port'
                  f' | late first/final {r["late_first"]}/{r["late_final"]}')
            print(f'    Worst stream P95 first/visible/final {times} | 30 s pairs {r["paired_pass"]}/{r["paired_total"]}'
                  f' | port windows {r["physical_pass"]}/{r["physical_total"]}')
            print(f'    Mean width {fmt(r["mean_width"])} | full batches {fmt(r["full_batch_pct"])}%'
                  f' | queue peak {r["queue_peak"]}/{c["queue_capacity"]}'
                  f' | P95 queue/backend {fmt(r["queue_p95_ms"])}/{fmt(r["backend_p95_ms"])}')
            if r["failed"]:
                print(f'    Failed {r["failed"]}/{r["events"]}, HTTP 429 {r["rejected_429"]},'
                      f' missing finals {r["missing_finals"]}')
            if r["excluded"]:
                print('    Excluded · '+', '.join(x.replace("_"," ") for x in r["excluded"]))
        measured = "Best single run on timing" if "required_seeds" in g else "Highest measured timing passes"
        print(f'  {measured} | P95 {g["highest_p95_lanes"] or "-"}'
              f' | all on time {g["highest_all_on_time_lanes"] or "-"}')
        choice = g["suggestion"]
        if choice:
            print(f'  Suggested for this workload | {choice["lanes"]} streams | input(s) {choice["inputs"]}')
            if "seeds" in choice:
                print(f'  Seeds {choice["seeds"]} | worst WER {choice["worst_wer_percent"]:.2f}%'
                      f' | all on time {choice["all_on_time"]}')
            print(f'  Selection · {choice["basis"]}. Worst P95 uses {choice["peak_p95_pct_of_limit"]:.1f}% of its limit.')
            print("  "+choice["up_template"])
        else:
            print("  No configuration suggested.")
    for item in data["incomplete"]:
        print(f'  #{item["input"]} incomplete · {item["reason"]}')
    if data["duplicate_inputs"]:
        print("  Skipped duplicate traces", data["duplicate_inputs"])


def budget(text):
    v = float(text)
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError("use a finite nonnegative number")
    return v


def seeds(text):
    error = "give at least two distinct, comma-separated nonnegative integer seeds"
    try:
        values = [int(x) for x in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(error) from None
    if len(values)<2 or min(values)<0 or len(set(values))!=len(values):
        raise argparse.ArgumentTypeError(error)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("files",nargs="+",type=Path,metavar="RUN",help="run folder or its benchmark.json")
    parser.add_argument("--max-wer",type=budget,help="absolute WER limit in percent, e.g. 8 for 8%%")
    parser.add_argument("--max-wer-rise-pp",type=budget,help="also limit WER rise vs serial B1 in percentage points")
    parser.add_argument("--baseline-run",type=Path,
                        help="also apply the rise limit against this run's serial WER on the same labelled recordings")
    parser.add_argument("--min-p95-headroom-pct",type=budget,default=0,
                        help="reserve this percent of each P95 limit when selecting runs (0 to <100)")
    parser.add_argument("--all-on-time",action="store_true",help="require every stream to meet the all-on-time criterion")
    parser.add_argument("--require-seeds", type=seeds, metavar="A,B,...",
                        help="require each named seed at identical settings, load and duration. Assess all supplied repeats")
    parser.add_argument("--json",action="store_true",help="machine-readable aggregates only")
    parser.add_argument("--prompt-budgets",type=json.loads,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_wer_rise_pp is not None and args.max_wer is None:
        parser.error("use --max-wer-rise-pp with --max-wer")
    if args.baseline_run is not None and args.max_wer_rise_pp is None:
        parser.error("use --baseline-run with --max-wer and --max-wer-rise-pp")
    if args.min_p95_headroom_pct>=100 or (args.min_p95_headroom_pct and args.max_wer is None):
        parser.error("use --min-p95-headroom-pct below 100 with --max-wer")
    data = compare(args.files,args.max_wer,args.max_wer_rise_pp,args.all_on_time,args.min_p95_headroom_pct,
                   args.baseline_run,args.require_seeds,args.prompt_budgets)
    if args.json:
        print(json.dumps(data,ensure_ascii=False,allow_nan=False))
    else:
        display(data)
    if data["incomplete"]:
        return 2
    return int(args.max_wer is not None and any(not g["suggestion"] for g in data["groups"]))


if __name__ == "__main__":
    sys.exit(main())
