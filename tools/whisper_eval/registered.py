"""Reconcile actual registered short144 / DHI artifacts with a frozen SDK workload."""
from __future__ import annotations

import math
import shutil

from core.graph import runtime_key
from models.whisper.shape import canonical
from .plan import HASH, digest, emit, identity, labels, load, new_dir, read_plan, records, require, source
from .review import summarize


def owner(path, bound, probe):
    meta, loaded, ready, fit = (load(path / name) for name in (
        "metadata.json", "loaded.json", "performance-ready.json", "performance-calibration.json"))
    cache = runtime_key("whisper", bound.plan, meta["runtime"])
    header = ("model_id", "weights_sha256", "profile", "inputs", "graph_key", "runtime_key",
              "elapsed_s", "calibration_key")
    stats = {k: v for k, v in fit.items() if k not in header}
    calibration = identity([cache, stats])
    require(ready["native_ready"] is True and ready["route"] == bound.route
            and ready["profile"] == fit["profile"] == bound.profile
            and ready["model_id"] == fit["model_id"] == loaded["model_id"] == meta["model"] == bound.key
            and ready["weights_sha256"] == fit["weights_sha256"] == bound.sha
            and ready["graph_key"] == fit["graph_key"] == bound.plan["graph_key"]
            and ready["calibration_inputs"] == fit["inputs"] == bound.data.digest
            and meta["execution_plan"] == dict(bound.plan, device="910B3", dtype="float16", engine=bound.profile)
            and meta["runtime"]["libraries"] and cache == loaded["cache_key"] == fit["runtime_key"] == meta["cache_key"]
            and ready["calibration_key"] == fit["calibration_key"] == calibration
            and ready["cache_key"] == identity([calibration, ready["selected"]])
            and loaded["device"] == "npu" and loaded["dtype"] == "float16" and loaded["probe_sha256"] == probe,
            "registration, loaded model, calibration, code or graph mismatch")
    return ready, dict(provider="ascendvox", route=bound.route, model_id=bound.key, weights_sha256=bound.sha,
                       device="npu", device_verified=False, precision=bound.plan["precision"],
                       graph_key=ready["graph_key"], calibration_inputs=bound.data.digest,
                       calibration_key=calibration, runtime_key=cache, probe_sha256=probe)


def short(args, bound, plan, evidence, ready, native_pin):
    replay = load(args.run / "replay.json")
    original = load(args.run / "plan.json")
    start, up, stop, summary = (load(args.service_run / name) for name in (
        "start.json", "ready.json", "exit.json", "state/session/summary.json"))
    health = summary["final_health"]
    clips = plan["clips"]
    require(all(replay[k] == v for k, v in original.items()) and
            replay["weights_sha256"] == start["model"] == bound.sha and replay["model_id"] == start["model_id"] == bound.key
            and replay["graph_key"] == bound.plan["graph_key"]
            and replay["route"] == start["route"] == stop["route"] == bound.route
            and replay["calibration_inputs"] == start["calibration"] == bound.data.digest
            and replay["unique_inputs"] == len(clips)
            and replay["inputs_sha256"] == identity([(r["language"], r["samples"], r["pcm_sha256"]) for r in clips])
            and replay["labels_sha256"] == plan["labels_sha256"] and replay["native_sha256"] == native_pin
            and replay["labels"] is bool(plan["labels_sha256"]) and replay["native"] is True
            and replay["simulation"] is False and replay["reported_card"] == up["card"] == "910B3"
            and replay["owner"] == [up["run_id"], ready["cache_key"], ready["calibration_key"]]
            and up["registration"] == health["registration"] == ready and up["state"] == "ready"
            and not up.get("simulation") and not health.get("simulation")
            and summary["run_id"] == up["run_id"] == health["run_id"]
            and summary["state"] == "service_stopped" and stop["drained"] is stop["ready"] is True
            and health["state"] == "stopping" and health["outstanding"] == health["queue"] == 0,
            "replay identity, recording, native control, owner or drain mismatch")
    if "backend_drain_checked" in replay or any("backend_active" in h for h in (up, health)):
        require(replay.get("backend_drain_checked") is True and up.get("backend_active") is False
                and health.get("backend_active") is False, "unconfirmed backend drain")
    evidence["backend_drain_checked"] = replay.get("backend_drain_checked", False)
    trace = args.run / "events.jsonl"
    require(trace.is_file() and not trace.is_symlink() and digest(trace) == replay["trace_sha256"],
            "bad replay trace")
    shutil.copyfile(trace, args.output / "events.jsonl")
    emit(args.output / "replay.json", replay)
    return dict(run_id=up["run_id"], replay_sha256=identity(replay),
                failed=sum(replay["failures"].values()), evidence=evidence)


def batch(args, bound, plan, evidence, pool, native, gold, probe):
    from performance_check import compare_order
    summary = load(args.run / "summary.json")
    require(len(summary["orders"]) == plan["workload"]["orders"], "DHI order count differs from frozen plan")
    orders = []
    for i, order in enumerate(summary["orders"]):
        # Preserve the runtime's own identity, row, timing and calibrated-kernel checks.
        submitted = args.run / "outputs" / f"{i:03}.jsonl"
        before = digest(submitted)
        compare_order(bound, pool, args.run, i, native, gold, probe)
        path = args.output / f"order-{i:03}.jsonl"
        with path.open("xb") as stream:
            for k, row in enumerate(records(submitted)):
                require(row["ok"] is row["eos"] is True and not row.get("truncated") and not row.get("possible_cap"),
                        "unfinished DHI output")
                observed = {key: row[key] for key in ("request_id", "language", "samples", "pcm_sha256")}
                stream.write(canonical(dict(index=k, input_sha256=identity(observed),
                                            text=row["text"], tokens=row["tokens"], error=None)) + b"\n")
        require(before == digest(submitted), "DHI output changed during audit")
        orders.append(dict(begin_ns=order["begin"], finish_ns=order["finish"], failed=0, sha256=digest(path)))
    require(load(args.run / "summary.json") == summary, "DHI summary changed during audit")
    return dict(run_id=identity(summary), evidence=evidence, failed=0, start_ns=summary["start_ns"],
                ready_ns=summary["ready_ns"], stop_ns=summary["end_ns"], exit_ns=summary["end_ns"], orders=orders)


def audit(args):
    import performance_check as pc
    plan = read_plan(args.plan)
    require("text_verification" not in plan, "this plan needs raw SDK output")
    require("long_form" not in plan, "this operation needs a single-window plan")
    require("no_repeat_ngram_size" not in plan["decoding"], "repetition blocking requires isolated SDK trials")
    require("generation_budget" not in plan, "matched steps require isolated SDK arms")
    require("language_detection" not in plan, "this operation needs a fixed-language plan")
    require(plan["decoding"]["beam_size"] == 1, "registered high-performance path is greedy")
    require(plan.get("ascend_padding", "waveform") == "waveform",
            "a Python-only feature override cannot be applied to a registered backend")
    online = plan["workload"]["kind"] == "online"
    require(bool(args.service_run) == online, "supply --service-run only for short144 after clean shutdown")
    if online:
        require(plan["policy"]["metric"] == "wer" or
                (plan["labels_sha256"] and load(args.run / "replay.json").get("character_counts") is True),
                "need labeled character evidence for this short144 replay")
    fallback = online and load(args.run / "replay.json")["route"] == "W_flow,A"
    bound = pc.registration(args.registered, plan["origin"]["model_id"], args.output, args.calibration,
                            "short144" if online else "fast", fallback=fallback)
    require(source(bound.ctx.card) == plan["origin"], "registered configuration differs from frozen source")
    pool = pc.samples(args.manifest, bound, batch=not online)
    require(plan["clips"] == [dict(request_id=rid, language=lang, samples=n, pcm_sha256=parts[n][1])
                              for rid, lang, n, parts in pool], "registered workload differs from frozen order")
    label_pin, refs = labels(args.references, plan["clips"])
    require(label_pin == plan["labels_sha256"], "references differ from plan")
    native_path = args.native_run / "outputs/000.jsonl"
    native_pin = digest(native_path)
    native, gold = pc.references(pool, bound, args.native_run, args.references)
    reference = load(args.native_run / "summary.json")["bound_model"]
    probe = reference["probe_sha256"]
    require(HASH.fullmatch(probe) and native_pin == digest(native_path), "changed native control")
    ready, evidence = owner(args.service_run or args.run, bound, probe)
    args.output = new_dir(args.output, args.registered, args.calibration, args.plan, args.run, args.native_run)
    data = (short(args, bound, plan, evidence, ready, native_pin) if online else
            batch(args, bound, plan, evidence, pool, native, gold, probe))
    data.update(plan_id=plan["plan_id"], source="registered_records",
                invocation=dict(reference_device=reference["device"], native_sha256=native_pin))
    arm, _ = summarize(plan, args.output, data, refs)
    if online and refs:
        reported = load(args.output / "replay.json")["by_language"]
        for lang, q in arm["quality"].items():
            if lang != "overall" and "wer" in q:
                require(math.isclose(q["wer"]["percent"], reported[lang]["wer_percent"], abs_tol=1e-10),
                        "word errors differ from registered replay")
    emit(args.output / "review.json", arm)
    emit(args.output / "audit.json", dict(record=data, digest=identity(data)))
    return dict(plan_id=plan["plan_id"], recorded_route=bound.route, device_verified=False,
                failed=bool(arm["failures"]) or arm.get("timing_pass") is False)
