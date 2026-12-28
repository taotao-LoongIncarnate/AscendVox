"""Cross-check the two isolated measurements. No model dependencies or devices."""
from __future__ import annotations

import csv
import math
from itertools import zip_longest
import re

from core.graph import runtime_key
from . import competition, language, score, resample, sdk_greedy, splits, verify_text
from .placement import validate
from .plan import HASH, annotations, digest, emit, identity, load, new_dir, read_plan, records, require
from .run import RECEIPT_SCHEMA, check_request, delivery_status
from .plan import sdk_budget


def sdk_record(plan, folder):
    req, receipt, result = (load(folder / name) for name in ("request.json", "receipt.json", "completed.json"))
    check_request(req, plan)
    require(type(receipt["returncode"]) is int and receipt["returncode"] == 0
            and receipt["completion_sha256"] == identity(result)
            and receipt["request_sha256"] == result["request_sha256"] == identity(req)
            and type(receipt["planned"]) is int and receipt["planned"] == plan["workload"]["planned"],
            "worker did not complete the frozen plan")
    online = plan["workload"]["kind"] == "online"
    replay = load(folder / "replay.json") if online else None
    delivery = delivery_status(plan, result, replay)
    failed = delivery.pop("failed")
    require(type(receipt["failed"]) is int and receipt["failed"] == failed
            and ("timing_pass" in receipt) == online
            and receipt.get("timing_pass") is delivery.get("timing_pass"), "conflicting delivery counts or timing")
    if "receipt_schema" in req or "receipt_schema" in receipt:
        require(req.get("receipt_schema") == receipt.get("receipt_schema") == RECEIPT_SCHEMA
                and all(receipt.get(k) is v for k, v in delivery.items()), "conflicting SDK receipt status")
    else:
        # Historical success marked completion even when every row failed.
        require(receipt["success"] is True and "worker_completed" not in receipt and "all_delivered" not in receipt,
                "incomplete or ambiguous legacy SDK receipt")
    delivery.update(receipt_schema=req.get("receipt_schema", "legacy"), worker_returncode=receipt["returncode"])
    clock = [receipt["start_ns"], result["started_ns"], result["ready_ns"],
             result["stopped_ns"], receipt["exit_ns"]]
    require(all(type(n) is int and n >= 0 for n in clock) and clock == sorted(clock) and clock[0] < clock[-1],
            "invalid process clocks")
    origin, evidence = plan["origin"], result["evidence"]
    validate(evidence)
    if "generation_budget" in plan:
        applied, cap = sdk_budget(plan, req["provider"], evidence["runtime"])
        require(identity(evidence.get("generation_budget")) == identity(dict(max_new_tokens=applied, steps=cap)),
                "worker used a different generation budget")
    else:
        require("generation_budget" not in evidence, "unexpected generation budget")
    language.capabilities(plan, evidence)
    require(evidence["model_id"] == origin["model_id"]
            and evidence["weights_sha256"] == origin["files"]["model.safetensors"]
            and all(req[k] == evidence[k] for k in ("provider", "device", "compute_type"))
            and HASH.fullmatch(evidence["module_sha256"]), "mismatched provider, model or placement")
    if "ascend_padding" in plan:
        padding = "faster_whisper" if req["provider"] == "faster-whisper" else plan["ascend_padding"]
        require(evidence.get("feature_padding") == padding, "front end differs from frozen plan")
    require(sdk_greedy.key(req) == sdk_greedy.key(evidence), "unexpected SDK acceleration")
    if req["provider"] == "ascendvox":
        loaded = load(folder / "binding/loaded.json")
        meta = load(folder / "binding/metadata.json")
        binding = meta["execution_plan"]
        if req["device"] == "npu" and req["compute_type"] == "float32":
            require(binding.get("npu_reference") == evidence["arithmetic"]
                    and binding["graph_key"] == identity({k: v for k, v in binding.items() if k != "graph_key"}),
                    "different NPU FP32 binding")
        sdk_greedy.check_placement(req, evidence, binding, plan)
        if "cpu_fp32" in plan:
            from .precision import check_receipt
            check_receipt(plan["cpu_fp32"], evidence, binding, loaded)
        require(loaded == evidence["loaded"] and meta["runtime"] == evidence["runtime"]
                and binding["device"] == ("cpu" if req["device"] == "cpu" else evidence["host"]["card"])
                and binding["dtype"] == req["compute_type"]
                and meta["cache_key"] == loaded["cache_key"] == runtime_key("whisper", binding, meta["runtime"])
                and binding["graph_key"] == evidence["graph_key"] and binding["engine"] == "eager"
                and binding["weights_sha256"] == evidence["weights_sha256"]
                and binding["prompt_digest"] == identity(origin["prompts"])
                and binding["masks"] == identity([origin["suppress"], origin["first"]]),
                "changed eager binding, prompts or masks")
        require(evidence["route"] == "WhisperModel.eager" and loaded["model_id"] == origin["model_id"]
                and loaded["device"] == req["device"] == evidence["host"]["device"]
                and loaded["dtype"] == req["compute_type"] and HASH.fullmatch(loaded["probe_sha256"])
                and loaded["projection"] == origin["vocab"], "missing model readback")
    else:
        require(evidence["route"] == "WhisperModel.ctranslate2" and evidence["devices"] == [0]
                and evidence["workers"] == req["workers"]
                and evidence["conversion_sha256"] == identity(plan["conversion"])
                and evidence["runtime"]["faster-whisper"] and evidence["runtime"]["ctranslate2"],
                "different CTranslate2 artifact or device count")
    data = dict(start_ns=clock[0], ready_ns=clock[2], stop_ns=clock[3], exit_ns=clock[4],
                run_id=req["run_id"], evidence=evidence, failed=failed, delivery=delivery,
                invocation=req, source="isolated_sdk")
    if plan["workload"]["kind"] == "offline":
        data.update(orders=result["orders"])
    else:
        require(identity(replay) == receipt["replay_sha256"], "replay changed")
        data.update(replay_sha256=receipt["replay_sha256"], completed=result["completed"],
                    timing_pass=receipt["timing_pass"])
    return data


def arm_record(plan, folder):
    if not (folder / "audit.json").is_file():
        return sdk_record(plan, folder)
    require("long_form" not in plan, "continuous audio requires isolated SDK arms")
    require("generation_budget" not in plan, "matched steps require isolated SDK arms")
    require("no_repeat_ngram_size" not in plan["decoding"], "repetition blocking requires isolated SDK trials")
    require("cpu_fp32" not in plan, "FP32 verification requires the isolated SDK arms")
    require("language_detection" not in plan, "automatic language mode needs isolated SDK arms")
    audit = load(folder / "audit.json")
    data = audit["record"]
    require(audit["digest"] == identity(data) and data["plan_id"] == plan["plan_id"]
            and data["source"] == "registered_records"
            and data["evidence"]["model_id"] == plan["origin"]["model_id"]
            and data["evidence"]["weights_sha256"] == plan["origin"]["files"]["model.safetensors"]
            and data["evidence"]["device"] in ("cpu", "npu")
            and data["evidence"]["route"] in ("DHI", "W_flow,A", "W_stage,D", "registered_eager"),
            "different registered audit")
    return data


def read_arm(plan, folder, refs):
    return summarize(plan, folder, arm_record(plan, folder), refs)


def summarize(plan, folder, data, refs):
    online = plan["workload"]["kind"] == "online"
    counts = online and data["source"] == "registered_records"
    chars = counts and load(folder / "replay.json").get("character_counts") is True
    finals = score.Finals(plan, refs, words_only=counts and not chars, character_counts=chars)
    if data["source"] == "isolated_sdk":
        evidence = data["evidence"]
        _, finals.cap = sdk_budget(plan, evidence["provider"], evidence["runtime"])
    metrics = (score.online if online else score.offline)(plan, folder, data, finals)
    require(sum(metrics["failures"].values()) == data["failed"], "failure count conflict")
    if data["source"] == "isolated_sdk":
        metrics["delivery"] = data["delivery"]
    if data["evidence"]["route"] == "registered_eager":
        from .eager import replay_work
        replay_work(plan, folder, data, metrics["orders"])
    return dict(run_id=data["run_id"], source=data["source"], binding=data["evidence"],
                invocation=data["invocation"], **metrics), finals


def differences(plan, baseline, candidate):
    """Budget is enforced on every language, even if the overall change is below budget."""
    policy, groups, failures = plan["policy"], {}, []
    metric = policy["metric"]
    assessed = bool(plan["labels_sha256"]) and any(
        policy[k] is not None for k in ("max_delta_pp", "max_error_percent"))
    base_violations = []
    absolute = policy["max_error_percent"]
    for name, base in baseline["quality"].items():
        test = candidate["quality"][name]
        if metric not in base or metric not in test:
            groups[name] = None
            assessed = False
            continue
        require(base[metric]["reference_units"] == test[metric]["reference_units"],
                "mismatched reference units")
        delta = 100 * (test[metric]["equal_clip_errors"] - base[metric]["equal_clip_errors"]) / base[metric]["reference_units"]
        groups[name] = delta
        if absolute is not None and base[metric]["percent"] > absolute + 1e-10:
            base_violations.append(dict(group=name, rule="max_error_percent",
                                        measured=base[metric]["percent"], limit=absolute))
        for key, value in (("max_delta_pp", delta), ("max_error_percent", test[metric]["percent"])):
            if policy[key] is not None and value > policy[key] + 1e-10:
                failures.append(dict(group=name, rule=key, measured=value, limit=policy[key]))
    return dict(metric=metric, delta_pp=groups, violations=failures, baseline_violations=base_violations,
                passes_frozen_limits=False if failures else True if assessed else None)


def paired(out, a, b, clusters):
    """Anonymous counts for the independent asr-benchmark-review skill."""
    metric = a.policy["metric"]
    if not a.ref or any(not x["success"] or x["success"] != y["success"]
                        or x["success"] != x["planned"] or y["success"] != y["planned"]
                        for x, y in zip(a.stats, b.stats, strict=True)):
        return False
    with (out / "paired.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("unit", "cluster", "group", "ref", "replays", "base_errors", "test_errors"))
        for k, (x, y) in enumerate(zip(a.stats, b.stats, strict=True)):
            unit = a.unit(k, metric)
            n = a.size(k, unit)
            group = clusters[k] if clusters else k
            writer.writerow((k, group, a.clips[k]["language"], n, x["success"], x[unit], y[unit]))
    return True


def changed_positions(out, folder_a, folder_b, orders):
    """Localize drift without exporting audio, labels, IDs, text or token values."""
    with (out / "differences.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("order", "index", "text_changed", "first_token_index", "baseline_tokens",
                         "candidate_tokens", "normalized_words_changed"))
        for j in range(orders):
            name = f"order-{j:03}.jsonl"
            for i, (a, b) in enumerate(zip(records(folder_a / name), records(folder_b / name), strict=True)):
                if a["error"] or b["error"]:
                    continue
                x, y = a["tokens"], b["tokens"]
                different = a["text"] != b["text"]
                if different or x != y:
                    first = next((k for k, (u, v) in enumerate(zip_longest(x, y)) if u != v), None)
                    normalized = score.words(a["text"]) != score.words(b["text"])
                    writer.writerow((j, i, int(different), first, len(x), len(y), int(normalized)))


def cost(arm, rate, currency, quantum=None, minimum=None):
    """Both scenarios charge for failures and drain. Only accepted audio earns credit."""
    span = arm["span_seconds"]
    require(type(rate) in (int, float) and math.isfinite(rate) and rate > 0
            and math.isfinite(span) and span > 0, "need a positive rate and measured interval")
    require(minimum is None or (type(minimum) is int and minimum >= 0),
            "minimum billing duration must be nonnegative whole seconds")
    charged = max(span, minimum or 0)
    if quantum is not None:
        require(type(quantum) is int and quantum > 0, "billing unit must be positive whole seconds")
        block = quantum * 10**9
        charged = ((max(1, round(charged*10**9)) + block - 1) // block) * quantum

    def estimate(x):
        return None if not x else rate * 1000 / x

    def billed(x):
        return None if not x else estimate(x) * charged / span

    return dict(scenario_only=True, currency=currency, hourly_rate=rate, rate_basis="whole_host",
                time_scope=arm["time_scope"], measured_seconds=span, billing_quantum_s=quantum,
                minimum_billing_s=minimum,
                billable_seconds=charged, interval_charge=charged * rate / 3600,
                billed_per_1000_valid_hours=billed(arm["valid_eligible_x"]),
                billed_per_1000_quality_hours=billed(arm["quality_eligible_x"]),
                per_1000_valid_hours=estimate(arm["valid_eligible_x"]),
                per_1000_quality_hours=estimate(arm["quality_eligible_x"]))


def throughput_ratios(plan, arms, quality, issues, scope, *, mode=None):
    """Publish only measured, quality-qualified offline ratios with matching time spans."""
    base, test = arms
    omitted = []
    if mode == competition.HOST:
        omitted.append("exploratory_host_economics")
    if all(a["source"] == "isolated_sdk" for a in arms) and {a["binding"]["device"] for a in arms} == {"cuda", "npu"}:
        settings = competition.conditions(base, test)
        omitted.extend("different_" + key for key in settings["differing_settings"])
    if plan["workload"]["kind"] != "offline":
        omitted.append("online_load_screen")
    if scope not in ("recorded", "accelerator_sdk"):
        omitted.append(scope)
    if plan["corpus"] == "synthetic":
        omitted.append("synthetic")
    if issues or quality["passes_frozen_limits"] is not True:
        omitted.append("delivery_or_quality")
    if "language_detection" in plan and plan["language_detection"]["max_error_percent"] is None:
        omitted.append("missing_language_limit")
    if any(plan["policy"][k] is None for k in ("max_delta_pp", "max_error_percent")):
        omitted.append("missing_quality_limits")
    if any(a["source"] == "isolated_sdk" and a["binding"]["device"] != "cpu"
           and a["invocation"]["deployment"] == "unknown" for a in arms):
        omitted.append("unspecified_sdk_deployment")
    ratios = {}
    if not omitted:
        if test["warm_x"] and base["warm_x"]:
            ratios["warm_x_ratio"] = test["warm_x"] / base["warm_x"]
        if base["time_scope"] == test["time_scope"]:
            ratios["complete_x_ratio"] = test["complete_x"] / base["complete_x"]
        else:
            omitted.append("different_complete_time_scopes")
    return ratios, omitted


def compare(args, *, sweep_cell=False):
    mode = competition.selection(args)
    plan = read_plan(args.plan)
    check_text = verify_text.requested(args, plan)
    resampling = resample.options(args, plan)
    pin, refs, clusters = annotations(args.references, plan["clips"])
    require(pin == plan["labels_sha256"], "score with the exact labels frozen for this plan")
    sampling = splits.describe(plan, clusters)
    base, a = read_arm(plan, args.baseline, refs)
    test, b = read_arm(plan, args.candidate, refs)
    require(base["run_id"] != test["run_id"], "cannot compare a run to itself")
    if "cpu_fp32" in plan:
        require(base["binding"]["provider"] == "faster-whisper" and test["binding"]["provider"] == "ascendvox"
                and base["binding"]["arithmetic"] == "float32" and HASH.fullmatch(base["binding"]["feature_sha256"]),
                "FP32 verification needs the original CPU baseline and the AscendVox CPU candidate")
    if base["source"] == test["source"] == "isolated_sdk":
        a_request, b_request = base["invocation"], test["invocation"]
        require(a_request["tool_sha256"] == b_request["tool_sha256"]
                and a_request.get("client_sha256") == b_request.get("client_sha256"),
                "different benchmark or replay clients")
    text_exclude = [x for x in (getattr(args, "verify_text", None), getattr(args, "recorded_tools", None),
                                getattr(args, "verify_ct2", None)) if x]
    text_report = verify_text.review(args, plan, base, test, a, b) if check_text else None
    if text_report and text_report["status"] == "mismatch":
        out = new_dir(args.output, args.plan, args.baseline, args.candidate, *text_exclude)
        emit(out / "text-verification.json", text_report)
        raise ValueError("raw transcript conflicts with token evidence, see text-verification.json")
    billing = getattr(args, "billing_quantum_s", None)
    minima = getattr(args, "minimum_billing_s", None)
    if args.hourly_rates is not None:
        require(args.currency and re.fullmatch("[A-Z]{3}", args.currency) and
                all(math.isfinite(rate) and rate > 0 for rate in args.hourly_rates),
                "provide two positive hourly rates in one three-letter currency")
        for arm, rate, quantum, minimum in zip((base, test), args.hourly_rates, billing or (None, None),
                                               minima or (None, None), strict=True):
            arm["cost"] = cost(arm, rate, args.currency, quantum, minimum)
    else:
        require(not args.currency and billing is None and minima is None,
                "currency, billing units and minimum charges require hourly rates")
    quality = differences(plan, base, test)
    common = changed = token_changes = normalized = 0
    for x, y in zip(a.hashes, b.hashes, strict=True):
        if x and y:
            common += 1
            changed += int(x[0] != y[0])
            token_changes += int(x[1] != y[1])
            normalized += int(x[2] != y[2])
    issues = []
    for name, arm in (("baseline", base), ("candidate", test)):
        if arm.get("language_detection", {}).get("violations"):
            issues.append(name + "_language")
        if arm["failures"] or arm.get("timing_pass") is False:
            issues.append(name + "_delivery")
        if arm.get("visible_pass") is False:
            issues.append(name + "_visible_first")
        if arm.get("completion_evidence") is False:
            issues.append(name + "_completion_evidence")
    if quality["baseline_violations"]:
        issues.append("baseline_quality")
    if quality["violations"]:
        issues.append("quality")
    if plan["labels_sha256"] and any(value is None for value in quality["delta_pp"].values()):
        issues.append("incomplete_quality")
    devices = {arm["binding"]["device"] for arm in (base, test)}
    scope = ("simulation" if "simulation" in devices else "cpu_reference" if "cpu" in devices
             else "recorded" if any(arm["source"] == "registered_records" for arm in (base, test))
             else "accelerator_sdk")
    if mode:
        screening = competition.paired_screen(plan, base, test, a, b, issues, text_report,
                                               mode=mode, sweep_cell=sweep_cell)
        if screening["exclusions"]:
            issues.append(mode + "_ineligible")
    ratios, omitted = throughput_ratios(plan, (base, test), quality, issues, scope, mode=mode)
    out = new_dir(args.output, args.plan, args.baseline, args.candidate, *text_exclude)
    if plan["workload"]["kind"] == "offline":
        changed_positions(out, args.baseline, args.candidate, plan["workload"]["orders"])
    paired_counts = paired(out, a, b, clusters)
    report = dict(plan_id=plan["plan_id"], corpus=plan["corpus"], scope=scope, policy=plan["policy"],
                  workload=plan["workload"], labels_sha256=pin, quality=quality, issues=issues,
                  baseline=base, candidate=test, paired_counts=paired_counts, observed_ratios=ratios,
                  paired_csv_sha256=digest(out / "paired.csv") if paired_counts else None,
                  ratio_exclusions=omitted, exclusive_device_verified=False,
                  sampling=sampling, duration_groups=splits.durations(plan, a, b, clusters),
                  cluster_source=("labels" if clusters else "recording") if pin else None,
                  clusters=(len(set(clusters)) if clusters else len(plan["clips"])) if pin else None,
                  drift=dict(paired_finals=common, different_text=changed, different_tokens=token_changes,
                             different_normalized_words=normalized) if common else None,
                  stable_capacity_verified=False, production_approved=False)
    if "generation_budget" in plan:
        report["generation_budget"] = plan["generation_budget"]
    if "language_detection" in plan:
        report["language_detection"] = language.paired(out / "language.csv", a.languages, b.languages)
    if text_report:
        report["text_verification"] = text_report
    if mode:
        report[mode] = screening
    if "long_form" in plan:
        from .long_form import paired as paired_windows
        report["long_form"] = paired_windows(out / "windows.csv", plan, a, b)
    if resampling:
        report["paired_audit"] = resample.audit(out, plan, report, clusters, resampling)
    emit(out / "comparison.json", report)
    result = dict(plan_id=plan["plan_id"], scope=scope, issues=issues, failed=bool(issues),
                  quality_pass=not quality["baseline_violations"] and quality["passes_frozen_limits"],
                  paired_finals=common, observed_ratios=ratios)
    if resampling:
        result["quality_confidence"] = report["paired_audit"]["confidence"]["status"]
    if mode:
        result[mode] = screening
    if "language_detection" in plan:
        gated = plan["language_detection"]["max_error_percent"] is not None
        result["language_pass"] = (not any(arm["language_detection"]["violations"] for arm in (base, test))
                                   if gated else None)
    return result
