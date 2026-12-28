"""Strict CUDA/Ascend SDK comparisons, final-by-final coverage and scenario costs."""
from __future__ import annotations

import math

from .plan import RATE, require

ARMS = ("baseline", "candidate")
MIN_SECONDS = 1800
STRICT = "nvidia_comparison"
HOST = "nvidia_host_economics"
SETTINGS = ("compute_type", "workers", "cpu_threads")


def selection(args):
    """Keep a cost scenario with unequal settings out of the matched comparison."""
    strict = getattr(args, STRICT, False)
    host = getattr(args, HOST, False)
    require(not (strict and host), "choose exactly one NVIDIA comparison mode")
    if host:
        require(args.hourly_rates is not None and args.currency,
                "--nvidia-host-economics requires both whole-host hourly rates and a currency")
        return HOST
    return STRICT if strict else None


def conditions(base, test):
    """Audit the SDK requests. Equal thread settings do not prove equal host resources."""
    rows = {}
    for name, arm in zip(ARMS, (base, test)):
        request, evidence = arm["invocation"], arm["binding"]
        rows[name] = dict({k: request.get(k) for k in (*SETTINGS, "deployment")},
                          arithmetic=evidence.get("arithmetic"))
    left, right = (rows[name] for name in ARMS)
    differences = [k for k in SETTINGS if left[k] != right[k]]
    return dict(**rows, differing_settings=differences,
                different_deployment=left["deployment"] != right["deployment"],
                host_resources_verified=False, kernel_precision_verified=False)


def mode_info(mode):
    require(mode in (STRICT, HOST), "unknown NVIDIA comparison mode")
    return dict(mode=mode, exploratory=mode == HOST, matched_settings_required=mode == STRICT,
                stable_capacity_verified=False, production_approved=False)


def overlap(a, b, *, qualified):
    """Align actual final occurrences, including repeated exposure to one recording."""
    require(a.clips == b.clips and a.final_indices == b.final_indices,
            "different final order in paired cost calculation")
    x, y = (a.qualified_finals, b.qualified_finals) if qualified else (a.valid_finals, b.valid_finals)
    planned = common = left = right = 0
    for k, first, second in zip(a.final_indices, x, y, strict=True):
        n = a.clips[k]["samples"]
        planned += n
        if first and second:
            common += n
        elif first:
            left += n
        elif second:
            right += n
    totals = (a.qualified, b.qualified) if qualified else (a.eligible, b.eligible)
    require((common + left, common + right) == totals, "paired credit differs from arm totals")
    return dict(planned_s=planned / RATE, both_s=common / RATE, baseline_only_s=left / RATE,
                candidate_only_s=right / RATE, neither_s=(planned - common - left - right) / RATE)


def price(arms, valid_s, quality_s):
    """Aggregate independently billed jobs before dividing by their identical audio."""
    base, test = arms
    require(len(base) == len(test) > 0 and valid_s > 0, "missing paired costs or valid exposure")
    currency = base[0]["currency"]
    time_scope = base[0]["time_scope"]
    charges = {}
    for name, jobs in zip(ARMS, arms, strict=True):
        rate = jobs[0]["hourly_rate"]
        require(all(x["currency"] == currency and x["hourly_rate"] == rate and x["time_scope"] == time_scope
                    and x["rate_basis"] == "whole_host" and x["billing_quantum_s"] == jobs[0]["billing_quantum_s"]
                    and x["minimum_billing_s"] == jobs[0]["minimum_billing_s"] for x in jobs),
                "changed pricing or timing basis")
        seconds = math.fsum(x["billable_seconds"] for x in jobs)
        charge = rate * seconds / 3600
        require(math.isfinite(charge) and charge > 0, "invalid paired host charge")
        charges[name] = dict(hourly_rate=rate, billable_seconds=seconds, charge=charge,
                             per_1000_shared_valid_hours=charge * 3600000 / valid_s,
                             per_1000_shared_quality_hours=charge * 3600000 / quality_s if quality_s else None)
    baseline, candidate = charges["baseline"], charges["candidate"]
    return dict(currency=currency, scenario_only=True, price_source_verified=False, time_scope=time_scope,
                independent_jobs_per_arm=len(base), shared_valid_s=valid_s, shared_quality_s=quality_s,
                **charges, candidate_to_baseline_charge=candidate["charge"] / baseline["charge"],
                break_even_candidate_hourly_rate=baseline["hourly_rate"] * baseline["billable_seconds"]
                / candidate["billable_seconds"])


def paired_screen(plan, base, test, a, b, issues, text_report, *, mode=STRICT, sweep_cell=False):
    """Fail closed for a labeled hardware comparison. Generic research comparisons stay separate."""
    exclusions = []
    settings = conditions(base, test)
    if mode == STRICT:
        exclusions.extend("different_" + key for key in settings["differing_settings"])
    if mode == HOST and not all("cost" in arm for arm in (base, test)):
        exclusions.append("requires_whole_host_prices")
    online = plan["workload"]["kind"] == "online"
    if online:
        if not sweep_cell:
            exclusions.append("online_requires_sweep")
        if plan["workload"]["seconds"] < MIN_SECONDS:
            exclusions.append("short_replay")
    for arm, provider, device, route, reason in (
            (base, "faster-whisper", "cuda", "WhisperModel.ctranslate2", "requires_upstream_cuda_sdk"),
            (test, "ascendvox", "npu", "WhisperModel.eager", "requires_ascend_npu_sdk")):
        evidence, request = arm["binding"], arm["invocation"]
        if arm["source"] != "isolated_sdk" or (evidence.get("provider"), evidence["device"],
                                              evidence["route"]) != (provider, device, route):
            exclusions.append(reason)
        if request.get("deployment") not in ("native", "container", "passthrough"):
            exclusions.append("undeclared_deployment")
        if any(request.get(key) is None for key in SETTINGS):
            exclusions.append("missing_execution_settings")
        compute = request.get("compute_type")
        arithmetic = compute if device == "cuda" else {
            "float16": "fp16", "float32": "fp16_storage_float32_compute"}.get(compute)
        if not arithmetic or evidence.get("compute_type") != compute or evidence.get("arithmetic") != arithmetic:
            exclusions.append("unconfirmed_arithmetic")
        if evidence.get("feature_padding") != "faster_whisper":
            exclusions.append("unmatched_feature_padding")
        if online and any(
                type(arm.get(k)) is not bool for k in ("timing_pass", "visible_pass", "completion_evidence")):
            exclusions.append("missing_service_evidence")
    if base["time_scope"] != test["time_scope"]:
        exclusions.append("different_time_scopes")
    if plan["corpus"] != "held-out":
        exclusions.append("requires_held_out_plan")
    policy = plan["policy"]
    if not plan["labels_sha256"] or policy["max_error_percent"] is None or policy["max_delta_pp"] is None:
        exclusions.append("missing_quality_limits")
    if "language_detection" in plan and plan["language_detection"]["max_error_percent"] is None:
        exclusions.append("missing_language_limit")
    if not online:
        if not text_report or text_report["status"] != "verified":
            exclusions.append("requires_verified_offline_text")
        if not text_report or text_report.get("ct2_checked") is not True:
            exclusions.append("requires_verified_ct2_export")
    valid = overlap(a, b, qualified=False)
    quality = (overlap(a, b, qualified=True) if policy["max_clip_percent"] is not None
               and plan["labels_sha256"] else None)
    if not valid["both_s"]:
        exclusions.append("no_shared_valid_audio")
    service_pass = not online or all(
        arm.get(k) is True for arm in (base, test) for k in ("timing_pass", "visible_pass", "completion_evidence"))
    passed = not exclusions and not issues and service_pass
    scenario = None
    # A single online cell can never establish the cost of a passing load.
    # Only aggregate complete loads after the entire grid has been verified.
    if passed and not online and "cost" in base and "cost" in test:
        scenario = price(([base["cost"]], [test["cost"]]), valid["both_s"], quality and quality["both_s"])
    return dict(**mode_info(mode), passed=passed, exclusions=sorted(set(exclusions)), valid=valid, quality=quality,
                price=scenario, hardware_exclusivity_verified=False, sampling_independence_verified=False,
                settings=settings, price_scope="all_seeds_at_load" if online else "offline_pair")


def frontier(cells, lanes, name, *, mode=STRICT):
    """Only extend a passing range through consecutively tested, all-seed passes."""
    def observed(row, arm):
        side = row[arm]
        if side["absolute_pass"] is None or (arm == "candidate" and side["relative_pass"] is None):
            return None
        return side["passes_joint_limits"]

    outcomes = {}
    for load in lanes:
        values = []
        for row in cells:
            if row["lanes"] != load:
                continue
            if name in ARMS:
                values.append(observed(row, name))
            elif any(observed(row, k) is None for k in ARMS):
                values.append(None)
            else:
                values.append(row[mode]["passed"])
        require(len(values) >= 2, "missing seed for tested load")
        outcomes[load] = ("incomplete" if None in values else "all_pass" if all(values)
                          else "all_miss" if not any(values) else "mixed")
    lower = None
    for n in lanes:
        if outcomes[n] != "all_pass":
            break
        lower = n
    higher_pass = [n for n in lanes if (lower is None or n > lower) and outcomes[n] == "all_pass"]
    adjacent = lower + 2 if lower is not None and lower + 2 in outcomes else None
    gaps = [n for n in range(lanes[0], lower or lanes[0], 2) if n not in outcomes]
    confirmed = adjacent is not None and not gaps and not higher_pass and outcomes[adjacent] == "all_miss"
    return dict(highest_consistent_tested_load=lower, adjacent_higher_load=adjacent,
                adjacent_outcome=outcomes.get(adjacent), repeatable_adjacent_miss=confirmed,
                passes_after_lower_miss=higher_pass, untested_before_highest_pass=gaps)


def series_screen(sweep, cells, *, mode=STRICT):
    """Thirty-minute replay per seed. No extrapolation beyond tested loads."""
    # An overloaded higher tier can have no timely common requests. Preserve
    # that observation instead of discarding the valid lower tiers.
    exclusions = {x for row in cells for x in row[mode]["exclusions"]
                  if x != "no_shared_valid_audio"}
    require(all(row[mode]["mode"] == mode for row in cells), "mixed NVIDIA comparison modes")
    if sweep["seconds"] < MIN_SECONDS:
        exclusions.add("short_replay")
    if len(set(sweep["seeds"])) < 2:
        exclusions.add("requires_two_seeds")
    expected = {(n, seed) for n in sweep["lanes"] for seed in sweep["seeds"]}
    if len(cells) != len(expected) or {(row["lanes"], row["seed"]) for row in cells} != expected:
        exclusions.add("incomplete_seed_matrix")
    tested = {}
    prices = []
    if not exclusions:
        tested = {name: frontier(cells, sweep["lanes"], name, mode=mode) for name in (*ARMS, "both")}
        for load in sweep["lanes"]:
            jobs = [r for r in cells if r["lanes"] == load]
            if not all(row[mode]["passed"] and all("cost" in row[name] for name in ARMS) for row in jobs):
                continue
            shared = [row[mode] for row in jobs]
            valid = math.fsum(v["valid"]["both_s"] for v in shared)
            quality = (math.fsum(v["quality"]["both_s"] for v in shared)
                       if all(v["quality"] is not None for v in shared) else None)
            charges = tuple([row[name]["cost"] for row in jobs] for name in ARMS)
            prices.append(dict(lanes=load, **price(charges, valid, quality)))
    return dict(**mode_info(mode), exclusions=sorted(exclusions), min_seconds_per_seed=MIN_SECONDS, tested=tested,
                shared_prices_by_load=prices, settings=cells[0][mode]["settings"] if cells else None)
