"""Independent descriptive paired checks using the installed count-only reviewer."""
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import subprocess
import sys

from .plan import decode, digest, require

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/whisper_eval/paired_quality.py"
SCRIPT_SHA256 = "6412463d9f09086e6bfdac3be407e4e3a396760459c204b0758b776398cd2274"
INTERVALS = {"base_pct": "base95_pct", "test_pct": "test95_pct", "delta_pp": "paired95_pp"}


def options(args, plan):
    draws, seed = (getattr(args, key, None) for key in ("quality_draws", "quality_seed"))
    if draws is None:
        require(seed is None, "--quality-seed needs --quality-draws")
        return None
    seed = 1217 if seed is None else seed
    require(type(draws) is int and draws >= 0 and type(seed) is int and seed >= 0,
            "paired resampling needs a nonnegative draw count and seed")
    require(plan["labels_sha256"], "the paired quality audit requires frozen labels")
    return dict(draws=draws, seed=seed)


def independent(csv, count, draws, seed):
    """No executable or module search path comes from the trial, arguments or environment."""
    require(SCRIPT.is_file() and SCRIPT.resolve() == SCRIPT and digest(SCRIPT) == SCRIPT_SHA256,
            "missing or modified installed paired reviewer")
    pin = digest(csv)
    command = [sys.executable, "-IBS", SCRIPT, csv, "--units", str(count), "--draws", str(draws), "--seed", str(seed)]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(result.returncode == 0 and pin == digest(csv) and digest(SCRIPT) == SCRIPT_SHA256,
            "independent paired review failed or its inputs changed")
    return pin, decode(result.stdout)


def check_intervals(item, available):
    for field in INTERVALS.values():
        bounds = item[field]
        if not available:
            require(bounds is None, "no interval for a singleton stratum or zero draws")
        else:
            require(isinstance(bounds, list) and len(bounds) == 2
                    and all(type(x) in (int, float) and math.isfinite(x) for x in bounds)
                    and bounds[0] <= bounds[1] and (field == "paired95_pp" or bounds[0] >= 0),
                    "invalid paired interval")


def check_group(item, name, indices, report, draws, cluster_ids):
    metric = report["policy"]["metric"]
    a, b = (report[k]["quality"][name] for k in ("baseline", "candidate"))
    n = len({cluster_ids[k] for k in indices})
    require(item["units"] == a["unique_inputs"] == b["unique_inputs"] == len(indices)
            and item["clusters"] == n and item["replays"] == a["valid_finals"] == b["valid_finals"]
            and item["ref"] == a[metric]["reference_units"] == b[metric]["reference_units"],
            "independent reference size, cluster count or repeat count disagrees")
    for key, values in (("base_pct", a), ("test_pct", b)):
        require(math.isclose(item[key], values[metric]["percent"], abs_tol=1e-9)
                and math.isclose(item["by_exposure"][key], values[metric]["exposure_percent"], abs_tol=1e-9),
                "independent error totals disagree")
    require(math.isclose(item["delta_pp"], report["quality"]["delta_pp"][name], abs_tol=1e-9),
            "independent paired delta disagrees")
    check_intervals(item, n >= 2 and draws > 0)


def check_design(path, clips, ids, stratified, draws):
    """Totals and distinct counts alone cannot detect reassigned speaker or prompt IDs."""
    membership = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as stream:
        for k, (row, clip, cluster) in enumerate(zip(csv.DictReader(stream), clips, ids, strict=True)):
            require((row["unit"], row["cluster"], row["group"]) == (str(k), str(cluster), clip["language"]),
                    "recording, cluster or language assignment changed")
            membership[cluster].add(clip["language"])
    counts = Counter(frozenset(s) for s in membership.values())
    sizes = sorted(counts.values())
    require(stratified["method"] == "cluster_group_membership" and stratified["strata_sizes"] == sizes
            and stratified["shared_clusters"] == sum(len(s) > 1 for s in membership.values()),
            "independent cluster strata disagree")
    check_intervals(stratified, min(sizes) >= 2 and draws > 0)


def confidence(plan, report, result=None):
    """Describe marginal uncertainty against fixed quality limits. Never authorize deployment."""
    policy = report["policy"]
    failures, gaps, checks = [], [], []
    if any(report[k]["failures"] for k in ("baseline", "candidate")):
        failures.append("delivery_failed")
    if report["quality"]["baseline_violations"] or report["quality"]["violations"]:
        failures.append("observed_limit_exceeded")
    if policy["max_error_percent"] is None and policy["max_delta_pp"] is None:
        gaps.append("no_frozen_quality_limit")
    if not plan.get("cluster"):
        gaps.append("sampling_unit_undeclared")
    if result is None:
        gaps.append("incomplete_pairing")
    else:
        # Fewer than 40 draws puts less than one expected draw in each 2.5% tail.
        if result["draws"] < 40:
            gaps.append("counts_only" if not result["draws"] else "too_few_draws")
        for group, item in {"overall": result["overall"], **result["groups"]}.items():
            intervals = result["stratified"] if group == "overall" else item
            for key, field in INTERVALS.items():
                rule = "max_delta_pp" if key == "delta_pp" else "max_error_percent"
                limit = policy[rule]
                if limit is None:
                    continue
                point, bounds = item[key], intervals[field]
                if point > limit + 1e-10:
                    reason = "observed_limit_exceeded"
                    failures.append(reason)
                elif bounds is None:
                    reason = "singleton_stratum" if result["draws"] else "counts_only"
                elif bounds[1] > limit + 1e-10:
                    reason = "upper_bound_exceeds_limit"
                elif bounds[0] == bounds[1]:
                    reason = "degenerate_interval"
                else:
                    reason = None
                if reason and reason != "observed_limit_exceeded":
                    gaps.append(reason)
                checks.append(dict(group=group, statistic=key, rule=rule, limit=limit,
                                   observed=point, interval=bounds, reason=reason))
    status = "failed" if failures else "insufficient_evidence" if gaps else "intervals_within_limits"
    return dict(status=status, scope="transcription_quality", approval_effect=False,
                marginal_percent=95, simultaneous=False, failures=sorted(set(failures)),
                evidence_gaps=sorted(set(gaps)), checks=checks)


def audit(folder, plan, report, clusters, config):
    work = plan["workload"]
    observation = dict(unique_audio_seconds=sum(c["samples"] for c in plan["clips"]) / 16000,
                       planned_orders=work.get("orders"), scheduled_seconds=work.get("seconds"),
                       arms={key: dict(seconds=report[key]["span_seconds"], scope=report[key]["time_scope"])
                             for key in ("baseline", "candidate")})
    context = dict(metric=report["policy"]["metric"], purpose="descriptive_only", observation=observation,
                   sampling_unit="labeled_cluster" if clusters else "recording", independence_verified=False,
                   approval_effect=False, **config)
    if plan.get("cluster"):
        context.update(cluster_unit=plan["cluster"]["unit"], cluster_namespace=plan["cluster"]["namespace"])
    if not report["paired_counts"]:
        return dict(status="incomplete_pairing", confidence=confidence(plan, report), **context)
    count = len(plan["clips"])
    path = folder / "paired.csv"
    csv_pin, result = independent(path, count, **config)
    by_language = defaultdict(list)
    for k, clip in enumerate(plan["clips"]):
        by_language[clip["language"]].append(k)
    require(result["seed"] == config["seed"] and result["draws"] == config["draws"]
            and result["groups"].keys() == by_language.keys(), "changed resampling parameters or language set")
    ids = clusters or range(count)
    check_design(path, plan["clips"], ids, result["stratified"], config["draws"])
    require(digest(path) == csv_pin == report["paired_csv_sha256"], "paired counts changed during review")
    check_group(result["overall"], "overall", range(count), report, config["draws"], ids)
    for name, group in by_language.items():
        check_group(result["groups"][name], name, group, report, config["draws"], ids)
    return dict(status="checked", csv_sha256=csv_pin, script_sha256=SCRIPT_SHA256,
                python=sys.version.split()[0], overall=result["overall"], groups=result["groups"],
                stratified=result["stratified"], confidence=confidence(plan, report, result), **context)
