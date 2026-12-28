"""Diagnose repeated or overextended single-window Whisper output in two offline SDK runs.

Use python3 -IBS (3.11+), the trusted application and tools, and authenticated plan
and comparison digests. This command does not load a model, run a tokenizer,
export text, probe a device, change the quality policy or approve a deployment.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__" and not (
        sys.flags.isolated and sys.flags.no_site and __debug__ and sys.version_info >= (3, 11)):
    print(json.dumps(dict(status="invalid_evidence", exit_code=2,
                          issue="use_python_3_11_IBS", production_approved=False)))
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "tools"), str(APP if (APP / "core").is_dir() else ROOT), str(APP)]

from evaluation.wer import distance, words
from models.whisper.shape import canonical as json_bytes, decode as parse, identity as pin, load
from whisper_eval import plan as bench, review, verify_text
from whisper_eval.run import RECEIPT_SCHEMA

SCHEMA = "whisper-repeat-review-v1"
HASH = re.compile(r"[0-9a-f]{64}")
ROLES = ("baseline", "candidate")
LIMIT = 32 << 20
RULES = dict(window_units=[6, 12], min_extra_windows=[8, 16], min_share_percent=20,
             max_period=[16, 32], min_copies=4, min_extra_units=[5, 10],
             expansion_ratio=2, expansion_min_extra=[10, 20], token_budget_percent=90)


class Invalid(ValueError):
    pass


def check(value, code):
    if not value:
        raise Invalid(code)


def same(a, b):
    # Distinguish an integer from a JSON boolean even in nested reports.
    return json_bytes(a) == json_bytes(b)


def regular(path, limit=LIMIT):
    check(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit, "file_or_limit")
    return path


def digest(path):
    with regular(path, 256 << 20).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def records(path):
    with regular(path, 256 << 20).open("rb") as fp:
        while line := fp.readline((1 << 20)+1):
            check(len(line) <= 1 << 20, "line_too_large")
            value = parse(line)
            check(type(value) is dict, "row_object")
            yield value


def integer(value, low=0, high=(1 << 63) - 1):
    return type(value) is int and low <= value <= high


def units(tokens, metric):
    values = tuple("".join(tokens)) if metric == "cer" else tuple(tokens)
    check(len(values) <= 2048, "unit_count")
    return values


def norm(text, metric):
    check(type(text) is str and text.strip() and len(text) <= 16384, "empty_or_excessive_text")
    return units(words(text), metric)


def ngrams(units, n):
    return Counter(units[i:i+n] for i in range(len(units)-n+1))


def consecutive(phrase, reference):
    n = len(phrase)
    best = 0
    for shift in range(min(n, len(reference))):
        streak = 0
        for i in range(shift, len(reference)-n+1, n):
            streak = streak + 1 if reference[i:i+n] == phrase else 0
            best = max(best, streak)
    return best


def tandem(reference, output, max_period, threshold):
    """Find exact runs by lag. Reference support is phrase-specific and counts non-overlapping copies."""
    support = {}
    strongest = 0
    observed = False
    for lag in range(1, min(max_period, len(output)//RULES["min_copies"])+1):
        matched = 0
        for i in range(lag, len(output)+1):
            if i < len(output) and output[i] == output[i-lag]:
                matched += 1
                continue
            # A run can start partway through a copy. Consider each phase
            # once, including shorter rotations with less label support.
            for shift in range(min(lag, max(0, matched - (RULES["min_copies"]-1)*lag + 1))):
                copies = 1 + (matched-shift) // lag
                if (copies-1)*lag >= threshold:
                    observed = True
                    start = i-matched-lag+shift
                    phrase = output[start:start+lag]
                    if phrase not in support:
                        support[phrase] = max(1, consecutive(phrase, reference))
                    strongest = max(strongest, (copies-support[phrase])*lag)
            matched = 0
    return strongest, observed


def inspect(reference, output, n_tokens, budget, metric):
    idx = int(metric == "cer")
    check(reference and integer(n_tokens, 1, budget-1), "unsupported_text_or_budget")
    size, threshold = RULES["window_units"][idx], RULES["min_extra_windows"][idx]
    base, target = ngrams(reference, size), ngrams(output, size)
    total = sum(target.values())
    extra = sum(max(0, count-max(1, base[g])) for g, count in target.items())
    repeated = total - len(target)
    long = extra >= threshold and 100*extra >= RULES["min_share_percent"]*total
    limit = RULES["min_extra_units"][idx]
    excess, observed = tandem(reference, output, RULES["max_period"][idx], limit)
    loop = excess >= limit
    expansion = (len(output) >= RULES["expansion_ratio"]*len(reference)
                 and len(output) - len(reference) >= RULES["expansion_min_extra"][idx])
    near = 100*n_tokens >= RULES["token_budget_percent"]*budget
    return dict(errors=distance(reference, output), predicted_units=len(output),
                complete_match=reference == output, supported_repetition=reference == output and bool(repeated or observed),
                duplicated_windows=repeated, extra_windows=extra, consecutive_extra_units=excess,
                long_repeat=long, short_loop=loop, repeat=loop or long, expansion=expansion, near_budget=near,
                review=long or loop or expansion or near)


def duration(n):
    return next(key for k, key in [(5, "0_5"), (15, "5_15"), (25, "15_25"), (30, "25_30")] if n <= k*16000)


def prepare(args):
    check(args.plan.name == "plan.json" and digest(args.plan) == args.plan_sha256
          and digest(args.comparison) == args.comparison_sha256, "file_digest")
    p = bench.read_plan(args.plan.parent)
    c = load(args.comparison)
    work, policy, clips = p["workload"], p["policy"], p["clips"]
    check(work["kind"] == "offline" and integer(work["orders"], 1, 32)
          and integer(work["planned"], 1, 200000) and work["planned"] == len(clips)*work["orders"]
          and not ({"long_form", "language_detection", "segment_times"} & p.keys())
          and integer(p["origin"]["vocab"], 256, 262144), "unsupported_plan")
    check(c["plan_id"] == p["plan_id"] and same(work, c["workload"])
          and same(policy, c["policy"]) and c["labels_sha256"] == p["labels_sha256"] == digest(args.labels),
          "plan_binding")
    label_pin, labels = bench.labels(args.labels, clips)
    check(label_pin == p["labels_sha256"], "label_binding")
    cer = set(policy.get("cer_languages", ()))
    prepared = []
    root = args.manifest.parent.resolve(strict=True)
    for signed, item, label in zip(clips, bench.inputs(regular(args.manifest)), labels, strict=True):
        path = regular(item[2], 4 << 20)
        check(path.resolve(strict=True).is_relative_to(root), "audio_root")
        check(same(bench.read_clip(item)[0], signed), "pcm_identity")
        metric = policy["metric"]
        if metric == "mixed":
            metric = "cer" if signed["language"] in cer else "wer"
        prepared.append((metric, duration(signed["samples"]), units(label, metric)))
    return p, c, prepared, labels


def verifier(plan, comparison):
    """Bind the trusted text check. Re-decoding requires the separate --verify-text workflow."""
    proof = comparison["text_verification"]
    decoder = proof["decoder"]
    orig = plan["origin"]
    check(proof["plan_id"] == plan["plan_id"] and proof["required"] is ("text_verification" in plan)
          and HASH.fullmatch(proof["reviewer_sha256"]) and HASH.fullmatch(decoder["module_sha256"])
          and decoder["version"] == verify_text.PROFILE["version"]
          and HASH.fullmatch(decoder["tokenizer_sha256"])
          and decoder["tokenizer_sha256"] == orig["files"]["tokenizer.json"], "decoder_binding")
    routes = [set(proof[k]) & {"join", "source"} for k in ROLES]
    check(routes[0] == routes[1] and routes[0] in (set(), {"join", "source"}), "incomplete_route")
    check(("ct2_checked" not in proof and not routes[0]) or type(proof.get("ct2_checked")) is bool, "ct2_status")
    if any(comparison[k]["binding"]["provider"] == "faster-whisper" for k in ROLES):
        ct = plan["conversion"]
        check(ct["model_id"] == orig["model_id"] and same(ct["source"], orig["files"])
              and HASH.fullmatch(decoder["upstream_tokenizer_sha256"])
              and decoder["upstream_tokenizer_sha256"] == ct["converted"]["tokenizer.json"]
              and (ct.get("mode") != "registered_ct2" or "ct2_checked" not in proof or proof["ct2_checked"]),
              "upstream_decoder_binding")
    else:
        check("upstream_tokenizer_sha256" not in decoder and not proof.get("ct2_checked"), "extra_decoder")


def arm(root, role, plan, comparison, labels, receipt_pin):
    """Check SDK placement, delivery, every row (including failures), and the reviewer's text digest."""
    check(root.is_dir() and not root.is_symlink() and not (root / "audit.json").exists(), "arm_root")
    anchors = [root / name for name in ("request.json", "receipt.json", "completed.json")]
    before = [digest(x) for x in anchors]
    check(receipt_pin is None or receipt_pin == before[1], "receipt_pin")
    binding = review.sdk_record(plan, root)
    req, orders = binding["invocation"], binding["orders"]
    check(req["receipt_schema"] == RECEIPT_SCHEMA
          and binding["evidence"]["runtime"]["tokenizers"] == verify_text.PROFILE["version"], "sdk_profile")
    if req["provider"] == "ascendvox":
        execution = load(root / "binding/metadata.json")["execution_plan"]
        check(execution["graph_key"] == pin({k:v for k,v in execution.items() if k != "graph_key"}), "graph_key")
    planned = plan["workload"]["planned"]
    expected = {f"order-{i:03}.jsonl" for i in range(len(orders))}
    check({p.name for p in root.glob("order-*.jsonl")} == expected, "order_inventory")
    check(sum(regular(root / name, 256 << 20).stat().st_size for name in expected) <= 256 << 20, "order_volume")
    by_order, proof = [], []
    origin = plan["origin"]
    for j, order in enumerate(orders):
        path = root / f"order-{j:03}.jsonl"
        check(digest(path) == order["sha256"], "order_digest")
        rows = []
        for i, (clip, row) in enumerate(zip(plan["clips"], records(path), strict=True)):
            check(same(row["index"], i) and pin(clip) == row["input_sha256"], "row_alignment")
            error = row["error"]
            if error is None:
                text, tokens = row["text"], row["tokens"]
                check(integer(row["api_ns"], 1, row["elapsed_ns"]) and type(text) is str and len(text) <= 16384
                      and isinstance(tokens, list) and tokens and tokens[0] not in origin["first"]
                      and (req["provider"] != "faster-whisper" or max(tokens) < origin["eos"]), "invalid_output")
                rows.append((text, len(tokens), None))
                proof.append([pin(text), pin(tokens)])
            else:
                check(type(error) is str and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,99}", error)
                      and "text" not in row and "tokens" not in row, "invalid_failed_row")
                reason = error if error in ("no_eos", "possible_truncation", "empty", "invalid_tokens") else "other"
                rows.append((None, None, reason))
                proof.append(None)
        by_order.append(rows)
    failed = binding["failed"]
    # Keep this separate from delivery. An upstream exception contributes
    # one failure and one null entry to the signed transcript sequence.
    saved = comparison["text_verification"][role]
    route = verify_text.check_route(plan, binding["source"], binding["evidence"], req, req["run_id"], APP)
    if "source" not in saved:
        # Older text reports bind the SDK worker and transcript but lack
        # explicit join/source fields. Never infer newer proof from those.
        route = {"tool_sha256": req["tool_sha256"]}
    check(saved["run_id"] == req["run_id"] and saved["provider"] == req["provider"]
          and all(saved[k] == v for k, v in route.items()) and saved["transcript_sha256"] == pin(proof)
          and same(saved["planned"], planned) and same(saved["delivery_failures"], failed)
          and same(saved["matched"], planned-failed) and same(saved["windows"], planned-failed)
          and same(saved["mismatched"], 0) and same(saved["mismatched_windows"], 0)
          and same(saved["examples"], []), "text_review_binding")
    # Reconstruct the complete SDK arm using the canonical scorer. Cost is
    # optional and outside the scope of a transcript review.
    report, _ = review.summarize(plan, root, binding, labels)
    check(same(report, {k:v for k,v in comparison[role].items() if k != "cost"}), "arm_summary")
    check([digest(x) for x in anchors] == before and same(review.sdk_record(plan, root), binding)
          and all(digest(root / f"order-{j:03}.jsonl") == order["sha256"] for j, order in enumerate(orders)),
          "receipt_changed")
    return report, by_order, dict(provider=req["provider"], device=req["device"], receipt_sha256=before[1],
                          failed=failed, delivered=planned-failed, order_sha256=pin([x["sha256"] for x in orders]))


def percent(n, d):
    return 100*n/d if d else None


class ArmTotals:
    def __init__(self):
        self.counts = Counter()
        self.unique = defaultdict(set)
        self.recordings = defaultdict(list)
        self.labels = {}

    def add(self, i, n, observed, error):
        c = self.counts
        c.update(planned=1, planned_units=n)
        self.labels[i] = n
        if observed is None:
            c.update(failed=1)
            c["failed_"+error] += 1
            self.unique["failed"].add(i)
            return
        self.recordings[i].append(observed["errors"])
        c.update(delivered=1, reference_units=n)
        for key, value in observed.items():
            if isinstance(value, bool):
                if value:
                    self.unique[key].add(i)
            c[key] += value

    def finish(self):
        c = self.counts
        unique = {k:len(self.unique[k]) for k in ("failed","repeat","review","expansion","near_budget","supported_repetition")}
        unique.update(planned=len(self.labels), any_delivery=len(self.recordings))
        all_delivered = c["failed"] == 0
        clip_errors = math.fsum(sum(v)/len(v) for v in self.recordings.values())
        unique_units = sum(self.labels[i] for i in self.recordings)
        return dict(scheduled=c["planned"], delivered=c["delivered"], failed=c["failed"],
                    failure_counts={k[7:]:v for k,v in c.items() if k.startswith("failed_")},
                    any_review=c["review"], repeated=c["repeat"], complete_match=c["complete_match"],
                    matched_repeated=c["supported_repetition"], long_repeat=c["long_repeat"], short_loop=c["short_loop"],
                    expansion=c["expansion"], near_budget=c["near_budget"], duplicates=c["duplicated_windows"],
                    unsupported_windows=c["extra_windows"], recording_incidence=unique, errors=c["errors"],
                    planned_units=c["planned_units"], scored_units=c["reference_units"],
                    observed_error_percent=percent(c["errors"],c["reference_units"]),
                    all_requests_error_percent=percent(c["errors"],c["reference_units"]) if all_delivered else None,
                    equal_recording_error_percent=percent(clip_errors,unique_units) if all_delivered else None)


class Group:
    def __init__(self):
        self.arms = [ArmTotals(), ArmTotals()]
        self.pairs = Counter()
        self.matched = set()
        self.review = set()

    def add(self, i, metric, n, both, errors):
        for arm, row, error in zip(self.arms, both, errors, strict=True):
            arm.add(i, n, row, error)
        left, right = both
        counts = self.pairs
        if left is None or right is None:
            counts["not_paired"] += 1
            counts["both_failed"] += left is None and right is None
            counts["baseline_repeat_candidate_failed"] += bool(left and left["repeat"])
            counts["candidate_repeat_baseline_failed"] += bool(right and right["repeat"])
            return
        self.matched.add(i)
        counts["paired"] += 1
        x, y = left["repeat"], right["repeat"]
        name = ("neither","candidate_only","baseline_only","both")[2*x+y]
        counts[name] += 1
        change = right["errors"] - left["errors"]
        counts["delta_errors"] += change
        counts["reference_units"] += n
        if x or y:
            self.review.add(i)
            counts["delta_on_repeat"] += change
            counts["max_error_increase_on_repeat"] = max(counts["max_error_increase_on_repeat"], change)
        if x and y:
            difference = right["extra_windows"] - left["extra_windows"]
            threshold = RULES["min_extra_windows"][int(metric=="cer")]
            counts["amplified" if difference >= threshold else "reduced" if -difference >= threshold else "similar"] += 1

    def finish(self):
        c = self.pairs
        left, right = (a.finish() for a in self.arms)
        check(left["scheduled"] == right["scheduled"] == c["paired"] + c["not_paired"]
              and c["paired"] == c["neither"]+c["baseline_only"]+c["candidate_only"]+c["both"]
              and c["both"] == c["amplified"]+c["reduced"]+c["similar"], "pair_totals")
        return dict(baseline=left, candidate=right,
                    paired=dict(paired=c["paired"], not_paired=c["not_paired"], recordings=len(self.matched),
                                both_failed=c["both_failed"],
                                baseline_repeat_candidate_failed=c["baseline_repeat_candidate_failed"],
                                candidate_repeat_baseline_failed=c["candidate_repeat_baseline_failed"],
                                repeat_recordings=len(self.review), neither=c["neither"], baseline_only=c["baseline_only"],
                                candidate_only=c["candidate_only"], both=c["both"], amplified=c["amplified"],
                                reduced=c["reduced"], similar=c["similar"], delta_errors=c["delta_errors"],
                                delta_pp_on_matched=percent(c["delta_errors"], c["reference_units"]),
                                delta_errors_on_repeat=c["delta_on_repeat"],
                                max_error_increase_on_repeat=c["max_error_increase_on_repeat"]))


def summarize(plan, inputs, arms):
    overall, bands, orders = defaultdict(Group), defaultdict(Group), []
    budget = plan["decoding"]["max_new_tokens"]
    for left, right in zip(*arms, strict=True):
        group = defaultdict(Group)
        for i, ((metric, band, reference), r0, r1) in enumerate(zip(inputs,left,right,strict=True)):
            pair = [inspect(reference,norm(text,metric),count,budget,metric) if reason is None else None
                    for text,count,reason in (r0,r1)]
            for target in (overall[metric], bands[metric,band], group[metric]):
                target.add(i, metric, len(reference), pair, (r0[2], r1[2]))
        orders.append({metric:v.finish() for metric,v in group.items()})
    totals = {metric:g.finish() for metric,g in overall.items()}
    return totals, orders, {metric:{band:g.finish() for (m,band),g in bands.items() if m==metric} for metric in totals}


def audit(args):
    plan, saved, inputs, labels = prepare(args)
    verifier(plan, saved)
    left, right = (saved[k]["invocation"] for k in ROLES)
    check(args.baseline.resolve() != args.candidate.resolve() and left["run_id"] != right["run_id"]
          and left["tool_sha256"] == right["tool_sha256"], "different_tools_or_same_run")
    reports, data, sources = {}, {}, {}
    pins = getattr(args, "receipt_sha256", None)
    check(pins is None or len(pins) == 2 and all(HASH.fullmatch(pin) for pin in pins), "receipt_pin")
    for key, receipt_pin in zip(ROLES, pins or (None, None), strict=True):
        reports[key], data[key], sources[key] = arm(getattr(args, key), key, plan, saved, labels, receipt_pin)
    failures = sum(s["failed"] for s in sources.values())
    check(saved["text_verification"]["status"] == ("incomplete" if failures else "verified"), "verification_status")
    # Rebuild the score groups in scoring order. JSON key sorting would
    # otherwise reorder violations whenever more than one group failed.
    quality = review.differences(plan, reports["baseline"], reports["candidate"])
    check(same(quality, saved["quality"]), "official_quality")
    check(digest(args.labels) == plan["labels_sha256"] and digest(args.plan) == args.plan_sha256
          and digest(args.comparison) == args.comparison_sha256, "inputs_changed")
    totals, orders, bands = summarize(plan, inputs, [data[k] for k in ROLES])
    flagged = sum(row[k]["any_review"] for row in totals.values() for k in ROLES)
    return dict(schema=SCHEMA, status="review_required" if flagged or failures else "no_rule_hit",
                exit_code=2 if flagged or failures else 0, rules=RULES, planned_per_arm=plan["workload"]["planned"],
                recordings=len(inputs), sources=sources, failed_arm_requests=failures, flagged_arm_requests=flagged,
                by_metric=totals, by_duration=bands, by_order=orders, plan_sha256=args.plan_sha256,
                comparison_sha256=args.comparison_sha256, official_text_proof_matched=True,
                receipt_pins_verified=pins is not None,
                text_route_recorded="source" in saved["text_verification"]["baseline"],
                ct2_check_recorded=saved["text_verification"].get("ct2_checked"),
                source_passes_frozen_limits=quality["passes_frozen_limits"], tool_sha256=digest(Path(__file__)),
                diagnostic_only=True, production_approved=False, hallucination_confirmed=False, audio_semantics_verified=False,
                hardware_independently_verified=False, token_text_independently_decoded=False)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Invalid("invalid_arguments")


def parse_args(argv):
    p = Parser(description=__doc__, allow_abbrev=False)
    for name, help_text in {
            "plan": "frozen plan folder or plan.json", "comparison": "official comparison.json with --verify-text",
            "manifest": "original WAV manifest", "labels": "frozen reference JSONL",
            "baseline": "original baseline SDK receipt directory",
            "candidate": "original candidate SDK receipt directory",
            "output": "new private JSON file outside the kit and receipt directories"}.items():
        p.add_argument("--"+name, type=Path, required=True, help=help_text)
    p.add_argument("--plan-sha256", required=True, help="trusted file SHA-256 of plan.json")
    p.add_argument("--comparison-sha256", required=True, help="trusted file SHA-256 of comparison.json")
    p.add_argument("--receipt-sha256", nargs=2, metavar=("BASELINE", "CANDIDATE"),
                   help="trusted SHA-256 of each receipt.json, recommended for archived results")
    args = p.parse_args(argv)
    if args.plan.is_dir() and not args.plan.is_symlink():
        args.plan /= "plan.json"
    return args


def main(argv=None):
    os.umask(0o077)
    try:
        args = parse_args(argv)
        dest = args.output.resolve()
        protected = (ROOT, args.candidate, args.baseline, args.plan.parent, args.comparison.parent)
        check(dest.parent.is_dir() and not args.output.is_symlink() and not dest.exists()
              and not any(dest.is_relative_to(p.resolve()) for p in protected), "fresh_output_required")
        result = audit(args)
        with dest.open("xb") as out:
            out.write(json_bytes(result)+b"\n")
        print(json.dumps(dict(status=result["status"], exit_code=result["exit_code"], sha256=digest(dest),
                              planned_per_arm=result["planned_per_arm"], failed=result["failed_arm_requests"],
                              flagged=result["flagged_arm_requests"], production_approved=False)))
        return result["exit_code"]
    except Exception as exc:
        # Native JSON, WAV and review errors may include paths or customer text.
        issue = str(exc) if isinstance(exc, Invalid) else "check_paths_and_evidence"
        print(json.dumps(dict(status="invalid_evidence", exit_code=2, issue=issue, production_approved=False)))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
