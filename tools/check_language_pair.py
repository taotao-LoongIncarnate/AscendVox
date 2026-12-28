"""Fit a private acoustic language profile from complete SDK ranks, then challenge it on a separate order.

Never invokes a model. Re-read the two benchmark arms and their tokenizers locally.
The outcome concerns only the declared data. The original transcripts are untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace
import unicodedata
import wave

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
PACKAGES = APP if (APP / "core").is_dir() else ROOT
sys.path[:0] = [str(ROOT / "tools"), str(PACKAGES), str(APP)]
from models.whisper import language_pair as classifier
from whisper_eval import review, verify_text
from whisper_eval.plan import (annotation_rows, canonical, digest, emit, identity, inputs, new_dir,
                               read_clip, read_plan, records, require)

SCHEMA = "whisper-acoustic-pair-check-v1"


def labels(plan, path):
    pin, refs, groups = annotation_rows(path, plan["clips"])
    declared = plan.get("cluster")
    require(pin and pin == plan["labels_sha256"] and declared and groups
            and len(set(groups)) == declared["count"]
            and all(name == name.strip() == unicodedata.normalize("NFC", name) for name in groups),
            "supply all original references and clusters")
    return refs, groups


def compare_sets(current, prior):
    """Count hit recordings, not Cartesian products, in a *single* pair of plans."""
    plan, refs, groups = current
    old, previous, names = prior
    hits = {}
    for field in ("request_id", "pcm_sha256"):
        existing = {v[field] for v in old["clips"]}
        hits[field] = sum(v[field] in existing for v in plan["clips"])
    same_clusters = all(old["cluster"][k] == plan["cluster"][k] for k in ("namespace", "unit"))
    ids, texts = set(names), set(map(tuple, previous))
    hits["cluster"] = sum(item in ids for item in groups) if same_clusters else None
    hits["normalized_reference"] = sum(tuple(item) in texts for item in refs)
    return hits


def distinct(plan, previous):
    """Enforce all frozen exclusions, then count normalized reference overlap too."""
    check = plan[0]
    expected = {old["plan_id"]: old for old in check.get("exclusions", ())}
    require(expected and len(expected) == len(previous)
            and set(expected) == {p["plan_id"] for p, _, _ in previous},
            "supply the calibration order and every other excluded plan")
    overlaps = Counter()
    for old, prior, names in previous:
        for field in ("namespace", "unit"):
            require(old["cluster"][field] == check["cluster"][field], "different cluster definitions")
        require(expected[old["plan_id"]] == dict(plan_id=old["plan_id"], inputs=len(old["clips"]),
                cluster_checked=True, labels_sha256=old["labels_sha256"], clusters=len(set(names))),
                "mismatched prior order, labels or cluster exclusion")
        overlaps.update(compare_sets(plan, (old, prior, names)))
    return dict(overlaps)


def inventory(plan, manifest):
    """Check the waveform digest and reject any constant calibration input."""
    pin = digest(manifest)
    samples = set()
    for wanted, item in zip(plan["clips"], inputs(manifest), strict=True):
        clip, pcm = read_clip(item)
        require(clip == wanted and clip["samples"] >= 160 and clip["pcm_sha256"] not in samples,
                "repeated, too short or changed PCM")
        require(pcm != pcm[:2] * clip["samples"], "constant PCM")
        samples.add(clip["pcm_sha256"])
    require(pin == digest(manifest), "changed order")
    return pin


def contract(plan, arm):
    b = arm["binding"]
    d = plan["language_detection"]
    require(arm["source"] == "isolated_sdk" and b["provider"] == "ascendvox"
            and b["route"] == "WhisperModel.eager" and b["model_id"] == plan["origin"]["model_id"]
            and b["feature_padding"] == plan.get("ascend_padding", "waveform")
            and b["language_support"]["multilingual"] is True and b["language_support"]["mode"] == "auto"
            and b["compute_type"] in ("float16", "float32")
            and b["device"] in ("cpu", "npu") and b.get("npu_layout") in (None, "nd")
            and d["segments"] == 1 and d["threshold"] == .5,
            "expected an unquantized, single-window automatic SDK receipt")
    codes = sorted(plan["origin"]["prompts"])
    require(codes == b["language_support"]["advertised"], "incomplete registered language inventory")
    return dict(model_id=b["model_id"], device=b["device"], compute_type=b["compute_type"],
                layout=b.get("npu_layout"), languages=codes, feature_padding=b["feature_padding"])


def arm(paths, registered, tools, role):
    folder, manifest, references, run = paths
    p = read_plan(folder)
    require(p["corpus"] == role and "language_detection" in p and "long_form" not in p
            and p["workload"] == dict(kind="offline", orders=1, planned=len(p["clips"])),
            "use single-order offline development and held-out plans")
    refs, clusters = labels(p, references)
    order = inventory(p, manifest)
    rows = run / "order-000.jsonl"
    pin = digest(rows)
    result, finals = review.read_arm(p, run, refs)
    binding = contract(p, result)
    args = SimpleNamespace(plan=folder, app=APP, baseline=run, verify_text=registered, recorded_tools=tools)
    proof = verify_text.review_arm(args, p, result, finals)
    values = list(records(rows))
    require(pin == digest(rows) and len(values) == len(p["clips"]) and proof["plan_id"] == p["plan_id"]
            and read_plan(folder) == p and order == digest(manifest) and digest(references) == p["labels_sha256"],
            "changed benchmark input or output")
    for i, (row, clip) in enumerate(zip(values, p["clips"], strict=True)):
        require(row["index"] == i and row["input_sha256"] == identity(clip), "SDK row at wrong position")
    checked = dict(plan_id=p["plan_id"], run_id=result["run_id"], order_sha256=pin,
                   manifest_sha256=order, labels_sha256=p["labels_sha256"], cluster=p["cluster"],
                   tools_sha256=result["invocation"]["tool_sha256"], text_verification=proof["status"],
                   verified=proof["baseline"]["matched"], delivered=result["delivery"]["all_delivered"])
    return (p, refs, clusters), result, values, binding, checked


def score(profile, plan, trial, rows, names):
    """Keep every scheduled recording in language and joint denominators, including failed SDK calls."""
    pair = tuple(profile["pair"])
    codes = profile["binding"]["languages"]
    groups, matrix, units = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for row, clip, name in zip(rows, plan["clips"], names, strict=True):
        given = clip["language"]
        item = row.get("prediction")
        original = chosen = None
        if item is not None:
            vector = classifier.vector(item["rank"], codes)
            original = item["code"]
            require((original, item["probability"]) == tuple(item["rank"][0]), "inconsistent top prediction")
            chosen, _ = classifier._select(original, vector, pair, profile["weights"], profile["midpoint"])
        received = row["error"] is None
        require(not received or chosen is not None, "missing automatic language")
        for lang in (given, "overall"):
            d = groups[lang]
            d["total"] += 1
            d["delivered"] += received
            d["unavailable"] += original is None
            d["original_correct"] += original == given
            d["correct"] += chosen == given
            d["correct_and_delivered"] += chosen == given and received
            d["improved"] += original != given and chosen == given
            d["regressed"] += original == given and chosen != given
            d["outside_pair"] += original is not None and original not in pair
        units[name]["misses"] += chosen != given or not received
        units[name]["delta"] += int(chosen == given) - int(original == given)
        matrix[given][chosen or "unavailable"] += 1

    limit = plan["language_detection"]["max_error_percent"]
    policy = plan["policy"]
    metric, absolute = policy["metric"], policy["max_error_percent"]
    require(limit is not None and absolute is not None and all(k in groups for k in pair),
            "declare both language and transcript limits and cover both languages in the held-out plan")
    issues = []
    for k, d in sorted(groups.items()):
        n = d["total"]
        d["error_percent"] = 100 * (n - d["correct"]) / n
        d["joint_error_percent"] = 100 * (n - d["correct_and_delivered"]) / n
        q = trial["quality"][k]
        require((d["delivered"], n) == (q["valid_finals"], q["planned_finals"]), "wrong transcript denominator")
        if d["delivered"] != n:
            issues.append([k, "incomplete_transcription"])
        if d["correct"] < d["original_correct"]:
            issues.append([k, "worse_language_accuracy"])
        if d["joint_error_percent"] > limit + 1e-10:
            issues.append([k, "joint_error"])
        quality = q.get(metric)
        value = quality["percent"] if quality and d["delivered"] == n else None
        if value is None or not math.isfinite(value) or value > absolute + 1e-10:
            issues.append([k, "transcript_error"])
        d["transcript_error_percent"] = value
    if groups["overall"]["correct"] <= groups["overall"]["original_correct"]:
        issues.append(["overall", "no_improvement"])
    return dict(groups=dict(groups), confusion=dict(matrix), issues=issues,
                limits=dict(joint_percent=limit, transcript_percent=absolute, metric=metric),
                clusters=dict(total=len(units), with_miss=sum(c["misses"]>0 for c in units.values()),
                              improved=sum(c["delta"]>0 for c in units.values()),
                              regressed=sum(c["delta"]<0 for c in units.values())))


def evaluate(args):
    import numpy as np
    fit, _, data, spec, first = arm(args.training, args.registered, args.training_tools, "development")
    a = fit[0]
    require(first["delivered"] and first["text_verification"] == "verified"
            and first["verified"] == len(data), "calibration requires complete text-verified delivery")
    # Derive the profile before opening the held-out order. Do not drop difficult predictions.
    inputs_for_fit = ((c["language"], row["prediction"]["rank"], c["pcm_sha256"])
                      for c, row in zip(a["clips"], data, strict=True) if c["language"] in args.pair)
    try:
        profile = classifier._fit(spec, args.pair, inputs_for_fit)
    except np.linalg.LinAlgError as exc:
        raise ValueError("language fit failed") from exc
    test, trial, answers, actual, second = arm(args.held_out, args.registered, args.held_out_tools, "held-out")
    p = test[0]
    require(spec == actual and a["origin"] == p["origin"] and a["decoding"] == p["decoding"]
            and first["run_id"] != second["run_id"], "model, language registration or decoding differs")
    prior = [fit]
    for directory, label in args.prior:
        old = read_plan(directory)
        prior.append((old, *labels(old, label)))
    overlap = distinct(test, prior)
    issues = [["split", field] for field, count in overlap.items() if count]
    seen = {p["plan_id"] for p, _, _ in (test, *prior)}
    history = []
    for path, label in args.history:
        old = read_plan(path)
        key = old["plan_id"]
        require(key not in seen, "duplicate historical plan")
        seen.add(key)
        counts = compare_sets(test, (old, *labels(old, label)))
        history.append(dict(plan_id=key, overlap=counts))
        issues.extend([key, field] for field, count in counts.items() if count)
    if second["text_verification"] != "verified" or second["verified"] != len(answers):
        issues.append(["overall", "unverified_text"])
    metrics = score(profile, p, trial, answers, test[2])
    issues += metrics.pop("issues")
    protected = [ROOT, APP, args.registered, *args.training, *args.held_out]
    protected.extend(x for item in (*args.prior, *args.history) for x in item)
    protected.extend(x for x in (args.training_tools, args.held_out_tools) if x is not None)
    dest = new_dir(args.output, *protected)
    passed = not issues
    digest_out = None
    if passed:
        raw = canonical(profile)
        require(len(raw) <= classifier._MAX_BYTES, "profile exceeds the SDK limit")
        target = dest / "profile.json"
        with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(raw)
        digest_out = digest(target)
        require(digest_out == identity(profile), "profile export failed")
    report = dict(schema=SCHEMA, pair=args.pair, training=first, held_out=second,
                  counts=profile["counts"], training_errors_before=profile["training_errors_before"],
                  training_errors_after=profile["training_errors_after"],
                  prior_plans=[old["plan_id"] for old, _, _ in prior], overlap=overlap, history=history, **metrics,
                  issues=issues, passed_on_declared_data=passed, profile_sha256=digest_out,
                  new_inference=False, original_transcripts=True, approval_effect=False)
    emit(dest / "language-pair.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--registered", type=Path, required=True)
    parser.add_argument("--pair", nargs=2, required=True, metavar=("FIRST", "SECOND"))
    for part in ("training", "held-out"):
        parser.add_argument("--" + part, nargs=4, required=True, type=Path,
                            metavar=("PLAN", "MANIFEST", "REFERENCES", "SDK_RUN"))
        parser.add_argument("--" + part + "-tools", type=Path, help="recorded tools/whisper_eval (hashed only)")
    parser.add_argument("--prior", nargs=2, action="append", type=Path, default=[],
                        metavar=("PLAN", "REFERENCES"), help="other frozen cluster exclusions in the test plan")
    parser.add_argument("--history", nargs=2, action="append", type=Path, default=[],
                        metavar=("PLAN", "REFERENCES"), help="also check older labeled experiments for reuse")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated or not __debug__ or sys.version_info < (3, 11):
        parser.error("use Python 3.11+ with -I and assertions enabled")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    try:
        summary = evaluate(args)
    except (OSError, EOFError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError,
            RecursionError, ZeroDivisionError, ImportError, wave.Error, subprocess.TimeoutExpired):
        parser.error("check automatic SDK orders, original audio, registration, labels, prior tools and pair")
    print(canonical(dict(issues=summary["issues"], profile_sha256=summary["profile_sha256"],
                         passed_on_declared_data=summary["passed_on_declared_data"])).decode())
    return 0 if summary["passed_on_declared_data"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
