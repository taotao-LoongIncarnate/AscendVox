"""Paired model quality. Keep weight changes separate from accelerator comparisons."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from . import competition, placement, resample, review, splits, verify_text
from .plan import HASH, annotation_rows, annotations, digest, emit, identity, load, new_dir, read_plan

SCHEMA = "whisper-model-quality-v1"
WEIGHTS = "model.safetensors"


class ReviewError(ValueError):
    """Only messages written here may reach the CLI. Input errors can contain private values."""


def require(condition, message):
    if not condition:
        raise ReviewError(message)


def design(plan, checked=None):
    """Only registration-derived fields may vary. Preserve order, policies and exclusions."""
    verify_text.validate(plan)
    require(plan["labels_sha256"], "model quality requires frozen reference labels")
    fixed = {k: v for k, v in plan.items() if k not in ("origin", "conversion", "plan_id")}
    # read_plan checked that the suppression list is exactly the registered one.
    fixed["decoding"] = {k: v for k, v in plan["decoding"].items() if k != "suppress_tokens"}
    if "cpu_fp32" in plan:
        fixed["cpu_fp32"] = {k: plan["cpu_fp32"][k] for k in ("threads", "arithmetic")}
    if checked:
        fixed["exclusions"] = [dict(old, plan_id=checked.get(old["plan_id"], old["plan_id"]))
                               for old in plan["exclusions"]]
    return identity(fixed)


class PriorPlans:
    """Two models can have different plan IDs for identical excluded recordings.

    Keep unmatched IDs literal. Re-run each supplied exclusion against its current
    labels and recurse through the supplied history before comparing designs.
    """
    def __init__(self, inputs):
        self.plans = {}
        self.verified = {}
        for folder, labels in inputs:
            prior = read_plan(folder)
            key = prior["plan_id"]
            require(key not in self.plans, "duplicate prior plan")
            require(digest(labels) == prior["labels_sha256"], "different prior labels")
            self.plans[key] = folder, labels

    def fingerprint(self, plan, labels):
        supplied = [old for old in plan.get("exclusions", []) if old["plan_id"] in self.plans]
        if not supplied:
            return design(plan)
        pin, _, names = annotation_rows(labels, plan["clips"])
        require(pin == plan["labels_sha256"], "changed labels for exclusion check")
        declared = plan.get("cluster", {})
        for old in supplied:
            key = old["plan_id"]
            folder, refs = self.plans[key]
            prior = read_plan(folder)
            require(prior["plan_id"] == key and digest(refs) == prior["labels_sha256"], "prior inputs changed")
            checked = old["cluster_checked"]
            opts = SimpleNamespace(cluster_unit=declared.get("unit"), cluster_namespace=declared.get("namespace"),
                                   exclude_plan=[] if checked else [folder],
                                   exclude_clusters=[(folder, refs)] if checked else [])
            probe = dict(clips=plan["clips"], labels_sha256=pin)
            splits.freeze(opts, probe, names)
            require(probe["exclusions"] == [old] and probe.get("cluster") == plan.get("cluster"),
                    "prior exclusion does not reproduce the frozen check")
            if key not in self.verified:
                self.verified[key] = self.fingerprint(prior, refs)
        return design(plan, self.verified)


def method(arm, folder):
    """Ignore model identities, observed graph counters and instantaneous free memory only."""
    request = arm["invocation"]
    binding = placement.stable_binding(arm["binding"])
    invocation = {k: v for k, v in request.items() if k not in ("run_id", "plan_id")}
    variable = {"model_id", "weights_sha256", "loaded", "graph_key", "expanded", "greedy", "beam", "conversion_sha256"}
    settings = {k: v for k, v in binding.items() if k not in variable}
    if request["provider"] == "ascendvox":
        p = load(folder / "binding/metadata.json")["execution_plan"]
        require(p["graph_key"] == binding["graph_key"] == identity({k: v for k, v in p.items() if k != "graph_key"})
                and p["model_id"] == binding["model_id"] and p["threads"] == request["cpu_threads"]
                and HASH.fullmatch(binding["runtime"]["code_sha256"]), "incorrect SDK model, thread or program binding")
        model_fields = {"graph_key", "model_id", "weights_sha256", "schema_sha256", "selection", "languages",
                        "masks", "prompt_digest", "operators", "graphs", "cache", "context"}
        settings["execution"] = {k: v for k, v in p.items() if k not in model_fields}
    return identity([invocation, settings])


def reimport(original, origin, scratch, *, registered):
    """Reconstruct a canonical ID and recheck the exact registration, streaming where available."""
    from models.whisper import registry
    if not original:
        return {"reimported": False}
    source = original[0]
    metadata = original[1] if len(original) == 2 else None
    pin = digest(source) if source.is_file() else None
    options = dict(languages=sorted(origin["prompts"]), expected=pin, metadata_root=metadata,
                   expected_id=origin["model_id"])
    stream = hasattr(registry, "verify_import")
    if stream:
        # Passing the real registry to register() would publish if the target disappeared.
        require(registered.name == origin["model_id"], "different registration path")
        result = registry.verify_import(source, registered.parent, **options)
        require(result.get("check") == "source_and_registration" and result.get("weights_verified") is True
                and result.get("registration_verified") is True and result.get("published") is False
                and result.get("verified_source_sha256") == pin, "unverified source or registration")
    else:
        # Historical apps lack this API. Only a private scratch directory is ever writable.
        with TemporaryDirectory(prefix=".import-", dir=scratch) as tmp:
            result = registry.register(source, Path(tmp) / "registry", **options)
    require(result["model_id"] == origin["model_id"] and result["weights_sha256"] == origin["files"][WEIGHTS],
            "source does not reproduce the recorded registration")
    details = {k: result[k] for k in ("source_format", "source_dtypes", "weight_transform", "geometry_family",
                                      "mlx", "ct2") if k in result}
    return dict(reimported=True, original_file_sha256=pin, temporary_snapshot=not stream, **details)


def load_arm(args, paths, original, frozen, refs, prior):
    folder, run, registered = paths[:3]
    converted = paths[3] if len(paths) == 4 else None
    plan = read_plan(folder)
    require(prior.fingerprint(plan, args.references) == frozen,
            "different recordings, labels, strata, exclusions, order or decoding policy")
    require(not (run / "audit.json").exists(), "expected original isolated SDK receipts")
    raw = review.sdk_record(plan, run)
    arm, finals = review.summarize(plan, run, raw, refs)
    provider = arm["binding"]["provider"]
    require((provider == "faster-whisper") == (converted is not None),
            "supply a CT2 directory on every faster-whisper arm and only on those arms")
    signature = method(arm, run)
    options = SimpleNamespace(app=args.app, plan=folder, baseline=run, verify_text=registered, verify_ct2=converted,
                              recorded_tools=args.recorded_tools)
    proof = verify_text.review_arm(options, plan, arm, finals)
    require(proof["status"] != "mismatch", "transcript does not match this model's registered decoder")
    origin = plan["origin"]
    provenance = reimport(original, origin, args.output, registered=registered)
    require(plan == read_plan(folder) and raw == review.sdk_record(plan, run), "SDK evidence changed during review")
    decoder = proof["decoder"]["upstream_tokenizer_sha256" if converted else "tokenizer_sha256"]
    info = dict(plan_id=plan["plan_id"], model_id=origin["model_id"], weights_sha256=origin["files"][WEIGHTS],
                tokenizer_sha256=decoder, source=provenance, receipt_sha256=digest(run / "receipt.json"),
                text_status=proof["status"], transcript_sha256=proof["baseline"]["transcript_sha256"],
                text_reviewer_sha256=proof["reviewer_sha256"], ct2_checked=proof["ct2_checked"],
                delivery=arm["delivery"], quality=arm["quality"], span_seconds=arm["span_seconds"],
                time_scope=arm["time_scope"], failures=sum(arm["failures"].values()))
    # Avoid exporting free-form text from an old or external SDK error record.
    named = {"no_eos", "empty", "invalid_tokens", "possible_truncation", "invalid_language",
             "unexpected_segmentation", "changed_input", "input_binding"}
    kinds = Counter()
    for key, count in arm["failures"].items():
        kinds[key if key in named else "other"] += count
    info["failure_types"] = dict(kinds)
    info["exclusions"] = plan.get("exclusions", [])
    if "language_detection" in arm:
        info["language_detection"] = arm["language_detection"]
    return SimpleNamespace(plan=plan, signature=signature, run_id=arm["run_id"],
                           record=arm, finals=finals, info=info)


def relation(a, b):
    left, right = a.plan["origin"], b.plan["origin"]
    changes = [k for k in ("prompts", "suppress", "first", "eos", "vocab", "mels") if left[k] != right[k]]
    def metadata(o):
        return {k: v for k, v in o["files"].items() if k != WEIGHTS}
    if metadata(left) != metadata(right):
        changes.append("registered_metadata")
    same_decoder = (a.info["tokenizer_sha256"] == b.info["tokenizer_sha256"]
                    and left["vocab"] == right["vocab"] and left["eos"] == right["eos"])
    if not same_decoder:
        changes.append("tokenizer")
    weights_changed = a.info["weights_sha256"] != b.info["weights_sha256"]
    kind = "model_contract" if changes else "weights_only" if weights_changed else "same_registration"
    return dict(kind=kind, weights_changed=weights_changed, contract_changes=changes,
                token_ids_comparable=same_decoder, shared_training_origin_verified=False)


def paired_diagnostics(a, b, comparable):
    """Keep drift on paired successes distinct from quality on the complete planned set."""
    counts = Counter()
    for x, y in zip(a.hashes, b.hashes, strict=True):
        if x and y:
            counts.update(paired=1, text=int(x[0] != y[0]), normalized=int(x[2] != y[2]))
            if comparable:
                counts["tokens"] += x[1] != y[1]
        else:
            counts["missing_both" if not x and not y else "missing_baseline" if not x else "missing_candidate"] += 1
    groups = defaultdict(list)
    for i, clip in enumerate(a.clips):
        groups["overall"].append(i)
        groups[clip["language"]].append(i)
    matched = {}
    metric = a.policy["metric"]
    for name, rows in groups.items():
        complete = [k for k in rows if all(side.stats[k]["success"] == side.stats[k]["planned"] > 0
                                            for side in (a, b))]
        def units(indices):
            return sum(a.size(k, metric) for k in indices)
        x, y = (side.group(name, complete)[metric] if complete else {} for side in (a, b))
        matched[name] = dict(planned_clips=len(rows), complete_clips=len(complete), planned_units=units(rows),
                             complete_units=units(complete), base_pct=x.get("percent"), test_pct=y.get("percent"),
                             base_errors=x.get("equal_clip_errors"), test_errors=y.get("equal_clip_errors"),
                             delta_pp=y["percent"] - x["percent"] if complete else None)
    eligible = competition.overlap(a, b, qualified=True) if a.policy["max_clip_percent"] is not None else None
    return dict(approval_effect=False, paired_finals=counts["paired"], different_text=counts["text"],
                different_normalized_words=counts["normalized"], different_tokens=counts["tokens"] if comparable else None,
                **{key: counts[key] for key in ("missing_baseline", "missing_candidate", "missing_both")},
                complete_clips_only=matched, delivered_audio=competition.overlap(a, b, qualified=False),
                qualified_audio=eligible)


def measured(arm):
    """Keep the full planned denominator visible even on partial deliveries."""
    scores = arm.info["quality"]
    metric = arm.plan["policy"]["metric"]
    return dict(metric=metric, planned=scores["overall"]["planned_finals"],
                delivered=scores["overall"]["valid_finals"], failures=arm.info["failure_types"],
                error_pct={key: item.get(metric, {}).get("percent") for key, item in scores.items()},
                weight_transform=arm.info["source"].get("weight_transform"))


def compare_pair(out, idx, a, b, clusters, options):
    plan = a.plan
    require(a.signature == b.signature, "different SDK settings, placement, runtime or measurement tools")
    info = relation(a, b)
    diag = paired_diagnostics(a.finals, b.finals, info["token_ids_comparable"])
    quality = review.differences(plan, a.info, b.info)
    faults = []
    for side, arm in (("baseline", a), ("candidate", b)):
        if arm.info["failures"]:
            faults.append(side + "_delivery")
        if arm.info.get("language_detection", {}).get("violations"):
            faults.append(side + "_language")
        # A delivery failure removes the paired delta for its group. An independently
        # complete arm can still exceed a frozen absolute ceiling on that same group.
        limit = plan["policy"]["max_error_percent"]
        key = "baseline_violations" if side == "baseline" else "violations"
        if limit is not None:
            for group, delta in quality["delta_pp"].items():
                stats = arm.info["quality"][group].get(quality["metric"])
                if delta is None and stats and stats["percent"] > limit + 1e-10:
                    quality[key].append(dict(group=group, rule="max_error_percent",
                                             measured=stats["percent"], limit=limit))
    if quality["violations"] or quality["baseline_violations"]:
        quality["passes_frozen_limits"] = False
    if quality["baseline_violations"]:
        faults.append("baseline_quality")
    if quality["violations"]:
        faults.append("candidate_quality")
    complete = review.paired(out, a.finals, b.finals, clusters)
    if not complete:
        faults.append("incomplete_pairing")
    report = dict(schema=SCHEMA, arm=idx, scope="model_quality", hardware_comparison=False,
                  production_approved=False, relation=info, diagnostics=diag, issues=faults,
                  baseline=a.info, candidate=b.info, policy=plan["policy"], quality=quality,
                  paired_counts=complete, paired_csv_sha256=digest(out / "paired.csv") if complete else None,
                  duration_groups=splits.durations(plan, a.finals, b.finals, clusters))
    audit = resample.audit(out, plan, report, clusters, options)
    report["paired_audit"] = audit
    status = "failed" if faults else "observed_within_limits" if quality["passes_frozen_limits"] else "unassessed"
    report["status"] = status
    emit(out / "comparison.json", report)
    return dict(arm=idx, registration=b.info["model_id"], relation=info["kind"], status=status, issues=faults,
                measured=measured(b), confidence=audit["confidence"]["status"], delta_pp=quality["delta_pp"],
                comparison_sha256=digest(out / "comparison.json"))


def evaluate(args):
    paths = [args.baseline, *args.candidate]
    require(len(paths) > 1 and all(len(v) in (3, 4) for v in paths), "expected PLAN RUN REGISTERED [CT2] per arm")
    originals = {}
    for spec in args.source:
        require(len(spec) in (2, 3) and spec[0].isascii() and spec[0].isdecimal(), "use INDEX SOURCE [METADATA]")
        k = int(spec[0])
        require(k < len(paths) and k not in originals, "unknown or duplicate source arm")
        originals[k] = list(map(Path, spec[1:]))
    plan = read_plan(paths[0][0])
    history = getattr(args, "prior_plan", [])
    prior = PriorPlans(history)
    frozen = prior.fingerprint(plan, args.references)
    pin, refs, clusters = annotations(args.references, plan["clips"])
    require(pin == plan["labels_sha256"], "use the original frozen labels")
    sampling = splits.describe(plan, clusters)
    options = resample.options(args, plan)
    require(options, "provide the paired resampling settings")
    protected = [x for spec in paths + list(originals.values()) + history for x in spec]
    protected.extend(v[0].parent for v in originals.values() if v[0].is_file())
    out = new_dir(args.output, args.app, *protected, *([args.recorded_tools] if args.recorded_tools else []))
    base = load_arm(args, paths[0], originals.get(0), frozen, refs, prior)
    runs = {base.run_id}
    cells = []
    for j, spec in enumerate(paths[1:], 1):
        arm = load_arm(args, spec, originals.get(j), frozen, refs, prior)
        require(arm.run_id not in runs, "SDK receipt reused")
        runs.add(arm.run_id)
        folder = out / f"candidate-{j:03}"
        folder.mkdir(mode=0o700)
        cells.append(compare_pair(folder, j, base, arm, clusters, options))
    require(digest(args.references) == pin, "reference labels changed during review")
    require(prior.verified.keys() == prior.plans.keys(), "unreferenced prior plan")
    sampling["verified_prior_designs"] = prior.verified
    failed = any(r["status"] == "failed" for r in cells)
    insufficient = any(r["status"] == "unassessed" or (
        args.require_intervals and r["confidence"] != "intervals_within_limits") for r in cells)
    summary = dict(schema=SCHEMA, scope="model_quality", baseline=base.info["model_id"], baseline_measured=measured(base),
                   candidates=cells, exit_code=2 if failed else 3 if insufficient else 0,
                   hardware_comparison=False, production_approved=False)
    control = base.record["invocation"]
    detail = dict(summary, design_sha256=frozen, settings_sha256=base.signature, sampling=sampling,
                  provider=control["provider"], device=control["device"], deployment=control["deployment"],
                  compute_type=control["compute_type"], greedy=control.get("greedy"), beam=control.get("beam"),
                  measured_tools_sha256=control["tool_sha256"], physical_identity_verified=False,
                  native_quantization_verified=False, simultaneous_intervals=False,
                  require_intervals=args.require_intervals, workload=plan["workload"], corpus=plan["corpus"],
                  policy=plan["policy"], labels_sha256=pin)
    emit(out / "model-quality.json", detail)
    return summary
