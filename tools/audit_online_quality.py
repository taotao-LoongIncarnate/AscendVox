"""Audit reply-level error counts separately from strict service acceptance. No inference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import audit_online_tail as tail
import online_quality as client
from model_shape import canonical, decode, digest, emit, identity, load, require
from whisper_eval import eager
from whisper_eval.plan import new_dir, records

SCHEMA = "whisper-online-quality-v1"
METRICS = ("wer", "cer")


def owner_files(root, count):
    """Pin every order and trace in order number sequence, preserving the single-order digest."""
    outputs = root / "outputs"
    require(not root.is_symlink() and not outputs.is_symlink() and count > 0
            and sum(1 for _ in outputs.iterdir()) == 2*count, "unexpected offline files")
    files = tail.reference_files(root)
    for i in range(1, count):
        files.extend([outputs / f"{i:03d}.jsonl", outputs / f"{i:03d}.trace.json"])
    require(all(f.is_file() and not f.is_symlink() for f in files), "unsafe offline evidence")
    return files


def offline_work(plan, summary, rows, count):
    """Each validated repeat has the same durations and tokens, including any short final batch."""
    by_width, counters = (Counter(), Counter()), {}
    work = eager.order_work(rows, rows, plan.get("batch_size", 1), plan["eager_frontend"],
                            plan.get("eos_interval"), plan["max_tokens"], by_width=by_width,
                            short_dft=(plan["eager_frontend"] == "npu-dft"
                                       and plan.get("short_window", {}).get("npu_dft_frames") == 448))
    for _ in range(count):
        eager.accumulate(counters, work, summary)
    widths, steps = ({k: v*count for k, v in values.items()} for values in by_width)
    require("warmup" not in summary and "online_warmup" not in plan
            and ("eos_interval" in plan) == ("decoder_work" in summary)
            and identity(widths) == identity(summary["physical_widths"]), "wrong offline work")
    eager.check_work(summary, counters)
    tail.check_encoder(plan, summary)
    tail.check_decoder(plan, summary)
    if "fixed_decoder" in summary:
        actual = {k: v["live"]["steps"] for k, v in summary["fixed_decoder"]["slots"].items()}
        require(identity(actual) == identity(steps), "wrong decoder steps by physical width")
    return dict(orders=count, calls=summary["calls"], physical_widths=widths,
                fixed_steps_by_width=steps if "fixed_decoder" in summary else None)


def replica_id(i, j):
    return f"av-repeat-{i}-{j}"


def replica_manifest(source, dest, width):
    """Place one complete group per recording into a fresh, local diagnostic manifest."""
    from offline.ingest import header
    require(type(width) is int and 2 <= width <= 32, "expected width between 2 and 32")
    require(not dest.exists() and not dest.is_symlink() and not dest.resolve().is_relative_to(ROOT),
            "use a fresh private manifest outside the application")
    require(source.is_file() and not source.is_symlink(), "expected a regular manifest")
    pin = digest(source)
    lines, seen = [], set()
    for i, row in enumerate(records(source)):
        key, language, name = (row[k] for k in ("request_id", "language", "path"))
        require(all(isinstance(k, str) and k.strip() for k in (key, language, name))
                and key not in seen, "invalid or duplicate recording")
        seen.add(key)
        path = (source.parent / name).resolve(strict=True)
        require(path.is_file(), "expected a regular audio file")
        samples, pcm = header(path, fetch=True)
        h = hashlib.sha256(pcm).hexdigest()
        require(samples > 0 and row.get("pcm_sha256", h) == h, "invalid audio or PCM digest")
        for j in range(width):
            lines.append(canonical(dict(request_id=replica_id(i, j), language=language,
                                        path=os.path.relpath(path, dest.resolve().parent), pcm_sha256=h)) + b"\n")
    require(lines and digest(source) == pin, "empty or changed recording inventory")
    with os.fdopen(os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.writelines(lines)
    return dict(recordings=len(seen), replicas_per_input=width, rows=len(lines), sha256=digest(dest))


def sources(root, context, refs, catalog, serial, *, replicas=False):
    """Only recognized signatures from this exact input and model can verify a count independently."""
    path = root / "summary.json"
    require(not root.is_symlink() and path.is_file() and not path.is_symlink(), "unsafe offline owner")
    header = digest(path)
    summary = load(path)
    orders = summary["orders"]
    require(isinstance(orders, list) and orders and (serial or len(orders) == 1), "wrong offline order count")
    count = len(orders)
    files = owner_files(root, count)
    pins = [digest(f) for f in files]
    signed = context["signed"]
    copies = 1
    if replicas:
        copies = summary["execution_plan"]["batch_size"]
        require(serial and count >= 2 and type(copies) is int and 2 <= copies <= 32,
                "replica evidence needs a reference, repeated orders and an explicit width")
        # Duration sorting is stable. Equal-duration consecutive copies form a whole batch.
        signed = [(i*copies+j, replica_id(i, j), lang, n, h)
                  for i, (_, _, lang, n, h) in enumerate(signed) for j in range(copies)]
    signatures, pin = tail.replay.reference(root, context["ready"], signed)
    meta, loaded = load(files[0]), load(files[1])
    plan = meta["execution_plan"]
    require(header == pins[2] and pin is None and summary["engine"] == plan["engine"] == "eager"
            and summary["calls"] == count*len(signed) and plan["device"] == context["plan"]["device"]
            and all(type(summary[k]) is int for k in ("start_ns", "ready_ns", "exit_ns"))
            and all(loaded[k] == plan["graphs"][k] for k in ("encoder_layers", "decoder_layers"))
            and loaded["projection"] == plan["operators"]["logits"][-1]
            and meta["runtime"]["code_sha256"] == context["plan"]["build_sha256"]
            and plan["graph_key"] == identity({k: v for k, v in plan.items() if k != "graph_key"}),
            "different offline source or build")
    cold = (orders[0]["finish"]-summary["start_ns"])/1e9
    require(all(type(orders[0][k]) is float for k in ("cold_s", "cold_x"))
            and orders[0]["cold_s"] == cold and orders[0]["cold_x"] == orders[0]["valid_audio_s"]/cold
            and all("cold_s" not in o and "cold_x" not in o for o in orders[1:])
            and all(type(o["prepared_ahead"]) is int and o["prepared_ahead"] == 0 for o in orders),
            "wrong eager order preparation or cold timing")
    if not serial:
        require(plan.get("batch_size", 1) == 1 and signatures == context["baseline"]
                and identity(pins) == context["reference_sha256"], "different serial evidence")
    if count > 1:
        # score replays every signed row, trace, clock and order total. A
        # disagreement anywhere disqualifies the owner, including order zero.
        result, values = tail.replay.score(root, signed, count, key=context["ready"]["model"], device=plan["device"])
        require(result["equal"] is True and result["output_sha256"] == identity(values)
                and signatures == [identity([ids, text]) for _, ids, text in values], "different offline repeats")
    rows = list(records(files[3]))
    require(all(len(r["tokens"]) < plan["max_tokens"] and max(r["tokens"]) < loaded["projection"]
                for r in rows), "invalid offline token count or projection")
    work = offline_work(plan, summary, rows, count)
    if replicas:
        require(plan["batch_request"] == copies and type(plan["batch_request"]) is int
                and work["physical_widths"] == {str(copies): len(serial)*count},
                "replicas must occupy complete fixed-width batches")
        work["replicas_per_input"] = copies
    require(pins == [digest(f) for f in owner_files(root, count)], "offline evidence changed")
    if not serial:
        serial.extend(r["text"] for r in rows)
    for i, (r, sig) in enumerate(zip(rows, signatures, strict=True)):
        require(identity([r["tokens"], r["text"]]) == sig, "offline output changed")
        k = i // copies
        catalog[k][sig] = client.counts(refs[k], r["text"], serial[k])
    return identity(pins), work


def validate(counts, ref, base):
    """Sanity checks for client-only variants are not a substitute for independent scoring."""
    keys = ("word_errors", "char_errors", "hyp_words", "hyp_chars")
    flags = ("text_same", "words_same", "chars_same")
    require(isinstance(counts, dict) and set(counts) == set(keys+flags)
            and all(type(counts[k]) is bool for k in flags)
            and all(type(counts[k]) is int and 0 <= counts[k] <= 1 << 24 for k in keys)
            and counts["hyp_words"] <= counts["hyp_chars"]
            and bool(counts["hyp_words"]) == bool(counts["hyp_chars"])
            and not (counts["text_same"] and not counts["words_same"])
            and not (counts["words_same"] and not counts["chars_same"]), "invalid count fields")
    for unit, n in (("word", len(ref)), ("char", len("".join(ref)))):
        hyp, edit = "hyp_"+unit+"s", unit+"_errors"
        require(abs(n-counts[hyp]) <= counts[edit] <= max(n, counts[hyp]), "impossible edits")
        if counts[unit+"s_same"]:
            require(counts[hyp] == base[hyp] and counts[edit] == base[edit], "inconsistent normalization")


class Scores:
    """Maintain per-recording sums. No transcript, signature or external recording ID is exported."""

    def __init__(self, refs, baseline):
        self.units = [(len(ref), len("".join(ref))) for ref in refs]
        self.base = [(r["word_errors"], r["char_errors"]) for r in baseline]
        self.observed = [[0, 0, 0] for _ in refs]
        self.drift = Counter()

    def add(self, k, value, changed):
        if value is None:
            return
        we, ce = value["word_errors"], value["char_errors"]
        row = self.observed[k]
        row[0] += 1
        row[1] += we
        row[2] += ce
        if changed:
            self.drift["signature_changed"] += 1
            kind = ("tokens_only" if value["text_same"] else "normalization_only" if value["words_same"]
                    else "word_boundaries_only" if value["chars_same"] else "normalized_content")
            self.drift[kind] += 1
            for name, n, base in zip(METRICS, (we, ce), self.base[k]):
                direction = "lower" if n < base else "higher" if n > base else "equal"
                self.drift[name + "_" + direction] += 1

    def summary(self, planned):
        seen = [k for k, row in enumerate(self.observed) if row[0]]
        n = sum(row[0] for row in self.observed)
        full = n == sum(planned.values())
        result = dict(scored_requests=n, scored_recordings=len(seen), complete=full,
                      complete_recordings=sum(self.observed[k][0] == count for k, count in planned.items()),
                      missing_requests=sum(planned.values())-n, missing_recordings=len(planned)-len(seen),
                      changed_scored_only=dict(self.drift))
        for mode in ("request_exposure", "recording_average"):
            metrics = {}
            for i, name in enumerate(METRICS):
                actual, baseline, units = [], 0, 0
                for k in seen:
                    count = self.observed[k][0]
                    weight = count if mode == "request_exposure" else 1
                    actual.append(self.observed[k][i+1] / (count if mode == "recording_average" else 1))
                    baseline += self.base[k][i]*weight
                    units += self.units[k][i]*weight
                errors = math.fsum(actual)
                percent = 100*errors/units if units else None
                delta = 100*(errors-baseline)/units if units else None
                total = sum(self.units[k][i]*(count if mode == "request_exposure" else 1)
                            for k, count in planned.items())
                metrics[name] = dict(observed_errors=errors, reference_units=units, serial_errors=baseline,
                                     planned_units=total, unscored_units=total-units,
                                     observed_percent=percent, observed_delta_pp=delta,
                                     full_percent=percent if full else None, full_delta_pp=delta if full else None)
            result[mode] = metrics
        return result


def check_slots(file, context, refs, catalog, primary, measured, verified):
    """Reconcile every position and the aggregate before publishing either column."""
    summary = context["result"]
    info = summary["quality_result"]
    require(file.is_file() and not file.is_symlink(), "missing reply counts")
    baseline = context["baseline"]
    captured, lookup, limited, scored = [dict() for _ in refs], Counter(), 0, 0
    raw_digest, signatures = hashlib.sha256(), hashlib.sha256(b"[")
    with file.open("rb") as stream:
        for pos, e in enumerate(context["events"]):
            raw = stream.readline(2049)
            require(0 < len(raw) <= 2048, "missing or oversized slot")
            raw_digest.update(raw)
            row = decode(raw)
            k, sig, value = e["index"], row["signature"], row["counts"]
            require(set(row) == {"slot", "index", "signature", "counts"}
                    and type(row["slot"]) is type(row["index"]) is int
                    and row["slot"] == pos and row["index"] == k, "different quality slot")
            signatures.update((b"," if pos else b"") + canonical(sig))
            if e["error"] is not None:
                require(sig is value is None, "failed delivery cannot earn quality credit")
                continue
            require(tail.HASH.fullmatch(sig) and (sig != baseline[k]) is e["changed"], "changed flag differs")
            actual = catalog[k].get(sig)
            if value is not None:
                validate(value, refs[k], primary[k])
                if actual is not None:
                    require(value == actual, "errors differ from matched offline signature")
                prior = captured[k].setdefault(sig, value)
                require(value == prior and len(captured[k].keys() - {baseline[k]}) <= client.MAX_VARIANTS,
                        "inconsistent or excessive variants")
                measured.add(k, value, e["changed"])
                scored += 1
            else:
                require(sig != baseline[k] and sig not in captured[k], "missing count for retained reply")
                limited += 1
            verified.add(k, actual, e["changed"])
            lookup["unknown" if actual is None else "serial" if sig == baseline[k] else "alternative"] += 1
        require(not stream.read(1), "unexpected extra slot")
    signatures.update(b"]")
    expected = dict(state="limited" if limited else "complete", slots=len(context["events"]), scored=scored,
                    retention_limited=limited, file_sha256=raw_digest.hexdigest())
    require(identity(expected) == identity(info) and digest(file) == raw_digest.hexdigest()
            and signatures.hexdigest() == summary["reply_sha256"],
            "quality summaries or ordered reply signatures differ")
    if limited:
        for row in records(file):
            require(row["counts"] is not None or row["signature"] not in captured[row["index"]],
                    "inconsistent retention for one variant")
        require(digest(file) == raw_digest.hexdigest(), "reply counts changed")
    return dict(lookup), limited


def verdict(args, verified):
    if not verified["complete"]:
        return "insufficient_evidence"
    if args.max_error_percent is None and args.max_delta_pp is None:
        return "recomputed"
    for mode in ("request_exposure", "recording_average"):
        values = verified[mode][args.metric]
        if ((args.max_error_percent is not None and values["full_percent"] > args.max_error_percent)
                or (args.max_delta_pp is not None and values["full_delta_pp"] > args.max_delta_pp)):
            return "failed"
    return "met_quality_limits"


def batch_rows(events, final):
    """Infer row order only when every physical batch has a unique observed backend duration."""
    if any(e["error"] is not None for e in events):
        return dict(status="incomplete_delivery")
    independent = bool(events) and events[0]["pair"] is None
    groups = defaultdict(list)
    for event in events:
        timing = event["timing_ms"]
        backend, queue = (round(timing[k]*1_000_000) for k in ("backend", "queue"))
        if backend/1_000_000 != timing["backend"] or queue/1_000_000 != timing["queue"]:
            return dict(status="imprecise_timing")
        groups[backend].append((queue, event))
    if (len(groups) != final["counts"]["batches"] or
            Counter(str(len(g)) for g in groups.values()) != final["physical_widths"]):
        return dict(status="ambiguous_batch_durations")
    widths = {}
    pairs = Counter()
    for group in groups.values():
        if len({q for q, _ in group}) != len(group):
            return dict(status="ambiguous_queue_order")
        # All jobs in a batch have one assignment clock. A longer queue
        # duration means an earlier submission under the same admission lock.
        width = str(len(group))
        if width not in widths:
            widths[width] = dict(batches=0, changed_by_row=[0]*len(group))
        widths[width]["batches"] += 1
        first = {}
        for position, (_, event) in enumerate(sorted(group, reverse=True)):
            widths[width]["changed_by_row"][position] += int(event["changed"])
            if independent:
                continue
            previous = first.get(event["pair"])
            if previous is None:
                first[event["pair"]] = event["changed"]
            else:
                key = ("both" if previous and event["changed"] else "earlier" if previous
                       else "later" if event["changed"] else "neither")
                pairs[key] += 1
    result = dict(status="inferred", batches=len(groups), widths=widths)
    if not independent:
        result.update(same_batch_pairs_changed=dict(pairs), split_pairs=len(events)//2-sum(pairs.values()))
    return result


def attribution(context, stage, evidence):
    if "batch_diagnostics" in context:
        return dict(context["batch_diagnostics"]["physical_order"], reply_evidence=evidence)
    # The inference assumes the reviewed implementation's shared assigned/
    # ended timestamps and FIFO dispatch. Do not assume this on other builds.
    manifest = set((stage / "app/SHA256SUMS").read_bytes().splitlines())
    for name in ("core/scheduler/__init__.py", "serving/eager.py", "kit/app/serve142.py", "eager_backend.py"):
        path = ROOT / "app" / name
        if not path.is_file():
            path = ROOT / name
        if f"{digest(path)}  {name}".encode() not in manifest:
            return dict(status="different_scheduler_build")
    return dict(**batch_rows(context["events"], context["final"]), reply_evidence=evidence)


def evaluate(args, path, report, context, phase):
    signed, events = context["signed"], context["events"]
    phase[0] = "label_binding"
    pin, refs = client.annotations(args.labels, signed)
    phase[0] = "offline_counts"
    serial, catalog = [], [{} for _ in refs]
    sources(args.reference, context, refs, catalog, serial)
    primary = [d[k] for d, k in zip(catalog, context["baseline"], strict=True)]
    owners = [sources(root, context, refs, catalog, serial) for root in args.alternative]
    owners.extend(sources(root, context, refs, catalog, serial, replicas=True)
                  for root in getattr(args, "replica_alternative", ()))
    alternatives = [pin for pin, _ in owners]
    require(len(set(alternatives + [context["reference_sha256"]])) == len(alternatives)+1,
            "repeated offline evidence")
    measured, verified = Scores(refs, primary), Scores(refs, primary)
    planned = Counter(e["index"] for e in events)
    totals = report["diagnostics"]["total"]
    phase[0] = "ordered_replies"
    file = path / "replay" / client.FILE
    plan, result = context["plan"], context["result"]
    captured = "quality_request" in plan
    if captured:
        require(identity(plan["quality_request"]) == identity(client.recipe(args.recorded_stage, pin))
                and "reply_proof" in plan, "label or scoring tool differs")
        lookup, limited = check_slots(file, context, refs, catalog, primary, measured, verified)
        evidence = "per_reply"
    else:
        require(not file.exists() and not file.is_symlink() and "quality_result" not in result
                and "quality_request" not in result, "unbound reply counts")
        limited = 0
        if report["reply_check"] == "matched_delivered":
            # Equality of the ordered aggregate covers every successfully
            # delivered position. A mismatch cannot identify any one slot.
            for e in events:
                if e["error"] is None:
                    k = e["index"]
                    verified.add(k, primary[k], False)
            lookup = {"serial": totals["delivered"]}
            evidence = "matched_aggregate"
        else:
            evidence = "no_per_reply_proof"
            lookup = {"unknown": totals["delivered"]}
    phase[0] = "scoring"
    independent = verified.summary(planned)
    quality = verdict(args, independent)
    gaps = list(report["evidence_gaps"])
    if lookup.get("unknown"):
        gaps.append("unmatched_signatures")
    if totals["delivered"] != totals["planned"]:
        gaps.append("incomplete_delivery")
    if args.require_client_counts and (not captured or limited):
        gaps.append("missing_client_counts")
    require(pin == digest(args.labels) and digest(path / "replay/summary.json") == report["summary_sha256"],
            "review input changed")
    strict = report["status"]
    status = ("failed" if "failed" in (strict, quality) else "insufficient_evidence" if gaps
              or quality == "insufficient_evidence" else "recomputed" if quality == "recomputed" else "met_protocol")
    return dict(status=status, evidence_gaps=gaps, quality_status=quality, strict_status=strict,
                batch_attribution=attribution(context, args.recorded_stage, evidence) if args.batch_attribution else None,
                strict_recorded_pass=result["ok"], reply_evidence=evidence, verified_matches=lookup,
                labels_bound_at_capture=captured,
                client_counts=measured.summary(planned) if captured else None, retention_limited=limited,
                independently_recomputed=independent, scheduled=totals["planned"], delivered=totals["delivered"],
                undelivered=totals["planned"]-totals["delivered"], outcomes=totals["outcomes"],
                signature_changes=result["changed"], recordings=len(refs),
                late_delivery=sum(e["error"] is None and e["end_ms"] > e["due_ms"]+args.deadline_ms for e in events),
                tail_requests=report["tail_requests"], labels_sha256=pin, input_set_sha256=report["input_set_sha256"],
                alternatives_sha256=alternatives, alternative_work=[work for _, work in owners],
                trace_sha256=report["trace_sha256"])


def audit(args):
    require(tail.replay.SAFE_ID.fullmatch(args.expect_id) and args.min_seconds >= 0 and args.deadline_ms > 0
            and all(v is None or (math.isfinite(v) and v >= 0) for v in (args.max_error_percent, args.max_delta_pp)),
            "invalid review conditions")
    args.require_reply_proof = True
    build = tail.recorded(args.recorded_stage)
    pin = digest(args.labels)
    traces, trials, patterns = set(), [], []
    for i, path in enumerate(args.trial, 1):
        phase, context, report = ["inputs"], {"retain_events": True}, None
        try:
            report = tail.trial(args, path, build, phase, context=context)
            patterns.append(report["arrival_pattern"])
            phase[0] = "duplicate_trace"
            require(report["trace_sha256"] not in traces, "duplicate trial")
            traces.add(report["trace_sha256"])
            result = evaluate(args, path, report, context, phase)
            if report.get("diagnostic_only"):
                result["diagnostic_only"] = True
            if report["arrival_pattern"] == "independent":
                result.update({k: report[k] for k in tail.replay.ARRIVAL_FIELDS})
            require(result["labels_sha256"] == pin, "different labels across trials")
        except tail.BAD_INPUT:
            result = dict(status="invalid_evidence", phase=phase[0], strict_status=report and report["status"])
        trials.append(dict(trial=i, **result))
    states = {row["status"] for row in trials}
    code = 2 if states & {"invalid_evidence", "failed"} else 3 if "insufficient_evidence" in states else 0
    summary = dict(schema=SCHEMA, exit_code=code, trials=trials, scope=tail.replay.recording_scope(patterns),
                   recorded_build=build, labels_sha256=pin, review_sha256=digest(Path(__file__)),
                   tail_review_sha256=digest(Path(tail.__file__)), scorer=client.recipe(ROOT, pin),
                   expect_id=args.expect_id, deadline_ms=args.deadline_ms, min_seconds=args.min_seconds,
                   require_client_counts=args.require_client_counts, metric=args.metric,
                   max_error_percent=args.max_error_percent, max_delta_pp=args.max_delta_pp,
                   label_truth_verified=False, token_text_decoding_verified=False,
                   stable_capacity_verified=False, production_approved=False)
    output = new_dir(args.output, args.recorded_stage, args.reference, *args.alternative,
                     *getattr(args, "replica_alternative", ()), *args.trial)
    emit(output / "online-quality.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    if sys.argv[1:2] == ["prepare-replicas"]:
        parser.description = "Build a private fixed-width recording replica manifest for a diagnostic offline order."
        parser.add_argument("--manifest", type=Path, required=True)
        parser.add_argument("--batch-size", type=int, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args(sys.argv[2:])
        if not __debug__ or sys.version_info < (3, 11) or not sys.flags.isolated:
            parser.error("use Python 3.11+ with -I and assertions enabled")
        os.umask(0o077)
        try:
            print(json.dumps(replica_manifest(args.manifest, args.output, args.batch_size), sort_keys=True))
        except tail.BAD_INPUT:
            parser.error("check source order, PCM, requested width and private output")
        return 0
    parser.add_argument("--trial", type=Path, action="append", required=True, help="parent of live/ and replay/")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="one real single-row offline order")
    parser.add_argument("--alternative", type=Path, action="append", default=[],
                        help="offline owner with one or more identical complete orders, repeatable")
    parser.add_argument("--replica-alternative", type=Path, action="append", default=[],
                        help="at least two full orders of a prepare-replicas manifest, repeatable")
    parser.add_argument("--expect-id", required=True)
    parser.add_argument("--recorded-stage", type=Path, default=ROOT)
    parser.add_argument("--deadline-ms", type=int, default=200)
    parser.add_argument("--min-seconds", type=int, default=0)
    parser.add_argument("--require-client-counts", action="store_true")
    parser.add_argument("--batch-attribution", action="store_true", help="attempt FIFO position inference from timings")
    parser.add_argument("--metric", choices=("wer", "cer"), default="wer")
    parser.add_argument("--max-error-percent", type=float)
    parser.add_argument("--max-delta-pp", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11) or not sys.flags.isolated:
        parser.error("use Python 3.11+ with -I and assertions enabled")
    os.umask(0o077)
    try:
        result = audit(args)
    except tail.BAD_INPUT:
        parser.error("check review options, archived build, labels and private output path")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
