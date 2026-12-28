#!/usr/bin/env python3
"""Inspect failed Direct full-window orders. Optionally retry periodic no-EOS rows.

Read-only: python3 -IBS recover_batch.py --batch RUN
Retry: bash start.sh direct python -- /path/to/recover_batch.py --batch RUN \
    --registered MODEL --out NEW --retry
Score existing proposals without inference: python3 -IBS recover_batch.py --tuning TUNING_DIR
Or: python3 -IBS recover_batch.py --batch RUN --score NEW --references LABELS [--manifest ORDER]

RUN contains pinned.jsonl and batch/summary.json. No transcript is printed.
Independent retry proposals are kept separate from the original delivery record.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import sys
import time
import wave

RATE = 16000
MIN_SPLIT = 6 * RATE
HEX = r"[a-f0-9]{64}"


class Invalid(ValueError):
    """Public error code, never a file path or customer text."""


def require(ok, code):
    if not ok:
        raise Invalid(code)


def identity(obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate_json_key")
    return obj


def read(path, *, lines=False, digests=None):
    require(path.is_file() and path.resolve() == path and 0 < path.stat().st_size <= 128 << 20,
            "missing_changed_or_oversize_evidence")
    raw = path.read_bytes()
    if digests is not None:
        digests.append(hashlib.sha256(raw).hexdigest())
    if lines:
        return [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
    return json.loads(raw, object_pairs_hook=unique)


def suffix(tokens):
    """Count the longest EXACT periodic tail, including any partial cycle.

    This is an offline diagnostic, never a token ban. A signal needs >=32
    tokens and >=4 complete repetitions. Shortest period wins ties.
    """
    period = span = 0
    for p in range(1, min(16, len(tokens) // 4) + 1):
        start = len(tokens) - p
        while start and tokens[start - 1] == tokens[start - 1 + p]:
            start -= 1
        length = len(tokens) - start
        if length >= max(32, p * 4) and length > span:
            period, span = p, length
    return dict(period=period, tail_tokens=span, cycles=span // period if period else 0)


def binding(root):
    summary = read(root / "summary.json")
    meta, loaded = read(root / "metadata.json"), read(root / "loaded.json")
    plan = summary["execution_plan"]
    require(re.fullmatch(r"(?:lv3|wsp)-" + HEX, summary["model"]) and
            summary["model"] == plan["model_id"] == loaded["model_id"] == meta["model"] and
            summary["bound_model"] == loaded and meta["execution_plan"] == plan and
            meta["cache_key"] == loaded["cache_key"] and re.fullmatch(HEX, plan["weights_sha256"]) and
            plan["graph_key"] == identity({k: v for k, v in plan.items() if k != "graph_key"}),
            "model_or_plan_mismatch")
    require(summary["engine"] == plan["engine"] == "eager" and summary["stopped_cleanly"] is True
            and summary["plain_eager"] is True and plan["device"] == "910B3" and loaded["device"] == "npu"
            and plan["dtype"] == loaded["dtype"] == "float16" and plan["eager_frontend"] == "full"
            and plan["generation"] == "greedy,no_timestamps" and plan["context"]["encoder"] == 1500
            and "short_window" not in plan and plan["batch_request"] == "auto"
            and type(plan["max_tokens"]) is int and 2 <= plan["max_tokens"] <= 256,
            "expected_completed_ordinary_direct_batch")
    return summary, meta["runtime"]["code_sha256"]


def inspect(batch):
    """Use the first order as the production order. Repeats are diagnostic only."""
    root = Path(batch).resolve(strict=True)
    if (root / "pinned.jsonl").is_file():
        root /= "batch"
    require(root.name == "batch", "supply_direct_run_or_batch_folder")
    manifest = read(root.parent / "pinned.jsonl", lines=True)
    summary, runtime = binding(root)
    plan = summary["execution_plan"]
    limit = plan["max_tokens"]
    ids = set()
    for item in manifest:
        rid = item["request_id"]
        require(type(rid) is str and rid and rid not in ids and item["language"] in plan["languages"]
                and Path(item["path"]).is_absolute() and re.fullmatch(HEX, item["pcm_sha256"]),
                "invalid_pinned_order")
        ids.add(rid)
    orders = summary["orders"]
    require(manifest and orders and summary["calls"] == len(manifest) * len(orders), "incomplete_orders")
    details, first, repeats = [], [], []
    empty = 0
    for number, order in enumerate(orders):
        path = root / "outputs" / f"{number:03d}.jsonl"
        rows = read(path, lines=True, digests=repeats)
        trace = read(path.with_suffix(".trace.json"))
        require(trace["summary"] == order and order["number"] == number and
                len(rows) == len(manifest) == order["count"] == len(trace["rows"]), "wrong_order_or_count")
        failed = blanks = good_samples = 0
        codes = {}
        for index, (item, row) in enumerate(zip(manifest, rows, strict=True)):
            require(type(row["index"]) is int and row["index"] == index and
                    all(item[k] == row[k] for k in ("request_id", "language", "pcm_sha256"))
                    and type(row["samples"]) is int and 0 < row["samples"] <= 30 * RATE,
                    "output_identity_mismatch")
            tokens = row["tokens"]
            require(type(tokens) is list and type(row["text"]) is str and type(row["ok"]) is bool
                    and row["ok"] is row["eos"] and all(type(t) is int and 0 <= t < summary["bound_model"]["projection"]
                                                         for t in tokens), "invalid_output")
            if row["ok"]:
                require(row["error"] is None and len(tokens) < limit, "invalid_completed_row")
                good_samples += row["samples"]
                blanks += int(not row["text"].strip())
                codes[index] = 200
            else:
                require(row["error"] == "no_eos" and len(tokens) == limit, "not_a_complete_decode_attempt")
                failed += 1
                codes[index] = 422
                details.append(dict(order=number, index=index, samples=row["samples"], tokens=len(tokens),
                                    distinct_tokens=len(set(tokens)), **suffix(tokens)))
        require({r[0]: r[6] for r in trace["rows"]} == codes and order["failed"] == order["no_eos"] == failed
                and order["all_complete"] is (failed == 0) and order["empty"] == blanks
                and order["sample_count"] == sum(r["samples"] for r in rows)
                and order["success_samples"] == good_samples, "order_summary_mismatch")
        empty += blanks
        if not number:
            first = rows
    candidates = [r["index"] for r in details if r["order"] == 0 and r["period"]]
    failed_indices = {r["index"] for r in details}
    languages = Counter(manifest[i]["language"] for i in failed_indices)
    identical = len(set(repeats)) == 1
    complete = identical and not details and not empty
    report = dict(schema="ascendvox-no-eos-v1", status="complete" if complete else "review",
                  row_count=len(manifest), order_count=len(orders), no_eos=len(details), empty=empty,
                  unique_no_eos=len(failed_indices), unique_by_language=dict(sorted(languages.items())),
                  periodic_no_eos=sum(bool(r["period"]) for r in details), retry_candidates=len(candidates),
                  repeats_identical=identical, details=details, quality_assessed=False,
                  original_delivery_complete=complete)
    return report, dict(root=root, plan=plan, runtime=runtime, manifest=manifest, first=first,
                        candidates=candidates, evidence=identity([summary, manifest, repeats]))


def diagnose(batch):
    """Return counts and zero-based positions only. Never read audio or import the SDK."""
    try:
        return inspect(batch)[0]
    except Invalid:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError, RecursionError) as exc:
        raise Invalid("invalid_direct_evidence") from exc


def split(pcm):
    """Reuse the SDK pause rule near the midpoint. Partition every sample once."""
    from audio.vad import _quiet_cut
    count = len(pcm) // 2
    edge = 2 * count // 3
    cut = _quiet_cut(pcm[:2 * edge], 0, edge // 2, None)
    return cut if cut < edge else count // 2


def propose(pcm, decode, *, cut=split, skip_full=False):
    """Up to two levels of independent windows, avoiding a known repeated failure."""
    attempts = []

    def visit(start, end, depth):
        raw = pcm[2 * start:2 * end]
        before = time.monotonic_ns()
        decoded = decode(raw)
        attempt = dict(start_sample=start, end_sample=end, elapsed_ns=time.monotonic_ns()-before)
        attempts.append(attempt)
        if decoded is not None:
            text, tokens = decoded
            if not text.strip() or not tokens:
                attempt["result"] = "empty"
                return []
            if suffix(tokens)["period"]:
                attempt["result"] = "periodic_after_eos"
                return []
            attempt["result"] = "eos"
            return [dict(start_sample=start, end_sample=end, text=text, tokens=tokens, eos=True)]
        attempt["result"] = "no_eos"
        return divide(start, end, depth)

    def divide(start, end, depth):
        if depth >= 2 or end - start < MIN_SPLIT:
            return []
        point = start + cut(pcm[2 * start:2 * end])
        require(start + 2*RATE <= point <= end - 2*RATE, "unsafe_split")
        left = visit(start, point, depth+1)
        if not left:
            return []
        right = visit(point, end, depth+1)
        return left + right if right else []

    first = divide if skip_full else visit
    pieces = first(0, len(pcm)//2, 0)
    if not pieces:
        return attempts, None
    tokens = [token for piece in pieces for token in piece["tokens"]]
    if suffix(tokens)["period"]:
        return attempts, None
    return attempts, dict(text="".join(piece["text"] for piece in pieces).strip(),
                          tokens=tokens, pieces=pieces, all_pieces_eos=True,
                          segmented=len(pieces) > 1, review_required=True)


def decoder(model, lang, limit):
    import numpy as np
    from models.whisper.search import TokenLimitError

    def decode(raw):
        # Direct counts the EOS decision. The SDK allows one extra EOS decision.
        segments, info = model.transcribe(
            np.frombuffer(raw, dtype="<i2"), language=lang, task="transcribe",
            temperature=0., beam_size=1, max_new_tokens=limit-1, condition_on_previous_text=False,
            vad_filter=False, without_timestamps=True, word_timestamps=False, feature_padding="waveform",
            compression_ratio_threshold=None, log_prob_threshold=None, no_speech_threshold=None)
        require(info.language == lang, "different_language")
        try:
            rows = list(segments)
        except TokenLimitError:
            return None
        require(len(rows) == 1 and rows[0].language == lang and not rows[0].retry_no_repeat_ngram_size
                and rows[0].start == 0 and round(rows[0].end * RATE) == len(raw)//2
                and len(rows[0].tokens) < limit, "wrong_sdk_segment")
        return rows[0].text, rows[0].tokens
    return decode


@contextmanager
def sdk_model(registered, run, plan, runtime):
    from sdk import open_whisper

    with open_whisper(str(registered), expected_id=plan["model_id"], local_files_only=True,
                      device="npu", compute_type="float16", run_dir=run) as model:
        meta, loaded = read(run / "metadata.json"), read(run / "loaded.json")
        actual = meta["execution_plan"]
        require(model.device == loaded["device"] == "npu" and model.model_id == loaded["model_id"] == plan["model_id"]
                and meta["runtime"]["code_sha256"] == runtime and meta["cache_key"] == loaded["cache_key"]
                and all(actual[k] == plan[k] for k in ("model_id", "weights_sha256", "device", "dtype",
                                                        "max_tokens", "prompt_digest", "masks", "languages")),
                "retry_owner_mismatch")
        yield model


def recover(batch, registered, out, *, owner=sdk_model, make_decoder=decoder, cut=split):
    """Publish separate review candidates. Never convert a failed original into a success."""
    from offline.ingest import header
    begin = time.monotonic_ns()
    report, source = inspect(batch)
    plan = source["plan"]
    registered = registered.expanduser().absolute()
    out = out.expanduser().absolute()
    require(registered.name == plan["model_id"] and registered.resolve(strict=True) == registered
            and (registered / "model.json").is_file(), "use_original_registration")
    require(out.resolve() == out and not out.is_relative_to(registered)
            and not out.is_relative_to(source["root"].parent) and not out.exists(), "use_new_separate_output")
    require(report["retry_candidates"], "no_periodic_no_eos_in_first_order")
    out.mkdir(mode=0o700, parents=True)
    proposals = []
    reproduced = report["order_count"] > 1 and report["repeats_identical"]
    with owner(registered, out / "binding", plan, source["runtime"]) as model:
        for index in source["candidates"]:
            row = source["first"][index]
            item = source["manifest"][index]
            path = Path(item["path"])
            require(path.is_file() and path.resolve() == path, "missing_or_linked_audio")
            count, pcm = header(path, True)
            require(count == row["samples"] and hashlib.sha256(pcm).hexdigest() == item["pcm_sha256"],
                    "retry_pcm_mismatch")
            detokenize = model.hf_tokenizer.decode
            require(detokenize(row["tokens"], skip_special_tokens=True).strip() == row["text"].strip(),
                    "source_text_mismatch")
            skip_full = reproduced and count >= MIN_SPLIT
            decode = make_decoder(model, row["language"], plan["max_tokens"])
            attempts, proposal = propose(pcm, decode, cut=cut, skip_full=skip_full)
            if proposal:
                require(detokenize(proposal["tokens"], skip_special_tokens=True).strip() == proposal["text"],
                        "proposal_text_mismatch")
            proposals.append(dict(index=index, request_id=row["request_id"], language=item["language"],
                                  pcm_sha256=item["pcm_sha256"], original_error=row["error"],
                                  skipped_full_retry=skip_full, attempts=attempts, candidate=proposal))
    require(inspect(batch)[1]["evidence"] == source["evidence"], "changed_original_run")
    count = sum(p["candidate"] is not None for p in proposals)
    remaining = sum(not r["ok"] or not r["text"].strip() for r in source["first"]) - count
    report.update(status="proposals_ready" if report["repeats_identical"] and not remaining else "review",
                  recovered=count,
                  skipped_full_retries=sum(p["skipped_full_retry"] for p in proposals),
                  first_order_unresolved=remaining, model_id=plan["model_id"], original_sha256=source["evidence"],
                  decoder_decisions_per_window=plan["max_tokens"], sdk_max_new_tokens=plan["max_tokens"]-1,
                  elapsed_ns=time.monotonic_ns()-begin, production_approved=False)
    with (out / "candidates.jsonl").open("x", encoding="utf-8") as dest:
        for p in proposals:
            print(json.dumps(p, ensure_ascii=False, allow_nan=False), file=dest)
    report["candidates_sha256"] = hashlib.sha256((out / "candidates.jsonl").read_bytes()).hexdigest()
    (out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    return report


def checked_proposals(folder, original, source):
    """Also accept R1 reports without a candidate digest. Recheck their piece boundaries."""
    folder = folder.resolve(strict=True)
    report = read(folder / "report.json")
    digests = []
    items = read(folder / "candidates.jsonl", lines=True, digests=digests)
    pinned = "candidates_sha256" in report
    require(report["original_sha256"] == source["evidence"] and report["model_id"] == source["plan"]["model_id"]
            and report["production_approved"] is False and report["original_delivery_complete"] is False
            and all(report[k] == original[k] for k in ("schema","row_count","order_count","repeats_identical",
                                                       "no_eos","retry_candidates"))
            and len(items) == len(source["candidates"]) > 0, "wrong_recovery_report")
    require(not pinned or report["candidates_sha256"] == digests[0], "changed_candidates")
    candidates = {}
    for index, item in zip(source["candidates"], items, strict=True):
        row = source["first"][index]
        require(type(item["index"]) is int and item["index"] == index
                and item["original_error"] == row["error"] == "no_eos" and 1 <= len(item["attempts"]) <= 7
                and all(item[k] == row[k] for k in ("request_id","language","pcm_sha256")),
                "candidate_identity_mismatch")
        candidate = candidates[index] = item["candidate"]
        if candidate is None:
            continue
        pieces = candidate["pieces"]
        end = 0
        for piece in pieces:
            require(type(piece["start_sample"]) is type(piece["end_sample"]) is int
                    and piece["start_sample"] == end < piece["end_sample"] and piece["eos"] is True
                    and piece["text"].strip() and 0 < len(piece["tokens"]) < source["plan"]["max_tokens"]
                    and all(type(t) is int and t >= 0 for t in piece["tokens"])
                    and not suffix(piece["tokens"])["period"], "invalid_candidate_piece")
            end = piece["end_sample"]
        require(1 <= len(pieces) <= 4 and end == row["samples"] and candidate["all_pieces_eos"] is True
                and candidate["segmented"] is (len(pieces) > 1) and candidate["review_required"] is True
                and candidate["text"] == "".join(p["text"] for p in pieces).strip()
                and candidate["tokens"] == [t for p in pieces for t in p["tokens"]]
                and not suffix(candidate["tokens"])["period"]
                and [(p["start_sample"],p["end_sample"]) for p in pieces] ==
                    [(a["start_sample"],a["end_sample"]) for a in item["attempts"] if a["result"] == "eos"],
                "invalid_candidate_coverage")
    return report, candidates, pinned


def quality_counts(groups):
    """Use the same full reference denominator on both sides of the deletion comparison."""
    done, proposed, unresolved = (groups[k] for k in ("completed","candidates","unresolved"))
    total = done + proposed + unresolved
    def summarize(counts):
        words, errors = counts["words"], counts["word_errors"]
        return dict(rows=counts["clips"], words=words, word_errors=errors,
                    wer_percent=100*errors/words if words else None, empty=counts["empty"],
                    critical_phrases=counts["critical_phrases"], critical_missed=counts["critical_missed"])
    failed = proposed["clips"] + unresolved["clips"]
    errors = done["word_errors"] + total["words"] - done["words"]
    delta = total["word_errors"] - errors
    return dict(original_completed=summarize(done), original_unfinished=failed, no_eos=total["no_eos"],
                candidates=summarize(proposed), segmented=proposed["segmented"],
                retry_failed=unresolved["attempted"], unresolved=unresolved["clips"],
                unresolved_words=unresolved["words"], fallback=summarize(total),
                best_possible_wer_percent=100*done["word_errors"]/total["words"],
                original_as_empty_word_errors=errors, original_as_empty_wer_percent=100*errors/total["words"],
                delta_word_errors_vs_empty=delta, delta_wer_pp_vs_empty=100*delta/total["words"],
                delta_wer_pp_vs_completed_original=None if failed else 0.)


def evaluate(batch, folder, references, manifest=None, *, tuning=None):
    """Score the first order once. Never compare a proposal to a truncated original transcript."""
    original, source = inspect(batch)
    if tuning is not None:
        require(tuning["schema"] == "ascendvox-auto-batch-v1" and tuning["references"] is True
                and tuning["model_id"] == source["plan"]["model_id"] and tuning["count"] == original["row_count"]
                and tuning["repeat_orders"] == original["order_count"], "wrong_tuning_report")
    retry, candidates, pinned = checked_proposals(folder, original, source)
    first = source["first"]
    keys = ("request_id","language","pcm_sha256")
    if manifest is not None:
        order = read(manifest.resolve(strict=True), lines=True)
        require(len(order) == len(first) and all(all(item[k] == row[k] for k in keys)
                and item.get("samples",row["samples"]) == row["samples"] for item,row in zip(order,first)),
                "wrong_evaluation_order")
    labels = read(references.resolve(strict=True), lines=True)
    refs = {ref["request_id"]:ref for ref in labels}
    require(len(labels) == len(refs) == len(first), "incomplete_references")
    score = runpy.run_path(str(Path(__file__).with_name("regional_score.py")))
    languages = defaultdict(lambda: defaultdict(Counter))
    counts, details = defaultdict(Counter), []
    for index, row in enumerate(first):
        ref = refs.get(row["request_id"])
        lang = row["language"]
        require(ref and re.fullmatch("[a-z]{2,3}",lang) and ref.get("language",lang) == lang
                and ref.get("pcm_sha256") == row["pcm_sha256"] and score["words"](ref["reference"]),
                "invalid_reference")
        if "critical_phrases" in ref:
            ref["critical_phrases"] = score["_phrases"](ref,index+1)
        candidate = candidates.get(index)
        if row["ok"] and row["text"].strip():
            group, text = "completed", row["text"]
        elif candidate is not None:
            group, text = "candidates", candidate["text"]
        else:
            group, text = "unresolved", ""
        stat = Counter()
        score["add"]({group:stat}, dict(ref,group=group), group=="unresolved", text, False)
        stat.update(attempted=int(index in candidates), no_eos=int(not row["eos"]),
                    segmented=int(bool(candidate and candidate["segmented"])))
        counts[group].update(stat)
        languages[lang][group].update(stat)
        if index in candidates:
            errors = stat["word_errors"] if candidate else None
            details.append(dict(index=index, language=lang, pieces=len(candidate["pieces"]) if candidate else 0,
                                words=stat["words"], word_errors=errors,
                                wer_percent=100*errors/stat["words"] if candidate else None))
    totals = quality_counts(counts)
    require(totals["candidates"]["rows"] == retry["recovered"]
            and totals["unresolved"] == retry["first_order_unresolved"], "recovery_count_mismatch")
    review = (not original["repeats_identical"] or totals["fallback"]["empty"] or totals["fallback"]["critical_missed"])
    return dict(schema="ascendvox-recovery-quality-v1", status="review" if review else "scored",
                original_delivery_complete=False, production_approved=False, review_required=True, quality_assessed=True,
                candidates_digest_verified=pinned, order_count=original["order_count"],
                repeats_identical=original["repeats_identical"], row_count=len(first),
                totals=totals, languages={k:quality_counts(v) for k,v in languages.items()}, candidate_rows=details)


def evaluate_tuning(tuning, folder=None):
    root = tuning.resolve(strict=True) / "batch"
    failed_run = runpy.run_path(str(Path(__file__).with_name("tune_short.py")))["failed_run"]
    batch = failed_run(root / "ordinary.log")
    require(batch is not None, "cannot_locate_failed_run")
    return evaluate(batch, folder or root / "retry", root / "labels.jsonl", root / "order.jsonl",
                    tuning=read(root / "report.json"))


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--batch", type=Path, help="original private Direct run or its batch/ folder")
    source.add_argument("--tuning", type=Path, help="score existing proposals from a labelled batch tuning directory")
    parser.add_argument("--score", type=Path, help="proposal directory (default with --tuning: batch/retry)")
    parser.add_argument("--references", type=Path, help="matching labels.jsonl with PCM digests")
    parser.add_argument("--manifest", type=Path, help="also verify the labelled order.jsonl against the run")
    parser.add_argument("--retry", action="store_true", help="explicitly propose new results for periodic failures")
    parser.add_argument("--registered", type=Path, help="same verified registration used for the original batch")
    parser.add_argument("--out", type=Path, help="new private directory, outside the original run")
    args = parser.parse_args(argv)
    if args.retry != (args.registered is not None) or args.retry != (args.out is not None):
        parser.error("use --retry, --registered and --out together")
    if args.tuning and (args.retry or args.references or args.manifest):
        parser.error("use --tuning DIR with optional --score DIR only")
    if args.batch and (bool(args.score) != bool(args.references) or args.manifest and not args.score
                       or args.retry and args.score):
        parser.error("use --batch RUN --score DIR --references LABELS [--manifest ORDER] without --retry")
    try:
        if args.retry:
            with redirect_stdout(sys.stderr):
                result = recover(args.batch, args.registered, args.out)
        elif args.tuning:
            result = evaluate_tuning(args.tuning, args.score)
        elif args.score:
            result = evaluate(args.batch, args.score, args.references, args.manifest)
        else:
            result = diagnose(args.batch)
        print(json.dumps(result, allow_nan=False))
        return int(result["status"] == "review")
    except (Invalid, ValueError, KeyError, IndexError, AttributeError, TypeError, OSError, RuntimeError,
            ImportError, EOFError, wave.Error) as exc:
        print(json.dumps(dict(status="incomplete", reason=str(exc) if isinstance(exc, Invalid)
                              else type(exc).__name__)))
        return 2


if __name__ == "__main__":
    sys.exit(main())
