"""Audit paired Parakeet receipts, including token-level timing, without running a model."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.fastconformer.source import TextCodec, load_nemo
from tools import parakeet_bench as bench
from tools.parakeet_bench import require
from tools.whisper_eval.resample import independent, SCRIPT_SHA256


def category(piece):
    """Classify the entire BPE piece, without silently dropping mixed pieces."""
    labels = {unicodedata.category(c)[0] for c in piece if c != "▁"}
    if not labels:
        return "space"
    if labels <= {"P", "S"}:
        return "punctuation_or_symbol"
    if labels <= {"L", "M", "N"}:
        return "lexical"
    return "mixed"


def audit(arm, bundle, paired_runs):
    """Check every returned lexical sequence, including any unpaired repeats."""
    require(arm["model_sha256"] == bundle.container, "unexpected model archive")
    route = arm["route"]
    size = len(bundle.tokenizer)
    if arm["settings"]["engine"] == "ascendvox":
        ref = route["ref"]
        require(ref["model_id"] == bundle.model_id and ref["weights"] == bundle.weights,
                "model identity disagrees with checkpoint")
    else:
        require(route["blank_id"] == size, "unexpected blank index")
    codec = TextCodec(bundle.config, bundle.tokenizer)
    orders = []
    for order in arm["runs"]:
        checked = tokens = 0
        for row in order["results"]:
            if "error" in row:
                continue
            ids = row["tokens"]
            require(all(0 <= t < size for t in ids), "token outside lexical vocabulary")
            require(codec.decode(ids) == row["text"], "lexical decoding disagrees with transcript")
            checked += 1
            tokens += len(ids)
        orders.append(dict(checked=checked, tokens=tokens, failed=len(arm["inputs"])-checked))
    frames = bench.audit_frames(arm, bundle.config, size)
    return dict(report_sha256=arm["report_sha256"], tool_sha256=arm.get("tool_sha256"), frames=frames,
                unstable_clips=arm["summary"]["unstable_clips"], orders=orders,
                unpaired_runs=len(orders)-paired_runs)


def timing(a, z, categories):
    """Use exact full sequences only. A signed offset is candidate minus reference."""
    histogram = defaultdict(Counter)
    counts = Counter()
    outliers = []
    for x, y in zip(a["results"], z["results"], strict=True):
        require(x["request_id"] == y["request_id"], "unpaired timing")
        if "error" in x or "error" in y:
            counts["failed"] += 1
        elif x["tokens"] != y["tokens"]:
            counts["different_tokens"] += 1
        elif x["frames"] is None or y["frames"] is None:
            counts["missing_frames"] += 1
        elif not x["tokens"]:
            counts["no_tokens"] += 1
        else:
            counts["compared"] += 1
            counts["identical"] += x["frames"] == y["frames"]
            for i, (token, left, right) in enumerate(zip(x["tokens"], x["frames"], y["frames"], strict=True)):
                delta = right-left
                tag = categories[token]
                histogram[tag][str(delta)] += 1
                if abs(delta) > 2:
                    outliers.append(dict(request_id=x["request_id"], index=i, sequence_size=len(x["tokens"]),
                                         token_id=token, category=tag, baseline_frame=left, candidate_frame=right))
    return dict(clips=dict(counts), frames_compared=sum(h.total() for h in histogram.values()),
                frames_identical=sum(h["0"] for h in histogram.values()),
                signed_frame_histogram=histogram, beyond_two_frames=outliers)


def characters(rows, stats, draws, seed, directory):
    """Recheck first-order CER with the repository's count-only cluster reviewer."""
    codes = {}
    changes = []
    with TemporaryDirectory(dir=directory) as temp:
        path = Path(temp) / "counts.csv"
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("unit", "cluster", "group", "ref", "replays", "base_errors", "test_errors"))
            for i, (item, x, y) in enumerate(rows):
                if "error" in x or "error" in y:
                    return {"status": "incomplete_pairs"}
                a, z = bench.errors(item, x), bench.errors(item, y)
                dw = z["word_errors"]-a["word_errors"]
                dc = z["char_errors"]-a["char_errors"]
                if dw or dc or x["text"] != y["text"] or x["tokens"] != y["tokens"]:
                    changes.append(dict(request_id=item["request_id"], word_error_delta=dw, char_error_delta=dc))
                cluster = codes.setdefault(item["cluster"], len(codes))
                writer.writerow((i, cluster, item["language"], a["characters"], 1, a["char_errors"], z["char_errors"]))
        sha, result = independent(path, len(rows), draws, seed)
    for arm, field in (("baseline", "base_pct"), ("candidate", "test_pct")):
        expected = stats[arm]
        require(result["overall"]["ref"] == expected["characters"]
                and math.isclose(result["overall"][field], 100*expected["cer"], abs_tol=1e-9),
                "independent CER differs")
    return dict(status="descriptive_only", reviewer_sha256=SCRIPT_SHA256, counts_sha256=sha,
                changed_outputs=changes, **result)


def review(base, candidate, bundle, draws, seed, output):
    match = bench.compare(base, candidate)
    left = bench.reported_head(base)
    require(left and left == bench.reported_head(candidate), "different or unknown heads")
    n = match["paired_runs"]
    first = match["first_quality"]
    a = audit(base, bundle, n)
    z = audit(candidate, bundle, n)
    tags = [category(bundle.tokenizer.id_to_piece(i)) for i in range(len(bundle.tokenizer))]
    rows = list(zip(base["inputs"], base["runs"][0]["results"], candidate["runs"][0]["results"], strict=True))
    return dict(baseline=a, candidate=z, same_tool=match["same_tool"], paired_runs=n,
                unmatched_settings=match["unmatched_settings"], first_quality=first, groups=match["groups"],
                all_paired=match["all_runs"], wer=bench.intervals(base, candidate, draws, seed, output),
                cer=characters(rows, first, draws, seed, output.parent),
                timing=[timing(base["runs"][i], candidate["runs"][i], tags) for i in range(n)])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("baseline", "model", "output"):
        cli.add_argument("--"+key, required=True, type=Path)
    cli.add_argument("--candidate", required=True, type=Path, action="append")
    cli.add_argument("--draws", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=1217)
    args = cli.parse_args(argv)
    os.umask(0o077)
    require(args.draws >= 0 and args.seed >= 0, "expected nonnegative draws and seed")
    require(args.model.is_file() and args.model.suffix.lower() == ".nemo", "use a local .nemo checkpoint")
    require(not args.output.exists() and not args.output.is_symlink() and not args.output.resolve().is_relative_to(ROOT),
            "use a new private output outside this checkout")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source = bench.file_sha(Path(__file__))
    helper = bench.file_sha(Path(bench.__file__))
    base = bench.load(args.baseline)
    bundle = load_nemo(args.model, tensors=False)
    pairs = {}
    for path in args.candidate:
        doc = bench.load(path)
        key = doc["report_sha256"]
        require(key not in pairs, "duplicate candidate")
        pairs[key] = review(base, doc, bundle, args.draws, args.seed, args.output)
    result = dict(schema="ascendvox.parakeet.paired-quality.v1", order_sha256=base["order_sha256"],
                  model_sha256=bundle.container, vocabulary_sha256=bundle.vocabulary, model_id=bundle.model_id,
                  tool_sha256=source, benchmark_sha256=helper,
                  draws=args.draws, seed=args.seed, pairs=pairs)
    result["report_sha256"] = bench.digest(result)
    bench.write(args.output, result)
    print(result["report_sha256"])


if __name__ == "__main__":
    main()
