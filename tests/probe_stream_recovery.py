"""Reproduce an unfinished real preview at a known packet, then compare every final field.

This is an explicit CPU regression test for a known recording order and model.
No hypotheses, input identifiers, token IDs or filenames are emitted.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from measure_whisper_stream import Settings, materialize
from evaluation.wer import distance, words
from models.whisper.search import TokenLimitError
from models.whisper.shape import require


def verify_case(model, pcm, language, labels, target, budget):
    cfg = Settings("projected", "cpu", "float32", "wer", "acoustic")
    stride = cfg.preview_ms // cfg.packet_ms
    require(stride < target and (target + stride) * cfg.packet * 2 <= len(pcm),
            "provide one full preview interval before and after the failure")
    points = (target - stride, target, target + stride)
    raw = memoryview(pcm)

    def run(*, strict=False, guard=False):
        settings = replace(cfg, max_preview_tokens=budget) if guard else cfg
        if not strict and not guard:
            settings = replace(cfg, preview_ms=0)
        fixed = []
        with model.stream(**settings.options(language, None)) as session:
            for i, start in enumerate(range(0, len(raw), 2 * cfg.packet), 1):
                try:
                    reply = session.feed(raw[start:start+2*cfg.packet], start_sample=start//2,
                                         allow_preview=i in points)
                except TokenLimitError:
                    if strict and i == target:
                        return None
                    raise
                fixed.extend(reply.committed)
                require(not strict or i < target, "did not reproduce the original failure")
                if guard and i in points:
                    if i == points[0]:
                        previous = reply.preview
                        require(previous and not session.preview_exhaustions, "missing valid initial display")
                    elif i == target:
                        require(not reply.committed and session.preview_exhaustions == 1
                                and reply.preview == previous, "partial output replaced a complete preview")
                    else:
                        require(session.preview_exhaustions == 1 and reply.preview
                                and reply.preview != previous, "next valid preview did not recover")
            end = session.flush(end_sample=len(raw)//2)
            require(end.final and end.samples == len(raw)//2 and not end.preview
                    and not session.pending_samples, "incomplete flush")
            fixed.extend(end.committed)
        return fixed

    require(run(strict=True) is None, "expected token limit")
    recovered = run(guard=True)
    original = run()
    require(recovered and recovered == original, "some committed fields changed")
    # Independent scalar dynamic programming over the complete text. Compare
    # both normalization routes before discarding the in-memory hypotheses.
    ref = [term for clip in labels for term in clip]
    hyp = words(" ".join(row.text for row in original))
    require(hyp == [term for row in original for word in row.words for term in words(word.word)],
            "word and segment normalization disagree")
    left, right = "".join(ref), "".join(hyp)
    require((len(left)+1)*(len(right)+1) <= 8_000_000, "use the small regression corpus")
    return dict(samples=len(raw)//2, packet=target, max_preview_tokens=budget,
                reproduced=True, recovered=True, identical_finals=True, segments=len(original),
                word_objects=sum(len(row.words) for row in original), normalized_words=len(hyp),
                reference_words=len(ref), word_errors=distance(ref, hyp),
                reference_chars=len(left), char_errors=distance(left, right))


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("registered", "manifest", "references"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--expect-id", required=True)
    cli.add_argument("--exhaust-packet", type=int, required=True)
    cli.add_argument("--max-preview-tokens", type=int, default=96)
    args = cli.parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    try:
        require((args.registered / "model.json").is_file(), "registered model required")
        cfg = Settings("projected", "cpu", "float32", "wer", "acoustic")
        pcm, _, language, labels, _ = materialize(args.manifest, args.references, cfg)
        from faster_whisper import WhisperModel
        with WhisperModel(args.registered, expected_id=args.expect_id, local_files_only=True,
                          device="cpu", cpu_threads=1, compute_type="float32") as model:
            report = verify_case(model, pcm, language, labels, args.exhaust_packet, args.max_preview_tokens)
    except Exception as exc:
        print(json.dumps(dict(result="rejected", category=type(exc).__name__)), file=sys.stderr)
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
