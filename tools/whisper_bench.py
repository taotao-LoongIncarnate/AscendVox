"""Local, blind Whisper SDK trials and registered high-performance audits.

Run with Python 3.11+ from this checkout. Each inference arm runs in a new
isolated process, using the interpreter that invoked this command.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def parse():
    root = Path(__file__).resolve().parents[1]
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--app", type=Path, default=root / "app",
                     help="trusted AscendVox app directory (source checkout or staged runtime)")
    sub = cli.add_subparsers(dest="action", required=True)

    def command(name, help_text, *required):
        p = sub.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
        for arg in (*required, "output"):
            p.add_argument("--" + arg, type=Path, required=True)
        return p

    p = command("convert", "Convert a verified local registration to FP16 CT2 and record its lineage.",
                "registered")
    p.add_argument("--expect-id", required=True)
    p = command("pin-ct2", "Verify a released CT2 directory against its own registration and copy it intact.",
                "registered", "ct2")
    p.add_argument("--expect-id", required=True)
    p = command("freeze", "Freeze the same inputs and acceptance rules before either run.",
                "registered", "manifest")
    p.add_argument("--expect-id", required=True)
    p.add_argument("--converted", type=Path, help="required for a faster-whisper arm")
    p.add_argument("--references", type=Path)
    p.add_argument("--cluster-unit", choices=("speaker", "session", "prompt", "source", "other"),
                   help="what the cluster in each label identifies")
    p.add_argument("--cluster-namespace", help="shared public name of the ID system, not an individual ID")
    p.add_argument("--exclude-plan", type=Path, action="append", metavar="PLAN",
                   help="reject request ID or PCM overlap with a prior plan, repeatable")
    p.add_argument("--exclude-clusters", type=Path, action="append", nargs=2, metavar=("PLAN", "LABELS"),
                   help="also reject overlap in the same declared cluster namespace, repeatable")
    p.add_argument("--corpus", choices=("synthetic", "development", "held-out"), required=True)
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument("--decode-steps", type=int, metavar="K",
                   help="match greedy SDK decisions including EOS, 4..224 (FW 1.2.1 + CT2 4.6.2)")
    p.add_argument("--no-repeat-ngram-size", type=int, default=0,
                   help="freeze identical token repetition blocking on both single-window offline SDK arms")
    p.add_argument("--language-mode", choices=("fixed", "auto"), default="fixed",
                   help="auto withholds language hints from multilingual offline SDK calls")
    p.add_argument("--max-language-error-percent", type=float,
                   help="auto detection ceiling for all planned samples, overall and in every language")
    p.add_argument("--ascend-padding", choices=("waveform", "faster_whisper"), default="waveform",
                   help="select the AscendVox Python front end, upstream always uses its own features")
    p.add_argument("--cpu-fp32", action="store_true",
                   help="offline CPU verification, both SDKs using FP32 on the same registered FP16 values")
    p.add_argument("--cpu-threads", type=int, help="freeze an identical thread count for --cpu-fp32 (default 1)")
    p.add_argument("--require-text-verification", action="store_true",
                   help="require isolated token-to-text readback at review time for offline SDK runs")
    p.add_argument("--long-form", action="store_true",
                   help="offline SDK calls on continuous audio, fixed language, --ascend-padding faster_whisper")
    p.add_argument("--segment-times", action="store_true",
                   help="long-form only, measure arrival of each SDK segment starting before file read")
    p.add_argument("--orders", type=int, help="offline repeats (default 2)")
    p.add_argument("--lanes", type=int, help="online continuous speakers across two loopback listeners")
    p.add_argument("--seconds", type=int)
    p.add_argument("--driver", choices=("threads", "asyncio"), help="online schedule driver (default threads)")
    p.add_argument("--seed", type=int)
    p.add_argument("--metric", choices=("wer", "cer", "mixed"), default="wer")
    p.add_argument("--cer-languages", nargs="+",
                   help="for --metric mixed, score these languages by CER and the others by WER")
    p.add_argument("--max-delta-pp", type=float, help="error increase budget overall and for EACH language")
    p.add_argument("--max-error-percent", type=float, help="absolute ceiling overall and for EACH language")
    p.add_argument("--max-clip-percent", type=float, help="per-final ceiling for quality-adjusted cost scenarios")

    p = command("sweep", "Freeze a paired lane-by-seed online matrix before screening.", "plan")
    p.add_argument("--lanes", type=int, nargs="+", required=True, help="strictly increasing even lane counts")
    p.add_argument("--seeds", type=int, nargs="+", required=True, help="two or more distinct nonnegative seeds")
    single = command("run", "Run one isolated Python API arm without reading references.",
                     "plan", "manifest", "model")
    series = command("run-sweep", "Run every cell of one isolated SDK arm in frozen order.",
                     "sweep", "manifest", "model")
    single.add_argument("--npu-layout", choices=("nd",),
                        help="request plain layout before the first AscendVox FP16 NPU load in the isolated worker")
    single.add_argument("--accelerate-greedy", nargs="?", const="auto", choices=("auto", "static", "graph"),
                        help="strict FP16 SDK offline greedy path (auto uses NPU graph or CPU static)")
    single.add_argument("--accelerate-beam", nargs="?", const="auto", choices=("auto", "static", "graph"),
                        help="strict FP16 single-window SDK beam search, use a plan with beam size 2..16")
    single.add_argument("--greedy-check-every", type=int, choices=(1, 2, 4, 8, 16),
                        help="host EOS check interval for --accelerate-greedy, default 4")
    for p in (single, series):
        p.add_argument("--provider", choices=("ascendvox", "faster-whisper"), required=True)
        p.add_argument("--device", choices=("cpu", "npu", "cuda"), required=True)
        p.add_argument("--compute-type", choices=("float16", "float32", "int8_float16", "int8_float32"))
        p.add_argument("--cpu-threads", type=int, help="default 4 or the frozen CPU verification count")
        p.add_argument("--workers", type=int, default=1, help="original faster-whisper parallel workers")
        p.add_argument("--deployment", choices=("native", "container", "passthrough", "unknown"), default="unknown")
        p.add_argument("--timeout-s", type=int, default=7200)
    p = command("short-sweep", "Prepare, replay and audit a matrix using one registered short144 owner.",
                "sweep", "registered", "calibration", "manifest", "native-run")
    p.add_argument("--references", type=Path)
    p.add_argument("--ports", type=int, nargs=2, default=[18080, 18081])
    p.add_argument("--fallback", action="store_true", help="explicitly use the W_flow,A registration route")
    p.add_argument("--timeout-s", type=int, default=7200, help="per operation including startup and shutdown")
    p.add_argument("--check", action="store_true", help="only run input and planning checks, no device")
    p = command("probe", "Cross both front ends at the first lexical disagreement in one offline CPU row.",
                "plan", "baseline", "candidate", "registered", "manifest", "fw-python")
    p.add_argument("--index", type=int, required=True, help="zero-based row from differences.csv")
    p.add_argument("--order", type=int, default=0)
    p = command("probe-precision", "Replay greedy CPU disagreements in two arithmetic modes.",
                "plan", "baseline", "candidate", "registered", "manifest", "fw-python")
    p.add_argument("--indices", type=int, nargs="+", help="zero-based rows, defaults to all token disagreements")
    p.add_argument("--order", type=int, default=0)
    p.add_argument("--timeout-s", type=int, default=7200)
    p = command("probe-language", "Check 1, 2 and 4 second prefixes against a completed automatic FP32 CPU pair.",
                "plan", "manifest", "registered", "converted", "baseline", "candidate", "fw-python")
    p.add_argument("--order", type=int, default=0)
    p.add_argument("--timeout-s", type=int, default=7200)
    p = command("audit", "Check an existing registered DHI or short144 run against the frozen plan.",
                "plan", "registered", "calibration", "manifest", "run", "native-run")
    p.add_argument("--references", type=Path)
    p.add_argument("--service-run", type=Path, help="short144 owner directory after a clean stop")
    p = command("audit-eager", "Verify every receipt of a completed registered eager order.",
                "plan", "registered", "manifest", "run")
    p.add_argument("--references", type=Path)
    p.add_argument("--device", choices=("cpu", "npu"), required=True)
    p.add_argument("--batch-size", help="expected request, auto or 1..32 (default 1 or the selected width)")
    p.add_argument("--eos-interval", type=int, choices=(1, 2, 4, 8, 16),
                   help="expect a measured greedy check interval, or derive it from a joint selection")
    position = p.add_mutually_exclusive_group()
    position.add_argument("--short-positions", choices=("uniform","graded"))
    position.add_argument("--short-profile", type=Path)
    p.add_argument("--short-profile-sha256")
    p.add_argument("--encoder-attention",choices=("fused","packed","fused-nd","packed-nd","fused-graph","packed-graph","flash","short-graph"),
                   help="expect the recorded encoder trial (short-graph requires vector-graph and 1 to 4 s recordings)")
    p.add_argument("--decoder-mode",choices=("static","graph","prefill-graph","cross-graph","step-graph","mask-graph","vector-graph"),
                   help="verify fixed KV, steps and captures per width")
    p.add_argument("--eager-frontend", choices=("full", "prefetch", "compact", "compact-prefetch", "compact-stft", "npu-dft"), default="full",
                   help="expected CPU frontend in this registered order")
    p.add_argument("--selection", type=Path, help="a measured offline batch or joint EOS selection")
    p.add_argument("--selection-sha256", help="trusted digest of the selection")
    p.add_argument("--tuning-manifest", type=Path, help="verify tuning provenance and reject PCM overlap")
    p.add_argument("--tuning-run", type=Path,
                   help="also verify complete forward and reverse owner receipts and repeat the decision")
    p.add_argument("--verify-text", type=Path, metavar="REGISTERED",
                   help="independently decode eager orders, including supplied raw tuning orders")
    p.add_argument("--require-absolute-quality", action="store_true",
                   help="require independent text readback, labels and the absolute limit overall and per language")
    single = command("compare", "Independently read back two completed runs or registered audit bundles.",
                     "plan", "baseline", "candidate")
    single.add_argument("--verify-text", type=Path, metavar="REGISTERED",
                        help="decode both SDK or audit-eager results with the verified local tokenizer")
    single.add_argument("--verify-ct2", type=Path, metavar="CONVERTED",
                        help="verify the pinned CT2 export as well, required for a published release")
    single.add_argument("--recorded-tools", type=Path, metavar="DIR",
                        help="match a prior tools/whisper_eval package by digest only, never execute it")
    series = command("compare-sweep", "Read back all paired trials, including missed windows.",
                     "sweep", "baseline", "candidate")
    for p in (single, series):
        p.add_argument("--references", type=Path)
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--nvidia-comparison", action="store_true",
                          help="held-out CUDA vs NPU SDK, matching compute types, workers and CPU threads")
        mode.add_argument("--nvidia-host-economics", action="store_true",
                          help="exploratory whole-host cost under disclosed settings, requires rates and currency")
        p.add_argument("--quality-draws", type=int,
                       help="independently audit paired counts, optionally resample (0 for counts only)")
        p.add_argument("--quality-seed", type=int, help="paired resampling seed, default 1217")
        p.add_argument("--hourly-rates", type=float, nargs=2, metavar=("BASE", "CANDIDATE"))
        p.add_argument("--currency", help="single currency code, e.g. USD")
        p.add_argument("--billing-quantum-s", type=int, nargs=2, metavar=("BASE", "CANDIDATE"),
                       help="round the whole measured interval up to each host's billing unit")
        p.add_argument("--minimum-billing-s", type=int, nargs=2, metavar=("BASE", "CANDIDATE"),
                       help="minimum billable seconds for each independent job before rounding")
    return cli.parse_args(), root


def main():
    args, root = parse()
    if not __debug__ or sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11+ with assertions enabled")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    args.app = args.app.resolve(strict=True)
    packages = args.app if (args.app / "core").is_dir() else args.app.parent
    if not (packages / "models/whisper/registry.py").is_file() or not (args.app / "av_paths.py").is_file():
        raise ValueError("not an AscendVox app")
    sys.path[:0] = [str(root / "tools"), str(packages), str(args.app)]
    if args.action == "run":
        from whisper_eval.run import run
        result = run(args)
    elif args.action in ("sweep", "run-sweep", "compare-sweep"):
        from whisper_eval.sweep import build, evaluate, execute
        result = {"sweep": build, "run-sweep": execute, "compare-sweep": evaluate}[args.action](args)
    elif args.action == "short-sweep":
        from whisper_eval.short_sweep import execute
        result = execute(args)
    elif args.action == "probe":
        from whisper_eval.probe import diagnose
        result = diagnose(args)
    elif args.action == "probe-precision":
        from whisper_eval.precision import diagnose
        result = diagnose(args)
    elif args.action == "probe-language":
        from whisper_eval.language_prefix import diagnose
        result = diagnose(args)
    elif args.action == "audit":
        from whisper_eval.registered import audit
        result = audit(args)
    elif args.action == "audit-eager":
        from whisper_eval.eager import audit
        result = audit(args)
    elif args.action == "compare":
        from whisper_eval.review import compare
        result = compare(args)
    else:
        from whisper_eval.plan import convert, freeze, pin_ct2
        result = {"convert": convert, "freeze": freeze, "pin-ct2": pin_ct2}[args.action](args)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 2 if result.get("failed") else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"Cannot complete trial: {exc}")
