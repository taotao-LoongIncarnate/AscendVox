"""Offline, labeled acceptance of one local Whisper model in two fresh registered workers.

Run from a validation bundle. Use --check alone to verify its files.
The baseline uses a single request at a time on the same device. This does not compare different vendors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import time

TOOLS = Path(__file__).resolve().parent
BENCH = TOOLS / "whisper_bench.py"
GRAPH_PROFILES = {
    "graph": ("fused-nd", "prefill-graph"),
    "cross-graph": ("fused-nd", "cross-graph"),
    "step-graph": ("fused-nd", "step-graph"),
    "mask-graph": ("fused-nd", "mask-graph"),
    "vector-graph": ("fused-graph", "vector-graph"),
    "short-graph": ("short-graph", "vector-graph"),
}
sys.dont_write_bytecode = True


class ValidationError(ValueError):
    """Only these controlled messages may go to the console."""


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def pin(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_bundle(root):
    """Authenticate the archive digest separately before extracting or executing this script."""
    listing = root / "SHA256SUMS"
    require(listing.is_file() and not listing.is_symlink(), "validation file inventory missing")
    before = pin(listing)
    paths = list(root.rglob("*"))
    require(not any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in paths),
            "unexpected link or special file")
    remaining = {p.relative_to(root).as_posix() for p in paths if p.is_file() and p != listing}
    require({"app/SHA256SUMS", "tools/accept_whisper.py", "tools/whisper_bench.py",
             "tools/whisper_eval/paired_quality.py"} <= remaining,
            "incomplete validation bundle, include hidden files")
    for line in listing.read_text("ascii").splitlines():
        expected, sep, name = line.partition("  ")
        require(sep and re.fullmatch("[0-9a-f]{64}", expected) and name in remaining
                and pin(root / name) == expected, "validation bundle has changed or missing files")
        remaining.remove(name)
    require(not remaining and pin(listing) == before, "unexpected file or inventory change")
    return before


def save(path, data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(raw + "\n")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--app", type=Path, default=TOOLS.parent / "app")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--registered", type=Path)
    source.add_argument("--source", type=Path, help="import a complete local checkpoint into the new workspace")
    p.add_argument("--expect-id", help="required when reusing a registration")
    p.add_argument("--device", choices=("cpu", "910B3"), required=True)
    for name in ("manifest", "references", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--profile", choices=("auto", *GRAPH_PROFILES, "tune", "tune-extended"), default="auto",
                   help="memory-based width, explicit NPU graphs (short-graph only for 1 to 4 s), or two-pass search")
    p.add_argument("--validation-manifest", type=Path, help="separate tuning clips, required for tune or tune-extended")
    p.add_argument("--frontend", choices=("full", "compact", "compact-stft", "npu-dft"), default="full",
                   help="candidate feature extractor (single-request reference always uses full)")
    p.add_argument("--graph-batch-size", type=int, metavar="N",
                   help="explicit candidate width (1..32) for graph profiles only, default auto")
    p.add_argument("--orders", type=int, default=2, help="orders per worker, 1..32, including cold order")
    p.add_argument("--metric", choices=("auto", "wer", "cer", "mixed"), default="auto")
    p.add_argument("--cer-languages", nargs="+", help="nonempty proper subset for mixed scoring")
    p.add_argument("--max-error-percent", type=float, default=12.)
    p.add_argument("--max-delta-pp", type=float, default=.5)
    p.add_argument("--max-clip-percent", type=float, default=15.)
    p.add_argument("--strict", action="store_true", help="also require identical token IDs and raw transcripts")
    a = p.parse_args(argv)
    if a.graph_batch_size is not None and (
            a.profile not in GRAPH_PROFILES or not 1<=a.graph_batch_size<=32):
        p.error("--graph-batch-size requires a graph profile and width 1..32")
    if bool(a.validation_manifest) != (a.profile in ("tune", "tune-extended")):
        p.error("use --validation-manifest together with --profile tune or tune-extended")
    if a.registered and not a.expect_id:
        p.error("--registered requires --expect-id")
    if a.device == "cpu" and (a.frontend == "npu-dft" or a.profile in GRAPH_PROFILES or a.profile == "tune-extended"):
        p.error("the requested profile or frontend requires --device 910B3")
    if not 1 <= a.orders <= 32:
        p.error("choose 1..32 orders")
    if not all(math.isfinite(x) and x >= 0 for x in (a.max_error_percent, a.max_delta_pp, a.max_clip_percent)):
        p.error("use finite nonnegative acceptance limits")
    if bool(a.cer_languages) != (a.metric == "mixed"):
        p.error("supply --cer-languages only for explicit --metric mixed")
    return a


def metric_for(request, languages, chars):
    require(languages, "empty evaluation manifest")
    if request == "auto":
        subset = languages & {"zh", "yue", "ja"}
        if subset == languages:
            return "cer", []
        if not subset:
            return "wer", []
        return "mixed", sorted(subset)
    if request == "mixed":
        require(chars and set(chars) < languages and len(set(chars)) == len(chars),
                "select a distinct, nonempty subset of languages for CER")
    return request, sorted(chars or ())


def tuning_widths(n, cpu):
    require(n >= 2, "need at least two distinct tuning clips")
    widths = (2, 4) if cpu else (8, 16)
    return [w for w in widths if w <= n] or [2 if n < 4 else 4]


def candidate_flags(profile, graph_batch_size=None):
    require(profile == "auto" or profile in GRAPH_PROFILES, "unsupported explicit candidate")
    require(graph_batch_size is None or (profile != "auto" and type(graph_batch_size) is int
            and 1<=graph_batch_size<=32), "incompatible graph width")
    options = ["--batch-size", "auto" if graph_batch_size is None else str(graph_batch_size)]
    if profile != "auto":
        encoder, mode = GRAPH_PROFILES[profile]
        options += ["--encoder-attention", encoder, "--decoder-mode", mode, "--eos-interval", "4"]
    return options


def tuning_text_counts(proof, selection):
    """Only aggregate independent readback counts, never example rows."""
    decoded = proof.get("tuning", {})
    require(proof.get("status") == "verified" and decoded.get("mismatched") == 0
            and decoded.get("owners") == selection["owners"]
            and decoded.get("planned") == decoded.get("matched") == selection["calls"]
            and selection["calls"] > 0, "incomplete tuning text verification")
    return dict(owners=decoded["owners"], orders=selection["orders"], matched=decoded["matched"])


def summarize(report, strict):
    """Project the independent comparison onto a small, non-textual customer receipt."""
    issues = list(report["issues"])
    drift = report["drift"]
    require(report["text_verification"]["status"] == "verified" and report["paired_counts"]
            and "paired_audit" in report, "missing text or count check")
    require(drift and drift["paired_finals"] > 0, "no paired results")
    if strict and (drift["different_tokens"] or drift["different_text"]):
        issues.append("strict_output_drift")
    if (report["quality"]["passes_frozen_limits"] is not True or report["quality"]["baseline_violations"]) and not issues:
        raise ValidationError("unconfirmed quality decision")
    result = dict(ok=not issues, issues=issues, strict=strict, plan_id=report["plan_id"], policy=report["policy"],
                  drift=drift, delta_pp=report["quality"]["delta_pp"], text_verified=True,
                  stable_capacity_verified=False, production_approved=False)
    for side in ("baseline", "candidate"):
        arm = report[side]
        require(arm["binding"]["route"] == "registered_eager", "expected registered orders")
        binding = arm["binding"]
        result[side] = dict(batch_size=binding["batch_size"], span_s=arm["span_seconds"],
                            physical_widths=binding.get("physical_widths"),
                            encoder_attention=binding.get("encoder_work", {}).get("mode"),
                            decoder_mode=binding.get("fixed_decoder", {}).get("mode"),
                            eos_interval=binding.get("eos_interval"),
                            complete_x=arm["complete_x"], warm_x=arm["warm_x"],
                            errors={lang: values.get(report["policy"]["metric"])
                                    for lang, values in arm["quality"].items()})
    return result


def offline_flags(flags):
    # A pinned selection sets the engine itself. The CLI rejects all manual overrides.
    if "--selection" in flags:
        require(flags[::2] == ["--selection", "--selection-sha256"] and len(flags) == 4,
                "unexpected overrides for a tuned worker")
        return flags
    return ["--engine", "eager", *flags]


class Session:
    def __init__(self, args, dest):
        self.args, self.dest = args, dest
        self.steps = []
        self.env = dict(os.environ)
        self.env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                        TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("PYTHONOPTIMIZE", None)
        if args.device == "cpu":
            self.env["ASCENDVOX_CPU_ONLY"] = "1"
            self.env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        self.app = [sys.executable, "-Bsu", args.app / "asr.py"]
        self.tool = [sys.executable, "-IBu", BENCH, "--app", args.app]

    def step(self, name, command, *, frontend="full", allow_reject=False):
        log = self.dest / (name + ".log")
        begin = time.monotonic_ns()
        print(f"Running {name}", file=sys.stderr, flush=True)
        with log.open("xb") as capture:
            done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=capture, stderr=subprocess.STDOUT,
                                  env=dict(self.env, ASCENDVOX_EAGER_FRONTEND=frontend), cwd=self.dest)
        self.steps.append(dict(name=name, code=done.returncode, seconds=(time.monotonic_ns()-begin)/1e9,
                               log_sha256=pin(log)))
        if done.returncode and not (allow_reject and done.returncode == 2):
            raise ValidationError(f"{name} exited {done.returncode}, inspect {name}.log")
        return done.returncode

    def run(self):
        a, out = self.args, self.dest
        cpu = a.device == "cpu"
        code_pin = pin(a.app / "SHA256SUMS")
        require(code_pin == pin(TOOLS.parent / "app/SHA256SUMS"), "tools and runtime inventories differ")
        self.step("doctor", [*self.app, "doctor", "--resources", *([] if cpu else ["--npu"])])
        if a.source:
            self.step("register", [*self.app, "register", "--source", a.source, "--registry", out / "registry",
                                   *(["--expect-id", a.expect_id] if a.expect_id else [])])
            a.registered, = [p for p in (out / "registry").iterdir() if p.is_dir() and (p / "model.json").is_file()]
            a.expect_id = a.registered.name
        sys.path[:0] = [str(TOOLS), str(a.app)]
        import av_paths
        require(av_paths.APP == a.app, "unexpected app import")
        from whisper_eval.plan import inputs, load, read_clip, read_plan, check_clips
        model = ["--registered", a.registered, "--expect-id", a.expect_id]
        job = [*model, "--device", a.device]
        trial = ["--manifest", a.manifest]
        labels = ["--references", a.references]
        plan = ["--plan", out / "plan"]
        metric, chars = metric_for(a.metric, {lang for _,lang,_ in inputs(a.manifest)}, a.cer_languages)
        self.step("freeze", [*self.tool, "freeze", *model, *trial, *labels, "--corpus", "development",
                             "--orders", str(a.orders), "--ascend-padding", "waveform", "--metric", metric,
                             *(["--cer-languages", *chars] if chars else []),
                             "--max-delta-pp", str(a.max_delta_pp), "--max-error-percent", str(a.max_error_percent),
                             "--max-clip-percent", str(a.max_clip_percent), "--output", out / "plan"])
        frozen = read_plan(out / "plan")
        clips = frozen["clips"]
        if a.profile == "short-graph":
            require(all(16000 <= c["samples"] <= 64000 for c in clips),
                    "short-graph requires 1 to 4 seconds per recording")
        extras = []
        if a.profile not in ("tune", "tune-extended"):
            options = candidate_flags(a.profile, a.graph_batch_size)
        else:
            held = [read_clip(x)[0] for x in inputs(a.validation_manifest)]
            check_clips(held, frozen["origin"]["prompts"], False)
            require({r["pcm_sha256"] for r in clips}.isdisjoint(c["pcm_sha256"] for c in held),
                    "tuning and evaluation PCM overlap")
            widths = [str(w) for w in tuning_widths(len(held), cpu)]
            directory = out / "tuning"
            self.step("tune", [*self.app, "tune-batch", *job, "--validation-manifest", a.validation_manifest,
                              "--batch-sizes", *widths, "--eos-intervals", "4",
                              "--extended-operators" if a.profile == "tune-extended" else "--operators",
                              "--repeats", "2", "--run", directory], frontend=a.frontend)
            selected = directory / "selection.json"
            options = ["--selection", selected, "--selection-sha256", pin(selected)]
            extras = ["--tuning-run", directory, "--tuning-manifest", a.validation_manifest]
        for side, frontend, flags in (("baseline", "full", ["--batch-size", "1"]),
                                      ("candidate", a.frontend, options)):
            raw = out / (side + "-run")
            self.step(side, [*self.app, "offline", *job, *offline_flags(flags),
                             *(trial * a.orders), "--run", raw], frontend=frontend)
            self.step("audit-" + side, [*self.tool, "audit-eager", *plan, "--registered", a.registered, *trial,
                          *labels, "--device", "cpu" if cpu else "npu", "--eager-frontend", frontend,
                          "--verify-text", a.registered,
                          *flags, *(extras if side == "candidate" else []), "--run", raw, "--output", out / side])
        pair = out / "review"
        rc = self.step("compare", [*self.tool, "compare", *plan, *labels, "--baseline", out / "baseline",
                       "--candidate", out / "candidate", "--verify-text", a.registered,
                       "--quality-draws", "0", "--output", pair], allow_reject=True)
        path = pair / "comparison.json"
        report = load(path, limit=128 << 20)
        require(bool(rc) == bool(report["issues"]) and frozen["plan_id"] == report["plan_id"]
                and pin(a.app / "SHA256SUMS") == code_pin, "acceptance artifacts changed")
        if a.inventory:
            require(check_bundle(TOOLS.parent) == a.inventory, "validation bundle changed during inference")
        result = summarize(report, a.strict)
        if a.profile in ("tune", "tune-extended"):
            proof = load(out / "candidate" / "text-verification.json", limit=128 << 20)
            selection = report["candidate"]["invocation"]["selection"]
            require(selection["sha256"] == pin(selected), "selection changed after verification")
            result["tuning_text"] = tuning_text_counts(proof, selection["raw_tuning"])
        result.update(schema="whisper-local-acceptance-v1", model_id=a.expect_id, input_count=len(clips),
                      device=a.device, orders=a.orders, app_sha256=code_pin, frontend=a.frontend, profile=a.profile,
                      comparison_sha256=pin(path), steps=self.steps, bundle_sha256=a.inventory,
                      evaluation_processes=2, reference="same-device full frontend batch 1",
                      comparison_kind="sequential_baseline_then_candidate", cpu_functional_only=cpu)
        save(out / "acceptance.json", result)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0 if result["ok"] else 2


def main(argv=None):
    os.umask(0o077)
    argv = sys.argv[1:] if argv is None else argv
    dest = session = None
    try:
        if argv == ["--check"]:
            print(json.dumps(dict(ok=True, inventory_sha256=check_bundle(TOOLS.parent), device_verified=False)))
            return 0
        args = parse(argv)
        # A source checkout or build stage has no distribution-level inventory.
        # Never silently downgrade a kit with a missing inventory to that path.
        in_tree = (TOOLS / "build_release.py").is_file() and not (TOOLS.parent / "SHA256SUMS").exists()
        args.inventory = None if in_tree else check_bundle(TOOLS.parent)
        for field in ("app", "registered", "source", "manifest", "references", "validation_manifest"):
            path = getattr(args, field)
            if path:
                require(not path.is_symlink(), "provide real paths, not symbolic links")
                setattr(args, field, path.resolve(strict=True))
        args.output = args.output.absolute()
        target = args.output.resolve()
        protected = [TOOLS.parent, args.app, args.source or args.registered]
        require(not args.output.is_symlink() and not any(target.is_relative_to(p) for p in protected),
                "choose an unused output directory outside the validation kit, app and model")
        require((args.app / "av_paths.py").is_file() and (args.app / "SHA256SUMS").is_file(), "use an assembled app")
        require((args.app / "kit/app/fullserve157/_full157/aux").is_dir(),
                "use the unpacked app from the validation bundle or pass --app pointing to release/app")
        target.mkdir(parents=True, mode=0o700)
        dest = target
        session = Session(args, dest)
        return session.run()
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        if dest:
            save(dest / "failure.json", dict(ok=False, error=type(exc).__name__, steps=session.steps if session else []))
        print(f"Validation did not complete ({type(exc).__name__})", file=sys.stderr)
        if isinstance(exc, ValidationError):
            print(str(exc)[:256], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
