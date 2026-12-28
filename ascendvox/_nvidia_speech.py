"""On-demand discovery and CLI for the NeMo-compatible speech runtimes."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path

from .registry import Provider, _activate, _routes
from ._nvidia_tasks import commands, endpoints


def _options(common, family):
    common.add_argument("source", type=Path)
    common.add_argument("--device", default="auto")
    common.add_argument("--precision", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    common.add_argument("--profile", choices=("auto", "eager", "packed", "graph"), default="auto")
    common.add_argument("--frontend", choices=("stft", "dft"), help="offline feature extraction")
    common.add_argument("--frame-bucket", type=int, help="offline encoder-frame alignment")
    common.add_argument("--max-graphs", type=int, help="combined graph cache capacity")
    common.add_argument("--fuse-norm", action="store_true", help="use Ascend FP16 residual LayerNorm")
    common.add_argument("--fusion-attention", action="store_true", help="use Ascend attention with relative scores")
    common.add_argument("--expected-id")
    common.add_argument("--kernel-dir", type=Path, help="explicitly trust this local Ascend C build")
    common.add_argument("--expected-kernel-id", help="pin the kernel build independently of weights")
    if family != "canary":
        common.add_argument("--pack-gates", action="store_true")
        common.add_argument("--fuse-gates", action="store_true", help="use the FP16 Ascend C LSTM update")
        common.add_argument("--fuse-input", action="store_true", help="pair the embedding and first LSTM state in the decision kernel")
        common.add_argument("--replay-interval", type=int, default=0,
                            help="check completion every N graph blocks (0 keeps full checks)")
    if family == "parakeet":
        common.add_argument("--head", choices=("tdt", "rnnt", "ctc", "aux_ctc"))
    elif family == "nemotron":
        common.add_argument("--context", type=int, nargs=2, metavar=("LEFT", "RIGHT"))


def provider(family):
    def load(source, **options):
        _activate()
        from sdk.nvidia_speech import open_engine
        return open_engine(source, family=family, **options)

    def inspect(source, **options):
        _activate()
        from models.fastconformer.network import inspect_model
        return inspect_model(source, family=family, **options)

    def command(argv):
        parser = argparse.ArgumentParser(prog=f"ascendvox {family}", allow_abbrev=False,
                                         description=f"Local {family} speech inference")
        commands = parser.add_subparsers(dest="action", required=True)
        check = commands.add_parser("inspect", help="verify a local model")
        check.add_argument("source", type=Path)
        check.add_argument("--analyze", action="store_true", help="validate every tensor key and shape")
        check.add_argument("--expected-id")
        common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        _options(common, family)
        common.add_argument("--batch-size", type=int)
        run = commands.add_parser("transcribe", parents=[common], allow_abbrev=False,
                                  help="transcribe mono PCM16 WAV files in input order")
        run.add_argument("audio", nargs="+", type=Path)
        run.add_argument("--order", choices=("fifo", "duration", "throughput", "compact", "balanced"))
        run.add_argument("--tokens", action="store_true", help="include raw IDs and frame indices")
        run.add_argument("--tuning", type=Path, help="apply a measured offline policy for this model")
        tune_cmd = commands.add_parser("tune", allow_abbrev=False, help="measure offline policies")
        tune_cmd.add_argument("source", type=Path)
        tune_cmd.add_argument("audio", nargs="+", type=Path)
        tune_cmd.add_argument("--output", required=True, type=Path)
        tune_cmd.add_argument("--batch-size", type=int, default=4)
        tune_cmd.add_argument("--order", choices=("fifo", "duration", "throughput", "auto"), default="fifo",
                              help="auto also tries smaller batches, graph scheduling and compatible fusions")
        tune_cmd.add_argument("--repeats", type=int, default=3)
        tune_cmd.add_argument("--device", default="auto")
        tune_cmd.add_argument("--precision", default="auto", choices=("auto", "float16", "bfloat16", "float32"))
        tune_cmd.add_argument("--expected-id")
        tune_cmd.add_argument("--kernel-dir", type=Path)
        tune_cmd.add_argument("--expected-kernel-id")
        if family == "parakeet":
            tune_cmd.add_argument("--head", choices=("tdt", "rnnt", "ctc", "aux_ctc"))
            run.add_argument("--window-seconds", type=float,
                             help="progressively read long recordings and use bounded encoder windows")
            run.add_argument("--overlap-seconds", type=float, help="shared audio at hard window cuts")
            tune_cmd.add_argument("--frame-tolerance", type=int, choices=(0, 1), default=0,
                                  help="allow up to one frame of timing drift, keeping tokens and text exact")
        if family == "nemotron":
            run.add_argument("--language")
            tune_cmd.add_argument("--language")
            tune_cmd.add_argument("--context", type=int, nargs=2, metavar=("LEFT", "RIGHT"))
        elif family == "canary":
            run.add_argument("--source-lang")
            run.add_argument("--target-lang")
            run.add_argument("--pnc", action=argparse.BooleanOptionalAction, default=None)
        serve_cmd = commands.add_parser("serve", parents=[common], allow_abbrev=False,
                                        help="serve this model over local HTTP")
        serve_cmd.add_argument("--port", type=int, default=8000)
        serve_cmd.add_argument("--connections", type=int, default=96)
        serve_cmd.add_argument("--freeze-startup", action="store_true",
                               help="exclude loaded objects from cyclic scans in a dedicated CLI process")
        serve_cmd.add_argument("--queue-size", type=int, default=64)
        serve_cmd.add_argument("--wait-ms", type=float, default=3.)
        serve_cmd.add_argument("--timeout", type=float, default=30.)
        serve_cmd.add_argument("--recording-seconds", type=int, default=30)
        if family == "parakeet":
            serve_cmd.add_argument("--group-shapes", action="store_true",
                                   help="batch only matching recording graph lengths, oldest first")
            serve_cmd.add_argument("--fixed-width", action="store_true",
                                   help="pad grouped recordings with silence to use one batch width")
            serve_cmd.add_argument("--warm-recordings", action="store_true",
                                   help="capture all permitted HTTP recording shapes before serving (graph)")
        if family == "nemotron":
            serve_cmd.add_argument("--streams", type=int, default=64)
            serve_cmd.add_argument("--warm-streams", action="store_true",
                                   help="capture all permitted native streaming batch widths before serving")
            serve_cmd.add_argument("--block-size", type=int, default=8, help="initial transducer steps per block")
            serve_cmd.add_argument("--tail-block-size", type=int, default=0,
                                   help="subsequent steps per graph replay within each streaming chunk")
            serve_cmd.add_argument("--coalesce-stream", action="store_true",
                                   help="defer feature work until the next complete encoder chunk")
            serve_cmd.add_argument("--batch-subsample", action="store_true",
                                   help="batch causal subsampling of streams with matching stride phase")
            serve_cmd.add_argument("--idle", type=float, default=60.)
            serve_cmd.add_argument("--stream-seconds", type=int, default=3600)
        args = vars(parser.parse_args(argv))
        for key in ("frontend", "frame_bucket", "max_graphs"):
            if args.get(key) is None:
                args.pop(key, None)
        _activate()
        source = args.pop("source")
        action = args.pop("action")
        if action == "inspect":
            result = inspect(source, **args)
        elif action == "tune":
            import os
            from sdk.nvidia_tuning import tune
            output = args.pop("output")
            if output.exists() or output.is_symlink():
                parser.error("select a new local tuning file")
            plan = tune(source, family=family, **args)
            with os.fdopen(os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
                json.dump(plan, f, sort_keys=True, allow_nan=False)
            result = dict(model=plan["model_id"], selected=plan["selected"], plan_id=plan["plan_id"],
                          batch_size=plan["batch_size"], order=plan["order"], needs_kernel=plan["needs_kernel"],
                          frame_tolerance=plan["frame_tolerance"],
                          max_frame_delta=plan["trials"][plan["selected"]]["max_frame_delta"])
        elif action == "serve":
            from contextlib import ExitStack
            import sys
            from serving.speech_http import serve
            from serving.speech_queue import Limits
            options = {k: args.pop(k) for k in (*Limits.__dataclass_fields__, "port", "connections")
                       if k in args}
            if options["batch_size"] is None:
                options["batch_size"] = 4
            warm = args.pop("warm_recordings", False)
            warm_streams = args.pop("warm_streams", False)
            freeze = args.pop("freeze_startup")
            if warm and args["profile"] != "graph":
                parser.error("--warm-recordings requires --profile graph")
            if options.get("group_shapes") and args["profile"] != "graph":
                parser.error("--group-shapes requires --profile graph")
            if options.get("fixed_width") and not options.get("group_shapes"):
                parser.error("--fixed-width requires --group-shapes")
            if warm_streams and args["profile"] != "graph":
                parser.error("--warm-streams requires --profile graph")
            with load(source, **args) as model, ExitStack() as startup:
                if warm:
                    report = model.warm_recordings(batch_size=options["batch_size"],
                                                   fixed_width=options["fixed_width"],
                                                   recording_seconds=options["recording_seconds"])
                    print(json.dumps({"recording_warmup": report}), file=sys.stderr, flush=True)
                if warm_streams:
                    report = model.warm_streams(batch_size=options["batch_size"])
                    print(json.dumps({"stream_warmup": report}), file=sys.stderr, flush=True)
                if freeze:
                    from serving.worker_gc import freeze_startup
                    result = startup.enter_context(freeze_startup())
                    print(json.dumps({"startup_gc": result}), file=sys.stderr, flush=True)
                serve(model, **options)
            return 0
        else:
            tokens = args.pop("tokens")
            window, overlap = args.pop("window_seconds", None), args.pop("overlap_seconds", None)
            if overlap is not None and window is None:
                parser.error("--overlap-seconds requires --window-seconds")
            call = {k: args.pop(k) for k in ("audio", "batch_size", "order", "source_lang", "target_lang",
                                              "pnc", "language") if k in args}
            if args["tuning"] is not None:
                if (args.pop("pack_gates", False) or args.pop("fuse_gates", False)
                        or args.pop("fuse_input", False) or args.pop("replay_interval", 0)
                        or args.pop("fuse_norm") or args.pop("fusion_attention")
                        or any(k in args for k in ("frontend", "frame_bucket", "max_graphs"))):
                    parser.error("the tuning policy controls the frontend, fusions, buckets and replay")
            with load(source, **args) as model:
                if window is None:
                    rows = model.transcribe(**call, return_hypotheses=True)
                    result = dict(model=asdict(model.ref), frame_seconds=model.frame_seconds,
                                  results=[asdict(h) if tokens else dict(text=h.text, stop=h.stop) for h in rows],
                                  counts=dict(model.counts),
                                  execution=[asdict(h.execution) for h in rows] if not tokens else [])
                else:
                    paths = call.pop("audio")
                    if overlap is not None:
                        call["overlap_seconds"] = overlap
                    outputs = []
                    for path in paths:
                        r = model.transcribe_long(path, max_seconds=window, **call)
                        item = asdict(r) if tokens else dict(text=r.text, windows=len(r.segments))
                        outputs.append(dict(item, complete=r.complete, needs_review=r.needs_review,
                                            samples=r.samples, processed_samples=r.processed_samples))
                    result = dict(model=asdict(model.ref), sample_rate=model.sample_rate,
                                  frame_seconds=model.frame_seconds, results=outputs, counts=dict(model.counts))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0

    def prepare(source, *, output=None, expected_id=None):
        if output is not None:
            raise ValueError("NVIDIA exports load directly, omit output")
        return inspect(source, expected_id=expected_id, analyze=True)

    def prepare_arguments(parser):
        parser.add_argument("--expected-id")

    def connect(*args, **options):
        from ._speech_client import Client
        return Client(family, *args, **options)

    bindings = _routes(family)
    return Provider(family, bindings,
                    (("numpy", "numpy"), ("torch", "torch"), ("yaml", "PyYAML"),
                     ("sentencepiece", "sentencepiece"), ("safetensors", "safetensors")), load, inspect, command,
                    prepare=prepare, prepare_arguments=prepare_arguments,
                    endpoints=endpoints(family, bindings), commands=commands(family, bindings, _options),
                    clients={"http": connect}, workflows={"serve": "serve", "batch": "transcribe"})
