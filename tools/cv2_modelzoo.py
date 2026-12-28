"""Replay the public Ascend ModelZoo CosyVoice2 SFT workload with AscendVox.

Use a dedicated process. No code from the reference checkout is imported.
"""
import argparse
import ast
from contextlib import closing, contextmanager, nullcontext
import hashlib
from itertools import count
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
from time import perf_counter_ns
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.tts import PCMPlayback
from models.cosyvoice2.inventory import inspect_model
from models.cosyvoice2.limits import frame_buckets, hift_shapes, prefill_shapes
from offline.tts import output_directory, staged_wav
from sdk._files import _new_file
from tools.cv2_fetch import FILES

SOURCE = "9bd5b08fc085bd93d3f8edb16b67295606290350"
SCRIPT = "4756dfa57102f718ad2299fbd8614787239ae648dc2cc022876fb2a396f47a1f"
VOICE = "中文女"
RATE = 24000
# Reuse only the identically pinned LLM, Flow, tokenizer and frontends.
# The legacy 50-token chunk is explicit in fd45708, cli/model.py L299–302.
ASSETS = dict(FILES)
ASSETS["hift.pt"] = (83364158, "1d4af0d661a416c69544eec83ff9c070dc80c37ee53ef44af3a37d910c95bc21")
ASSETS["spk2info.pt"] = (7772, "e3b1d62ca87cdcb25a9003fa0c8f2cba5c94f55b0d5f80f0b63ef8c22d919cfc")
ASSETS["cosyvoice2.yaml"] = (7330, "f5daf5d5a152295e68b89589f08a111fa1a6952afdd2a2262135fdf53a510a0d")


def reference_text(path):
    """Extract the published first full-text fixture from the pinned file as data."""
    if path.stat().st_size > 16384:
        raise ValueError("unexpected reference file size")
    source = path.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode()).hexdigest() != SCRIPT:
        raise ValueError("unexpected ModelZoo infer.py revision")
    assignment, = (node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "prompt_txt" for t in node.targets))
    return ast.literal_eval(assignment.value)[0]


def verify(inv):
    if {a.name: (a.size, a.sha256) for a in inv.files} != ASSETS or inv.chunk_size != 50:
        raise ValueError("expected the prepared 9bd5b08 ModelZoo variant with the SFT table")


def prepare(args):
    """Make a new benchmark directory, leaving the customer's runtime model alone."""
    base = args.base.resolve(strict=True)
    extra = {"hift.pt": args.vocoder, "spk2info.pt": args.speakers}
    target = args.output.absolute()
    if target.is_relative_to(base):
        raise ValueError("use a separate output directory")
    with output_directory(target):
        (target / "CosyVoice-BlankEN").mkdir(mode=0o700)
        for name, (size, _) in ASSETS.items():
            src, dst = extra.get(name, base / name), target / name
            if src.is_symlink() or not src.is_file() or src.stat().st_size != size:
                raise ValueError("unexpected local asset " + name)
            if name == "cosyvoice2.yaml":
                raw = src.read_bytes()
                if hashlib.sha256(raw).hexdigest() != FILES[name][1]:
                    raise ValueError("expected the official eec1ae6 inference configuration")
                dst.write_bytes(raw.replace(b"\nchunk_size: 25 ", b"\nchunk_size: 50 "))
            elif args.link and name not in extra and size > 16 << 20:
                os.link(src, dst)
            else:
                shutil.copyfile(src, dst)
        inv = inspect_model(target)
        verify(inv)
    print("Prepared", inv.model_id)


def fixed_ends(prompt_tokens, hop, first_hop):
    """The original 50-token commits do not depend on the prompt length."""
    if prompt_tokens < 0 or hop != 50 or first_hop not in (None, 50):
        raise ValueError("unexpected legacy streaming geometry")
    return count(50, 50)


def settings(args):
    if args.device != "cpu" and not re.fullmatch(r"npu:[0-9]+", args.device):
        raise ValueError("specify cpu or npu:<logical index>")
    if args.device == "cpu" and args.profile == "graph":
        raise ValueError("graph needs Ascend")
    options = dict(device=args.device, profile=args.profile,
                   precision="fp32" if args.device == "cpu" else "fp16",
                   flow_steps=args.steps, flow_schedule={10: "cosine", 6: "fitted", 4: "multistep"}[args.steps])
    if args.fast_decode:
        if args.profile != "graph":
            raise ValueError("fast decode requires the Ascend graph profile")
        options.update(precision="bf16", fast_decode=True)
    if args.profile != "graph" and (args.flow_graph_frames or args.prefill_graph_lengths or args.hift_graph_frames):
        raise ValueError("select --profile graph for custom graph sizes")
    if args.profile == "graph":
        frames = args.flow_graph_frames or (100, 200, 300, 400, 500, 700)
        vocoder = args.hift_graph_frames or ((100, 108) if args.stream_out else ())
        hift_shapes(vocoder, 1)
        options.update(flow_graph_frames=frame_buckets(frames),
                       prefill_graph_lengths=prefill_shapes(args.prefill_graph_lengths),
                       flow_graph_precision="fp16", flow_encoder_graph=True,
                       hift_graph_frames=tuple(vocoder))
    return options


def once(model, text, seed, stream):
    """Time SDK iteration and cumulative tensor concatenation, exactly up to EOF.

    Postprocess PCM, playback timings and the optional WAV after the timer.
    """
    import torch
    arrivals = []
    audio = torch.empty(0)
    start = perf_counter_ns()
    with closing(model.inference_sft(text, VOICE, stream=stream, seed=seed)) as results:
        for result in results:
            chunk = result["tts_speech"]
            audio = torch.cat((audio, chunk), dim=1)
            arrivals.append((perf_counter_ns(), audio.shape[1]))
    end = perf_counter_ns()
    if not arrivals or audio.shape[0] != 1 or not torch.isfinite(audio).all():
        raise RuntimeError("missing or invalid speech")
    data = (audio * 32768).round().clamp(-32768, 32767).short().numpy().astype("<i2", copy=False).tobytes()
    playback = PCMPlayback(RATE, 120)
    begin = 0
    for at, stop in arrivals:
        playback.receive(at, data[2 * begin:2 * stop])
        begin = stop
    row = playback.finish(start, start, end).metrics
    if not row["trimmed_audio_s"]:
        raise RuntimeError("no speech above the signal threshold")
    row.update(seed=seed, packets=len(arrivals), samples=begin, pcm_sha256=hashlib.sha256(data).hexdigest())
    return row, data


def aggregate(rows):
    avg = statistics.fmean(r["rtf"] for r in rows)
    seconds = sum(r["audio_s"] for r in rows)
    wall = sum(r["complete_ms"] for r in rows) / 1000
    if not (avg > 0 and math.isfinite(avg) and seconds > 0 and wall > 0):
        raise ValueError("invalid measurement")
    return dict(requests=len(rows), unique_texts=1, audio_s=seconds, wall_s=wall,
                mean_rtf=avg, reciprocal_mean_rtf=1 / avg, aggregate_rtf=wall / seconds,
                aggregate_realtime=seconds / wall, stalls=sum(r["stalls"] for r in rows),
                first_pcm_median_ms=statistics.median(r["first_pcm_ms"] for r in rows),
                ttfa_median_ms=statistics.median(r["ttfa_ms"] for r in rows),
                first_signal_median_ms=statistics.median(r["first_signal_play_ms"] for r in rows))


@contextmanager
def prepared(args, options):
    from sdk.cosyvoice2 import CosyVoice2, use_npu_base_format
    if args.device != "cpu":
        use_npu_base_format(args.device)
    import torch
    torch.set_num_threads(args.cpu_threads)
    from models.cosyvoice2 import engine
    # Scope this policy to one isolated process and restore it even on failure.
    policy = patch.object(engine, "stream_ends", fixed_ends) if args.stream_out else nullcontext()
    with policy, CosyVoice2(args.model_dir, **options) as model:
        verify(model.inventory)
        device_name = "cpu" if args.device == "cpu" else torch.npu.get_device_name(torch.device(args.device).index)
        yield model, device_name


def serve(args):
    """One resident AscendVox instance, using the same legacy assets as the SDK workload."""
    from sdk.cosyvoice2 import _warmup_requests, load_voices
    from serving.tts import serve as http_serve
    options = settings(args)
    if args.npu_prompts and not args.cosyvoice_api:
        raise ValueError("--npu-prompts requires --cosyvoice-api")
    options.update(max_batch=args.lanes, continuous=args.lanes > 1 and args.profile == "graph",
                   npu_prompts=args.npu_prompts,
                   flow_batch_size=args.flow_batch_size, batch_wait_ms=args.batch_wait_ms)
    with prepared(args, options) as (model, device_name):
        if args.voices:
            load_voices(model, args.voices)
        warm = None
        if args.warmup_requests:
            warm = model.warmup(_warmup_requests(args.warmup_requests), workers=args.concurrency)
        model.execution_counts(reset=True)
        print(json.dumps(dict(model_id=model.inventory.model_id, source=SOURCE, engine=model.model.profile,
                              options=options, device_name=device_name, warmup=warm,
                              http_concurrency=args.concurrency)), flush=True)
        http_serve(model, port=args.port, token_file=args.token_file, concurrency=args.concurrency,
                   cosyvoice_api=args.cosyvoice_api)
        print(json.dumps(dict(counts=model.execution_counts())), flush=True)


def run(args):
    if not 0 <= args.warm_up_times <= 32 or not 1 <= args.infer_count <= 200:
        raise ValueError("expected 0..32 warmups and 1..200 measurements")
    text = reference_text(args.reference_script)
    options = settings(args)
    rows = []
    with output_directory(args.output) as out, prepared(args, options) as (model, device_name):
        import torch
        print("SFT workload ready", model.inventory.model_id, flush=True)
        for i in range(args.warm_up_times):
            once(model, text, 1986 + i, args.stream_out)
        model.execution_counts(reset=True)
        for i in range(args.infer_count):
            row, data = once(model, text, 1986 + args.warm_up_times + i, args.stream_out)
            if args.save_wav:
                with staged_wav(out, i, RATE) as (_, wav):
                    wav.writeframes(data)
            rows.append(row)
            print(i + 1, "audio_s", row["audio_s"], "rtf", round(row["rtf"], 6), flush=True)
        report = dict(schema="cv2-ascend-sft-1", model_id=model.inventory.model_id, source=SOURCE,
                      script_sha256_lf=SCRIPT, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                      speaker=VOICE, stream_out=args.stream_out, buffer_ms=120, options=options,
                      warmups=args.warm_up_times, engine=model.model.profile, device_name=device_name,
                      torch=torch.__version__, cpu_threads=torch.get_num_threads(),
                      counts=model.execution_counts(), measurements=rows, summary=aggregate(rows))
        if args.device != "cpu":
            import torch_npu
            report["torch_npu"] = torch_npu.__version__
        with _new_file(args.output / "results.json") as output:
            output.write((json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
        print(json.dumps(report["summary"], allow_nan=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(required=True)
    p = commands.add_parser("prepare", help="assemble a separate benchmark model from local files")
    p.add_argument("--base", type=Path, required=True, help="official eec1ae6 model")
    p.add_argument("--vocoder", type=Path, required=True, help="9bd5b08 hift.pt")
    p.add_argument("--speakers", type=Path, required=True, help="CosyVoice-300M-SFT spk2info.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--link", action="store_true", help="hardlink large immutable base files on the same volume")
    p.set_defaults(fn=prepare)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--model-dir", type=Path, required=True, help="separate model made by prepare")
    shared.add_argument("--device", required=True, help="cpu or npu:<logical index>")
    shared.add_argument("--profile", choices=("auto", "graph"), default="auto")
    shared.add_argument("--steps", type=int, choices=(10, 6, 4), default=10)
    shared.add_argument("--flow-graph-frames", type=int, nargs="+",
                        help="up to six increasing mel extents, default 100 200 300 400 500 700")
    shared.add_argument("--prefill-graph-lengths", type=int, nargs="+", default=(),
                        help="optional exact prefix lengths to capture in graph mode")
    shared.add_argument("--hift-graph-frames", type=int, nargs="+",
                        help="up to four exact HiFT sizes including overlap, streaming default 100 108")
    shared.add_argument("--fast-decode", action="store_true",
                        help="separate BF16 fused experiment. Default on Ascend is FP16")
    shared.add_argument("--cpu-threads", type=int, choices=range(1, 33), default=1)
    p = commands.add_parser("serve", parents=[shared], help="test the legacy model with the SACT client")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--cosyvoice-api", action="store_true", help="enable per-request HTTP reference audio")
    p.add_argument("--npu-prompts", action="store_true", help="use native Ascend speech tokenization on uploads")
    p.add_argument("--token-file", type=Path, required=True)
    p.add_argument("--voices", type=Path, help="optional local zero-shot registration manifest")
    p.add_argument("--warmup-requests", type=Path, help="local JSONL to complete before listening")
    p.add_argument("--concurrency", type=int, choices=range(1, 33), default=8)
    p.add_argument("--lanes", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--flow-batch-size", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--batch-wait-ms", type=float, default=2.,
                   help="maximum initial wait for decode and acoustic batches, in milliseconds")
    p.set_defaults(fn=serve, stream_out=True)
    p = commands.add_parser("run", parents=[shared], help="measure a single warm SDK caller")
    p.add_argument("--reference-script", type=Path, required=True, help="pinned ModelZoo infer.py, read as data")
    p.add_argument("--output", type=Path, required=True, help="new local results directory")
    p.add_argument("--stream-out", action="store_true")
    p.add_argument("--warm-up-times", type=int, default=2)
    p.add_argument("--infer-count", type=int, default=20)
    p.add_argument("--save-wav", action="store_true")
    p.set_defaults(fn=run)
    args = ap.parse_args(argv)
    os.umask(0o077)
    args.fn(args)


if __name__ == "__main__":
    main()
