"""Compare whole-text streaming cadences with a private, local 910B3 service.

Run against a trusted native kit and a two-speaker pack. Each phase finishes
before the next one starts. The shipping configuration is never edited.
Shorter intermediate hops change stream boundaries and require audio review.
With no options, run a synthetic host check of packet timing only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic_ns
from unittest.mock import patch
import wave


# 'partial' adds exact shapes for batches of two and three, plus 64-frame chunks.
# Shorter second hops add 720 or 1120 ms to the previous playable horizon.
CADENCES = {"normal": (), "partial": (), "short": (18,), "medium": (28,),
            "stairs": (18, 28), "overlap": (), "overlap-partial": (),
            "overlap-short": (18,), "overlap-medium": (28,), "overlap-stairs": (18, 28)}


# Whole-text runs only. Capture any extra first-block sizes once and
# expose only the three real lengths and widths of each tested setup.
LEADS = {"lead24": 24, "lead26": 26, "lead28": 28, "lead30": 30, "lead32": 32}
CADENCES.update({k: () for k in LEADS})


def capture_leads(cv, modes):
    from models.cosyvoice2.hift import HiFTGraph
    model = cv.model
    for n in sorted({LEADS[m] for m in modes if m in LEADS}):
        for width in (1, 4):
            key = width, 2 * n
            if key not in model.hift_graphs:
                graph = HiFTGraph(model.hift, *key)
                graph.capture(model.decode_stream)
                model.hift_graphs[key] = graph


def analyse(result):
    from evaluation.tts import PCMPlayback
    start, end, packets = result
    player = PCMPlayback(24000, 40)
    for stamp, block in packets:
        player.receive(stamp, block)
    metrics = player.finish(start, start, end).metrics
    if metrics["first_signal_play_ms"] is None:
        raise ValueError("no signal in the response")
    return dict(metrics, packets=len(packets))


def capture(client, order):
    packets = []
    start = monotonic_ns()
    with client.synthesize(**order) as audio:
        for block in audio:
            packets.append((monotonic_ns(), block))
        end = monotonic_ns()
        if not audio.complete or 2 * audio.frames != sum(len(x) for _, x in packets):
            raise RuntimeError("incomplete stream")
    return start, end, packets


def group(pool, client, orders):
    begin = monotonic_ns()
    rows = list(pool.map(lambda row: capture(client, row), orders))
    # Measure the loopback requests only. Defer PCM analysis and file I/O.
    return (monotonic_ns() - begin) / 1e9, rows


def save_wav(filename, packets):
    with wave.open(str(filename), "wb") as file:
        file.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        for _, packet in packets:
            file.writeframesraw(packet)


@contextmanager
def overlap_vocoder(model, enabled):
    """Reuse the existing isolated worker while keeping requests in streaming mode.

    One private stream executes HiFT in submission order. Each request waits
    for its own result before sending the next prefix. Depth is bounded by
    the number of HTTP workers. The engine's graph objects have one reader.
    """
    if not enabled:
        yield
        return
    from types import MethodType, SimpleNamespace
    import torch
    from models.cosyvoice2.engine import Engine

    if model._vocoder_pool is not None or model.acoustic_stream is None:
        raise ValueError("expected a synchronous streaming engine")
    with ThreadPoolExecutor(max_workers=1, initializer=model._select_device) as pool:
        worker = SimpleNamespace(_vocoder_stream=torch.npu.Stream(device=model.device),
                                 _vocoder_pool=pool, acoustic_stream=model.acoustic_stream,
                                 _vocode_group=model._vocode_group)
        worker._vocode_ready = MethodType(Engine._vocode_ready, worker)
        submit = MethodType(Engine._submit_vocoder, worker)
        with patch.object(model, "_vocode_group", submit):
            yield


@contextmanager
def variant(cv, mode):
    from models.cosyvoice2 import engine
    old_segmenter = engine._segments
    graphs = cv.model.hift_graphs
    lead = LEADS.get(mode, 22)
    if mode in ("normal", "overlap") or mode in LEADS:
        graphs = {k: g for k, g in graphs.items() if k[0] in (1, 4) and k[1] in (lead * 2, 108, 208)}
    else:
        graphs = {k: g for k, g in graphs.items() if k[1] in (44, 64, 108, 208)}

    def segmenter(tokens, prompt, stream, hop, first=None, extra=()):
        if not stream or extra or first != 22:
            raise ValueError("expected whole-text streaming only")
        return old_segmenter(tokens, prompt, stream, hop, lead, CADENCES[mode])

    with (patch.object(engine, "_segments", segmenter),
          patch.object(cv.model, "hift_graphs", graphs),
          overlap_vocoder(cv.model, mode.startswith("overlap"))):
        yield


@contextmanager
def local_client(cv, token, width):
    from ascendvox_tts import TTSClient
    from serving.tts import TTSHTTPServer
    token.write_text(secrets.token_urlsafe(32), encoding="ascii")
    with TTSHTTPServer(cv, port=0, token_file=token, concurrency=width) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield TTSClient(f"http://127.0.0.1:{server.server_port}", token_file=token, timeout=60)
        finally:
            server.shutdown()
            thread.join()


def run(args):
    import torch
    from sdk.cosyvoice2 import CosyVoice2, use_npu_base_format

    os.umask(0o077)
    a, b = args.voices
    if a == b:
        raise ValueError("expected two voices")
    fixture = (args.kit / "examples/markets.jsonl").read_bytes()
    orders = [dict(json.loads(line), voice=(a, b)[i % 2], stream=True)
              for i, line in enumerate(fixture.splitlines())]
    if len(orders) != 8 or not all(isinstance(r["text"], str) and type(r["seed"]) is int for r in orders):
        raise ValueError("expected eight seeded, whole-text market orders")
    args.output.mkdir(mode=0o700)
    torch.set_num_threads(4)
    use_npu_base_format(args.device)
    # The unused live settings capture the partial HiFT shapes up front.
    # All requests in this process use full strings, never live text.
    opts = dict(device=args.device, precision="bf16", profile="graph", fast_decode=True,
                continuous=True, batch_wait_ms=1, max_batch=8, flow_batch_size=4,
                flow_steps=4, flow_schedule="multistep", flow_graph_precision="fp16",
                flow_graph_frames=(224, 320, 448, 832, 1088, 1792), flow_encoder_graph=True,
                prefill_graph_lengths=tuple(range(14, 26)), first_hop=22,
                hift_graph_frames=(44, 64, 108, 208), duplex_hops=(18, 28, 50, 100))
    with (CosyVoice2(args.model_dir, **opts) as cv,
          TemporaryDirectory(dir="/dev/shm") as private,
          (args.output / "measurements.jsonl").open("x") as log):
        cv.load_voice_pack(args.voice_pack, sha256=args.pack_sha256)
        if not {a, b}.issubset(cv.list_available_spks()):
            raise ValueError("missing measured voice")
        capture_leads(cv, args.modes)
        widths = {k[0] for k in cv.model.hift_graphs}
        if widths != {1, 2, 3, 4}:
            raise RuntimeError("partial graphs unavailable")
        with (local_client(cv, Path(private) / "token", args.width) as client,
              ThreadPoolExecutor(max_workers=args.width) as pool):
            seen = set()
            for number, mode in enumerate(args.modes + args.modes[::-1]):
                with variant(cv, mode):
                    if mode not in seen:
                        group(pool, client, orders)
                    cv.execution_counts(reset=True)
                    wall, streams = group(pool, client, orders * args.cycles)
                    counts = cv.execution_counts()
                metrics = list(map(analyse, streams))
                audio = sum(m["audio_s"] for m in metrics)
                if mode not in seen and args.save_audio:
                    for i, (_, _, packets) in enumerate(streams[:len(orders)]):
                        save_wav(args.output / f"{number * 100 + i:06d}.wav", packets)
                seen.add(mode)
                record = dict(index=number, mode=mode, full_input_sha256=sha256(fixture).hexdigest(),
                              width=args.width, wall_s=wall, audio_s=audio, speed=audio / wall,
                              rows=metrics, counts=counts)
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
                print("result", number, mode, len(streams), round(audio / wall, 3),
                      sum(m["stalls"] > 0 for m in metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--voice-pack", type=Path)
    parser.add_argument("--pack-sha256")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--voices", nargs=2, default=("a", "b"))
    parser.add_argument("--width", type=int, choices=(4, 6, 8), default=8)
    parser.add_argument("--cycles", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--modes", nargs="+", choices=tuple(CADENCES),
                        default=["normal", "partial", "short", "stairs"])
    parser.add_argument("--save-audio", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    required = (args.kit, args.model_dir, args.voice_pack, args.pack_sha256, args.output)
    if args.device == "cpu" and not any(required):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        packets = [(40_000_000, bytes(960) + b"\x00\x10" * 480), (90_000_000, b"\x00\x10" * 480)]
        data = analyse((0, 100_000_000, packets))
        assert data["ttfa_ms"] == 40 and data["stall_ms"] == 10 and data["first_signal_play_ms"] == 60
        print("synthetic packet measurements OK")
        return
    if not (args.device.startswith("npu:") and args.device[4:].isdecimal() and all(required)):
        parser.error("use no options or supply a kit, model, voice pack, SHA-256, output and npu:N")
    kit = args.kit.resolve(strict=True)
    wheel, = (kit / "client").glob("ascendvox_tts-*.whl")
    sys.path[:0] = [str(wheel), str(kit / "runtime/app")]
    run(args)


if __name__ == "__main__":
    main()
