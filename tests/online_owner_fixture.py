"""Registered eager owner exercising the real dispatcher with synthetic model output."""
import hashlib
import json
import time
from unittest.mock import patch

from eager_backend import One
from model_runtime import Binding
from model_shape import emit
from test_registered import new_card


class Sim:
    eos = 50257

    def __init__(self, prompts):
        self.prompts = prompts
        self.inputs = []
        self.transform = None
        self.timings = True

    def infer(self, queries):
        start = time.monotonic_ns()
        self.inputs.append([(q.lang, q.pcm[0]) for q in queries])
        rows = [dict(text=f"{q.lang} {q.pcm[0]}", tokens=[q.pcm[0]], eos=True,
                     auto_language=False, prompt=self.prompts[q.lang]) for q in queries]
        if self.transform:
            self.transform(queries, rows)
        duration = (time.monotonic_ns()-start)/1e6
        stats = dict(batch_size=len(rows), decoder_ms=round(duration, 3))
        if self.timings:
            stats.update(features_ms=0., transfer_ms=0., encoder_ms=0., output_ms=0., batch_ms=duration)
        return rows, stats


def make_owner(root, task, width, run="owner", *, tiny=False, capacity=None, wait_ms=None,
               diagnose=False, interval=None):
    snap = root / "reg" / "snap"
    snap.mkdir(parents=True)
    card = new_card(snap)
    if tiny:
        card["model_id"] = "wsp-" + "a"*64
        card["spec"]["geometry"].update(d_model=384, encoder_layers=4, decoder_layers=4,
                                        encoder_attention_heads=6, decoder_attention_heads=6,
                                        encoder_ffn_dim=1536, decoder_ffn_dim=1536, num_mel_bins=80)
    card["spec"]["prompts"]["en"] = [50258, 50259, 50360, 50364]
    ctx = Binding(card, snap, root / run, "cpu", "eager")
    if width is not None:
        ctx.configure_batch(task, width)
    if capacity is not None or wait_ms is not None:
        from serving.eager import bind_queue
        bind_queue(ctx.plan, capacity, wait_ms)
    if diagnose:
        from serving.batch_trace import bind
        bind(ctx.plan)
    if interval is not None:
        from models.whisper.greedy import bind_interval
        bind_interval(ctx.plan, interval)
    with patch("importlib.metadata.version", return_value="fixture"):
        ctx.prepare_inputs()
    ctx.run.mkdir()
    ctx.begin(ctx.run)
    ctx.loaded = dict(model_id=ctx.key, cache_key=ctx.cache_key, parameters_checked=123456,
                      probes=5, probe_sha256="b" * 64, dtype=ctx.plan["dtype"], device="cpu",
                      encoder_layers=ctx.geom.encoder_layers, decoder_layers=ctx.geom.decoder_layers,
                      projection=ctx.spec["vocab"])
    emit(ctx.run / "loaded.json", ctx.loaded)
    sim = Sim(ctx.spec["prompts"])
    return ctx, One(ctx, sim), sim


def make_manifest(root, sizes=(4, 2, 5)):
    manifest = root / "input.jsonl"
    with manifest.open("x", encoding="utf8") as stream:
        for i, n in enumerate(sizes):
            path = root / f"test{i}.pcm"
            pcm = bytes([23+i, 0]) * n
            path.write_bytes(pcm)
            row = dict(path=path.name, language="fr" if i % 2 else "en", request_id=f"fixture{i}",
                       pcm_sha256=hashlib.sha256(pcm).hexdigest())
            print(json.dumps(row), file=stream)
    return manifest
