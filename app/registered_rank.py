"""Verified registered-model binding for the sealed B200/DHI worker.

Keep the public worker and its pinned calibration intact. The registered worker
loads only executable libraries from transfer/, measures fresh moments and
supplies them before the first device graph is captured. All bindings have the
lifetime of one isolated CLI process.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
import os
import sys
import time

from model_shape import require, emit
from performance_fit import LAYERS, tensor_hash

DMA_SHA = "a91e45b809de777ba692b5325ad72d43faa9f888f951f8a3947594642c1fd8ee"


@contextmanager
def _bindings(target, **changes):
    """Bind only named fields of the verified parent. Restore on all failure paths."""
    old = {k: getattr(target, k) for k in changes}
    try:
        for k, value in changes.items():
            setattr(target, k, value)
        yield
    finally:
        for k, value in old.items():
            setattr(target, k, value)


def _libraries(boot, transfer):
    hashes = dict(boot.LIBS, **{"bucket8.so": DMA_SHA})
    payload = {}
    for k, pin in hashes.items():
        path = transfer/k
        require(path.is_file() and not path.is_symlink(), "missing batch library " + k)
        payload[k] = path.read_bytes()
        require(boot.sha(payload[k]) == pin, "batch library mismatch " + k)
    return payload


def _freeze_fc1(owner, enc, bound):
    import cal39
    table = bound.values(owner, "fast")["fc1"]
    opt = owner._encoder_opt
    require(getattr(opt, "quant10", None) is None, "encoder is already calibrated")
    q = enc.StaticEncoder10(opt)
    q.amax = dict(zip(cal39.KEYS, table.unbind(), strict=True))
    require(cal39.channel_bytes(q) == table.numpy().tobytes(), "changed FC1 input order")
    q.stats.update(calibration="fresh registered model", shared_calibration_lengths=[1500, 1056, 672])
    q.freeze()
    require(not q.calibrating and not q.amax and set(q.bank) == set(cal39.KEYS)
            and (tuple(q.ops), q.first, q.end, q.alpha, q.headroom) == (("fc1",), 1, 31, .5, 1.08)
            and q.stats["banks"] == {"1500":dict(calibration_sha256=tensor_hash(table),
                                                parameters=196608000)}, "wrong registered FC1 bank")
    opt.quant10 = q
    owner.host["static10"] = owner.args.quantization10 = q.stats
    owner.sync()
    owner.acc.empty_cache()


def _fold(slot, rank, bound, directions):
    t, e = slot.t, slot.engine
    start = time.perf_counter()
    require(not hasattr(e, "narrow19") and e is bound.owner and tuple(rank.LAYERS)==LAYERS
            and rank.KV=="int8" and rank.OP=="ifa"
            and list(rank.W)==[32 if i in LAYERS else 64 for i in range(32)],
            "unexpected decoder parent or projection layout")
    with t.inference_mode():
        e.narrow19 = {i:rank.folded(t, slot.slots[i][0].encoder_attn, directions[n], rank.W[i])
                      for n,i in enumerate(LAYERS)}
    e.sync()
    proof = dict(method="registered weighted rank 32", layers=list(LAYERS), head_dim=rank.W,
                 qk_scale=.125, heads=20, weight_dtype="fp16", narrow_kv_projection=rank.KV,
                 decoder=rank.OP, calibration_sha=tensor_hash(directions), source=bound.sha,
                 materialization_s=time.perf_counter()-start, dense_root_cross_bytes=200*1200*20*64*32*2*2,
                 root_cross_bytes=200*1200*20*sum(rank.W)*2*2, B1_and_B8="original", heads_per_token=20)
    e.host["rank19"] = e.args.rank19 = proof


@contextmanager
def _cross(owner, pre, bound):
    """Quantize all folded K/V projections using this registration's own gain."""
    import cal39
    require(not hasattr(owner, "ref16") and not hasattr(owner, "_full200"),
            "prior cross projections must not survive a model change")
    params = bound.values(owner, "fast")
    gain = params["gain"]
    used = []

    def prepare(slot, tn):
        require(not used and slot.engine is owner and slot.b==200, "invalid cross owner")
        used.append(True)
        _fold(slot, pre.rank19, bound, params["directions"])
        buf = {}
        for i, k, v, _ in pre._projs10(slot):
            if i not in range(1, 31):
                continue
            for p in (k, v):
                bias = p.bias if p.bias is not None else p.weight.new_zeros(p.weight.shape[0])
                buf[id(p)] = pre._prepare_proj10(slot.t, tn, p.weight, bias, gain)
        require(len(buf)==60, "incomplete cross quantization")
        slot.shared10 = SimpleNamespace(tn=tn, gain=gain.to(slot.penc.device), buf=buf)
        slot.stats["shared10"] = dict(projects=len(buf), activation_quantizations_per_prefill=1,
                                    sha256=tensor_hash(gain), calibration=bound.result["calibration_key"],
                                    cache="fp16", eager_reference="same registered int8 KV")

    # The parent uses attribute presence to distinguish a calibrated worker.
    owner.ref16 = None
    with _bindings(pre, _shared_prepare=prepare):
        yield
    require(len(used)==1 and cal39.to_bytes(owner._full200.shared10.gain, owner.torch)
            == gain.numpy().tobytes(), "wrong registered KV gain")


@contextmanager
def _resident(boot, modules, e, bound, batch):
    """Preserve the original static, runtime, parity, DMA and capacity checks."""
    import probe39, resident37, single40, ingest37
    p = bound.values(e, "fast")
    fc = tensor_hash(p["fc1"])
    directions = tensor_hash(p["directions"])
    languages = bound.langs
    waves, parity = probe39.waves, probe39.parity

    def own_waves(size, np):
        result = waves(size, np)
        for j, row in enumerate(result):
            row.lang = languages[j % len(languages)]
        return result

    def own_parity(engine, decoder, examples):
        require(engine is e, "wrong parity owner")
        import random
        test = list(bound.data.parity)
        if bound.data.paired:
            random.Random(1217).shuffle(test)
        return parity(engine, decoder, test[:8])

    ranks = {lang:batch.RANK.get(lang, 3+i) for i, lang in enumerate(languages)}
    with ExitStack() as stack:
        # The private worker checks the *actual* expected calibration bytes
        # on every capability call. The archive and binary pins never change.
        stack.enter_context(_bindings(resident37, MODEL=bound.sha, FC1=fc, DIRECTIONS=directions))
        stack.enter_context(_bindings(modules.ops, CAL18=fc))
        stack.enter_context(_bindings(single40, MODEL=bound.sha))
        stack.enter_context(_bindings(ingest37, LANGS=languages))
        stack.enter_context(_bindings(batch, LANGS=languages, RANK=ranks))
        with _bindings(probe39, waves=own_waves, parity=own_parity, restore_fc1=_freeze_fc1,
                       inject_gain=_cross, GAIN=tensor_hash(p["gain"])):
            proof = boot.warm(e, modules, bound)
        proof.update(parity_source="local registration startup set", calibration=bound.result["calibration_key"])
        yield proof


@contextmanager
def _start(batch, bound):
    boot = batch.boot39
    require(not set(sys.modules).intersection(("torch","torch_npu","whisper_backend","whisper_models",
         "runner","serve","adaptive","extra","rank19","bucket8","enc_opt","decoder_opt","local_http",
         "prefill_opt","duplex","pipeline8","prefetch34","b2_fast","pack","host18","fast_mel",
         "whisper_bench","npu_mel","sawrapper","smallln")), "need a clean full-batch worker")
    pairs = frozenset(batch.PAIRS)
    budget = batch.private_size(tuple(batch.CROSS))
    require(type(budget) is int and budget>=0 and all(k in batch.CROSS and
            (batch.CROSS[k],s) in batch.EVIDENCE for k,s in pairs), "invalid overlap capacity")
    require(os.environ.get("FRONT17_MODE", "stream")=="stream", "unexpected frontend")
    os.environ["FRONT17_MODE"]="stream"
    bundle = (batch.ROOT/"transfer").resolve(strict=True)
    files, libs = boot.p34(), _libraries(boot, bundle)
    model_dir = bound.ctx.snap
    bound.ctx.same(model_dir)
    state = bound.run/"resident"
    state.mkdir(mode=0o700)
    root = state/"verified"
    boot.install(files, libs, root)
    sys.path[:0] = [str(root), str(root/"engine/b2_serve")]
    import serve
    spec = boot.recipe(root, model_dir, state)
    sources, asr, argv = boot.launch_args(serve, spec)
    with serve.runtime(sources, asr, state/"runtime"):
        import path46
        paths = path46.before(root, sources, asr, bundle, files, libs)
        modules = SimpleNamespace()
        boot.device(modules)
        live = boot.fingerprint(bundle)
        require(live["libs"]["bucket8.so"]==DMA_SHA, "DMA library changed")
        emit(state/"fingerprint.json", live)
        bound.prepare(dict(live=live, code=paths["native"]))
        import whisper_backend

        def init(engine, args):
            # The sealed recipe contains a legacy family string. It is never
            # used for resolution. Bind and verify the requested directory.
            bound.initialize(engine, args, whisper_backend.check_host)

        with _bindings(whisper_backend.Backend, __init__=init), _bindings(boot, MODEL=bound.sha):
            e = boot.prepare(modules, argv, files, boot.transfer(bundle/"bucket8.so"))
        try:
            require(e is bound.owner and e.snapshot["model"]==bound.key, "incorrect owner")
            e.args.model = bound.key
            with _resident(boot, modules, e, bound, batch) as proof:
                path46.after(root, bundle, paths)
                worker = boot.Resident(e, modules.ops, modules.stage, modules.rank, archive=boot.ARC,
                                       pairs=pairs, private_budget=budget)
                emit(state/"probes.json", proof)
                bound.ready(e, dict(policy="DHI", rank=32, full_width=200, graph_roots=proof["graphs"],
                                    child_widths=proof["children"], frame_bands=list(batch.CROSS)))
                yield worker
        finally:
            e.sync()


def run_registered(batch, bound, orders, started):
    run = bound.run
    run.mkdir(mode=0o700, exist_ok=False)
    output = run/"outputs"
    output.mkdir()
    os.environ.update(batch.boot39.ENV)
    batch.boot39.settings(os.environ)
    summary = dict(model=bound.key, weights_sha256=bound.sha, backend="DHI registered 910B3",
                   start_ns=started, orders=[], quality_approved=False, stopped_cleanly=False,
                   source_calibration=bound.data.digest, new_calibration=True)
    try:
        with _start(batch, bound) as model:
            acc = model.eng.acc
            acc.synchronize()
            summary["ready_ns"] = batch.clock()
            summary["ready_s"] = (summary["ready_ns"]-started)/1e9
            summary["calibration_key"] = bound.result["calibration_key"]
            for idx, path in enumerate(orders):
                bound.ctx.same(bound.ctx.snap)
                summary["orders"].append(batch.infer(model, path, "trim", output, idx, started))
            acc.synchronize()
            summary["memory_bytes"] = dict(allocated=acc.memory_allocated(), reserved=acc.memory_reserved(),
                peak_allocated=acc.max_memory_allocated(), peak_reserved=acc.max_memory_reserved(),
                free=acc.mem_get_info()[0])
        summary["stopped_cleanly"] = True
    finally:
        summary["end_ns"] = batch.clock()
        emit(run/"summary.json", summary)
    return 2 if any(o["failed"] for o in summary["orders"]) else 0
