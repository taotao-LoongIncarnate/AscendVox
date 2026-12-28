"""Run real CPU inference, the two fitting algorithms and host weight packing.

This is an optional offline regression test for a trusted local installation.
No device, graph capture, load generator or reference transcripts are used.
The report contains hashes and counters only. It is not a calibration file.
"""
from __future__ import annotations
import argparse
import contextlib
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from model_registry import verify
from model_runtime import Binding, sdk_owner
from model_shape import identity, require, emit
from performance import Performance, verify_attention
from performance_fit import fit, _check, tensor_hash


def module(path, name):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def add(proof, *values):
    for value in values:
        proof.update(bytes.fromhex(tensor_hash(value.detach().cpu())))


def online(owner, params, item):
    """Use the actual host quantizers, plus a host attention-layout check."""
    t = owner.torch
    folder = APP / "live812/c288/engine/b2_round2/v11"
    ff = module(folder/"ffbank20.py", "cpu_ff20")
    q = module(folder/"qbank21.py", "cpu_q21")
    g = module(folder/"gqbank19.py", "cpu_gq19")
    opt = module(folder/"enc_opt.py", "cpu_online_encoder")
    from live812.fold802 import Layout
    from performance_fit import _tokens
    proof = sha256()
    positions = params["positions"]
    weights = params["mass"].tolist()
    mass = opt.Mass(t, None, t.empty(2, 1, dtype=t.half), "fa_batch_288", weights)
    # Run the exact decoder-prior constructor without loading device extensions.
    # Neither NPU kernel is called here.
    import math
    from unittest.mock import patch
    with patch.dict(sys.modules, {"torch_npu": SimpleNamespace(),
                                  "b2_fast": SimpleNamespace(FastStep=object)}):
        extra = module(folder/"extra.py", "cpu_cross_prior")
    def selected(engine, profile):
        require(engine is binding and profile=="short144", "incorrect cross owner")
        return params
    binding = SimpleNamespace(registration=SimpleNamespace(values=selected))
    decoder_prior = t.tensor(extra._decoder_log_mass(binding), dtype=t.half)
    required = t.tensor([8*math.log(v) for v in weights], dtype=t.half)
    require(t.equal(mass.bias[0, 0, 0], required) and t.equal(required / 8, decoder_prior),
            "encoder and decoder attention mass disagree")
    tables = {w:opt.Mass(t, None, t.empty(w, 1, dtype=t.half), "fa_batch_288", weights)
              for w in range(1, 17)}
    binding._encoder_opt = SimpleNamespace(index8=positions, mass8=tables)
    binding._mass9 = decoder_prior.view(1,1,1,288).expand(1,20,1,288).contiguous()
    readback = verify_attention(binding, params)
    for bad in (binding._mass9, tables[16].bias):
        v = bad[-1,-1,0,206]
        old = v.clone()
        v.add_(1.)
        try:
            verify_attention(binding, params)
        except ValueError as exc:
            require("prior" in str(exc), "unexpected failure during prior test")
        else:
            raise AssertionError("stale attention prior was accepted")
        finally:
            v.copy_(old)
    layout = Layout(mass.bias[0, 0, 0].numpy(), positions.numpy())
    for i in (1, 2):
        ids, inv, pse = layout.sub[i]
        require(len(ids)==144 and len(inv)==288 and len(pse)==144, "incorrect half-row geometry")
        require(abs(owner.np.exp(pse.astype("float64")/8).sum()-1500)<1, "half-row mass changed")
    for i, layer in enumerate(owner.model.model.decoder.layers):
        norm = layer.final_layer_norm
        add(proof, *ff.prepare_up(t, layer.fc1.weight, layer.fc1.bias, norm.weight,
                                  norm.bias, params["boost20"][i]))
        add(proof, *g.static(t, layer.fc2.weight, layer.fc2.bias, params["gain19"][i]))
        if i:
            sa = layer.self_attn
            w = t.cat([p.weight for p in (sa.q_proj, sa.k_proj, sa.v_proj)])
            b = t.cat([sa.q_proj.bias, t.zeros(1280, dtype=t.half), sa.v_proj.bias])
            norm = layer.self_attn_layer_norm
            bank = q.prepare(t, w, b, norm.weight, norm.bias, *params["q21"][i-1])
            add(proof, bank.g, bank.b, bank.w, bank.bias, bank.scale)
    # Exercise the learned positions and additive log mass on a separate warm
    # recording. This SDPA reference deliberately does not emulate NPU rounding.
    x = owner.np.frombuffer(item.pcm, dtype="<i2").astype("float32")/32768.
    mel = owner.fe([x], sampling_rate=16000, return_tensors="pt").input_features.half()
    enc = owner.model.model.encoder
    h = t.nn.functional.gelu(enc.conv2(t.nn.functional.gelu(enc.conv1(mel)))).transpose(1, 2)
    h = (h + enc.embed_positions.weight).index_select(1, positions)
    bias = (required/8).view(1, 1, 1, -1)
    for layer in enc.layers:
        h = layer(h, attention_mask=bias, layer_head_mask=None)[0]
    h = enc.layer_norm(h)
    require(h.shape==(1,288,1280) and t.isfinite(h).all(), "invalid 288-frame CPU output")
    prompt = [owner.vocab[k] for k in ("<|startoftranscript|>", "<|"+item.lang+"|>",
                                       "<|transcribe|>", "<|notimestamps|>")]
    # Seed every cross-attention call with the same prior as prefill and
    # incremental decoding. Include the first prompt and all later steps.
    seen = set()
    def cross(module, args, kwargs):
        require(kwargs.get("attention_mask") is None, "unexpected cross mask")
        seen.add(id(module))
        kwargs["attention_mask"] = decoder_prior.view(1,1,1,-1)
        return args, kwargs
    with contextlib.ExitStack() as stack:
        for layer in owner.model.model.decoder.layers:
            hook = layer.encoder_attn.register_forward_pre_hook(cross, with_kwargs=True)
            stack.callback(hook.remove)
        seq = _tokens(owner, h, [prompt], 24)
    require(len(seen)==32, "missing decoder cross-attention checks")
    return dict(ff_up=32, ff_down=32, qkv=31, projection_sha256=proof.hexdigest(),
                decoder_priors=len(seen), prior_sha256=tensor_hash(decoder_prior), readback=readback,
                host_compact_encoder_sha256=tensor_hash(h), host_tokens_sha256=identity(seq))


def offline(owner, params, work, source):
    """Check the verified parent and its actual full-size W8 and Rank19 maps."""
    import dispatch752
    import registered_rank as rr
    root = work/"parent"
    root.mkdir()
    with contextlib.ExitStack() as stack:
        old = sys.path[:]
        stack.callback(setattr, sys, "path", old)
        batch = dispatch752.rank_module(root, False)
        boot = batch.boot39
        libs = rr._libraries(boot, batch.ROOT/"transfer")
        root = root/"verified"
        boot.install(boot.p34(), libs, root)
        sys.path.insert(0, str(root))
        import prefill_opt, rank19
        opt = module(root/"engine/b2_round2/v11/enc_opt.py", "cpu_batch_encoder")
        t = owner.torch
        signature = sha256()
        for i, cal in enumerate(params["fc1"], 1):
            fc = owner.model.model.encoder.layers[i].fc1
            bank = opt.prepare(t, None, fc.weight, fc.bias, cal[None])
            add(signature, bank.w, bank.b, bank.unit, bank.gain)
        slot = SimpleNamespace(engine=owner, b=200, stats={}, t=t, penc=t.empty(0),
                               slots=[(layer,None,None) for layer in owner.model.model.decoder.layers])
        # Only the buffer descriptors are stand-ins. All 8 folded layers and
        # 60 projections are computed with the real selected checkpoint.
        def values(e, profile):
            require(e is owner and profile=="fast", "incorrect owner")
            return params
        bound = SimpleNamespace(owner=owner, sha=source, values=values,
                                result={"calibration_key":"cpu-check-only"})
        with rr._cross(owner, prefill_opt, bound):
            prefill_opt._shared_prepare(slot, None)
            owner._full200 = slot
            for part in slot.shared10.buf.values():
                add(signature, part.w, part.b, part.unit)
        require(tuple(owner.narrow19)==rank19.LAYERS and len(slot.shared10.buf)==60,
                "incomplete full-batch packing")
        return dict(fc1=30, folded_layers=list(rank19.LAYERS), kv=60, parent_libraries=len(libs),
                    projection_sha256=signature.hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registered", required=True, type=Path)
    p.add_argument("--expect-id", required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--profile", choices=["short144","fast","both"], default="both")
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    require(__debug__, "run without -O")
    root = a.run.resolve()
    card, snap = verify(a.registered, a.expect_id)
    profiles = ["short144", "fast"] if a.profile=="both" else [a.profile]
    plans = [Performance(card, snap, root, a.calibration, profile) for profile in profiles]
    require(len({i.plan["graph_key"] for i in plans})==len(plans), "profile collision")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    import torch
    from eager_backend import One
    torch.set_num_threads(4)
    ctx = Binding(card, snap, root, "cpu", "eager").prepare_inputs()
    owner = sdk_owner(ctx)
    probe = plans[0].data.warm[0]
    reference = One(ctx, owner)
    print("Full-window CPU reference", ctx.key, flush=True)
    first = reference.transcribe(probe.pcm, probe.lang)
    require(first["eos"] and first["tokens"], "reference did not emit a complete answer")
    result = dict(cpu_only=True, device_verified=False, model=ctx.key,
                  snapshot=ctx.snapshot["weights_sha256"], probe_sha256=identity(first),
                  probe_input_sha256=sha256(probe.pcm).hexdigest(), profiles={})
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for plan in plans:
            name = plan.profile
            start = time.perf_counter()
            print("Fitting", name, flush=True)
            params, stats = fit(owner, ctx.spec, plan.data, name)
            _check(params, name=="short144")
            elapsed = time.perf_counter()-start
            print("Checking host packing", name, flush=True)
            with torch.inference_mode():
                report = (online(owner, params, probe) if name=="short144" else
                          offline(owner, params, Path(tmp), plan.sha))
            result["profiles"][name] = dict(files=plan.files_only(), fit=stats, pack=report,
                    fit_seconds=elapsed, elapsed_seconds=time.perf_counter()-start)
            emit(root/(name+".json"), result["profiles"][name])
    last = reference.transcribe(probe.pcm, probe.lang)
    require(first==last, "calibration changed the original model")
    ctx.same(snap)
    result["reference_replay"] = True
    emit(root/"cpu.json", result)
    print("CPU checks passed", root/"cpu.json", flush=True)


if __name__=="__main__":
    main()
