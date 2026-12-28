"""Local, single-owner Whisper eager encoder calibration. Data-only, no model loader.

Call calibrate()/install() on the already verified Backend before serving. This
module never loads Python, tensors or libraries from a checkpoint or profile.
Quality is tested on disjoint audio using the owner's existing greedy decoder.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import re
import statistics
import sys
import time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

FORMAT = "whisper-eager-b1-fc1-813-v1"
FILE = "profile813.json"
MAX_BYTES = 8 << 20
# Fixed, recorded selection rule, not a claim about recognition quality.
RULE = dict(alpha=0.5, headroom=1.08, max_fc_relative_l2=0.03,
            max_hidden_relative_l2=0.05, layer_min_gain=0.02,
            encoder_min_gain=0.005, wins=3, order="AB BA BA AB", require_total_gain=True,
            layer_reps=8, encoder_reps=1)
_HASH = hashlib.sha256
_CLOCK = time.perf_counter_ns


def _check(cond, msg):
    if not cond:
        raise ValueError(msg)


def _canonical(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("ascii")


def _sha(value):
    return _HASH(value).hexdigest()


def _identity(value):
    return _sha(_canonical(value))


def _version(key):
    try:
        return version(key)
    except PackageNotFoundError:
        return None


def _cpu_bytes(x):
    return memoryview(x.detach().contiguous().cpu().numpy()).cast("B")


def _weights(model, t):
    """Hash live parameters even if the caller inadvertently reuses an old model_id."""
    h = _HASH()
    for name, tensor in sorted(model.state_dict().items()):
        _check(t.is_tensor(tensor) and tensor.layout == t.strided, "unsupported model state")
        h.update(_canonical([name, str(tensor.dtype), list(tensor.shape)]))
        # Bound CPU staging even for the output embedding. No pickle or disk readback.
        for part in tensor.detach().reshape(-1).split(4 << 20):
            h.update(_cpu_bytes(part.cpu().view(t.uint8)))
    return h.hexdigest()


def _libraries():
    """Digest the libraries already mapped by the eager backend. Do not dlopen anything."""
    libs = {n: set() for n in ("libascendcl.so", "libruntime.so", "libtorch_npu.so", "libascend_hal.so")}
    with open("/proc/self/maps", encoding="utf8") as source:
        for line in source:
            fields = line.split(maxsplit=5)
            if len(fields) < 6:
                continue
            p = Path(fields[5].strip())
            name = re.sub(r"(?:\.[0-9]+)+$", "", p.name)
            if name in libs:
                libs[name].add(p.resolve(strict=True))
    result = {}
    for key, paths in libs.items():
        _check(len(paths) == 1, "cannot bind active library " + key)
        with next(iter(paths)).open("rb") as stream:
            digest = _HASH()
            for block in iter(lambda: stream.read(4 << 20), b""):
                digest.update(block)
        result[key] = digest.hexdigest()
    return result


def _device(owner, device):
    t = owner.torch
    host = getattr(owner, "host", {})
    d = dict(backend=device.type, index=device.index, host=_identity(platform.node()),
             card=host.get("card"), platform=platform.platform(), machine=platform.machine(),
             threads=t.get_num_threads(), python=platform.python_version(),
             torch=str(t.__version__), transformers=_version("transformers"),
             numpy=_version("numpy"), tokenizers=_version("tokenizers"))
    if device.type == "cpu":
        d.update(cpu=t.backends.cpu.get_cpu_capability(), kernel="torch._int_mm")
        return d
    # torch_npu must already be initialized by the trusted backend.
    tn = sys.modules.get("torch_npu")
    _check(tn is not None and t.npu.current_device() == device.index, "active NPU mismatch")
    index = device.index
    prop = t.npu.get_device_properties(index)
    d.update(name=t.npu.get_device_name(index), torch_npu=_version("torch-npu"), libraries=_libraries(),
             total_bytes=int(getattr(prop, "total_memory", host.get("total_bytes") or 0)),
             physical=_identity([str(getattr(prop, "uuid", None)),
                                 [os.environ.get(k) for k in ("ASCEND_VISIBLE_DEVICES",
                                  "ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES")]]),
             cann=str(getattr(getattr(tn, "version", None), "cann", None)),
             internal_format=str(getattr(getattr(t.npu, "config", None), "allow_internal_format", None)),
             hf32=str(getattr(getattr(t.npu, "matmul", None), "allow_hf32", None)),
             kernel="npu_quantize+npu_quant_matmul/NT")
    return d


def _context(owner, binding):
    _check(type(binding) is dict and type(binding.get("model_id")) is str
           and binding["model_id"].strip(), "missing model_id")
    bound = {k: v for k, v in binding.items() if k != "calibration_sha256"}
    _check(bound.get("engine", "eager") == "eager", "eager only")
    t, model = owner.torch, owner.model
    cfg = model.config
    enc = model.get_encoder()
    _check(not model.training and not enc.training and enc is getattr(owner, "enc", enc)
           and not getattr(getattr(owner, "args", None), "short", False), "full-window eval only")
    _check(getattr(cfg, "model_type", None) == "whisper", "Whisper required")
    layers = [m.fc1 for m in enc.layers]
    shape = [int(getattr(cfg, k)) for k in ("num_mel_bins", "max_source_positions",
             "d_model", "encoder_ffn_dim", "encoder_layers", "decoder_layers",
             "encoder_attention_heads", "decoder_attention_heads")]
    mel, positions, d, f, depth = shape[:5]
    _check(len(layers) == depth and 0 < depth <= 32 and 0 < d <= 1280
           and 0 < f <= 5120 and 0 < positions <= 1500, "unsupported encoder dimensions")
    device = layers[0].weight.device
    requested = t.device(owner.device)
    _check(requested.type == device.type and requested.index in (None, device.index)
           and device.type in ("npu", "cpu"), "owner device mismatch")
    _check(owner.dtype in (t.float16, t.float32), "unsupported precision")
    if "dtype" in bound:
        _check(str(bound["dtype"]).removeprefix("torch.") == str(owner.dtype).removeprefix("torch."),
               "binding precision differs")
    if device.type == "npu":
        from models.whisper.operators import fc1_trial
        from models.whisper.shape import Shape
        geom = Shape.parse(cfg.to_dict())
        trial = fc1_trial(geom, "910B3")
        _check(trial["eligible"] and owner.dtype == t.float16,
               "NPU FC1 calibration requires a supported full-window FP16 Whisper model")
        _check(getattr(owner, "host", {}).get("card") == "910B3" and
               t.npu.is_available() and t.npu.device_count() == 1 and device.index == 0,
               "NPU calibration requires a verified single 910B3")
        tn = sys.modules.get("torch_npu")
        _check(all(callable(getattr(tn, name, None)) for name in
                   ("npu_trans_quant_param", "npu_quantize", "npu_quant_matmul")),
               "NPU quantization operators unavailable")
        _check(bound.get("runtime") and (bound.get("graph_key") or bound.get("cache_key")),
               "NPU needs trusted runtime and graph binding")
    snapshot = getattr(owner, "snapshot", {}) or {}
    if snapshot.get("model"):
        _check(snapshot["model"] == bound["model_id"], "owner model_id differs")
    if snapshot.get("weights_sha256") and "weights_sha256" in bound:
        _check(snapshot["weights_sha256"] == bound["weights_sha256"], "checkpoint mismatch")
    _check("forward" not in vars(enc) and len(set(map(id, layers))) == depth, "encoder already patched")
    for fc in layers:
        _check((type(fc) is t.nn.Linear or (device.type=='cpu' and type(fc) is __import__('eager_backend').cpu_linear_class())) and not fc.training and "forward" not in vars(fc)
               and fc.bias is not None and tuple(fc.weight.shape) == (f, d)
               and tuple(fc.bias.shape) == (f,) and fc.weight.dtype == fc.bias.dtype == owner.dtype
               and fc.weight.device == fc.bias.device == device, "unexpected FC1 ABI")
    platform_key = _device(owner, device)
    args = getattr(owner, "args", None)
    settings = dict(attention=str(getattr(cfg, "_attn_implementation", "")),
                    activation=str(getattr(cfg, "activation_function", "")),
                    vocab=cfg.vocab_size,
                    decoding=[getattr(args, k, None) for k in ("max_tokens", "check_every", "no_cache")],
                    masks=[getattr(owner, k, None) for k in ("first", "suppress", "eos")],
                    frontend=[getattr(owner.fe, k, None) for k in
                              ("sampling_rate", "feature_size", "hop_length", "n_fft", "chunk_length")])
    key = dict(format=FORMAT, code_sha256=_sha(Path(__file__).read_bytes()), binding=_identity(bound),
               contract=_identity(settings), weights=_weights(model, t), shape=shape,
               dtype=str(owner.dtype), device=platform_key, checkpoint=snapshot.get("weights_sha256"))
    return SimpleNamespace(owner=owner, t=t, enc=enc, layers=layers, device=device, key=key,
                           mel=mel, positions=positions, d=d, f=f, dtype=owner.dtype,
                           tn=sys.modules.get("torch_npu") if device.type == "npu" else None)


def _sync(ctx):
    if ctx.tn is not None:
        ctx.t.npu.synchronize()


def _samples(samples, validation, max_samples):
    def unique(rows):
        seen, out = set(), []
        for pcm, lang in rows:
            _check(type(pcm) is bytes and 0 < len(pcm) <= max_samples * 2 and len(pcm) % 2 == 0,
                   "expected nonempty mono PCM16 within one window")
            _check(type(lang) is str and lang.strip(), "explicit language required")
            code = _sha(pcm)
            if code not in seen:
                out.append((pcm, lang))
                seen.add(code)
        return out, seen
    data, training_hash = unique(samples)
    if validation is None:
        count = max(1, (len(data) + 3) // 4)
        train, test = data[:-count], data[-count:]
    else:
        train = data
        test, test_hash = unique(validation)
        _check(not training_hash.intersection(test_hash), "held-out audio overlaps calibration")
    _check(train and test, "need distinct training and held-out audio")
    return train, test


def _features(ctx, pcm):
    np = getattr(ctx.owner, "np", None)
    if np is None:
        import numpy as np
    wave = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
    ft = ctx.owner.fe([wave], sampling_rate=16000, return_tensors="pt",
                      padding="max_length", truncation=False)
    x = ft.input_features
    _check(tuple(x.shape) == (1, ctx.mel, 2 * ctx.positions), "expected full log-Mel geometry")
    return x.contiguous().to(device=ctx.device, dtype=ctx.dtype)


def _encode(ctx, x):
    if hasattr(ctx.owner, "run_encoder"):
        return ctx.owner.run_encoder(x)
    return ctx.enc(x, return_dict=True).last_hidden_state


def _collect(ctx, train):
    maxima, probes, hits = {}, {}, [0] * len(ctx.layers)
    def observe(i):
        def hook(_, args):
            x = args[0]
            _check(tuple(x.shape) == (1, ctx.positions, ctx.d) and x.dtype == ctx.dtype
                   and x.device == ctx.device and x.is_contiguous(), "noncanonical FC1 input")
            m = x.detach().view(-1, ctx.d).abs().amax(dim=0)
            maxima[i] = m if i not in maxima else ctx.t.maximum(maxima[i], m)
            if i not in probes:
                probes[i] = x.detach().clone()
            hits[i] += 1
        return hook
    with contextlib.ExitStack() as stack:
        for i, fc in enumerate(ctx.layers):
            stack.callback(fc.register_forward_pre_hook(observe(i)).remove)
        first = None
        for pcm, _ in train:
            x = _features(ctx, pcm)
            if first is None:
                first = x
            _encode(ctx, x)
        _sync(ctx)
    _check(hits == [len(train)] * len(ctx.layers), "did not observe every native FC1 once per sample")
    a = ctx.t.stack([maxima[i] for i in range(len(hits))]).float().cpu()
    _check(bool(ctx.t.isfinite(a).all()) and bool((a >= 0).all()), "non-finite activations")
    return a, probes, first

def _relative(a, ref):
    _check(a.shape == ref.shape and a.dtype == ref.dtype and a.device == ref.device,
           "candidate output ABI")
    x, y = a.float(), ref.float()
    n = float((x - y).norm().item())
    d = float(y.norm().item())
    _check(math.isfinite(n) and math.isfinite(d), "non-finite output")
    return n / max(1e-12, d)


def _bank(ctx, i, m):
    """P34 static FC1 math with new per-channel maxima and current weights only."""
    t, tn = ctx.t, ctx.tn
    fc = ctx.layers[i]
    _check(m.shape == (ctx.d,) and bool(t.isfinite(m).all()) and bool((m >= 0).all())
           and float(m.max()) > 0, "invalid maximum")
    w = fc.weight.detach().cpu().float()
    bias = fc.bias.detach().cpu().double()
    a = m.float().clamp_min(1e-5)
    scale = a.sqrt() / w.abs().amax(0).clamp_min(1e-6).sqrt()
    gain = (scale * ((a / scale).max() * RULE["headroom"] / 127)).reciprocal()
    gain = gain.clamp(1e-4, 60000).to(ctx.dtype).contiguous()
    normal = w / gain.float().unsqueeze(0)
    limit = (1 << 31) - 1 - ctx.d * 128 * 127
    step = (normal.abs().amax(1) / 127).clamp_min(1e-10)
    step = t.maximum(step, (bias.abs() / (limit - 1)).float() * 1.00001)
    ib = (bias / step.double()).round()
    _check(bool(t.isfinite(step).all()) and bool(t.isfinite(gain).all()) and
           bool((ib.abs() <= limit).all()), "non-finite/overflowing quantizer")
    ib = ib.to(t.int32)
    q = (normal / step[:, None]).round().clamp(-127, 127).to(t.int8)
    digest = _HASH()
    for x in (q, ib, gain, step):
        digest.update(_cpu_bytes(x))
    dev = ctx.device
    gain, ib = gain.to(dev), ib.to(dev)
    if tn is not None:
        mat = q.to(dev).t()
        encoded = tn.npu_trans_quant_param(step.to(dev).contiguous())
        _check(encoded.device == dev and encoded.dtype == t.int64 and tuple(encoded.shape) == (ctx.f,),
               "bad dequantization scale")
        digest.update(_cpu_bytes(encoded))

        def run(x):
            a8 = tn.npu_quantize(x.view(-1, ctx.d), gain, None, t.qint8, -1, False)
            _check(a8.device == dev and a8.dtype == t.int8 and tuple(a8.shape) == (ctx.positions, ctx.d),
                   "bad quantized FC1 input")
            z = tn.npu_quant_matmul(a8, mat, encoded, bias=ib, output_dtype=t.float16)
            _check(z.device == dev and z.dtype == t.float16 and tuple(z.shape) == (ctx.positions, ctx.f),
                   "bad quantized FC1 output")
            return z.view(1, ctx.positions, ctx.f)
    else:
        # Real CPU integer GEMM for local controls. Never use CPU times to select NPU ops.
        if not hasattr(t, "_int_mm"):
            raise NotImplementedError("missing CPU int8 mm")
        mat = q.t().contiguous()

        def run(x):
            a8 = (x.view(-1, ctx.d) * gain).round().clamp(-128, 127).to(t.int8)
            out = t._int_mm(a8, mat).add_(ib).float().mul_(step).to(ctx.dtype)
            return out.view(1, ctx.positions, ctx.f)
    return run, digest.hexdigest()


def _recoverable(exc):
    # Never retry a poisoned device, pending asynchronous failure, or allocation fault.
    msg = str(exc).lower()
    if isinstance(exc, MemoryError) or any(k in msg for k in (
            "out of memory", "device-side", "device error", "aicore", "aclrt",
            "synchronize", "timeout", "stream error", "5070", "5071", "alloc failed")):
        return False
    return isinstance(exc, (NotImplementedError, AttributeError, TypeError, ValueError)) or (
        isinstance(exc, RuntimeError) and any(k in msg for k in
        ("unsupported", "not support", "not implemented", "not available", "not compiled",
         "unavailable", "could not run", "no kernel", "shape mismatch")))


def _decision(values, threshold):
    gains = [1 - row["B"] / max(0.001, row["A"]) for row in values]
    wins = sum(v > 0 for v in gains)
    gain = statistics.median(gains)
    total = 1 - sum(row["B"] for row in values) / max(0.001, sum(row["A"] for row in values))
    return dict(median_gain=gain, total_gain=total, wins=wins,
                accepted=wins >= RULE["wins"] and min(gain, total) >= threshold)


def _measure(ctx, make, reps, threshold):
    """Synchronized blocks on the serving device. Packing and binding are outside."""
    def one(arm, count):
        with make(arm) as call:
            _sync(ctx)
            start = _CLOCK()
            for _ in range(count):
                call()
            _sync(ctx)
            return (_CLOCK() - start) / (1000.0 * count)
    for arm in "AB":
        one(arm, 2)
    values = []
    for order in RULE["order"].split():
        values.append({arm: one(arm, reps) for arm in order})
    return dict(unit="synchronized_wall_us_per_call", reps=reps, pairs=values,
                **_decision(values, threshold))


class _Retry(Exception):
    pass


class _Gate:
    """Install on one owner. A synchronous unsupported operation restarts the full encoder."""
    def __init__(self, ctx, banks):
        self.ctx, self.banks = ctx, banks
        self.entered = False
        self.saved = []
        self.info = dict(active=True, selected_layers=sorted(banks), status="int8",
                         hits=0, bypassed=0, fallback_count=0)

    def _fc(self, bank, native):
        def forward(x):
            if not self.entered:
                return native(x)
            if (x.shape != (1, self.ctx.positions, self.ctx.d) or not x.is_contiguous()
                    or x.dtype != self.ctx.dtype or x.device != self.ctx.device):
                raise _Retry("input_layout")
            try:
                v = bank(x)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                raise _Retry("operator_" + type(exc).__name__) from exc
            if (v.shape != (1, self.ctx.positions, self.ctx.f) or v.dtype != self.ctx.dtype
                    or v.device != self.ctx.device):
                raise _Retry("output_layout")
            return v
        return forward

    def _encoder(self, native):
        def forward(*args, **kwargs):
            x = args[0] if args else kwargs.get("input_features")
            ctx = self.ctx
            if not self.info["active"]:
                return native(*args, **kwargs)
            if (x is None or ctx.enc.training or ctx.t.is_grad_enabled() or
                    x.shape != (1, ctx.mel, 2 * ctx.positions) or x.device != ctx.device
                    or x.dtype != ctx.dtype):
                self.info["bypassed"] += 1
                return native(*args, **kwargs)
            _check(not self.entered, "single encoder owner required")
            self.entered = True
            try:
                result = native(*args, **kwargs)
                self.info["hits"] += 1
                return result
            except _Retry as exc:
                self.info.update(active=False, selected_layers=[], status="native",
                                 reason=str(exc), fallback_count=1)
            finally:
                self.entered = False
            # No mutated input, model state or decoder cache on this path.
            _sync(ctx)
            return native(*args, **kwargs)
        return forward

    def attach(self):
        _check(not self.saved, "already installed")
        try:
            for i, bank in self.banks.items():
                m = self.ctx.layers[i]
                _check("forward" not in vars(m), "FC1 already patched")
                m.forward = self._fc(bank, m.forward)
                self.saved.append(m)
            m = self.ctx.enc
            _check("forward" not in vars(m), "encoder already patched")
            m.forward = self._encoder(m.forward)
            self.saved.append(m)
        except BaseException:
            self.detach()
            raise

    def detach(self):
        while self.saved:
            delattr(self.saved.pop(), "forward")

    @contextlib.contextmanager
    def scoped(self):
        self.attach()
        try:
            yield
        finally:
            self.detach()

def _layers(ctx, maxima, probes):
    reports, banks = [], {}
    for i, fc in enumerate(ctx.layers):
        x = probes.pop(i)
        row = dict(index=i, op="native")
        baseline = fc(x)
        try:
            make_start = _CLOCK()
            candidate, signature = _bank(ctx, i, maxima[i])
            _sync(ctx)
            row.update(pack_ms=(_CLOCK() - make_start) / 1e6, bank_sha256=signature)
            value = candidate(x)
            row["relative_l2"] = _relative(value, baseline)
            del value

            def make(which):
                op = fc if which == "A" else candidate
                return contextlib.nullcontext(lambda: op(x))

            trial = row["timing"] = _measure(ctx, make, RULE["layer_reps"], RULE["layer_min_gain"])
            if row["relative_l2"] > RULE["max_fc_relative_l2"]:
                row["reason"] = "FC1_error"
            elif not trial["accepted"]:
                row["reason"] = "no_stable_gain"
            else:
                row["op"] = "int8"
                banks[i] = candidate
        except Exception as exc:
            if not _recoverable(exc):
                raise
            _sync(ctx)
            row["reason"] = "unavailable_" + type(exc).__name__
        reports.append(row)
        if (i+1) % 4 == 0:
            print("CALIBRATION_FC1", i+1, len(ctx.layers), "candidates", len(banks), flush=True)
    return reports, banks


def _combined(ctx, gate, features):
    @contextlib.contextmanager
    def make(which):
        guard = gate.scoped() if which == "B" else contextlib.nullcontext()
        with guard:
            yield lambda: _encode(ctx, features)
    result = _measure(ctx, make, RULE["encoder_reps"], RULE["encoder_min_gain"])
    result["candidate_hits"] = gate.info["hits"]
    result["accepted"] = bool(result["accepted"] and gate.info["active"]
                               and gate.info["hits"] == 2 + 4 * RULE["encoder_reps"])
    return result


def _infer(owner, pcm, lang):
    rows, _ = owner.infer([SimpleNamespace(pcm=pcm, lang=lang, duration=len(pcm)/32000)])
    _check(len(rows) == 1, "decoder row count")
    return rows[0]


def _observe(ctx, decode, pcm, lang):
    seen = []
    def capture(_, args, output):
        y = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
        _check(y.shape == (1, ctx.positions, ctx.d), "bad validation hidden shape")
        seen.append(y.detach().cpu().clone())
    guard = ctx.enc.register_forward_hook(capture)
    try:
        row = decode(ctx.owner, pcm, lang)
    finally:
        guard.remove()
    _sync(ctx)
    _check(len(seen) == 1, "validation must call this encoder exactly once")
    _check(type(row) is dict and type(row.get("eos")) is bool and
           type(row.get("tokens")) in (list, tuple) and
           all(type(k) is int and 0 <= k < ctx.owner.model.config.vocab_size for k in row["tokens"]),
           "decoder must return tokens and EOS")
    visible = bool(row["tokens"]) and ("text" not in row or bool(row["text"].strip()))
    answer = (tuple(row["tokens"]), row["eos"], tuple(row.get("prompt", ())), row.get("text"))
    return answer, row["eos"] and visible, seen[0]


def _validate(ctx, gate, test, decode):
    out = dict(count=len(test), compared=0, changed=0, native_incomplete=0,
               candidate_incomplete=0, nonfinite=0, max_relative_l2=0., accepted=False)
    hits = gate.info["hits"] if gate else 0
    for pcm, lang in test:
        a, good, native = _observe(ctx, decode, pcm, lang)
        out["native_incomplete"] += int(not good)
        if gate is None:
            continue
        with gate.scoped():
            b, complete, actual = _observe(ctx, decode, pcm, lang)
        out["compared"] += 1
        out["candidate_incomplete"] += int(not complete)
        out["changed"] += int(a != b)
        if not bool(ctx.t.isfinite(actual).all() and ctx.t.isfinite(native).all()):
            out["nonfinite"] += 1
        else:
            out["max_relative_l2"] = max(out["max_relative_l2"], _relative(actual, native))
    out["accepted"] = bool(gate and gate.info["active"] and gate.info["hits"]-hits == len(test)
                           and not any(out[k] for k in ("changed","native_incomplete",
                                                       "candidate_incomplete","nonfinite"))
                           and out["max_relative_l2"] <= RULE["max_hidden_relative_l2"])
    return out


def _destination(folder, create=False):
    folder = Path(folder)
    _check(not folder.is_symlink(), "profile symlink")
    if create:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        _check(not any(folder.iterdir()), "new empty profile directory required")
    return folder.resolve(strict=True) / FILE


def _publish(path, raw):
    _check(len(raw) <= MAX_BYTES, "profile too large")
    tmp = path.with_suffix(".pending")
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        _check(not path.exists(), "profile exists")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def calibrate(owner, samples, destination, binding, *, validation=None, decode=None):
    """Create a fresh data-only profile, leaving the original encoder installed.

    samples and validation contain (bytes of mono PCM16LE at 16 kHz, lang).
    decode(owner, pcm, lang) is optional trusted application code, not a profile
    field. It must run this owner's full encoder once and return tokens and EOS.
    """
    started = _CLOCK()
    _check(not hasattr(owner, "_gate813"), "uninstall before recalibrating")
    with owner.torch.inference_mode():
        ctx = _context(owner, binding)
        t_bound = _CLOCK()
        train, test = _samples(samples, validation, ctx.positions * 320)
        if decode is None:
            _check(callable(getattr(owner, "infer", None)), "need owner.infer or trusted decode callback")
            decode = _infer
        path = _destination(destination, create=True)
        print("CALIBRATION_BEGIN", len(train), len(test), flush=True)
        maxima, probes, features = _collect(ctx, train)
        print("CALIBRATION_ACTIVATIONS_READY", len(probes), flush=True)
        t_collect = _CLOCK()
        reports, banks = _layers(ctx, maxima, probes)
        t_layer = _CLOCK()
        gate = _Gate(ctx, banks) if banks else None
        combined = _combined(ctx, gate, features) if gate else None
        t_combo = _CLOCK()
        print("CALIBRATION_VALIDATE",len(test),flush=True)
        validation_result = _validate(ctx, gate, test, decode)
        status = ("no_layer_win" if not gate else
                  "candidate_unavailable" if not gate.info["active"] else
                  "heldout_rejected" if not validation_result["accepted"] else
                  "encoder_not_faster" if not combined["accepted"] else "accepted")
        selected = sorted(banks) if status == "accepted" else []
        t_done = _CLOCK()
        stats = dict(binding_ms=(t_bound-started)/1e6, collect_ms=(t_collect-t_bound)/1e6,
                     per_layer_ms=(t_layer-t_collect)/1e6, combo_ms=(t_combo-t_layer)/1e6,
                     validation_ms=(t_done-t_combo)/1e6)
        summary = dict(status=status, selected_layers=selected, proposed_layers=sorted(banks),
                       calibration_count=len(train), validation=validation_result,
                       encoder=combined, times=stats, fingerprint=_identity(ctx.key))
        doc = dict(format=FORMAT, rule=RULE, key=ctx.key, layers=reports, summary=summary,
                   maxima=maxima.tolist())
        raw = _canonical(doc)
        _publish(path, raw)
        pin = _sha(raw)
        # Same-owner use may trust the digest of the bytes just produced.
        owner._pin813 = (str(path), pin)
        return dict(summary, sha256=pin, file=FILE)


def _profile(owner, path, binding, pin):
    supplied = binding.get("calibration_sha256")
    if supplied is not None and pin is not None:
        _check(supplied == pin, "conflicting digests")
    if pin is None:
        pin = supplied
    if pin is None:
        local = getattr(owner, "_pin813", None)
        if local and local[0] == str(path):
            pin = local[1]
    _check(type(pin) is str and len(pin) == 64, "trusted calibration SHA256 required")
    _check(not path.is_symlink() and path.is_file(), "not a regular profile")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    _check(len(raw) <= MAX_BYTES and _sha(raw) == pin, "profile digest mismatch")
    doc = json.loads(raw)
    _check(_canonical(doc) == raw and doc["format"] == FORMAT and doc["rule"] == RULE, "profile version")
    return doc, pin


def _restore(ctx, doc):
    summary = doc["summary"]
    _check(_canonical(ctx.key) == _canonical(doc["key"]) and
           summary["fingerprint"] == _identity(ctx.key), "runtime, graph, device or live weights differ")
    selected = summary["selected_layers"]
    if not selected:
        return {}
    rows = doc["layers"]
    _check(summary["status"] == "accepted" and summary["encoder"]["accepted"] is True
           and summary["validation"]["accepted"] is True and summary["validation"]["compared"] > 0
           and len(rows) == len(ctx.layers) == len(doc["maxima"])
           and selected == summary["proposed_layers"] == [i for i,r in enumerate(rows) if r["op"] == "int8"],
           "missing eligibility evidence")
    banks = {}
    for i in selected:
        r = rows[i]
        _check(type(i) is int and r["index"] == i and r["timing"]["accepted"] is True
               and 0 <= r["relative_l2"] <= RULE["max_fc_relative_l2"]
               and len(doc["maxima"][i]) == ctx.d, "layer record")
        m = ctx.t.tensor(doc["maxima"][i], device="cpu", dtype=ctx.t.float32)
        bank, digest = _bank(ctx, i, m)
        _check(r["bank_sha256"] == digest, "packed bank drift")
        banks[i] = bank
    _sync(ctx)
    return banks


def uninstall(owner):
    """Restore original bound methods. Call only between orders, before new work."""
    gate = getattr(owner, "_gate813", None)
    if gate is not None:
        _check(not gate.entered, "encoder is busy")
        gate.detach()
        del owner._gate813
    return dict(active=False, status="native", selected_layers=[])


def status(owner):
    gate = getattr(owner, "_gate813", None)
    return dict(gate.info) if gate else dict(active=False, status="native", selected_layers=[])


def install(owner, destination, binding, *, expected_sha256=None):
    """Fail closed to unchanged native inference on stale profiles or unsupported kernels."""
    started = _CLOCK()
    result = uninstall(owner)
    try:
        with owner.torch.inference_mode():
            path = _destination(destination)
            doc, pin = _profile(owner, path, binding, expected_sha256)
            ctx = _context(owner, binding)
            banks = _restore(ctx, doc)
            result.update(sha256=pin, fingerprint=_identity(ctx.key))
            if banks:
                gate = _Gate(ctx, banks)
                gate.attach()
                owner._gate813 = gate
                result = gate.info
                result.update(sha256=pin, fingerprint=_identity(ctx.key))
            else:
                result["reason"] = doc["summary"]["status"]
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError, RecursionError,
            OverflowError, NotImplementedError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and not _recoverable(exc):
            raise
        uninstall(owner)
        result = dict(active=False, status="native", selected_layers=[],
                      reason=str(exc) if type(exc) is ValueError else type(exc).__name__)
    result["install_ms"] = (_CLOCK()-started)/1e6
    return result
