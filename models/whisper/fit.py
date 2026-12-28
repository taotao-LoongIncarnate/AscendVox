"""One-time, label-free calibration for a registered, merged Whisper Large-v3.

Use the loaded model's unmodified HF layers before capturing any graphs. The
statistics stay process local. No model or dataset is downloaded by this code.
"""
from contextlib import ExitStack
from .acoustic import _Sketch, check_plan
from .shape import require
from core.quantization import tensor_hash, fingerprints, power_of_two_gain as _boost

LAYERS = (0, 1, 2, 3, 5, 9, 11, 31)
FIT_ABI = "large-v3-native-v2"


def _basis(t, q, k, c):
    # All eigensolves are on the host in float64. A and B form dual Q/K bases.
    # Centering K within each utterance changes logits by a constant per query.
    d, u = t.linalg.eigh(k)
    require(t.isfinite(d).all() and (d[..., -1] > 0).all(), "degenerate cross keys")
    scale = t.maximum(d, d[..., -1:] * 1e-7).clamp_min(1e-12).sqrt().unsqueeze(-2)
    left = u * scale
    right = u / scale
    _, vec = t.linalg.eigh(left.transpose(-1, -2) @ q @ left)
    vec = vec[..., -32:]
    a, b = left @ vec, right @ vec
    balance = ((a * (q @ a)).sum(-2).clamp_min(1e-16) ** (-.25)).unsqueeze(-2)
    _, v = t.linalg.eigh(c)
    return t.stack((a * balance, b / balance, v[..., -32:]), dim=0).float()


def _directions(t, moments):
    output = []
    for layer in LAYERS:
        q, k, c = (moments[layer, name] for name in ("q", "k", "c"))
        output.append(_basis(t, q[0]/q[1], k[0]/k[1], c[0]/c[1]))
    return t.stack(output).contiguous()


def _shared_gain(t, model, hidden):
    # One activation gain for the original sixty K/V projections. Rank-32
    # folded weights are requantized with this same, model-specific gain.
    projections = (proj for m in model.model.decoder.layers[1:-1]
                   for proj in (m.encoder_attn.k_proj, m.encoder_attn.v_proj))
    peaks = t.stack([m.weight.detach().abs().amax(0).cpu() for m in projections])
    peaks = peaks.amax(0).float().clamp_min_(1e-6)
    a = hidden.cpu().float().clamp_min_(1e-5)
    smooth = a.sqrt()/peaks.sqrt()
    unit = (a/smooth).amax() * (1.08/127.)
    return (unit*smooth).reciprocal().clamp(1e-4, 60000.).half().contiguous()


def _tokens(owner, hidden, prompts, steps):
    """Short free-running references. Never feed a transcript or a foreign model."""
    t, m = owner.torch, owner.model
    token = t.tensor(prompts, device=hidden.device, dtype=t.long)
    rows = [list(p) for p in prompts]
    sup, first = (t.tensor(ids, device=hidden.device, dtype=t.long)
                  for ids in (owner.suppress, owner.first))
    cache = None
    alive = [True] * len(rows)
    for n in range(steps):
        out = m.model.decoder(input_ids=token, encoder_hidden_states=hidden,
                              use_cache=True, past_key_values=cache, return_dict=True)
        scores = m.proj_out(out.last_hidden_state[:, -1]).float()
        scores.index_fill_(1, sup, float("-inf"))
        if n == 0:
            scores.index_fill_(1, first, float("-inf"))
        top, token = scores.max(1, keepdim=True)
        require(t.isfinite(top).all().item(), "no finite calibration token")
        for j, value in enumerate(token.flatten().tolist()):
            alive[j] = alive[j] and value != owner.eos
            if alive[j]:
                rows[j].append(value)
        cache = out.past_key_values
        if not any(alive):
            break
    return rows


class PositionFit(_Sketch):
    """Legacy Large-v3 hooks collect the first four samples across microbatches."""

    def __init__(self, t):
        super().__init__(t, 20)
        self.take = 0
        self.parts = {}

    def observe(self, layer, name):
        def record(x):
            if not self.take:
                return
            z = self._heads(x[:self.take])
            if name != "out":
                self.parts[layer, name] = z
                return
            q, k, v = (self.parts.pop((layer, part)) for part in "qkv")
            self._accumulate(layer, q, k, v, z)
        return record

    def solve(self):
        require(self.count == 32 * 4 and not self.parts, "incomplete acoustic calibration")
        return self._solve(76)


def _check(params, online):
    import torch as t
    shapes = ({"q21": (31, 2, 1280), "boost20": (32, 1280), "gain19": (32, 5120),
               "positions": (288,), "mass": (288,)}
              if online else {"fc1": (30, 1280), "gain": (1280,),
                              "directions": (8, 3, 20, 64, 32)})
    require(set(params) == set(shapes), "missing calibration results")
    for name, value in params.items():
        require(value.device.type == "cpu" and tuple(value.shape) == shapes[name]
                and t.isfinite(value).all(), "invalid calibrated " + name)
    if online:
        check_plan(t, params["positions"], params["mass"])
        require((params["q21"][:, 0] > 0).all() and (params["boost20"] > 0).all()
                and params["gain19"].dtype==t.float16 and (params["gain19"] == 96).all(),
                "incompatible decoder quantizer")
    else:
        require((params["gain"] > 0).all() and (params["fc1"].amax(-1) > 0).all(),
                "degenerate encoder activation")


def fit(owner, spec, inputs, profile, *, batch=2):
    """Measure separate activation ranges for a short or full-batch execution."""
    t, np = owner.torch, owner.np
    model = owner.model
    require(profile in ("short144", "fast") and len(inputs.fc1) == 20 and batch in (1, 2, 4),
            "incorrect calibration profile, batch or corpus")
    online = profile == "short144"
    enc, dec = model.model.encoder, model.model.decoder
    require(not model.training and len(enc.layers) == len(dec.layers) == 32,
            "calibration requires a fresh Large-v3 evaluation model")
    moments, maxima, minima = {}, {}, {}
    valid = None

    def capture(i, what):
        def observe(x):
            value = x.detach()
            require(value.ndim == 3 and value.shape[2] == 1280,
                    "calibration layer mismatch")
            key = (i, what)
            if what == "enc":
                peak = value.abs().amax((0, 1)).cpu()
                maxima[key] = t.maximum(maxima.get(key, peak), peak)
                return
            if valid is None:
                return
            # Filter padding on the CPU, with no device-dependent dynamic shape.
            value = value.cpu().float()
            if what == "k":
                value = (value - value.mean(1, keepdim=True)).reshape(-1, 1280)
            else:
                value = value[valid]
            if what in ("q", "k", "c"):
                z = value.reshape(-1, 20, 64).transpose(0, 1).double()
                cov = z.transpose(-1, -2) @ z
                if key not in moments:
                    moments[key] = [cov, z.shape[1]]
                else:
                    moments[key][0].add_(cov)
                    moments[key][1] += z.shape[1]
            else:
                hi, lo = value.amax(0), value.amin(0)
                maxima[key] = t.maximum(maxima.get(key, hi), hi)
                minima[key] = t.minimum(minima.get(key, lo), lo)
        return observe

    with t.inference_mode(), ExitStack() as hooks:
        def before(module, observe):
            hooks.callback(module.register_forward_pre_hook(
                lambda _m, args: observe(args[0])).remove)

        def after(module, observe):
            hooks.callback(module.register_forward_hook(
                lambda _m, _a, result: observe(result)).remove)

        for i, layer in enumerate(dec.layers):
            if online:
                before(layer.fc1, capture(i, "ff"))
                if i:
                    before(layer.self_attn.q_proj, capture(i, "self"))
            elif i in LAYERS:
                after(layer.encoder_attn.q_proj, capture(i, "q"))
                after(layer.encoder_attn.k_proj, capture(i, "k"))
                before(layer.encoder_attn.out_proj, capture(i, "c"))
        if online:
            compact = PositionFit(t)
            for i, layer in enumerate(enc.layers):
                attn = layer.self_attn
                for name in "qkv":
                    after(getattr(attn, name + "_proj"), compact.observe(i, name))
                before(attn.out_proj, compact.observe(i, "out"))
        else:
            for i in range(1, 31):
                before(enc.layers[i].fc1, capture(i, "enc"))
        rows = inputs.fc1
        h_peak, tokens = None, 0
        for start in range(0, len(rows), batch):
            examples = rows[start:start+batch]
            if online:
                compact.take = max(0, min(len(examples), 4-start))
            waves = []
            for j, item in enumerate(examples, start):
                pcm = item.pcm[:32000*(1+j%4)] if online else item.pcm
                waves.append(np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.)
            features = owner.fe(waves, sampling_rate=16000, return_tensors="pt").input_features
            hidden = enc(features.to(device=owner.device, dtype=owner.dtype),
                         return_dict=True).last_hidden_state
            require(tuple(hidden.shape) == (len(examples), 1500, 1280),
                    "calibration must start from the full acoustic window")
            peak = hidden.abs().amax((0, 1)).cpu()
            h_peak = peak if h_peak is None else t.maximum(h_peak, peak)
            prompts = [spec["prompts"][item.lang] for item in examples]
            seq = _tokens(owner, hidden, prompts, 24 if online else 32)
            tokens += sum(len(r)-4 for r in seq)
            width = max(map(len, seq))
            ids = t.tensor([r + [owner.eos]*(width-len(r)) for r in seq], dtype=t.long)
            valid = t.arange(width)[None, :] < t.tensor(list(map(len, seq)))[:, None]
            dec(input_ids=ids.to(owner.device), encoder_hidden_states=hidden,
                use_cache=False, return_dict=True)
            valid = None
            del hidden, features
        require(tokens >= len(rows) and t.isfinite(h_peak).all() and h_peak.max() > 0,
                "invalid reference calibration")
        if online:
            peaks = t.stack([t.maximum(maxima[i, "ff"], -minima[i, "ff"]) for i in range(32)])
            hi, lo = (t.stack([a[i, "self"] for i in range(1, 32)]) for a in (maxima, minima))
            center = (hi + lo) / 2
            q21 = t.stack((_boost(t, (hi-lo)/2), center), dim=1)
            positions, mass = compact.solve()
            params = dict(q21=q21, boost20=_boost(t, peaks),
                          positions=positions, mass=mass,
                          # gq19's GELU affine byte kernel has a fixed scale and zero point.
                          gain19=t.full((32, 5120), 96., dtype=t.float16))
        else:
            params = dict(fc1=t.stack([maxima[i, "enc"] for i in range(1, 31)]).half(),
                          gain=_shared_gain(t, model, h_peak), directions=_directions(t, moments))
        _check(params, online)
        return params, dict(algorithm=FIT_ABI, utterances=len(rows), tokens=tokens,
                            parameters=fingerprints(params))
