"""Optional per-process teacher batching for the RC3 Direct DHI resident.

Use inside the verified Direct worker, around the existing Session.invoke().
Every calibration is fitted on this owner. No weights, activations or generated
tokens are loaded from a previous session. Only an exact prior receipt can
authorize accepting a differently batched teacher.
"""
from collections import deque
from contextlib import contextmanager
import json
from pathlib import Path
from time import monotonic


class _Miss(Exception):
    """A safe return to the original unmodified fit, never a device error."""


def _prior(calibration, bound):
    from model_shape import identity

    try:
        root = calibration.parent
        receipt = json.loads((root / "result.json").read_bytes())
        prior = json.loads((root / "dhi/performance-calibration.json").read_bytes())
        stats = {key: prior[key] for key in ("algorithm", "utterances", "tokens", "parameters")}
        eligible = (bound.base == calibration and bound.profile == prior["profile"] == "fast"
                    and receipt["stage"] == "completed" and receipt["route"] == bound.route == "DHI"
                    and receipt["calibration_overlap_rows"] == 0
                    and receipt["model_id"] == prior["model_id"] == bound.key
                    and receipt["weights_sha256"] == prior["weights_sha256"] == bound.sha
                    and receipt["calibration_sha256"] == prior["inputs"] == bound.data.digest
                    and receipt["graph_key"] == prior["graph_key"] == bound.plan["graph_key"]
                    and prior["runtime_key"] == bound.ctx.cache_key
                    and receipt["calibration_key"] == prior["calibration_key"] ==
                    identity([bound.ctx.cache_key, stats])
                    and stats["algorithm"] == bound.plan["version"] and stats["utterances"] == 20
                    and set(stats["parameters"]) == {"fc1", "gain", "directions"})
    except (OSError, ValueError, TypeError, KeyError):
        raise _Miss("missing_prior") from None
    if not eligible:
        raise _Miss("different_prior")
    return stats


def _trial(original, owner, spec, inputs, width, prior, report):
    """Run each encoder pair exactly once, retaining the original fit's hooks."""
    from models.whisper import fit as native
    from registered_rank import _bindings

    t, np = owner.torch, owner.np
    encoder = owner.model.model.encoder
    if getattr(encoder, "_forward_hooks", None) or getattr(encoder, "_forward_pre_hooks", None):
        raise _Miss("external_encoder_hooks")
    forward, tokens = encoder.forward, native._tokens
    pending = deque()
    consumed = groups = 0
    seconds = 0.

    def staged_forward(features, *, return_dict):
        if not pending:
            return forward(features, return_dict=return_dict)
        expected, output, _, _ = pending[0]
        if not return_dict or not t.equal(features, expected):
            raise _Miss("changed_features")
        return output

    def grouped(engine, hidden, prompts, steps):
        nonlocal consumed, groups, seconds
        if engine is not owner or steps != 32 or len(prompts) != 2 or consumed >= len(inputs.fc1):
            raise _Miss("unexpected_teacher_call")
        start = consumed
        consumed += 2
        if pending:
            _, output, expected, rows = pending.popleft()
            if prompts != expected or hidden is not output.last_hidden_state:
                raise _Miss("changed_encoder_or_prompt")
            return rows

        # Native fit calls _tokens with valid=None. The FC1 hooks see each pair
        # once in order. Decoder Q/K/C moments only see the subsequent original
        # two-row replay, with its original padding mask and reduction order.
        before = monotonic()
        chunk = inputs.fc1[start:start+width]
        expected = [spec["prompts"][row.lang] for row in chunk]
        if len(chunk) != width or prompts != expected[:2]:
            raise _Miss("unexpected_teacher_group")
        ahead = []
        for i in range(2, width, 2):
            waves = [np.frombuffer(row.pcm, dtype="<i2").astype("float32") / 32768.
                     for row in chunk[i:i+2]]
            features = owner.fe(waves, sampling_rate=16000, return_tensors="pt").input_features
            features = features.to(device=owner.device, dtype=owner.dtype)
            ahead.append((features, encoder(features, return_dict=True)))
        states = [hidden, *(output.last_hidden_state for _, output in ahead)]
        rows = tokens(owner, t.cat(states, dim=0), expected, steps)
        for j, (features, output) in enumerate(ahead, 1):
            i = 2*j
            pending.append((features, output, expected[i:i+2], rows[i:i+2]))
        groups += 1
        seconds += monotonic()-before
        return rows[:2]

    inherited = "forward" not in vars(encoder)
    try:
        with _bindings(native, _tokens=grouped), _bindings(encoder, forward=staged_forward):
            params, stats = original(owner, spec, inputs, "fast")
    finally:
        # _bindings restores the bound callable. Restore class lookup as well.
        if inherited and "forward" in vars(encoder):
            del encoder.forward
        pending.clear()
    report.update(prefetch_and_teacher_s=seconds, groups=groups, tokens=stats["tokens"])
    if stats["tokens"] != prior["tokens"]:
        raise _Miss("token_count_changed")
    if consumed != len(inputs.fc1) or stats != prior:
        raise _Miss("different_calibration")
    return params, stats


@contextmanager
def teacher_batches(calibration, width=10):
    """Capture timing and fallback in the session receipt, outside startup_parts_s."""
    import performance
    from registered_rank import _bindings

    if width not in (4, 10, 20) or type(width) is not int:
        raise ValueError("DHI teacher width must be 4, 10 or 20")
    original = performance.fit
    report = dict(width=width, mode="not_called")

    def fit(owner, spec, inputs, profile, **kwargs):
        bound = performance.active()
        started = monotonic()
        try:
            if (profile != "fast" or kwargs or bound is None or bound.owner is not owner
                    or bound.ctx.spec is not spec or bound.data is not inputs or len(inputs.fc1) != 20
                    or owner.model.training):
                raise _Miss("not_default_dhi")
            prior = _prior(Path(calibration), bound)
            result = _trial(original, owner, spec, inputs, width, prior, report)
            report.update(mode="grouped", trial_s=monotonic()-started)
            return result
        except _Miss as exc:
            report.update(mode="original", reason=str(exc), trial_s=monotonic()-started)
        return original(owner, spec, inputs, profile, **kwargs)

    with _bindings(performance, fit=fit):
        yield report
