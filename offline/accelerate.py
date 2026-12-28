"""Test the available eager kernels at a measured batch width and EOS interval."""
from __future__ import annotations

import math
import re

from model_shape import identity, require
from select_backend import fastest


def profiles(device, schema=4):
    """Names are immutable. No executable switches are ever read from a selection file."""
    require(device in ("cpu", "910B3"), "unsupported operator tuning device")
    require(schema == 4 or (schema in (5, 6) and device == "910B3"),
            "invalid operator grid for this device")
    decoder = "graph" if device == "910B3" else "static"
    encoders = ("fused", "packed") if device == "910B3" else ("packed",)
    modes = {"control": (None, None), decoder: (None, decoder)}
    for encoder in encoders:
        modes[encoder] = (encoder, None)
        modes[f"{encoder}-{decoder}"] = (encoder, decoder)
    if schema in (5, 6):
        modes["prefill-graph"] = (None, "prefill-graph")
        for encoder in encoders:
            modes[f"{encoder}-prefill-graph"] = (encoder, "prefill-graph")
    if schema == 6:
        # Extend the established 9 cells, preserving their order and meaning.
        for encoder in ("fused-nd", "packed-nd"):
            modes[encoder] = (encoder, None)
            for step in ("graph", "prefill-graph"):
                modes[f"{encoder}-{step}"] = (encoder, step)
        modes["cross-graph"] = (None, "cross-graph")
        for encoder in ("fused", "packed", "fused-nd", "packed-nd"):
            modes[f"{encoder}-cross-graph"] = (encoder, "cross-graph")
    return modes


def flags(mode):
    encoder, decoder = mode
    args = ["--encoder-attention", encoder] if encoder else []
    if decoder:
        args += ["--decoder-mode", decoder]
    return args


def choose(report, measured):
    """Recheck both passes against a fresh control and the original batch decision."""
    modes = profiles(report["device"], report["schema"])
    require(report["operator_candidates"] == list(modes)
            and set(measured) == set(modes), "incomplete operator sweep")
    original = report["trials"][report["selected"]]
    reference = measured["control"]
    require(original["eligible"] is True and reference["eligible"] is True
            and original["cache_key"] == reference["cache_key"]
            and original["output_sha256"] == reference["output_sha256"],
            "operator control differs from batch selection")
    n = report["repeats"]
    seen = set()
    for name in modes:
        trial = measured[name]
        if trial["eligible"] is False:
            require(trial.get("reason") in ("worker_failure", "text_or_token_mismatch"),
                    "missing operator rejection reason")
            continue
        key = trial["cache_key"]
        require(trial["eligible"] is True and trial["model_id"] == report["model_id"]
                and re.fullmatch("[a-f0-9]{64}", key) and key not in seen
                and len(trial["hot_s"]) == 2*n and len(trial["warmup_s"]) == 2
                and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in trial["warmup_s"])
                and identity(trial["decoder_work"]) == identity(original["decoder_work"]),
                "invalid operator workload, timing or runtime identity")
        seen.add(key)
    fastest(measured, "control", set(modes))  # Validate even those subsequently excluded by a margin.

    def improves(name, base):
        a, b = measured[name], measured[base]
        if not (a["eligible"] and b["eligible"]):
            return False
        first, other = a["hot_s"], b["hot_s"]
        return (all(math.fsum(first[i:i+n]) < .98*math.fsum(other[i:i+n]) for i in (0, n))
                and fastest({base: b, name: a}, base, {base, name}) == name)

    qualified = {"control": reference}
    for name, (encoder, decoder) in modes.items():
        if name != "control" and improves(name, "control"):
            # A combination has to earn both optimizations. A cheaper single change
            # wins when adding the second one helps only in one direction.
            if encoder and decoder and not (improves(name, encoder) and improves(name, decoder)):
                continue
            # Adding a prefill capture has its own cost and failure modes. It must
            # also beat step-only replay with the same encoder in both passes.
            step = f"{encoder}-graph" if encoder else "graph"
            if decoder in ("prefill-graph", "cross-graph") and not improves(name, step):
                continue
            if decoder == "cross-graph":
                prefill = f"{encoder}-prefill-graph" if encoder else "prefill-graph"
                if not improves(name, prefill):
                    continue
            if encoder and encoder.endswith("-nd"):
                # Compare to the same kernels in the default layout.
                default = encoder[:-3] + (f"-{decoder}" if decoder else "")
                if not improves(name, default):
                    continue
            qualified[name] = measured[name]
    return fastest(qualified, "control", set(qualified))


def resolve(report):
    stage = report["operators"]
    require(set(stage) == {"selected", "trials"} and stage["selected"] == choose(report, stage["trials"]),
            "operator decision differs from paired trials")
    name = stage["selected"]
    return profiles(report["device"], report["schema"])[name], stage["trials"][name]
