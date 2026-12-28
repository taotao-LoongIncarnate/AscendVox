"""Bind explicit scored SDK trials to their physical decoder work."""
import math
from dataclasses import asdict

from .plan import canonical, identity, require

INTERVALS = (1, 2, 4, 8, 16)


def bind(args, request):
    if getattr(args, "npu_layout", None) is not None:
        request["npu_layout"] = args.npu_layout
    mode = getattr(args, "accelerate_greedy", None)
    interval = getattr(args, "greedy_check_every", None)
    beam = getattr(args, "accelerate_beam", None)
    if beam is not None:
        require(mode is None and interval is None, "do not combine beam acceleration with greedy options")
        if beam == "auto":
            beam = "graph" if request["device"] == "npu" else "static"
        request["beam"] = dict(mode=beam, max_slots=1, strict=True)
        return
    if mode is None:
        require(interval is None, "use --greedy-check-every with --accelerate-greedy")
        return
    if mode == "auto":
        mode = "graph" if request["device"] == "npu" else "static"
    request["greedy"] = dict(mode=mode, check_every=4 if interval is None else interval,
                             max_slots=1, strict=True)


def key(source):
    modes = {"greedy", "beam"}.intersection(source)
    require(len(modes) <= 1, "multiple SDK acceleration modes")
    return next(iter(modes), None)


def validate(request, plan):
    if "npu_layout" in request:
        require(request["npu_layout"] == "nd" and request["provider"] == "ascendvox"
                and request["device"] == "npu" and request["compute_type"] == "float16"
                and request["workers"] == 1, "layout request requires an AscendVox FP16 NPU process")
    kind = key(request)
    if not kind:
        return
    beam = kind == "beam"
    profile = request[kind]
    require(isinstance(profile, dict) and profile.keys() == (
                {"mode", "max_slots", "strict"} if beam else {"mode", "check_every", "max_slots", "strict"})
            and profile["mode"] in ("graph", "static")
            and (beam or type(profile["check_every"]) is int and profile["check_every"] in INTERVALS)
            and profile["strict"] is True
            and type(profile["max_slots"]) is int and profile["max_slots"] == 1,
            f"invalid {kind} SDK profile")
    decode = plan["decoding"]
    if "language_detection" in plan:
        # The one-token language vote has no search state. The recognized
        # language changes one token in a constant-sized transcription prefix.
        from . import language
        prompts = list(plan["origin"]["prompts"].values())
        require(len(prompts) > 1 and all(isinstance(p, list) and len(p) == 4
                    and all(type(i) is int and 0 <= i < plan["origin"]["vocab"] for i in p)
                    and len(set(p)) == 4 and p[0] == prompts[0][0] and p[2:] == prompts[0][2:]
                    for p in prompts) and len({p[1] for p in prompts}) == len(prompts),
                "SDK acceleration with automatic language needs unique four-token multilingual prompts")
        language.validate(plan)
    require(request["provider"] == "ascendvox" and request["compute_type"] == "float16"
            and request["workers"] == 1 and request["device"] in ("npu", "cpu")
            and (profile["mode"] == "static" or request["device"] == "npu")
            and plan["workload"]["kind"] == "offline" and "long_form" not in plan
            and type(decode["beam_size"]) is int
            and (2 <= decode["beam_size"] <= 16 if beam else decode["beam_size"] == 1)
            and not decode.get("no_repeat_ngram_size") and not decode["temperature"]
            and decode["without_timestamps"] and not decode["word_timestamps"],
            f"SDK acceleration needs single-owner, single-window FP16 {kind} offline decoding")


def receipt(metrics, request, origin):
    values = asdict(metrics)
    require(values["model_id"] == origin["model_id"] and values["mode"] == request[key(request)]["mode"],
            "wrong accelerated SDK owner")
    return values


def check_placement(request, evidence, binding, plan):
    layout = "npu_layout" in request
    require(layout == ("sdk_npu_layout" in binding) == ("npu_layout" in evidence),
            "unexpected or missing SDK layout")
    if layout:
        require(request["npu_layout"] == evidence["npu_layout"] == "nd"
                and binding["sdk_npu_layout"] == dict(layout="nd", format_request="allow_internal_format=False")
                and binding["dtype"] == "float16" and binding["device"] == "910B3"
                and "encoder_trial" not in binding
                and binding["graph_key"] == identity({k:v for k,v in binding.items() if k != "graph_key"}),
                "different SDK NPU layout or graph key")
    kind = key(request)
    require(kind == key(evidence), "unrequested or missing SDK acceleration")
    if not kind:
        return
    width = plan["decoding"]["beam_size"]
    stats = evidence[kind]
    context, graphs = binding["context"], binding["graphs"]
    require(stats.keys() == {"mode", "model_id", "calls", "rows", "missing_eos", "fallbacks", "widths"}
            and stats["model_id"] == evidence["model_id"] and stats["mode"] == request[kind]["mode"]
            and stats["fallbacks"] == {} and set(stats["widths"]) in ({str(width)}, set())
            and all(type(stats[k]) is int for k in ("calls", "rows", "missing_eos"))
            and 0 <= stats["missing_eos"] <= stats["rows"] == stats["calls"] <= plan["workload"]["planned"]
            and bool(stats["widths"]) == bool(stats["calls"]), "unexpected accelerated SDK routes or calls")
    require(context["encoder"] == 1500 and context["prompt"] in (2, 4)
            and all(len(p) == context["prompt"] for p in plan["origin"]["prompts"].values())
            and context["target"] >= context["prompt"] + plan["decoding"]["max_new_tokens"]
            and graphs["encoder_output"][:2] == [1, 1500]
            and graphs["encoder_output"][-1] > 0 and graphs["encoder_output"][-1] % 64 == 0
            and type(graphs["decoder_layers"]) is int and graphs["decoder_layers"] > 0,
            "unsupported accelerated SDK binding")
    if stats["calls"]:
        row = stats["widths"][str(width)]
        extra = {}
        if kind == "beam":
            extra = {k: row.get(k) for k in ("candidate_reads", "padded_rows", "reordered_rows")}
            require(all(type(value) is int and value >= 0 for value in extra.values())
                    and type(row["steps"]) is int and extra["candidate_reads"] == stats["calls"] + row["steps"]
                    and extra["padded_rows"] <= (width-1)*row["steps"]
                    and extra["reordered_rows"] + extra["padded_rows"] <= width*row["steps"],
                    "invalid SDK beam work")
        elapsed = row["capture_ms"]
        captured = int(stats["mode"] == "graph" and row["steps"] > 0)
        expected_bytes = (4 * width * graphs["decoder_layers"] * graphs["encoder_output"][-1]
                          * (1500 + context["target"]))
        require(type(row["steps"]) is int and 0 <= row["steps"] <= stats["calls"]*plan["decoding"]["max_new_tokens"]
                and type(elapsed) in (float, int) and math.isfinite(elapsed)
                and (elapsed > 0 if captured else elapsed == 0)
                and canonical(row) == canonical(dict(
                    **extra, batch=width, frames=1500, prompt=context["prompt"], capacity=context["target"],
                    prefill_calls=stats["calls"], steps=row["steps"], captures=captured,
                    replays=row["steps"] if captured else 0, capture_ms=elapsed, kv_bytes=expected_bytes)),
                "invalid SDK decoder counters, cache size or graph evidence")


def steps(tokens, cap, interval):
    # The first prediction belongs to prefill. EOS is read after the final
    # text token, possibly followed by padding until the next host check.
    return min(cap, ((tokens + interval) // interval) * interval - 1)


def check_work(data, successful_steps, failures, plan):
    stats = data["evidence"]["greedy"]
    count = sum(failures.values())
    valid = plan["workload"]["planned"] - count
    missing = failures.get("no_eos", 0)
    actual = stats["widths"].get("1", {}).get("steps", 0)
    cap = plan["decoding"]["max_new_tokens"]
    require(valid + missing <= stats["calls"] and missing == stats["missing_eos"]
            and successful_steps + missing * cap <= actual <= successful_steps + (stats["calls"] - valid) * cap,
            "SDK decoder steps do not explain actual tokens or missing EOS")
    if not count:
        require(valid == stats["calls"] and successful_steps == actual,
                "incomplete greedy SDK trial")


def beam_counts(metrics, width):
    """Read monotone counters only. Never retain model outputs in the runtime profile."""
    slot = metrics.widths.get(str(width), {})
    return dict(calls=metrics.calls, missing_eos=metrics.missing_eos, steps=slot.get("steps", 0),
                padded_rows=slot.get("padded_rows", 0), reordered_rows=slot.get("reordered_rows", 0))


def beam_row(plan, row):
    """Check the actual search depth. Other paths can outlive the winning EOS."""
    work = row.get("beam_work")
    width = plan["decoding"]["beam_size"]
    cap = plan["decoding"]["max_new_tokens"]
    names = {"calls", "missing_eos", "steps", "padded_rows", "reordered_rows"}
    require(type(work) is dict and work.keys() == names
            and all(type(n) is int and n >= 0 for n in work.values()), "missing or invalid per-row beam counts")
    calls, depth, fault = work["calls"], work["steps"], row["error"]
    require(calls <= 1 and depth <= calls * cap and work["missing_eos"] == int(fault == "no_eos")
            and (fault != "no_eos" or depth == cap)
            and (fault != "changed_input" or calls == 0)
            and (fault is not None or calls == 1 and len(row["tokens"]) <= depth)
            and work["padded_rows"] <= (width - 1) * depth
            and work["reordered_rows"] + work["padded_rows"] <= width * depth
            and (not depth or work["reordered_rows"] + work["padded_rows"] >= width - 1),
            "impossible SDK beam history")
    return work


def check_beam(data, work, failures, plan):
    stats = data["evidence"]["beam"]
    width = plan["decoding"]["beam_size"]
    slot = stats["widths"].get(str(width), {})
    require(stats["calls"] == work["calls"]
            and stats["missing_eos"] == work["missing_eos"] == failures.get("no_eos", 0)
            and all(slot.get(k, 0) == work[k] for k in ("steps", "padded_rows", "reordered_rows")),
            "SDK beam counters disagree with per-row work")
