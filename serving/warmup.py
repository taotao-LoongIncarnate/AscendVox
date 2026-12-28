"""Startup-only exercise of each eager width. Never enqueue or score synthetic traffic."""
from __future__ import annotations

from models.whisper.batches import MAX_ONLINE
from models.whisper.shape import identity, require

POLICY = "silence_all_widths_v1"
SAMPLES = 16000


def samples(plan):
    return plan.get("short_window", {}).get("min_samples", SAMPLES)


def bind(plan, enabled):
    if not enabled:
        return
    require(plan["engine"] == "eager", "online warmup requires plain eager")
    plan["online_warmup"] = POLICY
    plan["graph_key"] = identity({k:v for k,v in plan.items() if k != "graph_key"})


def verify(evidence):
    """Validate the separate startup clock at ready and again at shutdown."""
    plan = evidence["execution_plan"]
    if "online_warmup" not in plan:
        require("warmup" not in evidence, "unexpected online warmup")
        return
    info = evidence.get("warmup")
    width = plan.get("batch_size", 1)
    require(plan["engine"] == "eager" and plan["online_warmup"] == POLICY
            and type(width) is int and 1 <= width <= MAX_ONLINE and type(info) is dict,
            "unconfirmed online warmup")
    start, end = info.get("begin_ns"), info.get("end_ns")
    rows = width * (width + 1) // 2
    require(all(type(x) is int for x in (start, end, evidence["ready_ns"], evidence["start_ns"]))
            and 0 < evidence["start_ns"] <= start < end <= evidence["ready_ns"]
            and info.get("language") == plan["languages"][0]
            and type(info.get("samples_per_row")) is int and info["samples_per_row"] == samples(plan)
            and type(info.get("calls")) is int and info["calls"] == rows
            and type(info.get("eos_rows")) is int and 0 <= info["eos_rows"] <= rows
            and identity(info.get("physical_widths")) == identity({str(i):1 for i in range(1,width+1)}),
            "incomplete online warmup or invalid startup clock")
    from models.whisper.encoder_attention import validate_work
    validate_work(plan, info)
    return info
