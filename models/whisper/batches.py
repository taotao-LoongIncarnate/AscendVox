"""Whisper order hints and eager full-window batch sizing."""
from .shape import identity, require

RANK = {"en": 0, "pcm": 0, "ha": 1, "ig": 2, "yo": 2}
LIMITS = ((580-6)*320, (980-6)*320, 480000)
MAX_OFFLINE = 32
MAX_ONLINE = 20


def batch_request(task, value):
    require(task in ("online", "offline"), "invalid operation for eager batching")
    limit = MAX_ONLINE if task == "online" else MAX_OFFLINE
    if value == "auto":
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 2:
        value = int(value)
    require(type(value) is int and 1 <= value <= limit, f"batch size must be auto or 1..{limit}")
    return value


def choose_width(geom, elements, plan, task, request, available=None, cpu_cache_bytes=0):
    """Size a batch before loading the model. This heuristic is not a memory guarantee."""
    request = batch_request(task, request)
    require(plan["engine"] == "eager", "batch sizing requires eager")
    if request != "auto":
        return request, dict(reason="explicit_width")
    cpu = plan["device"] == "cpu"
    cap = 4 if cpu else (8 if task == "online" else 16)
    frames = geom.max_source_positions
    positions = plan["max_tokens"] + plan["context"]["prompt"]
    # FP16 self/cross key and value projections. Eager attention may keep
    # multiple score/softmax buffers including an intermediate FP32 buffer.
    kv = 4 * geom.decoder_layers * (positions + frames) * geom.d_model
    scores = 10 * geom.encoder_attention_heads * frames**2
    workspace = frames * (32 * geom.d_model + 8 * geom.encoder_ffn_dim) + (32 << 20)
    per_row = kv + scores + workspace
    packed = plan.get("encoder_trial",{}).get("packed_bytes",0)
    fixed = 2 * elements + (cpu_cache_bytes if cpu else 0) + (512 << 20) + packed
    evidence = dict(available_bytes=available, estimated_fixed_bytes=fixed,
                    estimated_row_bytes=per_row, policy_limit=cap)
    if type(available) is not int or available < 0:
        return 1, dict(evidence, reason="unknown_free_memory")
    room = available - available // 5 - fixed
    width = min(cap, room // per_row)
    if width < 2:
        return 1, dict(evidence, reason="limited_free_memory")
    # Only auto sizing rounds down. A short final block is never padded with other audio.
    width = 1 << (width.bit_length() - 1)
    return width, dict(evidence, reason="memory_estimate")


def bind_width(plan, request, width):
    """Record one physical owner and per-batch upper bounds in the cache identity."""
    require(plan["engine"] == "eager" and type(width) is int and 1 <= width <= MAX_OFFLINE,
            "invalid eager batch width")
    require(request == "auto" or (type(request) is int and request == width), "batch width changed")
    plan.update(batch_size=width, batch_request=request)
    for layer in ("self", "cross"):
        plan["cache"][layer][2] = width
    plan["cache"]["allocation"] = "batch_dynamic_upper_bound"
    for tensor in ("encoder_input", "encoder_output"):
        plan["graphs"][tensor][0] = width
    plan["graph_key"] = identity({k: v for k, v in plan.items() if k != "graph_key"})
