"""Shared geometry checks for the engine, model-independent probes and tuner."""

SEGMENT_LIMIT = 80
SPEECH_LIMIT = 20
QWEN_LAYERS = 24
PROJECTIONS = ("qkv", "out", "ff", "down")
MAX_CALIBRATION_BYTES = 4 << 20
HIFT_BATCH_FRAMES = 1024
OVERLAP = 8


# Euler nodes chosen on the 0.5B checkpoint. See the fitted-grid experiment
# in docs/engineering-notes.md. Keep the upstream cosine path as default.
_FITTED = {
    4: (0., .054409, .178258, .561548, 1.),
    5: (0., .040985, .120353, .337868, .689442, 1.),
    6: (0., .023480, .057476, .137938, .333468, .677485, 1.),
}


# Evaluation times and coefficients calibrated with the discrete adjoint on
# four synthetic trajectories, frozen official 0.5B weights. See graphs.md.
_MULTISTEP_TIMES = (0., .0522520181, .178802728, .561440969, 1.)
MULTISTEP_WEIGHTS = (
    (.0533601629, -.0247678185, 0.),
    (.125026587, -.00966143986, .00547217038),
    (.397053226, -.0569126472, .0180177193),
    (.423308502, -.10533416, .13811238),
)


def flow_nodes(steps, schedule):
    if type(steps) is not int or not 1 <= steps <= 32:
        raise ValueError("flow_steps must be 1..32")
    if schedule == "cosine":
        return None
    if schedule == "fitted" and steps in _FITTED:
        return _FITTED[steps]
    if steps == 4 and schedule == "multistep":
        return _MULTISTEP_TIMES
    if steps == 2 and schedule in ("fsu", "fsu-mid"):
        return (0., .5 if schedule == "fsu-mid" else 1. - .5**.5, 1.)
    raise ValueError("expected cosine, fitted with 4..6 steps, multistep with 4 or fsu / fsu-mid with 2")


def stream_ends(prompt_tokens, hop, first_hop, extra_hops=()):
    """Cumulative speech tokens available to render, excluding the three-token lookahead."""
    end = first_hop or (hop + (-prompt_tokens) % hop)
    if end * 2 <= OVERLAP:
        end += ((OVERLAP // 2 - end) // hop + 1) * hop
    for size in extra_hops:
        yield end
        end += size
    step = 2 * hop
    while True:
        yield end
        end += step
        step = min(step * 2, hop * 4)


def prefill_shapes(lengths):
    """Each graph owns a full transient KV, so keep only a small set of hot exact lengths."""
    if (not isinstance(lengths, (list, tuple)) or len(lengths) > 16
            or any(type(n) is not int or not 3 <= n <= 512 for n in lengths)
            or list(lengths) != sorted(set(lengths))):
        raise ValueError("expected up to 16 increasing Qwen prefix lengths in 3..512")
    return tuple(lengths)


def hift_shapes(frames, width, *, live_frames=()):
    """HiFT is non-causal. Only exact lengths may use a captured graph."""
    if (not isinstance(frames, (tuple, list)) or len(frames) > 4
            or any(type(n) is not int or not OVERLAP < n <= 512 for n in frames)
            or list(frames) != sorted(set(frames))):
        raise ValueError("expected up to four increasing HiFT frame counts in 9..512")
    base = tuple((b, n) for b in sorted({1, width}) for n in frames if b * n <= HIFT_BATCH_FRAMES)
    if width != 4 or not live_frames:
        return base
    # Live chunks reach the same few exact sizes across users. Only these
    # lengths get graphs for the partial groups of two and three rows.
    return base + tuple((b, n) for b in (2, 3) for n in frames
                        if n in live_frames and b * n <= HIFT_BATCH_FRAMES)


# Each speech token adds two mel frames. Buckets with the same effective
# capacity cannot both be reached by a smallest-fitting lookup.
def frame_buckets(frames):
    if (not isinstance(frames, (tuple, list)) or len(frames) > 6
            or any(type(n) is not int or not 32 <= n <= 2048 for n in frames)
            or any(a // 2 >= b // 2 for a, b in zip(frames, frames[1:]))):
        raise ValueError("expected up to six sizes in 32..2048 mel frames with increasing speech token capacity")
    return tuple(frames)


def flow_widths(width, precision, fast_decode):
    """Physical acoustic widths, in dispatch order for each frame bucket."""
    if width == 4 and fast_decode and precision == "fp16":
        return (1, 2, 4)
    return (1,) if width == 1 else (1, width)


def graph_options(frames, width, precision):
    frames = frame_buckets(frames)
    if type(width) is not int or width not in (1, 2, 4, 8):
        raise ValueError("flow_batch_size must be 1, 2, 4 or 8")
    if precision not in ("fp32", "fp16"):
        raise ValueError("flow_graph_precision must be fp32 or fp16")
    if not frames and (precision != "fp32" or width != 1):
        raise ValueError("flow graph settings require flow_graph_frames")
    return frames
