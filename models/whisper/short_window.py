"""Explicit, model-local compressed acoustic geometries for short speech.

The logical window remains 30 s. Short NPU DFT and convolution need
only a silent margin beyond the last valid sample. Keep this
experimental geometry out of automatic selection and the normal full path.
"""
import hashlib
import math
import re
import struct

from . import acoustic
from .shape import canonical, decode, identity, require

# Fixed policies and historical profiles retain their original 288 rows.
FRAMES = 288
FIT_SCHEMAS = {288: "whisper-c288-v1", 256: "whisper-c256-v1"}
REPRESENTATIVES = FRAMES - acoustic.PREFIX - acoustic.SUFFIX
MIN_SAMPLES, MAX_SAMPLES = 16000, 64000
DFT_FRAMES = 448


def uses_short_dft(plan):
    return (plan.get("eager_frontend") == "npu-dft"
            and plan.get("short_window", {}).get("npu_dft_frames") == DFT_FRAMES)


def convolution_positions(positions):
    # After at most 64000 samples, Mel frames >= 402 have the same normalized
    # silence. Two k3,p1 convolutions at s1,s2 read [2*i-2,2*i+2]. Preserve
    # both physical boundaries. Absolute positional embeddings remain unchanged.
    result = positions.clone()
    result[acoustic.PREFIX:-acoustic.SUFFIX] = acoustic.PREFIX
    result[-acoustic.SUFFIX:] -= acoustic.WINDOW - DFT_FRAMES // 2
    return result


UNIFORM = "stratified_left_center_v1"
GRADED = "graded_5_2_v1"
FITTED = "position_fit4_v1"


def graded_positions():
    """Stratify more finely near the last convolution boundary, without a teacher."""
    # Round sqrt((m-n)^2 * j^5 / n^5) to the nearest integer, ties up.
    # Each cell always owns at least one position. Integer arithmetic makes the
    # profile and the graph key portable across host math libraries.
    n, m = REPRESENTATIVES, acoustic.INTERIOR
    den = n**5
    edges = []
    for j in range(n, -1, -1):
        num = (m-n)**2 * j**5
        k = math.isqrt(num//den)
        edges.append(m-j-k-int(4*num >= (2*k+1)**2 * den))
    return [((a+b-1)//2, b-a) for a, b in zip(edges, edges[1:])]


def representatives(rows):
    require(type(rows) is int and rows in FIT_SCHEMAS, "unsupported short encoder width")
    return rows - acoustic.PREFIX - acoustic.SUFFIX


def fit_record(positions, mass, model_id, calibration_sha256):
    """Keep only the variable interior. Both physical boundaries are fixed."""
    interior = slice(acoustic.PREFIX, -acoustic.SUFFIX)
    rows = len(positions)
    require(rows in FIT_SCHEMAS and len(mass) == rows, "unexpected fitted encoder geometry")
    return dict(schema=FIT_SCHEMAS[rows], method=FITTED, teacher_rows=4, model_id=model_id,
                calibration_sha256=calibration_sha256, positions=positions[interior], mass=mass[interior])


def _validate(record, model_id):
    require(isinstance(record, dict) and set(record) ==
            {"schema", "method", "teacher_rows", "model_id", "calibration_sha256", "positions", "mass"}
            and record["method"] == FITTED
            and type(record["teacher_rows"]) is int and record["teacher_rows"] == 4
            and record["model_id"] == model_id and isinstance(record["calibration_sha256"], str)
            and re.fullmatch("[0-9a-f]{64}", record["calibration_sha256"]),
            "short profile belongs to another model or schema")
    indexes, weights = record["positions"], record["mass"]
    require(isinstance(indexes, list) and isinstance(weights, list)
            and len(indexes) == len(weights)
            and len(indexes) + acoustic.PREFIX + acoustic.SUFFIX in FIT_SCHEMAS
            and all(type(x) is int and acoustic.PREFIX <= x < acoustic.WINDOW-acoustic.SUFFIX for x in indexes)
            and all(x < y for x, y in zip(indexes, indexes[1:]))
            and all(type(x) is float and .05 < x < 256 and struct.unpack("<f",struct.pack("<f",x))[0] == x
                    for x in weights) and abs(math.fsum(weights)-acoustic.INTERIOR) < .001,
            "invalid calibrated short-window positions or attention mass")
    rows = len(indexes) + acoustic.PREFIX + acoustic.SUFFIX
    # Preserve existing file hashes, including the original C256 pilot.
    require(record["schema"] == FIT_SCHEMAS[rows]
            or (rows == 256 and record["schema"] == "whisper-c256-lab-v1"),
            "short profile schema and position count differ")


def load_profile(path, pin, model_id):
    require(path and not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= 16384,
            "provide a regular short-profile.json")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, "short profile SHA256 mismatch")
    profile = decode(data)
    _validate(profile, model_id)
    require(data == canonical(profile)+b"\n", "noncanonical short profile")
    return profile


def options(parser):
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--short-positions", choices=("uniform", "graded"),
                        help="use fixed strata or a denser tail for short-graph")
    from pathlib import Path
    choice.add_argument("--short-profile", type=Path, help="model-specific short-profile.json from prepare-short")
    parser.add_argument("--short-profile-sha256", help="trusted SHA256 of the file")


def selection(args, model_id):
    path = getattr(args, "short_profile", None)
    pin = getattr(args, "short_profile_sha256", None)
    mode = getattr(args, "short_positions", None)
    require((path is None) == (pin is None), "use --short-profile and --short-profile-sha256 together")
    require(not (path or mode) or getattr(args, "encoder_attention", None) == "short-graph",
            "short-window position options require --encoder-attention short-graph")
    if path is not None:
        return load_profile(path, pin, model_id)
    return GRADED if mode == "graded" else None


def specification(profile=None):
    method = UNIFORM if profile is None else GRADED if profile == GRADED else FITTED
    details = {}
    rows = FRAMES
    if method == FITTED:
        rows = len(profile["positions"]) + acoustic.PREFIX + acoustic.SUFFIX
        details.update(profile=profile, profile_sha256=hashlib.sha256(canonical(profile)+b"\n").hexdigest())
    return dict(**details, method=method, source=acoustic.WINDOW, rows=rows,
                prefix=acoustic.PREFIX, suffix=acoustic.SUFFIX, representatives=representatives(rows),
                log_mass="fp32_log_then_fp16", min_samples=MIN_SAMPLES, max_samples=MAX_SAMPLES,
                npu_dft_frames=DFT_FRAMES, experimental=True)


def _geometry(plan, frames):
    c, g = plan["context"], plan["graphs"]
    require(plan["device"] == "910B3" and plan["engine"] == "eager" and plan["dtype"] == "float16"
            and c["utterance_frames"] == g["encoder_input"][-1] == 3000
            and c["encoder"] == g["encoder_output"][1] == plan["cache"]["cross"][-2] == frames,
            "compressed encoder requires matching registered 910B3 FP16 geometry")


REPEAT_GUARD = "periodic_suffix_20_v1"


def bind(plan, profile=None, *, repeat_guard=False):
    _geometry(plan, acoustic.WINDOW)
    if profile is not None and profile != GRADED:
        _validate(profile, plan["model_id"])
    require(not any(k in plan for k in ("encoder_trial", "decoder_trial", "short_window")),
            "choose the short window before installing the encoder and decoder")
    window = specification(profile)
    plan["context"]["encoder"] = window["rows"]
    plan["graphs"]["encoder_output"][1] = window["rows"]
    plan["cache"]["cross"][-2] = window["rows"]
    plan["short_window"] = window
    if repeat_guard:
        plan["short_repeat_guard"] = REPEAT_GUARD
    plan["graph_key"] = identity({k:v for k,v in plan.items() if k != "graph_key"})


def check_short_window(plan):
    window = plan.get("short_window", {})
    require(plan.get("short_repeat_guard",REPEAT_GUARD) == REPEAT_GUARD,
            "unexpected short-window repetition control")
    profile = window.get("profile")
    if profile is not None:
        _validate(profile, plan["model_id"])
    elif window.get("method") == GRADED:
        profile = GRADED
    expected = specification(profile)
    _geometry(plan, expected["rows"])
    require(identity(window) == identity(expected),
            "unexpected acoustic compression plan")


def short_tensors(torch, plan):
    check_short_window(plan)
    window = plan["short_window"]
    if window["method"] == UNIFORM:
        positions, mass = acoustic.uniform_positions(torch, REPRESENTATIVES)
    else:
        if window["method"] == GRADED:
            offsets, weights = zip(*graded_positions())
        else:
            profile = window["profile"]
            offsets = [i-acoustic.PREFIX for i in profile["positions"]]
            weights = profile["mass"]
        positions, mass = acoustic._plan(torch, torch.tensor(offsets, dtype=torch.long, device="cpu"),
                                         torch.tensor(weights, dtype=torch.float32, device="cpu"))
    return positions.contiguous(), mass.log().to(dtype=torch.float16).contiguous()


def check_samples(count):
    require(MIN_SAMPLES <= count <= MAX_SAMPLES,
            "short-graph expects 1 to 4 seconds of speech per row, use fused-graph for other durations")
