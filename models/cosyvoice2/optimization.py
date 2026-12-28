"""Replay one independently pinned cv2_optimize directory. No paths from JSON."""
from hashlib import sha256 as digest
from pathlib import Path

from core.graph import fingerprint
from .limits import MAX_CALIBRATION_BYTES
from .requests import decode_request
from .tuning import _hash, _keys, _verified_plan, read_regular, require


SCHEMA = "cv2-optimization-v1"
_FIELDS = ("analysis", "bundled_model", "calibration", "format", "input_id", "model_id", "npu_base_format",
           "options", "production_approved", "quality_approved", "schema", "selected", "status", "target",
           "tuning_sha256", "voice_pack_sha256", "wall_s")


def _calibration(folder, report, plan):
    info = report["calibration"]
    pins = {row["options"]["calibration_sha256"] for row in plan["results"] if row["options"]["w8a8"]}
    if info is None:
        require(not pins, "missing measured calibration")
        return None
    require(isinstance(info, dict) and _hash(info.get("sha256")), "invalid calibration receipt")
    pin = info["sha256"]
    require(not pins or pins == {pin}, "optimization calibration mismatch")
    path = folder / "calibration.safetensors"
    require(digest(read_regular(path, MAX_CALIBRATION_BYTES)).hexdigest() == pin,
            "optimization calibration changed")
    # A CPU run may have prepared scales for a later NPU experiment.
    return path if report["options"]["w8a8"] else None


def load_optimization(path, inventory, *, sha256, device, precision="auto", lexicon_sha256=None):
    """Recompute the winner and restore measured prompts before allocating the executor."""
    require(_hash(sha256), "optimization requires a trusted SHA-256")
    folder = Path(path).absolute()
    require(folder.is_dir() and folder.resolve(strict=True) == folder, "expected local optimization directory")
    raw = read_regular(folder / "optimization.json", 256 << 10)
    require(digest(raw).hexdigest() == sha256, "unexpected optimization receipt SHA-256")
    report = decode_request(raw)
    _keys(report, _FIELDS)
    require(report["schema"] == SCHEMA and report["status"] == "selected"
            and type(report["selected"]) is int and report["quality_approved"] is False
            and report["production_approved"] is False, "no usable optimization result")
    require(report["model_id"] == inventory.model_id and _hash(report["tuning_sha256"]),
            "optimization model or tuning identity mismatch")
    plan = _verified_plan(folder / "tuning.json", inventory, device=device, precision=precision,
                          sha256=report["tuning_sha256"], lexicon_sha256=lexicon_sha256)
    options = plan["results"][plan["selected"]]["options"]
    require(report["target"] == plan["target"] and report["selected"] == plan["selected"]
            and fingerprint(report["options"]) == fingerprint(options), "optimization selection mismatch")
    base_format = False
    if plan["target"]["device"].startswith("npu:"):
        from .engine import base_format_selected
        base_format = base_format_selected()
    require(report["npu_base_format"] is base_format, "optimization NPU format mismatch")
    calibration = _calibration(folder, report, plan)
    voices = {}
    pin = report["voice_pack_sha256"]
    if pin is not None:
        from .voice_pack import read_pack
        require(_hash(pin), "invalid optimization voice pack pin")
        voices = read_pack(inventory, folder / "voices.safetensors", sha256=pin)
    return dict(options), voices, calibration
