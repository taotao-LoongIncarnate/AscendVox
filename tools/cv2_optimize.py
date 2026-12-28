"""Prepare, analyze and benchmark one trusted local CosyVoice 2 input. Linux only."""
import argparse
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cosyvoice2.inventory import _trial_inspection, inspect_model
from models.cosyvoice2.limits import MAX_CALIBRATION_BYTES
from models.cosyvoice2.optimization import SCHEMA
from models.cosyvoice2.tuning import load_tuning, read_regular, require
from sdk.cosyvoice2 import _new_file, use_npu_base_format
from tools import cv2_calibrate, cv2_prepare, cv2_tune, cv2_voices
from tools.cv2_fetch import _install, _parent
from tools.cv2_import import _local


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid options. Use --help for usage.\n")


def parser():
    cmd = _Parser(description=__doc__, allow_abbrev=False)
    cmd.add_argument("--source", type=Path, required=True, help="full SDK model or supported derived checkpoint")
    cmd.add_argument("--input-id", help="trusted identity from cv2_prepare.py")
    cmd.add_argument("--model-dir", type=Path, help="floating training base for derived sources only")
    cmd.add_argument("--base-id", help="verified identity of the training base")
    cmd.add_argument("--component", choices=cv2_prepare._ROLES)
    cmd.add_argument("--weights-sha256", help="trusted MLX weight digest")
    cmd.add_argument("--gguf-base-bias", action="store_true",
                     help="merge the official speech bias for a reviewed partial Tinysoft export")
    cmd.add_argument("--include-speakers", action="store_true", help="copy authorized speaker table during import")
    cmd.add_argument("--output", type=Path, required=True, help="new private directory, outside the input and code")
    cmd.add_argument("--fit-w8a8", choices=["bf16", "fp16"], help="fit W8A8 from these same registered requests")
    cmd.add_argument("--fit-steps", type=int, choices=range(257), default=8, metavar="N")
    return cv2_tune.add_options(cmd)


def _save(path, value):
    data = (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    with _new_file(path) as f:
        f.write(data)
    return sha256(data).hexdigest()


def _copy(path, target, pin, limit):
    data = read_regular(path, limit)
    require(pin is not None and sha256(data).hexdigest() == pin, "unexpected source digest")
    with _new_file(target) as f:
        f.write(data)


def _check(args):
    require((args.model_dir is None) == (args.base_id is None), "provide the base directory and its ID")
    require((args.voice_pack is None) == (args.voice_pack_sha256 is None), "expected voice pack and pin")
    require((args.calibration is None) == (args.calibration_sha256 is None), "expected calibration and pin")
    require(not (args.fit_w8a8 and args.calibration), "choose one calibration source")
    require(args.fit_w8a8 or args.fit_steps == 8, "no requested fit")
    if args.device == "cpu":
        require(not args.calibration and not args.npu_base_format and args.precision in ("auto", "fp32"),
                "CPU tuning requires FP32")
    elif args.fit_w8a8 or args.calibration:
        require(args.allow_approximate and (args.fit_w8a8 is None or
                args.fit_w8a8 == ("bf16" if args.precision == "auto" else args.precision)),
                "calibration precision must match the selected Ascend target")
    require(args.device == "cpu" or args.device == "npu" or (
            args.device.startswith("npu:") and args.device[4:].isascii() and args.device[4:].isdigit()),
            "invalid device")
    rows = cv2_tune._requests(args.requests)
    require(1 <= args.workers <= min(len(rows), 32) and 1 <= args.warmup <= 5 and 2 <= args.repeat <= 20,
            "invalid workload")
    return rows


def _prepare(args, work, pins):
    derived = args.model_dir is not None
    model = work / "model" if derived else args.source
    source = cv2_prepare.prepare(args.source, output=model if derived else None, model_dir=args.model_dir,
                                 base_id=args.base_id, component=args.component, input_id=args.input_id,
                                 weights_sha256=args.weights_sha256, trusted_frontends=pins,
                                 include_speakers=args.include_speakers, analyze=not derived,
                                 gguf_base_bias=args.gguf_base_bias)
    report = cv2_prepare.prepare(model, input_id=source["model_id"], trusted_frontends=pins,
                                 analyze=True) if derived else source
    require(report["validation"] == "components_reloaded", "incomplete analysis")
    inventory = inspect_model(model, trusted_frontends=pins)
    require(inventory.model_id == source["model_id"], "model changed after analysis")
    args.model_dir = inventory.root
    kind = source["source_format"] if args.gguf_base_bias else source["format"]
    return inventory, dict(format=kind, input_id=source["input_id"],
                           model_id=inventory.model_id, bundled_model=derived, analysis=report["analysis"])


def _prompts(args, work, inventory, pins, rows):
    dest = work / "voices.safetensors"
    if args.voices is not None:
        pack = cv2_voices.prepare(inventory.root, args.voices, dest, trusted_frontends=pins)
        require(pack["model_id"] == inventory.model_id, "wrong speaker pack")
        args.voices, args.voice_pack, args.voice_pack_sha256 = None, dest, pack["sha256"]
    elif args.voice_pack is not None:
        from models.cosyvoice2.voice_pack import MAX_BYTES, read_pack
        read_pack(inventory, args.voice_pack, sha256=args.voice_pack_sha256)
        _copy(args.voice_pack, dest, args.voice_pack_sha256, MAX_BYTES)
        args.voice_pack = dest
    # Reject missing registrations and incompatible request modes before
    # fitting, allocating the device or capturing any graph.
    cv2_calibrate._registered(inventory, rows, args.voice_pack, args.voice_pack_sha256)


def _calibrate(args, work, inventory, pins, rows):
    dest = work / "calibration.safetensors"
    if args.fit_w8a8:
        fitted = cv2_calibrate.calibrate(
            inventory.root, None, dest, precision=args.fit_w8a8, steps=args.fit_steps,
            trusted_frontends=pins, _requests=rows, voice_pack=args.voice_pack,
            voice_pack_sha256=args.voice_pack_sha256, lexicon=args.lexicon, lexicon_sha256=args.lexicon_sha256)
        require(fitted["model_id"] == inventory.model_id, "wrong calibration model")
        if args.device != "cpu":
            args.calibration, args.calibration_sha256 = dest, fitted["sha256"]
        return {k: fitted[k] for k in ("sha256", "precision", "calibration_id", "rows", "segments", "observed_tokens")}
    if args.calibration is not None:
        _copy(args.calibration, dest, args.calibration_sha256, MAX_CALIBRATION_BYTES)
        args.calibration = dest
        return dict(sha256=args.calibration_sha256)
    return None


def _run(args, work, progress):
    from models.cosyvoice2.pronunciation import optional_lexicon
    rows = _check(args)
    dictionary = optional_lexicon(args.lexicon, args.lexicon_sha256)
    if dictionary:
        args.lexicon_sha256 = dictionary.sha256
    pins = {key: value for key, value in (("campplus.onnx", args.campplus_sha256),
                                          ("speech_tokenizer_v2.onnx", args.speech_tokenizer_sha256))
            if value is not None}
    # One inventory per model for import, prompt preparation and all trials.
    # Re-read the complete selected model outside this context before publication.
    with _trial_inspection():
        progress("model")
        inv, result = _prepare(args, work, pins)
        progress("voices")
        _prompts(args, work, inv, pins, rows)
        progress("calibration")
        calibration = _calibrate(args, work, inv, pins, rows)
        progress("measurement")
        if args.npu_base_format:
            use_npu_base_format(args.device)
        measured, plan = cv2_tune._trials(args, rows)
        require(measured == inv, "model changed before measurement")
    require(plan["model_id"] == inv.model_id, "model changed between import and tuning")
    path = work / "tuning.json"
    pin = _save(path, plan)
    choice = plan["selected"]
    progress("verification")
    selected = None
    if choice is not None:
        selected = load_tuning(path, inv, device=args.device, precision=args.precision, sha256=pin,
                               lexicon_sha256=args.lexicon_sha256)
        require(selected == plan["results"][choice]["options"], "replayed selection changed")
    else:
        require(sha256(read_regular(path, 256 << 10)).hexdigest() == pin, "rejected plan changed")
    if calibration:
        require(sha256(read_regular(work / "calibration.safetensors", MAX_CALIBRATION_BYTES)).hexdigest()
                == calibration["sha256"], "calibration changed")
    if args.voice_pack:
        from models.cosyvoice2.voice_pack import read_pack
        read_pack(inv, args.voice_pack, sha256=args.voice_pack_sha256)
    inv.verify()
    result.update(schema=SCHEMA, status="selected" if selected is not None else "no_candidate",
                  target=plan["target"], tuning_sha256=pin, voice_pack_sha256=args.voice_pack_sha256,
                  npu_base_format=args.npu_base_format, calibration=calibration, selected=choice,
                  options=selected, quality_approved=False, production_approved=False)
    return result


def optimize(opts, progress=lambda stage: None):
    """Atomically publish a new, private, auditable result. Never update the source."""
    args = copy(opts)
    target = _local(args.output)
    roots = [ROOT, _local(args.source)]
    if args.model_dir is not None:
        roots.append(_local(args.model_dir))
    require(not os.path.lexists(target) and target.parent.is_dir()
            and not any(target.is_relative_to(p if p.is_dir() else p.parent) for p in roots),
            "unsafe optimization destination")
    start = perf_counter()
    with _parent(target) as parent, tempfile.TemporaryDirectory(dir=target.parent) as td:
        work = Path(td) / "bundle"
        work.mkdir(mode=0o700)
        result = _run(args, work, progress)
        result["wall_s"] = perf_counter() - start
        receipt = _save(work / "optimization.json", result)
        progress("publish")
        require(sha256(read_regular(work / "optimization.json", 256 << 10)).hexdigest() == receipt,
                "optimization receipt changed")
        require(os.path.samestat(os.fstat(parent), target.parent.stat()), "changed output parent")
        fd = os.open(td, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            _install(fd, work.name, parent, target.name)
        finally:
            os.close(fd)
    return dict(status=result["status"], sha256=receipt, model_id=result["model_id"],
                tuning_sha256=result["tuning_sha256"], selected=result["selected"],
                quality_approved=False, production_approved=False)


def main(argv=None):
    args = parser().parse_args(argv)
    stage = "preflight"

    def progress(value):
        nonlocal stage
        stage = value

    try:
        result = optimize(args, progress)
    except Exception:
        print(json.dumps(dict(error="optimization_failed", stage=stage)), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["selected"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
