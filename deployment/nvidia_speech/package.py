"""Stage the verified Python runtime for an existing PyTorch environment."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from deployment.profiles import compose, read_layout, read_pins

SOURCES_SHA256 = "ee3330fb1617823ef20b566686c151bafb422547afbfe526192b15cb5dca56a5"

MINIMUM = set("""
ascendvox/_worker.py ascendvox/_parakeet.py ascendvox/_nemotron.py ascendvox/_canary.py
audio/_phone_decoder.py audio/_phone_encoder.py audio/telephony.py benchmarks/__init__.py
core/hardware.py core/memory/__init__.py core/paths.py core/quantization/__init__.py
deployment/field/probe.py evaluation/__init__.py evaluation/wer.py offline/__init__.py sdk/_files.py
models/transducer/__init__.py models/transducer/decoding.py
models/nemotron/__init__.py models/nemotron/streaming.py
ascendvox/__init__.py ascendvox/__main__.py ascendvox/cli.py ascendvox/registry.py
ascendvox/_diagnostics.py ascendvox/_nvidia_speech.py ascendvox/_nvidia_tasks.py ascendvox/_speech_client.py
core/__init__.py core/runtime.py core/contract.py core/batching/__init__.py core/graph/__init__.py
kernels/__init__.py models/__init__.py sdk/__init__.py
core/scheduler/__init__.py serving/__init__.py serving/admission.py serving/multipart.py
serving/speech_http.py serving/speech_queue.py serving/worker_gc.py
kernels/spectral.py kernels/temporal.py kernels/transformer.py kernels/fusion/depthwise9.asc kernels/fusion/decision.asc
kernels/fusion/gather_joint.asc kernels/fusion/lstm_gate.asc
kernels/fusion/causal9.asc kernels/fusion/decision_core.h
kernels/fusion/decision_input.asc kernels/fusion/depthwise9_core.h
audio/__init__.py audio/decode.py audio/vad.py audio/subtitles.py audio/windows.py
models/fastconformer/__init__.py models/fastconformer/adapter.py sdk/nvidia_speech.py sdk/nvidia_tuning.py
models/fastconformer/source.py models/fastconformer/frontend.py models/fastconformer/encoder.py
models/fastconformer/network.py models/fastconformer/orders.py models/fastconformer/streaming.py
models/fastconformer/huggingface.py
models/fastconformer/graphs.py models/parakeet/__init__.py models/parakeet/decoding.py models/parakeet/longform.py
models/canary/__init__.py models/canary/prompt.py models/canary/decoder.py models/canary/aggregate.py
models/canary/longform.py
""".split())


def manifest():
    path = HERE / "sources.sha256"
    pins = read_pins(path)
    if sha256(path.read_bytes()).hexdigest() != SOURCES_SHA256 or pins.keys() != MINIMUM:
        raise ValueError("unexpected NVIDIA speech source inventory")
    return pins


def selected_manifest(root, models):
    """Use just the requested SDK profiles and shared libraries for a smaller native stage."""
    from deployment.sdk_manifest import plan
    build = plan(root, {"models": models})
    if not set(build.choice["models"]) <= {"parakeet", "nemotron", "canary"}:
        raise ValueError("select NVIDIA speech models only")
    expected = {name: pin for data in build.markers.values() for name, pin in json.loads(data)["files"].items()}
    pins = {}
    for source, dest in build.files.items():
        if dest.removeprefix("ascendvox/_runtime/") != source or source not in MINIMUM:
            raise ValueError("unexpected NVIDIA speech layout")
        pins[source] = expected[dest]
    return pins


def sources(root, pins, *, models=None):
    layout = read_layout(root / "deployment/layout.json", targets=pins)
    if ((pins.keys() != MINIMUM if models is None else pins != selected_manifest(root, models))
            or any(layout.get(name) != name for name in pins)):
        raise ValueError("unexpected NVIDIA speech layout")
    selected = compose({key: (key, pin) for key, pin in pins.items()})
    output = {}
    for name, (_, pin) in sorted(selected.items()):
        path = root / name
        if (path.resolve(strict=True) != path or not path.is_file()
                or path.stat().st_size > 8 << 20 or not name.endswith((".py", ".asc", ".h"))):
            raise ValueError("invalid runtime path: " + name)
        data = path.read_bytes()
        if sha256(data).hexdigest() != pin:
            raise ValueError("runtime source mismatch: " + name)
        output[name] = data
    return output


def stage(output, *, models=None):
    pins = manifest() if models is None else selected_manifest(ROOT, models)
    files = sources(ROOT, pins, models=models)
    files["SHA256SUMS"] = "".join(pin + "  " + name + "\n" for name, pin in sorted(pins.items())).encode("ascii")
    target = output.absolute()
    if target.exists() or target.is_symlink() or target.resolve().is_relative_to(ROOT):
        raise ValueError("select a new directory outside the checkout")
    with TemporaryDirectory(dir=target.parent) as tmp:
        root = Path(tmp) / "app"
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as fp:
                fp.write(data)
        if target.exists() or target.is_symlink():
            raise ValueError("output already exists")
        root.rename(target)
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", help="comma-separated NVIDIA providers, default all")
    args = parser.parse_args()
    print("Staged verified files", stage(args.output, models=args.models))
