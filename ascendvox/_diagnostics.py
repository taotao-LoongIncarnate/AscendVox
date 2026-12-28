"""Optional CPU and accelerator probes. No model loading or device work on import."""
from __future__ import annotations

from importlib import import_module, metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys


def _exercise(modules):
    """Test the interfaces used at startup. Do not load a checkpoint or request a device."""
    installed, versions = {}, {}
    checking = "imports"
    try:
        for name, dist in modules:
            checking = dist
            installed[name] = import_module(name)
            versions[dist] = metadata.version(dist)
        if "torch" in installed:
            checking = "torch CPU and NumPy bridge"
            torch, np = installed["torch"], installed["numpy"]
            x = torch.from_numpy(np.eye(2, dtype=np.float32))
            if x.device.type != "cpu" or (x @ x).tolist() != [[1., 0.], [0., 1.]]:
                raise RuntimeError("CPU matmul check failed")
        if "torchaudio" in installed:
            checking = "torchaudio resampling"
            y = installed["torchaudio"].functional.resample(x, 24000, 16000)
            if y.device.type != "cpu" or not torch.isfinite(y).all():
                raise RuntimeError("audio check failed")
        if "soundfile" in installed:
            checking = "libsndfile PCM16"
            if not installed["soundfile"].check_format("WAV", "PCM_16"):
                raise RuntimeError("WAV not supported")
        if "onnxruntime" in installed:
            checking = "ONNX Runtime CPU provider"
            if "CPUExecutionProvider" not in installed["onnxruntime"].get_available_providers():
                raise RuntimeError("CPU provider unavailable")
        if "av" in installed:
            checking = "PyAV PCM decoder"
            installed["av"].codec.Codec("pcm_s16le", "r")
        if "transformers" in installed:
            checking = "Transformers Whisper"
            getattr(installed["transformers"], "WhisperForConditionalGeneration")
        return dict(status="ok", versions=versions)
    except Exception as exc:
        # Do not copy library exception details or local paths into diagnostics.
        return dict(status="failed", component=checking, error=type(exc).__name__, versions=versions)


def probe(provider):
    if provider.missing():
        return {"status": "missing_packages"}
    env = dict(os.environ)
    env.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", CUDA_VISIBLE_DEVICES="",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    # ARM64 launchers install wheels into a private site directory. Starting
    # with -I alone would silently drop it and possibly test a different torch.
    # Use only explicit absolute entries, omit the shell's working directory
    # and don't run site hooks or discover new paths in the worker.
    cwd = Path.cwd().resolve()
    search = [p for p in sys.path if isinstance(p, str) and Path(p).is_absolute() and Path(p).resolve() != cwd]
    try:
        child = subprocess.run([sys.executable, "-I", "-B", "-S", str(Path(__file__).resolve())],
                               input=json.dumps([provider.dependencies, search]), capture_output=True,
                               env=env, text=True, timeout=180)
        if child.returncode:
            return {"status": "process_failed", "exit_code": child.returncode}
        return json.loads(child.stdout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    except (OSError, ValueError) as exc:
        return {"status": "failed", "error": type(exc).__name__}


def probe_npu():
    """Reuse the native launcher's bounded isolated worker and allowlisted report."""
    from .registry import ROOT
    script = ROOT / "deployment/field/probe.py"
    if not script.is_file() or script.resolve() != script:
        return {"status": "probe_unavailable"}
    return runpy.run_path(str(script))["probe"]()


if __name__ == "__main__":
    from contextlib import redirect_stdout
    dependencies, search = json.load(sys.stdin)
    sys.path[:] = search
    # Transformers 4.57's SDPA module actively imports torch_npu when
    # find_spec() sees it, even with torch backend autoload disabled.
    # Keep this CPU worker independent from drivers and NPU visibility.
    # The parent and the explicit arithmetic worker retain the real stack.
    sys.modules["torch_npu"] = None
    with redirect_stdout(sys.stderr):
        result = _exercise(dependencies)
    print(json.dumps(result))
