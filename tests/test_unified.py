"""Interfaces used by both installations. No model weights or framework imports."""
from dataclasses import replace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ascendvox as av
from core.contract import Candidate, ModelRef, Request, TaskRequest
from core.runtime import Runtime, Unsupported
from kernels import Catalog
from models.cosyvoice2.adapter import CosyVoice2Adapter, Synthesis, catalog
from models.whisper.adapter import registered
from sdk import Client


def run(*args):
    return subprocess.run([sys.executable, "-B", "-S", *args], text=True, capture_output=True,
                          cwd=ROOT, timeout=30)


class TestDiscovery(unittest.TestCase):
    def test_no_framework_or_device_on_discovery(self):
        child = run("-c", """
import sys
import ascendvox as av
assert not ({'core', 'sdk', 'models', 'audio'} & sys.modules.keys())
paths = sys.path[:]
assert {row['family'] for row in av.list_models()} == {'whisper', 'cosyvoice2', 'parakeet', 'nemotron', 'canary'}
assert sys.path == paths
assert not ({'core', 'sdk', 'kernels', 'tools', 'audio', 'models.whisper.adapter', 'models.cosyvoice2.adapter',
             'torch', 'torch_npu', 'transformers', 'onnxruntime', 'av', 'numpy', 'torchaudio',
             'models.cosyvoice2.engine', 'faster_whisper', 'sdk.cosyvoice2', 'sdk.nvidia_speech',
             'models.transducer.decoding', 'models.canary.decoder', 'sentencepiece'} & sys.modules.keys())
""")
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_sdk_discovery_leaves_the_host_application_namespace_untouched(self):
        from deployment.sdk_manifest import plan
        with tempfile.TemporaryDirectory() as folder:
            bundle = plan(ROOT, {"models": "whisper,cosyvoice2,parakeet,nemotron,canary"})
            for src, name in bundle.files.items():
                dest = Path(folder) / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / src, dest)
            for name, data in bundle.markers.items():
                dest = Path(folder) / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            child = run("-c", """
import sys, types
sys.path.insert(0, sys.argv[1])
paths = sys.path[:]
foreign = types.ModuleType('models')
sys.modules['models'] = foreign
import ascendvox
assert len(ascendvox.list_models()) == 5
assert sys.path == paths
assert sys.modules['models'] is foreign
assert not ({'sdk', 'core', 'models.whisper', 'models.cosyvoice2'} & sys.modules.keys())
try:
    ascendvox.open_whisper('unused')
except ascendvox.Unavailable as error:
    assert "another 'models'" in str(error)
else:
    raise AssertionError("collision not rejected")
assert sys.path == paths
""", folder)
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_cli_has_an_honest_dependency_report(self):
        child = run("-m", "ascendvox", "doctor")
        self.assertEqual(child.returncode, 1, child.stderr)
        result = json.loads(child.stdout)
        self.assertFalse(result["device_verified"] or result["dependencies_present"])
        self.assertTrue(all("torch" in m["missing_packages"] for m in result["models"]))

    def test_probe_missing_deps_skips_imports_and_never_reports_device_verification(self):
        child = run("-m", "ascendvox", "doctor", "cosyvoice2", "--probe")
        self.assertEqual(child.returncode, 1, child.stderr)
        result = json.loads(child.stdout)
        self.assertFalse(result["device_verified"])
        self.assertEqual(result["models"][0]["cpu_probe"], {"status": "missing_packages"})

    def test_cpu_probe_does_not_expose_exception_text_or_ignore_child_failures(self):
        from ascendvox._diagnostics import _exercise, probe
        provider = av.Provider("test", {("test", "single"): "run"}, (), str, dict)
        self.assertEqual(_exercise([]), {"status": "ok", "versions": {}})
        with patch("ascendvox._diagnostics.import_module", side_effect=OSError("private_path")):
            self.assertEqual(_exercise([("foo", "Foo")]), dict(status="failed", component="Foo",
                                                               error="OSError", versions={}))
        with patch("ascendvox._diagnostics.subprocess.run") as worker:
            worker.return_value.returncode = -6
            self.assertEqual(probe(provider), {"status": "process_failed", "exit_code": -6})
            worker.side_effect = subprocess.TimeoutExpired("diagnostics", 180)
            self.assertEqual(probe(provider), {"status": "timeout"})

    def test_npu_check_is_explicit_and_requires_verified_arithmetic_on_one_card(self):
        from ascendvox.cli import main
        from ascendvox._diagnostics import probe_npu
        evidence = dict(status="pass", fp16_matmul=True, device_count=1)
        with patch("ascendvox._diagnostics.runpy.run_path", return_value={"probe": lambda: evidence}) as worker:
            self.assertEqual(probe_npu(), evidence)
            self.assertEqual(Path(worker.call_args.args[0]), ROOT / "deployment/field/probe.py")
        with patch.object(av.Provider, "missing", return_value=()), \
                patch("ascendvox._diagnostics.probe_npu") as worker:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["doctor", "whisper"]), 0)
            worker.assert_not_called()
            for edit in ({}, {"device_count": True}, {"device_count": 2}, {"status": "timeout"},
                         {"fp16_matmul": False}, {"fp16_matmul": 1}):
                worker.return_value = {**evidence, **edit}
                data = io.StringIO()
                with self.subTest(edit=edit), redirect_stdout(data):
                    self.assertEqual(main(["doctor", "cosyvoice2", "--npu"]), int(bool(edit)))
                    self.assertIs(json.loads(data.getvalue())["device_verified"], not edit)

    def test_probe_uses_private_wheel_location_without_importing_into_the_parent(self):
        from ascendvox._diagnostics import probe
        provider = av.Provider("test", {("test", "single"): "run"}, (("avfixture", "avfixture"),), str, dict)
        with tempfile.TemporaryDirectory() as folder:
            site = Path(folder).resolve()
            (site / "torch_npu.py").write_text("raise ImportError('This synthetic driver cannot load')\n")
            (site / "avfixture.py").write_text(
                "import sys, importlib.util\nassert sys.flags.isolated and sys.flags.no_site\n"
                "if importlib.util.find_spec('torch_npu') is not None:\n    import torch_npu\n")
            metadata = site / "avfixture-42.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: avfixture\nVersion: 42\n")
            with patch.object(sys, "path", [str(site), *sys.path]):
                import importlib.util
                self.assertFalse(provider.missing())
                self.assertIsNotNone(importlib.util.find_spec("torch_npu"))
                self.assertEqual(probe(provider), {"status": "ok", "versions": {"avfixture": "42"}})
                self.assertIsNotNone(importlib.util.find_spec("torch_npu"))
                self.assertNotIn("avfixture", sys.modules)

    def test_probe_avoids_implicit_current_directory_and_relative_paths(self):
        from ascendvox._diagnostics import probe
        provider = av.Provider("test", {("test", "single"): "run"}, (), str, dict)
        with patch.object(sys, "path", ["", ".", "local", str(Path.cwd()), "/safe/dist"]), \
                patch("ascendvox._diagnostics.subprocess.run") as worker:
            worker.return_value = SimpleNamespace(returncode=0, stdout='{"status": "ok"}')
            probe(provider)
            self.assertEqual(json.loads(worker.call_args.kwargs["input"])[1], ["/safe/dist"])

    def test_catalog_routes_cannot_be_changed_by_a_caller(self):
        routes = {("classify", "single"): "predict"}
        deps = [["example", "example"]]
        provider = av.Provider("probe", routes, deps, str, dict)
        routes.clear()
        deps[0].clear()
        api = av.Registry().register(provider)
        self.assertEqual(api.open("probe", "original", task="classify"), "original")
        self.assertEqual(provider.dependencies, (("example", "example"),))
        with self.assertRaises(TypeError):
            provider.routes["detect", "batch"] = "predict"
        with self.assertRaises(ValueError):
            av.Registry().register(replace(provider, dependencies=(("pkg.child", "pkg"),)))
        with self.assertRaises(TypeError):
            av.registry().get("whisper").routes["synthesize", "single"] = "transcribe"
        with self.assertRaises(av.Unavailable):
            av.registry().get("whisper", task="synthesize")

    def test_foreign_packages_never_used(self):
        child = run("-c", """
import sys, types, ascendvox
sys.modules['models'] = types.ModuleType('models')
ascendvox.list_models()
""")
        self.assertNotEqual(child.returncode, 0)
        self.assertIn("another 'models'", child.stderr)

    def test_specific_tool_argv(self):
        for command, option in (("whisper fetch", "--download"), ("cosyvoice2 verify", "--model-dir"),
                                ("cosyvoice2 fetch", "--source"), ("cosyvoice2 serve", "--concurrency")):
            with self.subTest(command=command):
                child = run("-m", "ascendvox", *command.split(), "--help")
                self.assertEqual(child.returncode, 0, child.stderr)
                self.assertIn(option, child.stdout)

    def test_cli_rejects_before_open(self):
        for args in (("inspect", "whisper", ".", "--analyze"),
                     ("synthesize", ".", "--text", "x", "--prompt-wav", "a", "--output", "b"),
                     ("transcribe", ".", "a", "--device", "cpu", "--compute-type", "q3"),
                     ("doctor", "unknown")):
            child = run("-m", "ascendvox", *args)
            self.assertEqual(child.returncode, 2)
            self.assertNotIn("Traceback", child.stderr)

    def test_application_owned_providers(self):
        api = av.Registry()
        provider = av.Provider("probe", {("classify", "single"): "predict"}, (),
                               lambda path: ("loaded", path), lambda path: {"checked": path})
        api.register(provider)
        self.assertEqual(api.open("probe", "local", task="classify"), ("loaded", "local"))
        self.assertEqual(api.inspect("probe", "local"), {"checked": "local"})
        with self.assertRaises(ValueError):
            api.register(provider)
        for rows in ({("classify", "fast"): "predict"}, {("?", "single"): "go"}, {"wrong": "go"}):
            with self.assertRaises(ValueError):
                av.Registry().register(replace(provider, routes=rows))
        with self.assertRaises(av.Unavailable):
            av.registry().get("probe")
        with self.assertRaises(av.Unavailable):
            av.open_model("whisper", "x", task="synthesize")
        with self.assertRaises(av.Unavailable):
            av.open_model("whisper", "x", profile="fast")
        with self.assertRaises(av.Unavailable):
            av.open_model("cosyvoice2", "x", mode="stream")
        with self.assertRaises(av.Unavailable):
            av.open_model("cosyvoice2", "x", task="transcribe")

    def test_registration_cannot_be_reinterpreted(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "model.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "registration includes"):
                av.inspect_model("whisper", folder, metadata_root=folder)

    def test_prepare_does_not_guess_an_input_identity_or_overwrite_a_registration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "registered ID"):
                av.inspect_model("whisper", root, expected_id="any")
            with self.assertRaisesRegex(ValueError, "digest"):
                av.prepare_model("whisper", root, weights_sha256="a" * 64)
            (root / "model.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "already registered"):
                av.prepare_model("whisper", root, output=root / "other")
            self.assertFalse((root / "other").exists())
            with patch("models.cosyvoice2.inventory.inspect_model", return_value=SimpleNamespace(model_id="first")):
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    av.inspect_model("cosyvoice2", root, expected_id="second", analyze=True)

    def test_prepare_reopens_the_registered_snapshot_and_native_derived_import_stays_read_only(self):
        with patch("models.whisper.registry.register", return_value=dict(model_id="test", root="/new/test")) as write, \
                patch("models.whisper.registry.verify") as verify:
            result = av.prepare_model("whisper", "input", output="out", expected_id="test")
            write.assert_called_once_with("input", "out", expected=None, expected_id="test")
            verify.assert_called_once_with(Path("/new/test"), expected_id="test")
        self.assertTrue(result["weights_verified"])
        self.assertFalse(result["device_verified"])
        with patch("tools.cv2_prepare.prepare", return_value=dict(validation="source_metadata", status="identified")) as identify:
            source = av.prepare_model("cosyvoice2", "derived.gguf")
            identify.assert_called_once_with("derived.gguf", output=None)
            self.assertFalse(source["weights_verified"] or source["device_verified"])

    def test_prepare_option_sets_are_model_owned(self):
        for family, accepted, rejected in (("whisper", "--ct2-tokenizer", "--gguf-base-bias"),
                                           ("cosyvoice2", "--gguf-base-bias", "--ct2-tokenizer")):
            help_text = run("-m", "ascendvox", "prepare", family, "--help")
            self.assertEqual(help_text.returncode, 0, help_text.stderr)
            self.assertIn(accepted, help_text.stdout)
            self.assertNotIn(rejected, help_text.stdout)
            self.assertEqual(run("-m", "ascendvox", "prepare", family, ".", rejected).returncode, 2)
        provider = av.Provider("demo", {("caption", "single"): "decode"}, (), str, dict)
        with self.assertRaises(av.Unavailable):
            av.Registry().register(provider).prepare("demo", "x")
        with self.assertRaises(ValueError):
            av.Registry().register(replace(provider, prepare_arguments=str))
        with self.assertRaises(ValueError):
            av.Registry().register(replace(provider, prepare=2))

    def test_task_specific_loader_is_optional_and_called_only_for_a_valid_route(self):
        routes = {("identify", "single"): "probe", ("detect", "stream"): "probe"}
        open_task = MagicMock(return_value="stream worker")
        provider = av.Provider("probe", routes, (), str, dict, open_task=open_task)
        api = av.Registry().register(provider)
        self.assertEqual(api.open("probe", "source"), "source")
        with self.assertRaises(av.Unavailable):
            api.open("probe", "source", task="identify", mode="stream")
        open_task.assert_not_called()
        result = api.open("probe", "source", task="detect", mode="stream", device="cpu")
        self.assertEqual(result, "stream worker")
        open_task.assert_called_once_with("source", task="detect", mode="stream", device="cpu")
        with self.assertRaises(ValueError):
            av.Registry().register(replace(provider, open_task=1))


class Classifier:
    """Minimal example of two tasks sharing one operation, with no core changes."""
    family = "probe"
    capabilities = {"predict": ("eager",)}
    routes = {("classify", "single"): "predict", ("detect", "single"): "predict",
              ("detect", "batch"): "predict"}

    def candidates(self, request, payload):
        return (Candidate("eager"),)

    def invoke(self, plan, payload):
        return plan.request.task, payload


class TestRoutes(unittest.TestCase):
    def setUp(self):
        self.ref = ModelRef("probe", "id", "source", "frontend", "cpu", "fp32")
        self.api = Client(Runtime(Catalog()).register(Classifier()))

    def test_unsupported_routes_and_foreign_tasks(self):
        self.assertEqual(self.api.run_task(self.ref, "classify", 5), ("classify", 5))
        self.assertEqual(self.api.describe()["probe"]["tasks"]["detect"]["batch"], "predict")
        with self.assertRaises(Unsupported):
            self.api.run_task(self.ref, "classify", 5, mode="stream")
        with self.assertRaises(Unsupported):
            self.api.runtime.run(TaskRequest(self.ref, "predict", task="transcribe", mode="single"), 5)
        with self.assertRaises(ValueError):
            Request(self.ref, "../../escape")
        adapter = Classifier()
        adapter.routes = {("classify", "single"): "undeclared"}
        with self.assertRaises(ValueError):
            Runtime(Catalog()).register(adapter)

    def test_graph_keys_bind_task_usage_and_active_owner(self):
        def key(ref, task="detect", mode="single", width=1):
            return self.api.plan_task(ref, task, None, mode=mode, width=width).graph_key
        keys = {key(self.ref), key(self.ref, mode="batch"), key(self.ref, task="classify"),
                key(self.ref, width=2)}
        self.assertEqual(len(keys), 4)
        for field in ("model_id", "weights", "config", "calibration", "device", "precision"):
            changed = key(replace(self.ref, **{field: "other"}))
            self.assertNotIn(changed, keys)
            keys.add(changed)
        self.assertEqual(key(self.ref), key(replace(self.ref)))

    def test_precision_is_bound_to_loaded_whisper(self):
        ctx = SimpleNamespace(card={"model_id": "m", "spec": {}, "tensor_schema_sha256": "t",
                                    "files": {"model.safetensors": "w", "tokenizer.json": "t"}},
                              plan={"device": "cpu", "dtype": "float32"})
        self.assertEqual(registered(ctx).precision, "fp32")
        ctx.plan["dtype"] = "float16"
        self.assertEqual(registered(ctx).precision, "fp16")

    def test_two_real_adapters_can_be_planned_without_loading_torch(self):
        ref = replace(self.ref, family="cosyvoice2")
        engine = SimpleNamespace(model=ref, max_batch=1, profile="eager", reason="CPU only",
                                 run=lambda payload, stream: (payload.mode, stream))
        runtime = Runtime(catalog("cpu", "fp32", 1, False)).register(CosyVoice2Adapter(ref, engine))
        api = Client(runtime)
        from models.whisper.adapter import WhisperAdapter
        runtime.register(WhisperAdapter(None))
        self.assertEqual(runtime.request_for(replace(ref, family="whisper"), "transcribe", "stream").operation,
                         "online")
        job = Synthesis("hello", None, "zero_shot", 42)
        legacy = api.plan(ref, "offline", job)
        self.assertEqual(legacy, api.plan_task(ref, "synthesize", job))
        self.assertEqual(legacy.profile, "eager")
        self.assertTrue(any("CPU only" in row for row in legacy.rejected))
        self.assertEqual(api.run_task(ref, "synthesize", job, mode="stream"), ("zero_shot", True))
        self.assertEqual(api.offline(ref, job), ("zero_shot", False))
        vc = replace(job, mode="vc")
        self.assertNotEqual(legacy.graph_key, api.plan(ref, "offline", vc).graph_key)
        self.assertEqual(api.run_task(ref, "voice_conversion", vc), ("vc", False))
        with self.assertRaises(Unsupported):
            api.run_task(ref, "synthesize", vc)
        with self.assertRaises(Unsupported):
            api.run_task(ref, "synthesize", job, profile="graph")
        with self.assertRaises(Unsupported):
            api.run_task(replace(ref, weights="swapped"), "synthesize", job)
        with self.assertRaises(Unsupported):
            api.run_task(ref, "synthesize", job, width=8)


class TestOutputs(unittest.TestCase):
    @patch("ascendvox.open_model")
    def test_generator_drained_before_owner_close(self, opener):
        owner = opener.return_value.__enter__.return_value
        owner._ctx.plan = {"engine": "eager"}
        owner.calibration = {"status": "active", "hits": 2}
        def segments():
            opener.return_value.__exit__.assert_not_called()
            yield SimpleNamespace(text=" hi")
        owner.transcribe.return_value = segments(), "details"
        result = av.transcribe("folder", "audio.wav")
        self.assertEqual((result.text, result.info, result.execution.counts), ("hi", "details", {"hits": 2}))
        opener.return_value.__exit__.assert_called_once()

    @patch("ascendvox.open_model")
    def test_error_closes_stream_and_releases_owner(self, opener):
        owner = opener.return_value.__enter__.return_value
        chunks = MagicMock()
        chunks.__iter__.side_effect = ValueError("bad stream")
        owner.synthesize.return_value = chunks
        with self.assertRaisesRegex(ValueError, "bad stream"):
            av.synthesize("folder", "hi")
        chunks.close.assert_called_once()
        opener.return_value.__exit__.assert_called_once()

    def test_wav_publication_is_no_clobber(self):
        execution = av.Execution("cosyvoice2", "id", "cpu", "fp32", "eager", "CPU", "none")
        with self.assertRaises(ValueError):
            av.Speech(b"1", 24000, execution)
        speech = av.Speech(bytes(20), 24000, execution)
        with tempfile.TemporaryDirectory() as folder:
            path = speech.save(Path(folder) / "sample.wav")
            with wave.open(str(path), "rb") as audio:
                self.assertEqual((audio.getframerate(), audio.getnframes(), audio.getsampwidth()), (24000, 10, 2))
            with self.assertRaises(FileExistsError):
                speech.save(path)
            self.assertEqual(list(Path(folder).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
