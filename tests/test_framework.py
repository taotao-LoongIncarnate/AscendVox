"""Run from a source tree, or pass --stage PATH to exercise only a rebuilt runtime."""
import ast
from collections import deque
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
STAGED = "--stage" in sys.argv
if STAGED:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
APP = ROOT / "app"
PACKAGES = APP if STAGED else ROOT
sys.path[:0] = [str(PACKAGES), str(APP), str(ROOT / "tools")]
import test_registered as fixtures
from core.batching import chunked, order
from core.contract import Candidate, Need, ModelRef, Request
from core.graph import Slots, eviction_key, warm_plan
from core.memory import check_reserve, verify_planes
from core.runtime import Unsupported
from core.scheduler import take_ready
from kernels import Catalog, Kernel
from models.whisper.adapter import Work, registered
from models.whisper.operators import catalog, requirements, LIVE
from sdk import Client, Runtime
from sdk.whisper import Backend, fixed
from serving.admission import admit
from offline.ingest import ingest
from evaluation.wer import words, distance


class Probe:
    """Independent test-only adapter. Real integer sample processing, no speech claims."""
    family = "probe"
    capabilities = {"offline": ("paired", "scalar"), "online": ("scalar",),
                    "transcribe": ("scalar",)}

    def candidates(self, request, samples):
        scalar = Candidate("scalar")
        if request.operation != "offline":
            return (scalar,)
        need = Need("abs_sum", (len(samples),), request.width)
        return (Candidate("paired", (need,)), scalar)

    def invoke(self, plan, samples):
        if plan.profile == "paired":
            return sum(abs(x) + abs(y) for x, y in zip(samples[::2], samples[1::2], strict=True))
        return sum(map(abs, samples))


class Contracts(unittest.TestCase):
    def test_accelerator_probe_rejects_wrong_placement_shape_dtype_and_incomplete_values(self):
        from deployment.field import probe
        self.assertEqual(Path(probe.__file__).resolve(), PACKAGES / "deployment/field/probe.py")
        path = str(APP / "kit/app/fullserve157")
        with patch.object(sys, "path", [path, *sys.path]):
            from _full157 import whisper_backend as backend

        class Input:
            def __matmul__(self, other):
                events.append("matmul")
                return output

        class Readback:
            device = NS(type="cpu")
            dtype = "fp16"
            shape = (32, 32)

            def __eq__(self, value):
                return NS(all=lambda: all(x == value for x in values))

        def ones(shape, *, dtype, device):
            self.assertEqual((shape, dtype, device), ((32, 32), "fp16", target + ":0"))
            return Input()

        for target, card in (("npu", "910B3"), ("cuda", "L20")):
            acc = NS(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda _: card,
                     set_device=lambda k: self.assertEqual(k, 0), synchronize=lambda: events.append("sync"),
                     get_device_properties=lambda _: NS(total_memory=4 << 30))
            torch = NS(float16="fp16", ones=ones, inference_mode=nullcontext, __version__="fixture", **{target: acc})
            with patch.dict(sys.modules, {"torch": torch, "torch_npu": NS()}), patch.object(
                    backend, "version", return_value="fixture"):
                for bad in (None, "last", "truncated", "dtype", "host_shape", "placement", "ordinal"):
                    events, values, cpu = [], [32] * 1024, Readback()
                    output = NS(shape=(32, 32), dtype="fp16", device=NS(type=target, index=0),
                                cpu=lambda: events.append("cpu") or cpu)
                    if bad == "last":
                        values[-1] = 31
                    elif bad == "truncated":
                        output.shape = (1, 1)
                    elif bad == "host_shape":
                        cpu.shape = (1, 1)
                    elif bad == "dtype":
                        output.dtype = "fp32"
                    elif bad == "placement":
                        output.device.type = "cpu"
                    elif bad == "ordinal":
                        output.device.index = 1
                    with self.subTest(device=target, fault=bad):
                        if bad:
                            with self.assertRaisesRegex(RuntimeError, "FP16 matmul"):
                                backend.check_host(card)
                        else:
                            self.assertEqual(backend.check_host(card)["device"], target)
                            self.assertEqual(events, ["matmul", "sync", "cpu"])
                        self.assertEqual(events[:2], ["matmul", "sync"])
                        if target == "npu":
                            self.assertIs(probe.arithmetic()["fp16_matmul"], bad is None)
                self.assertEqual(backend.check_host("CPU")["device"], "cpu")

    def setUp(self):
        self.model = ModelRef("probe", "first", "weight-A", "cfg", "cpu", "int16")
        self.client = Client(Runtime(Catalog([Kernel("abs_sum", "pairs", "cpu", "int16", (4,), (2,))])))
        self.client.runtime.register(Probe())
        self.samples = [-2, 8, -5, 1]

    def test_independent_adapter(self):
        self.assertEqual(self.client.offline(self.model, self.samples, width=2), 16)
        self.assertEqual(self.client.online(self.model, self.samples), 16)
        self.assertEqual(self.client.transcribe(self.model, self.samples), 16)
        plan = self.client.plan(self.model, "offline", self.samples, width=2)
        self.assertEqual((plan.profile, plan.kernels), ("paired", ("pairs",)))
        with self.assertRaises(ValueError):
            self.client.runtime.register(Probe())

    def test_auto_fallback_is_explicit_and_strict_mode_fails_closed(self):
        for m, data, width in ((self.model, [3], 2), (self.model, self.samples, 3),
                               (replace(self.model, device="other"), self.samples, 2),
                               (replace(self.model, precision="int8"), self.samples, 2)):
            plan = self.client.plan(m, "offline", data, width=width)
            self.assertEqual(plan.profile, "scalar")
            self.assertIn("no kernel", plan.rejected[0])
            with self.assertRaises(Unsupported):
                self.client.offline(m, data, profile="paired", width=width)
        with self.assertRaises(Unsupported):
            self.client.online(self.model, self.samples, profile="paired")

    def test_pending_families_cannot_silently_use_whisper(self):
        client = Client()
        status = client.describe()
        self.assertEqual({k for k, v in status.items() if v["supported"]}, {"whisper"})
        for family in ("sensevoice", "paraformer", "qwen_asr"):
            self.assertTrue(status[family]["requires"])
            with self.assertRaisesRegex(Unsupported, "unsupported"):
                client.online(replace(self.model, family=family), [])
        with self.assertRaises(Unsupported):
            client.offline(self.model, [])

    def test_graph_namespace_and_kv_ownership(self):
        def key(**change):
            return self.client.plan(replace(self.model, **change), "offline", self.samples, width=2).graph_key
        keys = {key(), key(weights="B"), key(model_id="second"), key(config="tuned"),
                key(calibration="new"), key(device="other"), key(precision="fp32")}
        self.assertEqual(len(keys), 7)
        cache = object()
        slots = Slots()
        token = slots.claim(key(), cache)
        slots.verify(key(), cache, token)
        with self.assertRaises(ValueError):
            slots.verify(key(weights="B"), cache, token)
        with self.assertRaises(ValueError):
            Slots().verify(key(), cache, token)
        with self.assertRaises(ValueError):
            slots.claim(key(), cache)
        with self.assertRaises(ValueError):
            verify_planes([1, 1], 1, 2)
        verify_planes([1, 2, 3, 4], 2, 2)

    def test_deadlines_queue_capacity_and_drain(self):
        jobs = deque([NS(id=i, start=0, deadline=t) for i, t in enumerate((1, 3, 4, 5))])
        expired = []
        stop = threading.Event()
        take = lambda: take_ready(jobs, threading.Condition(), stop, 2, 0, lambda: 2, expired.append)
        self.assertEqual([j.id for j in take()], [1, 2])
        self.assertEqual([j.id for j in expired], [0])
        stop.set()
        self.assertFalse(take())
        self.assertEqual(len(jobs), 1)
        controller = NS(draining=True, status="ready", stop=stop)
        with self.assertRaisesRegex(ValueError, "not_ready"):
            admit(controller, jobs[0], ValueError)

    def test_batch_and_memory_limits(self):
        self.assertEqual(list(chunked(range(5), 2)), [[0, 1], [2, 3], [4]])
        items = [(10, 2), (20, 1), (10, 1), (5, 0)]
        self.assertEqual(order(items, "ranked", length=lambda x:x[0], rank=lambda x:x[1], limits=(16,)),
                         [(20, 1), (10, 2), (10, 1), (5, 0)])
        self.assertEqual(warm_plan(NS(batch_size=8, max_shapes=3, warm_shapes=[4])), [1, 4, 8])
        self.assertEqual(eviction_key([1, 4, 8], 8, {1}, {1:0, 4:3, 8:2}), 4)
        self.assertEqual(check_reserve(NS(mem_get_info=lambda:(10, 30)), 4, 6), 4)
        with self.assertRaises(RuntimeError):
            check_reserve(NS(mem_get_info=lambda:(2, 30)), 4, 6)

    def test_kernel_specs_and_artifact_paths(self):
        cat = catalog()
        layout = {} if STAGED else json.loads((ROOT / "deployment/layout.json").read_bytes())
        for width in range(1, 17):
            selected = tuple(cat.resolve(n, "910B3", "fp16") for n in requirements("short144", width))
            self.assertEqual(selected, tuple(k[1] for k in LIVE))
        for op, path, target in LIVE:
            if STAGED:
                self.assertTrue((APP / target).is_file())
            else:
                self.assertEqual(layout[target], "kernels/" + path)
                self.assertTrue((ROOT / layout[target]).is_file())
        for n in requirements("short144", 17):
            self.assertIsNone(cat.resolve(n, "910B3", "fp16"))
        self.assertIsNone(cat.resolve(requirements("direct", 1)[0], "cpu", "fp16"))
        self.assertIsNone(cat.resolve(Need("full_fc1", (7, 9), 1), "910B3", "fp16"))

    def test_layering_and_import_locations(self):
        groups = {"ascendvox", "core", "models", "kernels", "sdk", "serving", "offline",
                  "audio", "benchmarks", "evaluation"}
        for group in groups:
            self.assertTrue(Path(importlib.import_module(group).__file__).is_relative_to(PACKAGES / group))
            for path in (PACKAGES / group).rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_bytes())):
                    if isinstance(node, ast.ImportFrom) and node.level == 0:
                        roots = {node.module.split(".")[0]}
                    elif isinstance(node, ast.Import):
                        roots = {n.name.split(".")[0] for n in node.names}
                    else:
                        continue
                    if group in {"core", "kernels"}:
                        self.assertFalse(roots - sys.stdlib_module_names - {group}, (path, roots))
                    if group in {"models", "audio", "offline", "serving"}:
                        self.assertNotIn("sdk", roots, path)
        self.assertFalse({"torch", "torch_npu"} & set(sys.modules))
        if not STAGED:
            paths = json.loads((ROOT / "deployment/layout.json").read_bytes())
            expected = {p.relative_to(ROOT).as_posix() for g in groups for p in (ROOT / g).rglob("*.py")}
            for name in ("deployment/__init__.py", "deployment/field/probe.py"):
                self.assertEqual(paths[name], name)
                expected.add(name)
            # Only reviewed service tools and the Whisper file client ship in the runtime.
            expected.update("""
                tools/__init__.py tools/cv2_calibrate.py tools/cv2_convert.py
                tools/cv2_dequant.py tools/cv2_duplex_client.py tools/cv2_fetch.py
                tools/cv2_gguf.py tools/cv2_import.py tools/cv2_mlx.py
                tools/cv2_optimize.py tools/cv2_prepare.py tools/cv2_tune.py
                tools/cv2_voices.py tools/resident_whisper.py
            """.split())
            self.assertEqual({k for k in paths if k.endswith(".py")}, expected)
            self.assertEqual({v for v in paths.values() if v.endswith(".asc")},
                             {p.relative_to(ROOT).as_posix() for p in (ROOT / "kernels").rglob("*.asc")})

    def test_metric_normalization(self):
        self.assertEqual(distance(words("One, TWO!"), words("one three")), 1)
        self.assertEqual(words("e\u0301"), words("É"))


class Whisper(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.ModelBoundary()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.tmp = self.case.root

    def test_registered_and_fixed_online_dispatch(self):
        from sdk.whisper import short, pinned_online
        bound = self.case.plan()
        with patch("serving.short.run_owner", return_value="sim") as run:
            self.assertEqual(short(NS(bound=bound)), "sim")
            plan = run.call_args.args[1]
            self.assertEqual(plan.request.model.weights, bound.sha)
            self.assertEqual(plan.profile, "short144")
            self.assertEqual(len(plan.kernels), 7)
            with patch("serving.short.load", return_value=NS(digest="fixed-set")):
                self.assertEqual(short(NS(bound=None, calibration=self.tmp)), "sim")
            self.assertEqual(run.call_args.args[1].request.model.model_id, "naijavox")
        with patch("models.whisper.pinned.online", return_value="fixed") as start:
            self.assertEqual(pinned_online("large-v3", self.tmp, self.tmp, (0, 0)), "fixed")
            self.assertEqual(start.call_args.args[1], "large-v3")

    def test_registered_and_fixed_batch_and_remainder(self):
        import fast807
        bound = self.case.plan("fast")
        manifest = fixtures.order(self.tmp / "order", 10)
        with patch.object(fast807, "_execute", return_value=0) as native:
            fast807.run([manifest], bound.key, bound.ctx.weight, bound.run, 0, "fast", registered=bound)
            self.assertIs(native.call_args.kwargs["registered"], bound)
            self.assertEqual(native.call_args.args[-1], "fast")
            with self.assertRaises(ValueError):
                fast807.run([manifest], "other", bound.ctx.weight, bound.run, 0, "fast", registered=bound)
            fixtures.order(manifest, 10, lang="en")
            fast807.run([manifest], "naijavox", self.tmp, bound.run, 0)
            self.assertEqual(native.call_args.args[-1], "fast")
            fixtures.order(manifest, 9, lang="en")
            fast807.run([manifest], "naijavox", self.tmp, bound.run, 0)
            self.assertEqual(native.call_args.args[-1], "auto")
        manifest.write_text(json.dumps({"path":"cal/w1.wav","request_id":"one","language":"fr"})+"\n")
        rows, tasks = ingest(manifest, ["fr"])
        self.assertEqual((len(tasks), rows[0]["samples"]), (1, 32000))

    def test_cpu_general_and_native_bindings(self):
        import model_runtime
        for device, engine in (("cpu", "eager"), ("910B3", "direct")):
            ctx = model_runtime.Binding(self.case.card, self.case.snap, self.tmp/"work", device, "auto")
            ctx.cache_key = "isolated"
            self.assertEqual(ctx.plan["engine"], engine)
            with patch.object(model_runtime, "_execute", return_value=10) as run:
                for task in ("online", "offline"):
                    result = model_runtime.execute(ctx, task, [], [0,0], 123)
                    self.assertEqual(result, 10)
                    self.assertIs(run.call_args.args[0], ctx)

    def test_eager_order_writes_results_with_only_the_model_simulated(self):
        import model_runtime
        ctx = model_runtime.Binding(self.case.card, self.case.snap, self.tmp/"eager", "cpu", "eager")
        ctx.cache_key, ctx.runtime = "private-cache", {}
        order_file = self.tmp/"synthetic-order"
        order_file.write_text(json.dumps(dict(path="cal/w1.wav", request_id="one", language="fr"))+"\n")
        def infer(items):
            self.assertEqual(items[0].lang, "fr")
            return [dict(prompt=ctx.spec["prompts"]["fr"], auto_language=False,
                         text="ok", tokens=[250], eos=True)], {"batch_size":len(items)}
        with patch("eager_backend.backend", return_value=NS(infer=infer, eos=50257)), patch("offline752.CLOCK", return_value=0):
            self.assertEqual(model_runtime.execute(ctx, "offline", [order_file], [], 0), 0)
        summary = json.loads((ctx.run/"summary.json").read_bytes())
        reply = json.loads((ctx.run/"outputs/000.jsonl").read_bytes())
        self.assertTrue(summary["stopped_cleanly"] and reply["ok"])
        self.assertIsNone(summary["orders"][0]["complete_x"])
        self.assertIsNone(summary["orders"][0]["cold_x"])
        self.assertEqual((summary["model"], reply["request_id"], reply["text"]), (ctx.key, "one", "ok"))

    def test_registered_auto_profile_and_explicit_failure(self):
        import model_cli
        manifest = fixtures.order(self.tmp / "small", 9)
        args = ["offline", "--registered", str(self.case.snap.parent), "--run", str(self.tmp/"out"),
                "--manifest", str(manifest), "--calibration", str(self.case.cal), "--check"]
        from contextlib import redirect_stderr
        with patch.object(model_cli, "verify", return_value=(self.case.card, self.case.snap)), \
                redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
            self.assertEqual(model_cli.cli(args, 0), 0)
            result = json.loads(output.getvalue().splitlines()[-1])
            self.assertEqual(result["profile"], "general")
            self.assertTrue(result["fallback"])
            with self.assertRaises(SystemExit):
                model_cli.cli(args+["--offline-policy", "fast"], 0)

    def test_mismatched_registration_never_executes(self):
        bound = self.case.plan("fast")
        ref = registered(bound.ctx, bound.data.digest)
        client = Client()
        for changed in (replace(ref, weights="wrong"), replace(ref, config="other"),
                        replace(ref, calibration="wrong")):
            with self.assertRaises(ValueError):
                client.offline(changed, Work(changed,"offline",bound), profile="fast", width=200)
        with self.assertRaises(Unsupported):
            client.offline(ref, Work(ref, "offline", bound), profile="fast", width=1)

    def test_registered_cli_check_does_not_start_an_engine(self):
        import model_cli
        manifest = fixtures.order(self.tmp / "manifest", 10)
        argv = ["offline", "--registered", str(self.case.snap.parent), "--run", str(self.tmp/"out"),
                "--manifest", str(manifest), "--calibration", str(self.case.cal), "--check"]
        with patch.object(model_cli, "verify", return_value=(self.case.card,self.case.snap)), \
                redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(model_cli.cli(argv, 0), 0)
            result = json.loads(buf.getvalue().splitlines()[-1])
            self.assertFalse(result["device_verified"])
            self.assertEqual(result["profile"], "fast")
            self.assertFalse((self.tmp/"out").exists())

    def test_pinned_cli_and_automatic_profile(self):
        import asr, start_service
        weight = self.tmp/"placeholder"
        weight.write_text("test fixture")
        run = str(self.tmp/"run")
        for name in ("large-v3", "naijavox"):
            flags = ["--run", run, "--model", name, "--weights", str(weight)]
            self.assertEqual(start_service.online(flags)[2], "general")
            with patch.object(sys,"argv",["asr.py","online",*flags]), \
                    patch("models.whisper.pinned.online",return_value=9) as serve:
                self.assertEqual(asr.main(),9)
                self.assertEqual(serve.call_args.args[1], name)
        self.assertEqual(start_service.online(flags+["--calibration",str(self.case.cal)])[2], "short144")


if __name__ == "__main__":
    unittest.main(verbosity=2)
