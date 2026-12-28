"""Conformance probes for new backends. No weights, device, vendor code or network."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ascendvox as av
from ascendvox.cli import main
from core.contract import Candidate, ModelRef, Need, Request
from core.graph import fingerprint, graph_id
from core.runtime import Runtime, Unsupported
from kernels import Catalog, Kernel
from sdk import Client


class Probe:
    family = "acoustic_probe"
    capabilities = {"decode": ("specialized", "portable")}
    routes = {("transcribe", "stream"): "decode", ("translate", "stream"): "decode"}

    def candidates(self, request, options):
        need = Need("attention", (8, 64), request.width, options["abi"], options["dtype"])
        spec = fingerprint({"context": options["context"], "frontend": options["frontend"]})
        return (Candidate("specialized", (need,), specialization=spec), Candidate("portable"))

    def invoke(self, plan, options):
        return plan


class Operators(unittest.TestCase):
    def setUp(self):
        self.model = ModelRef("acoustic_probe", "v1", "weights", "config", "device", "fp16")
        self.base = Kernel("attention", "shared.entry", "device", "fp16", (8, 64), (1, 4))
        self.key = Need("attention", (8, 64), 1)
        self.fused = replace(self.base, abi="blocked-v1")
        self.shared = Catalog([self.base])
        self.more = Catalog([self.fused, replace(self.fused, precision="fp32"),
                             replace(self.fused, abi="packed-v2", precision="fp32")])
        self.api = Client(Runtime(self.shared.combine(self.more)).register(Probe()))
        self.payload = dict(abi="blocked-v1", dtype="fp32", context=(8, 2), frontend="standard")

    def plan(self, task="transcribe", *, profile="auto", width=1, **kwargs):
        return self.api.run_task(self.model, task, {**self.payload, **kwargs},
                                 mode="stream", width=width, profile=profile)

    def test_exact_catalog_composition_does_not_mutate_the_other_adapter(self):
        op = replace(self.key, abi="blocked-v1")
        self.assertIsNone(self.shared.resolve(op, "device", "fp16"))
        self.assertIsNone(self.more.resolve(self.key, "device", "fp16"))
        both = self.shared.combine(self.more, self.shared)
        self.assertEqual(both.resolve(op, "device", "fp16"), "shared.entry")
        self.assertEqual(both.resolve(self.key, "device", "fp16"), "shared.entry")
        self.assertIsNone(both.resolve(op, "wrong", "fp16"))
        self.assertIsNone(both.resolve(replace(op, layout=(64, 8)), "device", "fp16"))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            both.combine(Catalog([replace(self.fused, source="other.entry", widths=(4, 16))]))
        self.assertIsNone(both.resolve(replace(op, width=16), "device", "fp16"))
        with self.assertRaises(ValueError):
            Catalog([self.base, self.base])

    def test_equal_entrypoints_still_partition_the_computation(self):
        cases = [self.plan(), self.plan(context=(8, 4)), self.plan(frontend="custom"),
                 self.plan(dtype="fp16"), self.plan(abi="packed-v2"),
                 self.plan(task="translate"), self.plan(width=4)]
        self.assertTrue(all(x.kernels == ("shared.entry",) for x in cases))
        self.assertEqual(len({x.graph_key for x in cases}), len(cases))
        self.assertEqual(self.plan().graph_key, cases[0].graph_key)

    def test_automatic_rejection_and_explicit_failure_never_degrade_the_abi(self):
        for changes in (dict(dtype="bf16"), dict(abi="other"), dict(width=3)):
            plan = self.plan(**changes)
            self.assertEqual(plan.profile, "portable")
            self.assertIn("abi=", plan.rejected[0])
            self.assertIn("precision=", plan.rejected[0])
            self.assertEqual(plan.request.model, self.model)
            with self.assertRaises(Unsupported):
                self.plan(**changes, profile="specialized")

    def test_old_keys_and_operator_rules_are_stable(self):
        request = Request(self.model, "decode")
        old = fingerprint(["graph-v1", asdict(request), "profile", ["shared.entry"]])
        self.assertEqual(graph_id(request, "profile", ["shared.entry"], requirements=(self.key,)), old)
        self.assertEqual(self.shared.resolve(self.key, "device", "fp16"), "shared.entry")
        self.assertIsNone(self.shared.resolve(self.key, "device", "fp32"))

    def test_invalid_requirements_never_alias_width_one(self):
        for edit in (dict(op=""), dict(layout=(False,)), dict(width=True), dict(width=1.0),
                     dict(abi="  "), dict(precision=None)):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                replace(self.key, **edit)
        for edit in (dict(widths=(True,)), dict(widths=(2, 0)), dict(layout=(-1,)), dict(abi=123)):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                Catalog([replace(self.base, **edit)])


class PublicContracts(unittest.TestCase):
    def setUp(self):
        self.events = []

        @contextmanager
        def own(source, *, task, mode):
            self.events.append(("open", source, task, mode))
            try:
                yield source
            finally:
                self.events.append(("release", source))

        def steps(owner, inputs, *, task):
            try:
                for item in inputs:
                    yield owner, item
            finally:
                self.events.append(("cancel", owner))

        def batch(owner, items, *, task, language, target_language):
            return [(owner, task, language, target_language, item) for item in items]

        self.probe = av.Provider("acoustic_probe",
                                 {("detect", "stream"): "online", ("translate", "batch"): "offline"},
                                 (), str, dict, open_task=own, endpoints={
                                     ("detect", "stream"): av.Endpoint(steps, "native"),
                                     ("translate", "batch"): av.Endpoint(batch)})
        self.catalog = av.Registry().register(self.probe)

    def test_native_streams_are_isolated_lazy_and_close_in_order(self):
        pending = iter([1, 2, 3])
        options = dict(task="detect", require="native", catalog=self.catalog)
        with av.stream("acoustic_probe", "first", pending, **options) as a:
            self.assertEqual(next(a), ("first", 1))
            with self.assertRaisesRegex(RuntimeError, "disconnect"):
                with av.stream("acoustic_probe", "second", [9, 8], **options) as b:
                    self.assertEqual(next(b), ("second", 9))
                    raise RuntimeError("disconnect")
            self.assertEqual(self.events[-2:], [("cancel", "second"), ("release", "second")])
            self.assertEqual(next(a), ("first", 2))
        self.assertEqual(self.events[-2:], [("cancel", "first"), ("release", "first")])
        self.assertEqual(list(pending), [3])
        self.assertNotIn(self.probe.name, {m["family"] for m in av.list_models()})

    def test_cosyvoice_offline_overlap_retains_identity_and_cannot_be_planned_as_live(self):
        from sdk.cosyvoice2 import CosyVoice2
        from models.cosyvoice2.adapter import Synthesis
        ref = ModelRef("cosyvoice2", "bound", "weights", "config", "npu:0", "bf16")
        fake = SimpleNamespace(model=ref, profile="graph", reason="loaded", max_batch=4, flow_batch_size=2,
                               hift_graphs={}, lm=SimpleNamespace(fused=True), close=Mock())
        engine = Mock(return_value=fake)
        speakers = Mock(return_value={})
        mocks = {
            "models.cosyvoice2.engine": SimpleNamespace(Engine=engine),
            "models.cosyvoice2.frontend": SimpleNamespace(Prompt=object),
            "models.cosyvoice2.weights": SimpleNamespace(load_speakers=speakers),
            "models.cosyvoice2.pronunciation": SimpleNamespace(optional_lexicon=lambda *_: None),
        }
        snapshot = SimpleNamespace(root=ROOT, model_id=ref.model_id)
        options = dict(offline_pipeline=True, max_batch=4, profile="graph", flow_batch_size=2)
        with patch.dict(sys.modules, mocks), patch("sdk.cosyvoice2.inspect_model", return_value=snapshot):
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                CosyVoice2("inputs", expected_id="foreign", **options)
            engine.assert_not_called()
            speakers.assert_not_called()
            with CosyVoice2("inputs", expected_id=ref.model_id, **options) as model:
                self.assertTrue(engine.call_args.kwargs["offline_pipeline"])
                self.assertEqual(model.plan.request.operation, "offline")
                with self.assertRaisesRegex(Unsupported, "stream=False"):
                    model.client.plan(ref, "online", Synthesis("", None, "zero_shot", 0), width=4)
                with self.assertRaisesRegex(Unsupported, "complete input"):
                    model.client.plan(ref, "offline", Synthesis(iter(["x"]), None, "zero_shot", 0), width=4)
            fake.close.assert_called_once()

            settings = dict(options, continuous=False, fast_decode=False, hift_graph_frames=(128,),
                            prefill_graph_lengths=(), flow_encoder_graph=False, w8a8=False, skip_layers=(),
                            first_hop=None, flow_steps=10, flow_schedule="cosine", batch_wait_ms=2.,
                            flow_graph_frames=(), flow_graph_precision="fp32")
            fake.hift_graphs = {(width, 128): object() for width in (1, 2)}
            loader = Mock(return_value=settings)
            with patch.dict(sys.modules, {"models.cosyvoice2.tuning": SimpleNamespace(load_tuning=loader)}):
                with CosyVoice2("inputs", expected_id=ref.model_id, tuning="measured",
                                tuning_sha256="4" * 64) as model:
                    self.assertEqual(model.plan.request.operation, "offline")
                    self.assertTrue(engine.call_args.kwargs["offline_pipeline"])
                    self.assertEqual(loader.call_args.kwargs["sha256"], "4" * 64)
                    with self.assertRaisesRegex(Unsupported, "stream=False"):
                        model.client.plan(ref, "online", Synthesis("", None, "zero_shot", 0), width=4)
            self.assertEqual(fake.close.call_count, 2)

    def test_batch_keeps_model_specific_language_pairs_and_order(self):
        self.assertEqual(av.run("acoustic_probe", "x", [2, 1], task="translate", execution_mode="batch",
                                language="fr", target_language="de", catalog=self.catalog),
                         [("x", "translate", "fr", "de", i) for i in [2, 1]])
        self.assertEqual(self.events, [("open", "x", "translate", "batch"), ("release", "x")])
        with self.assertRaises(av.Unavailable):
            av.run("acoustic_probe", "x", [2, 1], task="translate", catalog=self.catalog)
        with self.assertRaises(ValueError):
            av.run("acoustic_probe", "x", [], task="detect", execution_mode="stream", catalog=self.catalog)

    def test_resident_owner_reuses_weights_and_drains_an_inflight_stream(self):
        started = Event()
        release = Event()
        results = []
        with av.worker("acoustic_probe", "pinned", task="detect", require="native",
                       execution_mode="stream", catalog=self.catalog) as worker:
            def receive():
                with worker.stream([1, 2]) as data:
                    results.append(next(data))
                    started.set()
                    release.wait(10)
                    results.extend(data)

            for value in (5, 7):
                with worker.stream([value]) as data:
                    self.assertEqual(next(data), ("pinned", value))
            self.assertEqual(sum(r[0] == "open" for r in self.events), 1)
            actor = Thread(target=receive)
            actor.start()
            try:
                self.assertTrue(started.wait(10))
                with self.assertRaises(av.Busy), worker.stream([]):
                    self.fail("over capacity")
                self.assertFalse(worker.drain())
                with self.assertRaisesRegex(av.Unavailable, "draining"), worker.stream([]):
                    self.fail("after drain")
                self.assertEqual(worker.status(), dict(accepting=False, capacity=1, active=1, admitted=3, rejected=2))
                self.assertNotIn(("release", "pinned"), self.events)
            finally:
                release.set()
                actor.join(10)
            self.assertTrue(worker.drain(1.0))
            self.assertEqual(results, [("pinned", 1), ("pinned", 2)])
        self.assertEqual(self.events[-2:], [("cancel", "pinned"), ("release", "pinned")])
        with self.assertRaises(av.Unavailable), worker.stream([]):
            self.fail("after release")

    def test_capacity_is_separate_from_a_batch_and_never_bypasses_validation(self):
        kwargs = dict(task="translate", execution_mode="batch", catalog=self.catalog)
        for value in (0, True, 1.5):
            with self.assertRaises(ValueError), av.worker("acoustic_probe", "x", capacity=value, **kwargs):
                self.fail("bad capacity")
        self.assertEqual(self.events, [])
        with av.worker("acoustic_probe", "x", **kwargs) as worker:
            for value in (False, -1, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    worker.drain(value)
            with self.assertRaises(av.Unavailable), worker.stream([]):
                self.fail("wrong owner mode")
            with self.assertRaises(TypeError):
                worker.run([1, 2])
            self.assertEqual(worker.status()["active"], 0)
            self.assertEqual(len(worker.run(range(4), language="fr", target_language="es")), 4)
        self.assertFalse(worker.status()["accepting"])

    def test_modes_and_unsupported_targets_fail_before_open(self):
        with patch("ascendvox.open_model") as start:
            for family, task in (("whisper", "transcribe"), ("cosyvoice2", "synthesize")):
                with self.assertRaisesRegex(av.Unavailable, "native"):
                    with av.stream(family, "absent", [], task=task, require="native"):
                        self.fail("wrong streaming contract")
            with self.assertRaisesRegex(av.Unavailable, "only supports"):
                av.translate("absent", "missing", language="en", target_language="de")
            with self.assertRaisesRegex(av.Unavailable, "no Python endpoint"):
                av.run("whisper", "missing", [], task="transcribe", execution_mode="batch")
            start.assert_not_called()

    def test_legacy_keyword_preserves_translation_and_multilingual_guard(self):
        with patch("ascendvox.open_model") as start:
            model = start.return_value.__enter__.return_value
            model.is_multilingual = False
            with self.assertRaisesRegex(av.Unavailable, "multilingual"):
                av.transcribe("en-only", "a", task="translate")
            model.transcribe.assert_not_called()
            model.is_multilingual = True
            model.transcribe.return_value = iter(()), None
            av.translate("multilingual", "a", language="es")
            model.transcribe.assert_called_once_with("a", task="translate", language="es")
            self.assertEqual(start.call_args.kwargs["task"], "translate")

    def test_native_worker_receives_unmodified_arguments_and_returns_its_status(self):
        for family, serve, batch in (("whisper", "online", "offline"), ("cosyvoice2", "serve", "batch")):
            for cmd, native in (("serve", serve), ("batch", batch)):
                worker = Mock(return_value=23)
                provider = replace(av.registry().get(family), command=worker)
                registry = av.Registry().register(provider)
                options = ["--name", "two words", "--key=a,b", "--", "-1"]
                with patch("ascendvox.cli.registry", return_value=registry):
                    self.assertEqual(main([cmd, family, *options]), 23)
                worker.assert_called_once_with([native, *options])
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["serve", "absent"]), 2)
        for workflow in ("batch", "serve"):
            out = io.StringIO()
            with self.assertRaises(SystemExit) as result, redirect_stdout(out):
                main([workflow, "--help"])
            self.assertEqual(result.exception.code, 0)
            self.assertIn("FAMILY --help", out.getvalue())

    def test_endpoint_and_workflow_validation(self):
        for edit in (dict(name="serve"), dict(workflows={"serve": "worker"}),
                     dict(command=str, workflows={"delete": "unknown"}),
                     dict(endpoints={("other", "stream"): av.Endpoint(str, "native")}),
                     dict(endpoints={("detect", "stream"): av.Endpoint(str)}),
                     dict(endpoints={("translate", "batch"): av.Endpoint(str, "windowed")}),
                     dict(endpoints={("detect", "stream"): av.Endpoint(str, "native", validate=2)})):
            with self.assertRaises(ValueError):
                av.Registry().register(replace(self.probe, **edit))
        with self.assertRaises(TypeError):
            self.probe.endpoints["detect", "stream"] = None
        with self.assertRaises(av.Unavailable):
            self.catalog.dispatch(self.probe.name, "batch", [])


class IndependentCommands(unittest.TestCase):
    def setUp(self):
        self.loader = Mock()
        self.runner = Mock(return_value={"segments": 3})
        def arguments(parser, task):
            parser.add_argument("source")
            parser.add_argument("--symbols", type=int, required=True)
            if task == "translate":
                parser.add_argument("--direction", required=True)

        commands = {task: av.TaskCommand(arguments, self.runner) for task in ("transcribe", "translate")}
        self.provider = av.Provider("custom", {(task, "single"): "run" for task in commands}, (),
                                    self.loader, dict, commands=commands,
                                    endpoints={(task, "single"): av.Endpoint(self.runner) for task in commands})
        commands.clear()
        self.catalog = av.registry().register(self.provider)

    def test_select_before_parsing_and_return_provider_result(self):
        for args in (["transcribe", "wave", "--symbols", "10", "--family", "custom"],
                     ["translate", "--family=custom", "--symbols=2", "wave", "--direction", "x-y"]):
            stream = io.StringIO()
            with patch("ascendvox.cli.registry", return_value=self.catalog), redirect_stdout(stream):
                self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(stream.getvalue()), {"segments": 3})
            options, selected = self.runner.call_args.args
            self.assertIs(selected, self.catalog)
            self.assertEqual(options.source, "wave")
            self.assertEqual(options.family, "custom")
            self.assertNotIn("beam_size", vars(options))
            self.assertNotIn("registry", vars(options))
            self.assertNotIn("target_language", vars(options))
        self.assertEqual(self.runner.call_count, 2)
        self.loader.assert_not_called()

    def test_wrong_options_or_ambiguous_family_cannot_load(self):
        for extra in (["--beam-size", "2"], ["--family", "custom"], ["--family=whisper"], ["--direction", "x-y"]):
            with patch("ascendvox.cli.registry", return_value=self.catalog), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    main(["transcribe", "wave", "--symbols", "5", "--family", "custom", *extra])
            self.assertEqual(caught.exception.code, 2)
        self.runner.assert_not_called()
        self.loader.assert_not_called()

    def test_help_preserves_default_and_never_opens_a_model(self):
        for task, flag in (("transcribe", "--word-timestamps"), ("translate", "--target-language"),
                           ("synthesize", "--text-language")):
            stream = io.StringIO()
            with patch("ascendvox.cli.registry", return_value=self.catalog), redirect_stdout(stream):
                with self.assertRaises(SystemExit) as result:
                    main([task, "--help"])
            self.assertEqual(result.exception.code, 0)
            self.assertIn(flag, stream.getvalue())
            self.assertNotIn("--symbols", stream.getvalue())
        self.loader.assert_not_called()
        self.runner.assert_not_called()

    def test_commands_require_a_matching_endpoint_and_callable_pair(self):
        with self.assertRaises(TypeError):
            self.provider.commands["translate"] = None
        for change in ({"transcribe": 0}, {"transcribe": av.TaskCommand(None, str)},
                       {"render": av.TaskCommand(str, str)}, {"synthesize": av.TaskCommand(str, str)}):
            with self.assertRaises(ValueError):
                av.Registry().register(replace(self.provider, commands=change))
        with self.assertRaises(ValueError):
            av.Registry().register(replace(self.provider, preview_text=3))
        with self.assertRaises(av.Unavailable):
            av.preview_text("hello", family="custom", catalog=self.catalog)

    def test_synthesis_uses_same_explicit_reading_option_as_preview(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(main(["preview", "--text-language", "en-GH", "--text", "GHS 2.00"]), 0)
        self.assertEqual(json.loads(stream.getvalue())["reading"], av.preview_text("GHS 2.00", text_language="en-GH"))
        with tempfile.TemporaryDirectory() as temp, patch("ascendvox.synthesize") as render, redirect_stdout(io.StringIO()):
            render.return_value = SimpleNamespace(execution=av.Execution("cosyvoice2", "testing", "cpu", "fp32",
                                                                         "eager", "test", "none"),
                                                  sample_rate=24000, frames=240, save=Mock())
            self.assertEqual(main(["synthesize", "local", "--text", "GHS 2.00", "--text-language", "en-GH",
                                   "--voice", "demo", "--output", str(Path(temp) / "out.wav")]), 0)
        self.assertEqual(render.call_args.kwargs["text_language"], "en-GH")
        self.assertEqual(render.call_args.kwargs["family"], "cosyvoice2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
