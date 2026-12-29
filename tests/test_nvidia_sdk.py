"""CPU-only provider checks with private in-memory tokenizers and generated checkpoints."""
import argparse
from contextlib import contextmanager, nullcontext
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

OPTIONS = ("parakeet", "nemotron", "canary")
parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--family", choices=OPTIONS)
parser.add_argument("--stage", type=Path)
args, remaining = parser.parse_known_args()
sys.argv[1:] = remaining
ROOT = (args.stage or Path(__file__).resolve().parents[1]).resolve(strict=True)
sys.path.insert(0, str(ROOT))
import ascendvox as av

FAMILIES = (args.family,) if args.family else OPTIONS


class Routing(unittest.TestCase):
    def test_single_and_ordered_batch_preserve_native_hypotheses(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                owner = MagicMock()
                options = dict(language="es") if family == "canary" else {}
                expected = dict(source_lang="es", target_lang="es") if options else dict(language=None)
                first, second = (SimpleNamespace(text=t, stop="end", execution=object()) for t in ("one", "two"))
                owner.sample_rate, owner.frame_seconds = 16000, .08
                owner.transcribe.side_effect = [[first], [second, first]]
                with patch.object(av, "open_model", return_value=nullcontext(owner)):
                    result = av.transcribe("local", "one", family=family, **options)
                    self.assertIsInstance(result, av.Transcript)
                    self.assertIs(result.segments[0], first)
                    self.assertIs(result.execution, first.execution)
                    self.assertEqual((result.info.stop, result.info.sample_rate), ("end", 16000))
                    batch = av.run(family, "local", ["two", "one"], task="transcribe",
                                   execution_mode="batch", **options)
                    self.assertEqual([row.segments[0] for row in batch], [second, first])
                    owner.transcribe.assert_called_with(["two", "one"], return_hypotheses=True, **expected)
                    with self.assertRaises(ValueError):
                        av.run(family, "local", [], task="transcribe", execution_mode="batch", **options)
                    with self.assertRaises(ValueError):
                        av.transcribe("local", ["one"], family=family, **options)

    def test_explicit_direction_and_mismatched_routes_fail_before_open(self):
        for family in FAMILIES:
            with self.subTest(family=family), patch.object(av, "open_model") as acquire:
                with self.assertRaises(ValueError):
                    av.transcribe("local", "one", family=family, target_lang="es", language="en")
                if family == "canary":
                    for invalid in (dict(), dict(language="en", target_language="EN"),
                                    dict(language="<|es|>", target_language="es")):
                        with self.assertRaises(ValueError):
                            av.translate("local", "one", family=family, **invalid)
                else:
                    with self.assertRaises(av.Unavailable):
                        av.translate("local", "one", family=family, language="es")
                if family != "nemotron":
                    with self.assertRaises(av.Unavailable):
                        with av.stream(family, "local", [], task="transcribe", require="native"):
                            self.fail("unsupported stream was opened")
                acquire.assert_not_called()

    def test_missing_family_rejected_before_resolving_checkpoint(self):
        present = {m["family"] for m in av.list_models()}
        self.assertTrue(set(FAMILIES) <= present)
        for name in (set(OPTIONS) | {"absent"}) - present:
            with self.assertRaises(av.Unavailable):
                av.open_nemo("missing", family=name)
            with self.assertRaises(av.Unavailable):
                av.tune_nemo("missing", [], family=name)

    def test_early_stream_exit_closes_state_before_owner(self):
        if "nemotron" not in FAMILIES:
            for family in FAMILIES:
                self.assertNotIn(("transcribe", "stream"), av.registry().get(family).routes)
            return
        order = []
        session, owner = MagicMock(), MagicMock()
        session.push.return_value = "update"

        @contextmanager
        def use(resource, name):
            try:
                yield resource
            finally:
                order.append(name)

        owner.open_stream.return_value = use(session, "state")
        with patch.object(av, "open_model", return_value=use(owner, "model")):
            with av.stream("nemotron", "local", [b"\0", b"\0"], task="transcribe", require="native") as output:
                self.assertEqual(next(output), "update")
        self.assertEqual(order, ["state", "model"])
        session.finish.assert_not_called()


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("torch", "numpy", "yaml", "sentencepiece")),
                     "install the selected speech runtime for the native engine")
class RecordingBoundary(unittest.TestCase):
    """Check the public call boundary without opening any checkpoint or device."""

    @classmethod
    def setUpClass(cls):
        from ascendvox.registry import _activate
        _activate()

    @staticmethod
    def engine(family, text):
        from sdk.nvidia_speech import Engine, Hypothesis

        row = Hypothesis(text, (9, 3), (0, 5), (1, 2), object(), "eos", 2, (6, 7))
        owner = object.__new__(Engine)
        owner.ref = SimpleNamespace(family=family)
        owner.closed, owner.profile = False, "eager"
        owner.default_batch = owner.max_batch = 2
        owner.default_order = "fifo"
        owner.sample_rate, owner.frame_seconds = 16000, .08
        owner.client = MagicMock()
        owner.client.run_task.side_effect = lambda ref, task, data, **kw: [row] * len(data.audio)
        return owner, row

    @unittest.skipUnless("canary" in FAMILIES, "Canary only")
    def test_whole_recording_finalizes_text_without_changing_raw_pieces_or_ids(self):
        from dataclasses import replace
        from models.canary.aggregate import Aggregate

        pieces = ("▁blue", "▁", "▁sky", "▁")
        processor = SimpleNamespace(get_piece_size=lambda: len(pieces), id_to_piece=pieces.__getitem__)
        codec = Aggregate({"en": processor}, "fixture")
        self.assertEqual(codec.decode_ids([2]), " sky")
        text = codec.decode_ids(range(len(pieces)))
        self.assertEqual(text, " blue  sky ")
        engine, row = self.engine("canary", text)
        for target in ("en", "de"):
            options = dict(source_lang="en", target_lang=target)
            for source in ("test.wav", [Path("test.wav")]):
                with self.subTest(target=target, source=source):
                    self.assertEqual(engine.transcribe(source, **options), ["blue  sky"])
                    answer, = engine.transcribe(source, return_hypotheses=True, **options)
                    self.assertEqual(answer, replace(row, text="blue  sky"))
                    self.assertEqual(row.text, text)
        with patch.object(av, "open_model", return_value=nullcontext(engine)):
            value = av.translate("local", "test.wav", family="canary", language="en", target_language="de")
            self.assertEqual(value.text, "blue  sky")
            self.assertEqual(value.segments[0], replace(row, text=value.text))

    @unittest.skipUnless("canary" in FAMILIES, "Canary only")
    def test_single_recording_edges_and_batch_tail(self):
        for value in ("", "\t  ", "\nbonjour\u00a0", "mañana"):
            engine, row = self.engine("canary", value)
            self.assertEqual(engine.transcribe(["test.wav"]), [value.strip()])
            # A last physical group of one is still part of a multi-recording request.
            for width in (1, 2):
                engine.client.run_task.reset_mock()
                rows = engine.transcribe(["a", "b", "c"], batch_size=width, return_hypotheses=True)
                self.assertEqual(rows, [row, row, row])
                self.assertEqual(engine.client.run_task.call_args.kwargs["width"], 1)
                self.assertTrue(all(call.kwargs["mode"] == "batch"
                                    for call in engine.client.run_task.call_args_list))

    @unittest.skipUnless(set(FAMILIES) - {"canary"}, "transducer families only")
    def test_other_families_retain_their_own_decoding(self):
        for family in FAMILIES:
            if family != "canary":
                with self.subTest(family=family):
                    engine, row = self.engine(family, " part ")
                    self.assertEqual(engine.transcribe(["sample.wav"]), [row.text])
                    self.assertIs(engine.transcribe("sample.wav", return_hypotheses=True)[0], row)


def fixture(name):
    # Never let a helper from the checkout prepend checkout code in a staged test.
    flags = ["--stage", str(ROOT)] if name == "canary" else ["--installed"]
    with patch.object(sys, "argv", [sys.argv[0], *flags]), patch.object(sys, "path", list(sys.path)):
        return import_module("test_" + name)


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("torch", "sentencepiece", "yaml", "numpy")),
                     "install the selected family extra for local checkpoints")
class Generated(unittest.TestCase):
    def test_real_owners_on_cpu(self):
        import torch
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(420)
        pcm = (torch.randn(8321, generator=generator) * 512).short()
        audio = pcm.float() / 32768
        for family in FAMILIES:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "local.nemo"
                if family == "canary":
                    archive = fixture("canary").CanaryArchive
                    archive.setUpClass()
                    archive().export(path)
                else:
                    fixtures = fixture("fastconformer")
                    proto = fixtures.tokenizer()
                    causal = family == "nemotron"
                    config = fixtures.configuration(proto, kind="rnnt" if causal else "tdt", causal=causal)
                    fixtures.export(path, config, proto, fixtures.tensors(config, proto))
                identity = av.inspect_model(family, path, analyze=True)["model_id"]
                options = dict(expected_id=identity, device="cpu", max_batch=2)
                with av.open_nemo(path, **options) as native:
                    self.assertEqual(native.ref.family, family)
                    expected = native.transcribe(audio, return_hypotheses=True, **(
                        dict(source_lang="en", target_lang="en", max_new_tokens=1) if family == "canary" else {}))[0]
                request = dict(language="en", max_new_tokens=1) if family == "canary" else {}
                with av.worker(family, path, task="transcribe", execution_mode="batch", model_options=options) as worker:
                    rows = worker.run([audio, audio[:4000]], order="duration", **request)
                    self.assertEqual(len(rows), 2)
                    self.assertEqual(rows[0].segments[0].y_sequence, expected.y_sequence)
                    self.assertEqual(rows[0].text, expected.text)
                    self.assertEqual(rows[0].execution.model_id, identity)
                if family == "canary":
                    value = av.translate(path, audio, family=family, language="en", target_language="es",
                                         device="cpu", model_options=dict(expected_id=identity), max_new_tokens=1)
                    self.assertEqual(value.text, "h")
                    self.assertNotEqual(value.segments[0].prompt_ids, expected.prompt_ids)
                elif family == "nemotron":
                    raw = pcm.numpy().tobytes()
                    with av.stream(family, path, [raw[:1], raw[1:3223], raw[3223:]], task="transcribe",
                                   require="native", model_options=options) as stream:
                        journal = list(stream)
                    self.assertEqual([item.final for item in journal], [False, False, False, True])
                    self.assertEqual(journal[-1].samples, len(audio))
                    self.assertEqual(journal[-1].text, expected.text)
                    self.assertEqual(tuple(i for step in journal for i in step.new_ids), expected.y_sequence)
                else:
                    with self.assertRaisesRegex(ValueError, "identity"):
                        av.open_nemo(path, family=family, device="cpu", expected_id="0" * 64)


if __name__ == "__main__":
    unittest.main()
