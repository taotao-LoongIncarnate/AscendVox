"""CPU-only CosyVoice 2 calibration, voice and tuning integration on synthetic inputs."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from functools import partial
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

SOURCE = Path(__file__).resolve().parents[1]
ROOT = SOURCE
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    if (ROOT / "app/core").is_dir():
        ROOT = (ROOT / "app").resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT))

from core.graph import fingerprint
from models.cosyvoice2 import inventory, tuning, voice_pack, weights
from sdk import cosyvoice2 as sdk
from tools import cv2_calibrate as fit, cv2_fetch, cv2_optimize as opt, cv2_prepare, cv2_tune as tune

try:
    import torch
    import safetensors
except ImportError:
    torch = None

if torch:
    from models.cosyvoice2 import engine, frontend, llm, quantization as quant
    from models.cosyvoice2.text import Text
    # Only pull fixtures from the checkout. Resolve all implementation modules
    # before the old fixture modules adjust their own import paths.
    with patch.object(sys, "path", [str(SOURCE / "tests"), *sys.path]):
        import test_cv2
        import test_cv2_import


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def request(name, mode, seed=42, **extras):
    return dict(text="private phrase", voice=name, mode=mode, stream=False, seed=seed, **extras)


class Contracts(unittest.TestCase):
    def test_selected_tree(self):
        modules = (inventory, tuning, voice_pack, weights, sdk, fit, opt, cv2_prepare, tune)
        if torch:
            modules += (engine, frontend, llm, quant)
        for mod in modules:
            self.assertTrue(Path(mod.__file__).resolve().is_relative_to(ROOT))

    def test_check_options_before_workload_or_device(self):
        args = ["--source", "unused", "--output", "unused", "--requests", "unused"]
        bad = (["--voice-pack", "unused"], ["--voice-pack-sha256", "0"*64],
               ["--fit-steps", "0"], ["--calibration", "unused"],
               ["--fit-w8a8", "bf16", "--calibration", "unused", "--calibration-sha256", "0"*64],
               ["--device", "npu:0", "--fit-w8a8", "bf16"],
               ["--device", "npu:0", "--fit-w8a8", "fp16", "--precision", "bf16", "--allow-approximate"],
               ["--device", "cpu", "--npu-base-format"], ["--precision", "fp16"])
        with patch.object(tune, "_requests", side_effect=AssertionError("read before validation")):
            for flags in bad:
                with self.subTest(flags=flags), self.assertRaises(ValueError):
                    opt._check(opt.parser().parse_args(args + flags))


@unittest.skipUnless(torch, "requires CPU PyTorch and safetensors")
class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        sample = test_cv2_import.Numeric()
        self.addCleanup(sample.doCleanups)
        sample.setUp()
        self.sample = sample
        self.root, self.src, self.out = sample.root, sample.base, sample.output
        self.orders, self.pack = self.root / "private.jsonl", self.root / "private.safetensors"
        self.lm, tensors, shape, _ = test_cv2.Numeric()._model()
        self.lm.eval()
        torch.save(tensors, self.src / "llm.pt")
        stack = ExitStack()
        self.addCleanup(stack.close)
        schema = fingerprint({k: tuple(v.shape) for k, v in tensors.items()})
        stack.enter_context(patch.dict(weights._SCHEMA, llm=schema))
        self.trained = frontend.Prompt.from_table(dict(embedding=torch.ones(192)))
        torch.save({"private-trained": self.trained.to_table()}, self.src / "spk2info.pt")
        self.inv = inventory.inspect_model(self.src)
        self.spoken = frontend.Prompt((7, 8), (19, 20, 21), torch.zeros(1, 6, 80), torch.ones(1, 192))
        self.only_audio = frontend.Prompt((), (1, 2), torch.zeros(1, 4, 80), torch.ones(1, 192))
        self.pin = self.write_pack({"private-ref": self.spoken, "private-audio": self.only_audio})
        self.rows = [request("private-ref", "zero_shot", 2**63 - 1),
                     request("private-audio", "cross_lingual", 6),
                     request("private-ref", "instruct2", 7, instruct_text="private order 2"),
                     request("private-trained", "sft", 8)]
        self.write_orders(self.rows)

        # Keep real Qwen forward, cache, gains, segmented text, registered SDK,
        # engine counters and PCM/Mel comparisons. Substitute the vocab, endpoint
        # decision, ONNX encoders, acoustic network and vocoder only.
        qwen = llm.Qwen
        original = qwen.generate
        self.seen = []

        def generate(model, rows, **kw):
            self.seen.extend((tuple(t), tuple(p), tuple(s), g.initial_seed()) for t, p, s, g in rows)
            return original(model, rows, **kw)

        def sample_token(logits, history, generator, **kw):
            return len(history) if len(history) < 5 else llm.EOS

        def flow(*args, **kwargs):
            module = torch.nn.Module()
            module.prepare = lambda ids, prompt, mel, emb, final: (ids.size(1) + prompt.size(1),)
            module.solve = lambda n: torch.zeros(1, 80, n * 2)
            return module

        def hift(*args):
            module = torch.nn.Module()
            module.forward = lambda mel, rng, previous: (self.audio, self.audio[:, None])
            return module

        self.audio = (.2 * (torch.arange(4800).float().square() / 50000).sin())[None]
        self.acoustic = SimpleNamespace(speaker=lambda buf: [1., .5])
        for mod, key, replacement in (
            (Text, "__init__", lambda self, inv, *, lexicon=None: setattr(self, "lexicon", lexicon)),
            (Text, "encode", lambda self, s: [ord(ch) % shape.vocab for ch in s]),
            (qwen, "generate", generate), (llm, "sample", sample_token),
            (llm, "Qwen", partial(qwen, shape=shape)), (engine, "Qwen", partial(qwen, shape=shape)),
            (engine, "Flow", flow), (engine, "HiFT", hift),
            (engine, "AcousticFrontend", lambda inv: self.acoustic),
            (frontend, "AcousticFrontend", lambda inv: self.acoustic),
            (frontend, "SpeakerEncoder", lambda path, *, trusted_sha256: self.acoustic.speaker),
        ):
            stack.enter_context(patch.object(mod, key, replacement))

    def write_pack(self, prompts):
        with sdk._new_file(self.pack) as stream:
            return voice_pack.save_pack(self.inv, prompts, stream)

    def write_orders(self, rows):
        self.orders.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    def argv(self, *extra, pack=True, direct=True):
        args = ["--output", self.out, "--requests", self.orders]
        if direct:
            args += ["--source", self.src, "--input-id", self.inv.model_id]
        if pack:
            args += ["--voice-pack", self.pack, "--voice-pack-sha256", self.pin]
        return [str(arg) for arg in (*args, *extra)]

    def call(self, expected, *extra, **kwargs):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = opt.main(self.argv(*extra, **kwargs))
        self.assertEqual(code, expected, (out.getvalue(), err.getvalue()))
        self.assert_private(out.getvalue() + err.getvalue())
        self.assertEqual(bool(err.getvalue()), expected == 2)
        return json.loads((err if expected == 2 else out).getvalue().splitlines()[-1])

    def assert_private(self, value):
        for hidden in ("private", str(self.root)):
            self.assertNotIn(hidden, value)

    def reports(self, reply):
        receipt, plan = (self.out / n for n in ("optimization.json", "tuning.json"))
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        for item in self.out.iterdir():
            self.assertEqual(item.stat().st_mode & 0o777, 0o700 if item.is_dir() else 0o600)
        self.assertEqual(digest(receipt), reply["sha256"])
        self.assertEqual(digest(plan), reply["tuning_sha256"])
        self.assert_private(receipt.read_text() + plan.read_text())
        a, b = json.loads(receipt.read_bytes()), json.loads(plan.read_bytes())
        for key in ("selected", "model_id", "quality_approved"):
            self.assertEqual(a[key], reply[key])
            self.assertEqual(a[key], b[key])
        self.assertFalse(a["production_approved"] or a["quality_approved"])
        self.assertEqual(a["tuning_sha256"], digest(plan))
        self.assertEqual(a["status"], reply["status"])
        self.assertEqual(a["target"], b["target"])
        return a, b

    def test_fit_matches_registered_sdk_inputs_and_keeps_one_workload_snapshot(self):
        self.rows[0]["text"] *= 7  # split request; the second segment's seed wraps to 0
        lexicon = self.orders.with_name("pronunciation.json")
        lexicon.write_bytes(b'{"VoxBay":"Vox Bay"}')
        self.rows[2]["text"] = "Welcome to VoxBay."
        self.write_orders(self.rows)
        text = Text(self.inv)
        prefixes = ((self.spoken.text, self.spoken.speech), ((), ()),
                    (tuple(text.encode(self.rows[2]["instruct_text"] + "<|endofprompt|>")), ()), ((), ()))
        expected = [(tuple(ids), prefix, speech, (row["seed"]+i) % 2**63)
                    for row, (prefix, speech) in zip(self.rows, prefixes, strict=True)
                    for i, ids in enumerate(text.segments(row["text"].replace("VoxBay", "Vox Bay")))]
        self.assertGreater(len(expected), len(self.rows))
        self.assertEqual(expected[1][-1], 0)

        def progress(stage):
            if stage == "calibration":
                self.write_orders([request("missing", "zero_shot")])

        opts = opt.parser().parse_args(self.argv("--fit-w8a8", "bf16", "--fit-steps", "2",
                                                  "--lexicon", lexicon, "--lexicon-sha256", digest(lexicon)))
        before = vars(opts).copy()
        log = StringIO()
        with redirect_stdout(log):
            reply = opt.optimize(opts, progress)
        self.assert_private(log.getvalue())
        self.assertEqual(vars(opts), before)
        self.assertEqual(self.seen, expected * 4)  # fit + warm-up + two measurements
        result, plan = self.reports(reply)
        self.assertEqual((reply["status"], reply["selected"]), ("selected", 0))
        self.assertFalse(result["bundled_model"] or result["options"]["w8a8"])
        self.assertIsNone(result["options"]["calibration_sha256"])
        self.assertEqual(plan["results"][0]["evidence"]["routes"]["decode"], {"1": 2*len(expected)})
        self.assertEqual(result["voice_pack_sha256"], self.pin)
        self.assertEqual(digest(self.pack), digest(self.out / "voices.safetensors"))
        self.assertEqual(digest(self.pack), self.pin)
        info = result["calibration"]
        path = self.out / "calibration.safetensors"
        self.assertEqual(info["sha256"], digest(path))
        gains, identity = quant.read_calibration(self.lm, self.inv, "bf16", path, info["sha256"])
        self.assertEqual(identity, info["calibration_id"])
        self.assertEqual(set(gains), set(dict(quant.projections(self.lm))))
        observed = sum(len(t) + len(p) + len(s) + 2 + 2 for t, p, s, _ in expected)
        self.assertEqual((info["rows"], info["segments"], info["observed_tokens"]),
                         (len(self.rows), len(expected), observed))
        self.inv.verify()

    def test_rejected_timing_and_silent_baseline_publish_no_usable_selection(self):
        self.write_orders([dict(self.rows[1], stream=True)])
        for case in ("timing", "silence"):
            with self.subTest(case=case):
                self.out = self.root / case
                if case == "silence":
                    self.audio.zero_()
                result, plan = self.reports(self.call(1, "--max-ttfa-ms", 0))
                self.assertEqual(result["status"], "no_candidate")
                self.assertIsNone(result["selected"])
                self.assertIsNone(result["options"])
                row, = plan["results"]
                if case == "silence":
                    self.assertEqual(row["failed"], "invalid_audio")
                    self.assertIsNone(row["evidence"])
                else:
                    self.assertIsNone(row["failed"])
                    self.assertIn("ttfa_p95_ms", tuning.rejections(row["evidence"], plan["policy"], row["options"]))
                self.assertRaises(ValueError, tuning.load_tuning, self.out / "tuning.json", self.inv,
                                  device="cpu", sha256=result["tuning_sha256"])

    def test_rejected_plan_is_also_checked_after_writing(self):
        self.write_orders([dict(self.rows[1], stream=True)])
        opts = opt.parser().parse_args(self.argv("--max-ttfa-ms", 0))
        with redirect_stdout(StringIO()), patch.object(opt, "_save", wraps=opt._save) as saved:
            def corrupt(stage):
                if stage == "verification":
                    path, plan = saved.call_args.args
                    self.assertIsNone(plan["selected"])
                    path.write_bytes(b"truncated")

            with self.assertRaises(ValueError):
                opt.optimize(opts, corrupt)
        self.assertFalse(self.out.exists())

    def test_multibyte_instruction_can_exceed_1024_tokens(self):
        # The public request limit is in Unicode characters. A two-token BPE
        # encoding per character can exceed 1024 IDs within that contract.
        instruction = "深" * 513
        ids = [4, 5] * len(instruction) + [6]
        self.write_orders([dict(self.rows[2], instruct_text=instruction)])
        encode = Text.encode
        with patch.object(Text, "encode", lambda obj, s: ids if s == instruction + "<|endofprompt|>" else encode(obj, s)):
            self.call(0, "--fit-w8a8", "bf16", "--fit-steps", 1)
            # A raw corpus retains its own 1024-token limit. An input record
            # must never be able to grant itself the registered-request budget.
            raw = dict(text="private phrase", instruct_text=instruction)
            self.write_orders([raw])
            with self.assertRaisesRegex(ValueError, "instruction token length"):
                fit.collect(self.lm, self.inv, fit.examples(self.orders), 1, 8)
            self.write_orders([dict(raw, _instruction_limit=4096)])
            self.assertRaises(ValueError, fit.examples, self.orders)
        self.assertEqual([(p, s) for _, p, s, _ in self.seen], [(tuple(ids), ())] * 4)

    def test_imported_model_owns_the_calibration_and_speakers(self):
        sample = self.sample
        torch.save({k: t + 1 for k, t in sample.parts["flow"].items()}, sample.flow)
        report = cv2_prepare.prepare(sample.flow, model_dir=self.src, base_id=self.inv.model_id, component="flow")
        self.write_orders(self.rows[-1:])
        reply = self.call(0, "--source", sample.flow, "--input-id", report["input_id"], "--component", "flow",
                          "--model-dir", self.src, "--base-id", self.inv.model_id, "--include-speakers",
                          "--fit-w8a8", "fp16", "--fit-steps", "0", pack=False, direct=False)
        result, _ = self.reports(reply)
        self.assertTrue(result["bundled_model"])
        self.assertIsNone(result["voice_pack_sha256"])
        new = inventory.inspect_model(self.out / "model")
        self.assertNotEqual(new.model_id, self.inv.model_id)
        self.assertEqual(result["model_id"], new.model_id)
        path = self.out / "calibration.safetensors"
        pin = result["calibration"]["sha256"]
        quant.read_calibration(self.lm, new, "fp16", path, pin)
        self.assertRaises(ValueError, quant.read_calibration, self.lm, self.inv, "fp16", path, pin)
        self.inv.verify()

    def test_stale_scales_block_measurement_even_with_their_correct_file_digest(self):
        path = self.root / "old.safetensors"
        gains = {key: torch.ones(op.in_features) for key, op in quant.projections(self.lm)}

        def write(inv=self.inv, precision="bf16"):
            path.write_bytes(quant.calibration_bytes(self.lm, inv, precision, gains,
                                                    corpus_id="b"*64, rows=1, tokens=10))
            return digest(path)

        tune._check_calibration(self.inv, "bf16", path, write())
        self.assertRaises(ValueError, tune._check_calibration, self.inv, "bf16", path, "0"*64)
        # This is a target descriptor only. Neither device resolution nor any
        # candidate, including the floating control, may start.
        target = dict(device="npu:0", baseline="fused", precision="bf16")
        other = SimpleNamespace(model_id="cv2-" + "0"*64)
        with (patch.object(tune, "target_for", return_value=target),
              patch.object(tune, "_run", side_effect=AssertionError) as start,
              patch.object(tune, "_release") as release):
            for kind in ("inventory", "precision", "packed"):
                with self.subTest(kind=kind):
                    if kind == "packed":
                        with torch.no_grad():
                            self.lm.layers[0].qkv.weight[0, 0].add_(1.)
                    pin = write(other if kind == "inventory" else self.inv,
                                "fp16" if kind == "precision" else "bf16")
                    args = self.argv("--device", "npu:0", "--allow-approximate", "--calibration", path,
                                     "--calibration-sha256", pin)
                    with self.assertRaisesRegex(ValueError, "calibration identity"):
                        opt.optimize(opt.parser().parse_args(args))
                    self.assertFalse(self.out.exists())
            start.assert_not_called()
            release.assert_not_called()

    def test_wrong_voice_kind_alias_conflict_and_bad_pin_do_not_reach_fit(self):
        with patch.object(fit, "calibrate", side_effect=AssertionError) as launch:
            for name, mode in (("missing", "zero_shot"), ("private-ref", "sft"),
                               ("private-trained", "cross_lingual"), ("private-audio", "zero_shot")):
                self.write_orders([request(name, mode)])
                self.assertEqual(self.call(2, "--fit-w8a8", "bf16")["stage"], "voices")
            self.write_orders(self.rows[:1])
            self.pin = "1"*64
            self.assertEqual(self.call(2, "--fit-w8a8", "bf16")["stage"], "voices")
            self.pack.unlink()
            self.pin = self.write_pack({"private-trained": self.spoken, "private-ref": self.spoken})
            self.assertEqual(self.call(2, "--fit-w8a8", "bf16")["stage"], "voices")
            launch.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_manifest_extracts_once_for_fit_and_all_measurements(self):
        path, clip = self.root / "manifest.json", self.root / "sample.wav"
        with wave.open(str(clip), "wb") as f:
            f.setparams((1, 2, 24000, 0, "NONE", "NONE"))
            f.writeframes((self.audio * 32768).short().numpy().astype("<i2").tobytes())
        path.write_text(json.dumps({"private-ref": dict(prompt_wav=clip.name, prompt_text="private prompt")}))
        self.write_orders(self.rows[:1])
        extracted = []

        def extract(tokens, data):
            extracted.append(tuple(tokens))
            self.assertEqual(data.read(4), b"RIFF")
            return frontend.Prompt(tuple(tokens), self.spoken.speech, self.spoken.mel, self.spoken.embedding)

        self.acoustic.extract = extract
        result, _ = self.reports(self.call(0, "--voices", path, "--fit-w8a8", "bf16", pack=False))
        self.assertEqual(len(extracted), 1)
        self.assertEqual([(p, s) for _, p, s, _ in self.seen], [(extracted[0], self.spoken.speech)] * 4)
        self.assertEqual(result["voice_pack_sha256"], digest(self.out / "voices.safetensors"))

    def test_existing_and_concurrently_created_destinations_survive(self):
        self.write_orders(self.rows[-1:])
        self.out.mkdir()
        marker = self.out / "unrelated"
        marker.write_bytes(b"preserve")
        self.assertEqual(self.call(2)["stage"], "preflight")
        self.assertEqual(marker.read_bytes(), b"preserve")
        self.out = self.src / "forbidden"
        self.assertEqual(self.call(2)["stage"], "preflight")
        self.assertFalse(self.out.exists())
        self.out = self.root / "racing"
        before = set(self.root.iterdir())

        def collide(stage):
            if stage == "publish":
                self.out.mkdir()  # even an empty destination may not be replaced

        with redirect_stdout(StringIO()), self.assertRaises(cv2_fetch.Failure):
            opt.optimize(opt.parser().parse_args(self.argv()), collide)
        self.assertEqual(set(self.root.iterdir()), before | {self.out})
        self.assertEqual(list(self.out.iterdir()), [])
        self.inv.verify()

    def test_changed_calibration_pack_or_model_aborts_publication(self):
        self.write_orders(self.rows[-1:])
        opts = opt.parser().parse_args(self.argv("--fit-w8a8", "bf16", "--fit-steps", 0))
        before = set(self.root.iterdir())
        for kind in ("calibration", "voices", "source"):
            with (self.subTest(kind=kind), redirect_stdout(StringIO()),
                  patch.object(opt, "_save", wraps=opt._save) as saved):
                def change(stage):
                    if stage == "verification":
                        work = saved.call_args.args[0].parent
                        path = self.src / "cosyvoice2.yaml" if kind == "source" else work / (kind + ".safetensors")
                        path.write_bytes(b"changed")

                with self.assertRaises(ValueError):
                    opt.optimize(opts, change)
                self.assertEqual(set(self.root.iterdir()), before)

    def test_failed_collection_removes_hooks_and_preserves_model(self):
        rows = fit._registered(self.inv, tune._requests(self.orders), self.pack, self.pin)
        random_state = torch.get_rng_state()
        original = {k: t.clone() for k, t in self.lm.named_parameters()}
        owner = self.lm.owner
        with torch.inference_mode():
            with patch.object(llm, "sample", side_effect=RuntimeError("private error")):
                with self.assertRaisesRegex(RuntimeError, "private error"):
                    fit.collect(self.lm, self.inv, rows, 1, 8)
            obs, _, _ = fit.collect(self.lm, self.inv, rows, 1, 8)
            _, stats = fit.fit(self.lm, obs, "bf16", "auto")
        self.assertLessEqual(stats["selected_relative_l2"], stats["unit_relative_l2"])
        self.assertTrue(torch.equal(random_state, torch.get_rng_state()))
        self.assertIs(owner, self.lm.owner)
        self.assertTrue(all(not op._forward_pre_hooks for _, op in quant.projections(self.lm)))
        for key, param in self.lm.named_parameters():
            self.assertTrue(torch.equal(param, original[key]))


if __name__ == "__main__":
    unittest.main()
