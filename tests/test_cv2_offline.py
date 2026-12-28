"""CPU-only request contract, complete-file publication and ordered offline accounting."""
from contextlib import nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import wave

PACKAGES = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    arg = sys.argv.index("--stage")
    PACKAGES = Path(sys.argv[arg+1]).resolve(strict=True) / "app"
    del sys.argv[arg:arg+2]
sys.path.insert(0, str(PACKAGES))
from models.cosyvoice2 import SpeechTokenLimit
from models.cosyvoice2.requests import parse_request, validate_request
from core.batching.streams import StreamBatcher
from offline.tts import MAX_ROW_BYTES, run_orders
from models.cosyvoice2.adapter import Synthesis
from models.cosyvoice2.token_cache import OfflineTokens, offline_ids


class Contract(unittest.TestCase):
    def test_defaults_and_boundaries(self):
        row = {"text": "合成文本", "voice": "test"}
        self.assertEqual(validate_request(row, ["test"]), dict(row, mode="zero_shot", seed=None,
                                                              stream=False, speed=1., instruct_text=""))
        self.assertEqual(set(row), {"text", "voice"})
        for mode in ("sft", "cross_lingual", "zero_shot"):
            for speed in (.5, 1, 2):
                job = validate_request(dict(row, speed=speed, mode=mode, seed=0), ["test"])
                self.assertEqual((job["mode"], job["speed"]), (mode, speed))
        item = dict(row, stream=True, speed=1., mode="instruct2", instruct_text="慢"*1024, seed=2**63-1)
        self.assertEqual(parse_request(json.dumps(item).encode(), ["test"], max_chars=4), item)

    def test_invalid_request(self):
        row = {"text": "hello", "voice": "test"}
        for update in [dict(text=" "), dict(text="\udcff"), dict(text="a\x00b"), dict(voice="unknown"),
                       dict(mode="instruct2"), dict(mode="instruct2", instruct_text="\t"), dict(mode=[]),
                       dict(instruct_text=""), dict(seed=False), dict(seed=-1), dict(seed=2**63),
                       dict(seed=4.), dict(speed=float("nan")), dict(stream=True, speed=2),
                       dict(speed=.4999), dict(speed=True), dict(speed=2.1), dict(stream=1),
                       dict(output="../test.wav"), dict(eos_retries=1)]:
            with self.subTest(fields=list(update)), self.assertRaises(ValueError):
                validate_request(dict(row, **update), ["test"])
        with self.assertRaisesRegex(ValueError, "text_too_long"):
            validate_request(row, ["test"], max_chars=4)
        with self.assertRaisesRegex(ValueError, "instruct_too_long"):
            validate_request(dict(row, mode="instruct2", instruct_text="x"*1025), ["test"])

    def test_invalid_json(self):
        for invalid in (b'{"voice":"test","text":"a","text":"b"}', b'\xff', b'{"speed":NaN}',
                        b"{", b'{"speed":Infinity}'):
            with self.assertRaisesRegex(ValueError, "invalid_json"):
                parse_request(invalid, ["test"])
        # Depth limits depend on the Python decoder. A nested array is never a request.
        self.assertRaises(ValueError, parse_request, b'['*5000 + b']'*5000, ["test"])


class Model:
    sample_rate = 24000

    def __init__(self):
        self.started = []
        self.closed = []

    def list_available_spks(self):
        return ["voice"]

    def synthesize(self, text, *, voice, mode, seed, instruct_text, speed, stream):
        self.started.append(text)
        try:
            if text == "empty":
                return
            if text == "odd":
                yield b"\x01"
            yield bytes((ord(text[0]), 0))*12000
            if text == "failure":
                raise RuntimeError("sensitive input")
            yield b"\x04\x00"*12000
        finally:
            self.closed.append(text)


class Orders(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "requests"
        self.dest = self.root / "out"
        self.model = Model()

    def load(self, *items):
        lines = (i if isinstance(i, dict) else dict(text=i, voice="voice") for i in items)
        self.source.write_text("".join(json.dumps(v) + "\n" for v in lines))

    def test_multi_voice_order_admits_distinct_decodes_first(self):
        from offline.tts import _decode_order, _read
        a = dict(text="First", voice="a", seed=0, mode="cross_lingual")
        b = dict(a, voice="b", speed=0.9)
        self.load(a, b, dict(a, text="Other"), dict(b, text="Other"),
                  dict(a, mode="zero_shot"), dict(b, mode="zero_shot"),
                  dict(a, seed=None), dict(b, seed=None),
                  dict(a, text_language="en-GH"), dict(a, text_language="en-NG"),
                  dict(a, seed=1), dict(a, mode="instruct2", instruct_text="Slow"),
                  dict(b, mode="instruct2", instruct_text="Fast"))
        rows, tasks = _read(self.source, {"a", "b"})
        planned = _decode_order(tasks, 2)
        self.assertEqual([row["index"] for row, _ in planned], [0, 2, 1, 3, *range(4, 13)])
        self.assertEqual([row["index"] for row in rows], list(range(13)))
        self.assertIs(_decode_order(tasks[4:], 3)[0][0], rows[4])
        for row, _ in planned:
            self.assertIs(row, rows[row["index"]])

    def test_multi_voice_job_reuses_only_eligible_segments(self):
        class Voices(Model):
            def list_available_spks(self):
                return ["a", "b"]

            def synthesize(self, text, *, voice, mode, seed, instruct_text, **other):
                def decode():
                    self.started.append(mode)
                    yield from (31, 17)
                row = Synthesis(text, None, mode, seed, instruction=tuple(map(ord, instruct_text)))
                ids = offline_ids(self, row, list(map(ord, text)), decode())
                # Simulate speaker conditioning after decoding.
                yield bytes((sum(ids), ord(voice)))

        model = Voices()
        rows = [dict(voice=v, text="Good morning", mode="cross_lingual", seed=11) for v in "ab"]
        self.load(*rows, dict(rows[0], seed=12), dict(rows[0], seed=None),
                  *(dict(row, mode="zero_shot") for row in rows),
                  *(dict(rows[0], mode="instruct2", instruct_text=t) for t in ("soft", "firm")))
        report = run_orders(model, self.source, self.dest, workers=3, reuse_speech_tokens=True)
        self.assertEqual(report["completed"], 8)
        self.assertEqual(report["speech_tokens"], dict(decodes=4, reused=1, reused_tokens=2))
        self.assertEqual(len(model.started), 7)
        self.assertNotEqual((self.dest/"000000.wav").read_bytes(), (self.dest/"000001.wav").read_bytes())
        follow = run_orders(model, self.source, self.root / "new")
        self.assertNotIn("speech_tokens", follow)
        self.assertEqual(len(model.started), 15)

    def test_failed_decoder_does_not_publish_partial_tokens(self):
        pool = OfflineTokens()
        row = Synthesis("hi", None, "sft", 0)

        def fail():
            yield 8
            raise SpeechTokenLimit()

        with pool.activate():
            with self.assertRaises(SpeechTokenLimit):
                list(offline_ids(self, row, [1], fail()))
            self.assertEqual(list(offline_ids(self, row, [1], iter((4, 5)))), [4, 5])
            self.assertEqual(list(offline_ids(self, row, [1], iter(()))), [4, 5])
        self.assertEqual(pool.stats(), dict(decodes=2, reused=1, reused_tokens=2))

    def test_order_and_timing(self):
        self.load("a", "bbb", "ccc", "de")
        with patch("offline.tts.perf_counter_ns", side_effect=[0, 500_000_000, 2_000_000_000]):
            r = run_orders(self.model, self.source, self.dest, price_per_hour=10)
        self.assertEqual(self.model.started, ["bbb", "ccc", "de", "a"])
        self.assertEqual(self.model.started, self.model.closed)
        self.assertEqual((r["scheduled"], r["completed"], r["failed"]), (4, 4, 0))
        self.assertEqual((r["preflight_s"], r["wall_s"], r["audio_s"], r["audio_s_per_s"]), (.5, 2, 4, 2))
        self.assertEqual(r["cost_per_audio_hour"], 5)
        self.assertFalse(r["quality_approved"])
        self.assertEqual(stat.S_IMODE(self.dest.stat().st_mode), 0o700)
        for i, row in enumerate(r["rows"]):
            self.assertEqual((row["index"], row["file"], row["frames"]), (i, f"{i:06d}.wav", 24000))
            wav = self.dest / row["file"]
            self.assertEqual(stat.S_IMODE(wav.stat().st_mode), 0o600)
            with wave.open(str(wav)) as reader:
                self.assertEqual(reader.getparams()[:4], (1, 2, 24000, 24000))
                self.assertEqual(reader.readframes(1), bytes((97+i, 0)))

    def test_partial_order(self):
        self.load("valid", "failure", "odd", "empty", dict(text="stream", voice="voice", stream=True),
                  dict(text="unknown", voice="other"), dict(text="bad", voice="voice", output="../oops"))
        with self.source.open("ab") as f:
            f.write(b"\xff\n")
        report = run_orders(self.model, self.source, self.dest, eos_retries=3)
        self.assertEqual((report["scheduled"], report["completed"], report["failed"]), (8, 1, 7))
        self.assertEqual((report["attempts"], report["eos_failures"], report["recovered"]), (4, 0, 0))
        self.assertEqual([r["attempts"] for r in report["rows"]], [1, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(report["audio_s"], 1.)
        self.assertEqual(report["errors"], {"invalid_pcm": 2, "RuntimeError": 1,
                         "offline_requires_nonstreaming": 1, "unknown_voice": 1,
                         "invalid_fields": 1, "invalid_json": 1})
        self.assertEqual(set(p.name for p in self.dest.iterdir()), {"000000.wav"})
        self.assertNotIn("sensitive input", json.dumps(report))
        self.assertEqual(self.model.started, self.model.closed)
        self.assertEqual(len(self.model.started), 4)

    def test_eos_restarts_the_entire_row_after_discarding_staging(self):
        self.load(dict(text="private text", voice="voice", seed=2**63-1,
                       mode="instruct2", instruct_text="private instruction"))
        events = []
        unlink = os.unlink

        def remove(name, **kwargs):
            unlink(name, **kwargs)
            events.append("removed")

        def synthesize(**args):
            events.append(args["seed"])
            try:
                if args["seed"] != 1:
                    yield b"\x01\x00"*12000
                    yield b"\x02\x00"*12000
                    raise SpeechTokenLimit("private decoder state")
                yield b"\x03\x00"*24000
            finally:
                events.append("closed")

        self.model.synthesize = synthesize
        with patch("offline.tts.os.unlink", side_effect=remove), \
                patch("offline.tts.perf_counter_ns", side_effect=[0, 500_000_000, 4_000_000_000]):
            result = run_orders(self.model, self.source, self.dest, eos_retries=2, price_per_hour=10)
        self.assertEqual(events, [2**63-1, "closed", "removed", 0, "closed", "removed", 1, "closed", "removed"])
        self.assertEqual((result["scheduled"], result["completed"], result["failed"], result["errors"]),
                         (1, 1, 0, {}))
        self.assertEqual((result["attempts"], result["eos_failures"], result["recovered"]), (3, 2, 1))
        self.assertEqual((result["preflight_s"], result["wall_s"], result["audio_s"], result["audio_s_per_s"],
                          result["requests_per_s"], result["cost_per_audio_hour"]), (.5, 4, 1, .25, .25, 40))
        self.assertEqual(result["rows"], [dict(index=0, file="000000.wav", frames=24000,
                                               attempts=3, eos_failures=2, ok=True, error=None)])
        self.assertEqual(list(self.dest.iterdir()), [self.dest / "000000.wav"])
        with wave.open(str(self.dest / "000000.wav")) as wav:
            self.assertEqual(wav.readframes(24001), b"\x03\x00"*24000)
        for private in ("private", "voice", str(2**63-1), str(self.root)):
            self.assertNotIn(private, json.dumps(result))

    def test_no_eos_default_off_and_exhaustion_preserve_unset_seed(self):
        self.load("unspecified")
        seeds = []

        def fail(**args):
            seeds.append(args["seed"])
            raise SpeechTokenLimit("private failure before first packet")

        self.model.synthesize = fail
        for limit in range(4):
            seeds.clear()
            dest = self.root / str(limit)
            opts = dict(eos_retries=limit) if limit else {}
            result = run_orders(self.model, self.source, dest, **opts)
            self.assertEqual(seeds, [None]*(limit+1))
            self.assertEqual((result["eos_retries"], result["attempts"], result["eos_failures"],
                              result["recovered"]), (limit, limit+1, limit+1, 0))
            self.assertEqual(result["rows"], [dict(index=0, file=None, frames=0, ok=False,
                                                   attempts=limit+1, eos_failures=limit+1, error="SpeechTokenLimit")])
            self.assertEqual(result["errors"], {"SpeechTokenLimit": 1})
            self.assertEqual((result["completed"], result["failed"], result["audio_s"]), (0, 1, 0))
            self.assertEqual(list(dest.iterdir()), [])
            self.assertNotIn("private", json.dumps(result))

    def test_non_eos_error_ends_retries_even_after_a_token_limit(self):
        self.load(dict(voice="voice", text="private", seed=42))
        for failure in (RuntimeError, TimeoutError, ValueError, OSError):
            def synthesize(**args):
                yield b"\x01\x00"
                if args["seed"] == 42:
                    raise SpeechTokenLimit
                raise failure("speech token limit reached without EOS")

            self.model.synthesize = synthesize
            dest = self.root / failure.__name__
            report = run_orders(self.model, self.source, dest, eos_retries=3)
            self.assertEqual(report["errors"], {failure.__name__: 1})
            self.assertEqual((report["attempts"], report["eos_failures"], report["recovered"]), (2, 1, 0))
            self.assertEqual(list(dest.iterdir()), [])

    def test_file_failures_do_not_trigger_retries(self):
        self.load("valid")
        for i, target in enumerate(("offline.tts.wave.Wave_write.writeframesraw", "offline.tts.os.link")):
            dest = self.root / str(i)
            # Even a mislabelled file error must not rerun the synthesizer.
            with patch(target, side_effect=SpeechTokenLimit):
                result = run_orders(self.model, self.source, dest, eos_retries=3)
            self.assertEqual((result["attempts"], result["eos_failures"], result["failed"]), (1, 0, 1))
            self.assertEqual(list(dest.iterdir()), [])
        self.assertEqual(self.model.started, self.model.closed)
        self.assertEqual(len(self.model.started), 2)

        def limit(**args):
            raise SpeechTokenLimit

        self.model.synthesize = limit
        with patch("offline.tts.os.unlink", side_effect=OSError):
            result = run_orders(self.model, self.source, self.dest, eos_retries=3)
        self.assertEqual((result["attempts"], result["eos_failures"], result["recovered"]), (1, 1, 0))
        self.assertEqual(result["errors"], {"OSError": 1})
        self.assertFalse((self.dest / "000000.wav").exists())

    def test_only_the_affected_batch_member_retries(self):
        batches = []

        def produce(items):
            batches.append(items)
            yield [b"\x07\x00" for _ in items]
            yield [SpeechTokenLimit("private") if seed == 10 else b"\x08\x00" for seed in items]

        batcher = StreamBatcher(produce, 2, wait=.05)
        self.addCleanup(batcher.close)
        self.model.synthesize = lambda **kw: batcher.stream(kw["seed"])
        self.load(*(dict(text="private", voice="voice", seed=seed) for seed in (10, 20)))
        result = run_orders(self.model, self.source, self.dest, workers=2, eos_retries=1)
        self.assertEqual(sorted(seed for batch in batches for seed in batch), [10, 11, 20])
        self.assertEqual((result["completed"], result["failed"], result["recovered"]), (2, 0, 1))
        self.assertEqual([(r["attempts"], r["eos_failures"], r["frames"]) for r in result["rows"]],
                         [(2, 1, 2), (1, 0, 2)])
        self.assertNotIn("private", json.dumps(result))

    def test_batch_cli_reports_final_status_and_prior_failures(self):
        from sdk import cosyvoice2

        def synthesize(**args):
            if args["seed"] == 10:
                raise SpeechTokenLimit("private")
            yield b"\x08\x00"

        self.model.synthesize = synthesize
        self.load(dict(text="private", voice="voice", seed=10))
        for limit in (0, 1):
            argv = ["cv2", "batch", "--model-dir", str(self.root), "--requests", str(self.source),
                    "--output-dir", str(self.root / str(limit))]
            if limit:
                argv.extend(["--eos-retries", "1"])
            output = io.StringIO()
            with patch.object(sys, "argv", argv), redirect_stdout(output), \
                    patch.object(cosyvoice2, "CosyVoice2", return_value=nullcontext(self.model)):
                self.assertEqual(cosyvoice2.main(), 1-limit)
            self.assertNotIn("private", output.getvalue())
            result = json.loads(output.getvalue())
            self.assertEqual((result["attempts"], result["eos_failures"], result["recovered"]), (limit+1, 1, limit))

    def test_workers_and_out_of_order_completion(self):
        self.load("second", "first")
        barrier = threading.Barrier(2, timeout=3)
        finished = threading.Event()
        original = self.model.synthesize

        def synthesize(**args):
            barrier.wait()
            if args["text"] == "second" and not finished.wait(3):
                raise TimeoutError
            yield from original(**args)
            finished.set()

        self.model.synthesize = synthesize
        report = run_orders(self.model, self.source, self.dest, workers=2)
        self.assertEqual(self.model.closed, ["first", "second"])
        self.assertEqual(report["completed"], 2)
        with wave.open(str(self.dest / "000000.wav")) as wav:
            self.assertEqual(wav.readframes(1), b"s\x00")

    def test_one_failed_decoder_row_does_not_drop_batch_mate(self):
        def produce(items):
            yield [ValueError("sensitive input") if x == "bad" else b"\x07\x00" for x in items]
            yield [None if x == "bad" else b"\x08\x00" for x in items]

        batcher = StreamBatcher(produce, 2, wait=.5)
        self.addCleanup(batcher.close)
        self.model.synthesize = lambda **kw: batcher.stream(kw["text"])
        self.load("bad", "good")
        result = run_orders(self.model, self.source, self.dest, workers=2)
        self.assertEqual((result["completed"], result["failed"]), (1, 1))
        self.assertEqual(result["rows"][0]["error"], "ValueError")
        self.assertEqual(result["rows"][1]["frames"], 2)
        self.assertEqual(list(self.dest.iterdir()), [self.dest / "000001.wav"])
        self.assertNotIn("sensitive input", json.dumps(result))

    def test_backend_exit_drops_only_its_own_staging_file(self):
        def synthesize(**kwargs):
            yield b"\x03\x00"
            if kwargs["text"] == "bad":
                raise SystemExit("private decoder state")

        self.model.synthesize = synthesize
        self.load("bad", "ok")
        for workers in (1, 2):
            dest = self.root / str(workers)
            result = run_orders(self.model, self.source, dest, workers=workers)
            self.assertEqual(result["errors"], {"SystemExit": 1})
            self.assertEqual(list(dest.iterdir()), [dest / "000001.wav"])
            self.assertNotIn("private", json.dumps(result))

    def test_large_rows_count_once_and_keep_following_rows(self):
        row = json.dumps(dict(text="valid", voice="voice")).encode()
        exact = row.ljust(MAX_ROW_BYTES)
        self.source.write_bytes(exact + b"\r\n" + exact + b" \n" + exact*5 + b"\n" + row + b"\n" + exact*2)
        result = run_orders(self.model, self.source, self.dest)
        self.assertEqual((result["scheduled"], result["completed"]), (5, 2))
        self.assertEqual(result["errors"], {"body_too_large": 3})
        self.assertEqual([r["index"] for r in result["rows"] if r["ok"]], [0, 3])
        self.assertEqual(self.model.started, ["valid", "valid"])

    def test_invalid_order_or_options_do_not_start(self):
        self.load()
        self.assertRaises(ValueError, run_orders, self.model, self.source, self.dest)
        self.load("valid")
        for invalid in (-1, 4, True, False, 1., "1", None):
            with self.assertRaisesRegex(ValueError, "invalid_eos_retries"):
                run_orders(self.model, self.source, self.dest, eos_retries=invalid)
        for opts in [dict(workers=True), dict(workers=0), dict(price_per_hour=-1),
                     dict(price_per_hour=float("nan")), dict(price_per_hour=10**400)]:
            self.assertRaises(ValueError, run_orders, self.model, self.source, self.dest, **opts)
        self.model.sample_rate = 16000
        self.assertRaises(ValueError, run_orders, self.model, self.source, self.dest)
        self.assertFalse(self.model.started)
        self.assertFalse(self.dest.exists())

    def test_output_path_protection(self):
        self.load("valid")
        self.dest.mkdir()
        link = self.root / "link"
        link.symlink_to(self.dest, target_is_directory=True)
        for unsafe in (self.dest, link, link / "child", self.dest / ".." / "escape"):
            self.assertRaises((ValueError, OSError), run_orders, self.model, self.source, unsafe)
        self.assertFalse(self.model.started)
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_publish_does_not_clobber(self):
        self.load("valid")
        guard = self.root / "guard"
        guard.write_bytes(b"protected")
        original = self.model.synthesize

        def synthesize(**args):
            (self.dest / "000000.wav").symlink_to(guard)
            yield from original(**args)

        self.model.synthesize = synthesize
        report = run_orders(self.model, self.source, self.dest)
        self.assertEqual(report["errors"], {"FileExistsError": 1})
        self.assertEqual(guard.read_bytes(), b"protected")
        self.assertEqual(list(self.dest.iterdir()), [self.dest / "000000.wav"])

    def test_replaced_output_directory_cannot_redirect_writes(self):
        self.load("valid")
        target = self.root / "other"
        target.mkdir()
        original = self.model.synthesize

        def synthesize(**args):
            self.dest.rename(self.root / "moved")
            self.dest.symlink_to(target, target_is_directory=True)
            yield from original(**args)

        self.model.synthesize = synthesize
        with self.assertRaisesRegex(OSError, "output_directory_changed"):
            run_orders(self.model, self.source, self.dest)
        self.assertEqual(list(target.iterdir()), [])

    def test_replaced_staging_file_is_neither_published_nor_deleted(self):
        self.load("valid")
        original = self.model.synthesize

        def synthesize(**args):
            part = next(self.dest.glob("*.part"))
            part.unlink()
            part.symlink_to(self.source)
            yield from original(**args)

        self.model.synthesize = synthesize
        result = run_orders(self.model, self.source, self.dest)
        self.assertEqual(result["failed"], 1)
        self.assertFalse((self.dest / "000000.wav").exists())
        self.assertTrue(next(self.dest.glob("*.part")).is_symlink())


if __name__ == "__main__":
    unittest.main()
