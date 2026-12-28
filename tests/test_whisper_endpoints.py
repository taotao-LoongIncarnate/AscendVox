"""Single-session preview reuse with bounded PCM, VAD and private replay evidence."""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools"), str(ROOT / "tests")]

from faster_whisper import Segment, WhisperModel, Word
from audio.vad import StreamSegmenter
from models.whisper.search import TokenLimitError
from whisper_eval.sdk_stream import Settings, plan_for, replay, review

RATE = 16000
VAD = dict(min_silence_duration_ms=800, speech_pad_ms=160)
CONFIG = dict(chunk_length=4., preview_interval=3., endpoint_preview_delay=.1, vad_parameters=VAD)
VOICE = np.rint(8000*np.sin(2*np.pi*240*np.arange(30*512)/RATE)).astype("<i2").tobytes()
MAYBE = VOICE + bytes(10*512*2)
REST = bytes(40*512*2)


class Fixture:
    stream = WhisperModel.stream
    transcribe_stream = WhisperModel.transcribe_stream
    supported_languages = ("en", "es")
    model_id = "local"
    max_length = 256

    def __init__(self, confidence=1., failures=0):
        self.confidence, self.failures, self.calls = confidence, failures, 0
        self.last = None

    def _check(self):
        return self

    def transcribe(self, data, **options):
        temperature = options.get("temperature", 0.)
        config = SimpleNamespace(temperatures=temperature if isinstance(temperature, tuple) else (temperature,),
                                 initial_prompt=options.get("initial_prompt"), suppress_tokens=(),
                                 multilingual=False, prompt_reset_on_temperature=.5)
        info = SimpleNamespace(transcription_options=config, language="en", language_probability=self.confidence)
        if not len(data):
            return iter(()), info
        assert not options.get("vad_filter") and not options.get("condition_on_previous_text")
        self.calls += 1
        self.last = (config.initial_prompt, options.get("prefix"), options.get("language"), len(data))
        if self.failures:
            self.failures -= 1
            raise TokenLimitError("fixture")
        end = len(data) / RATE
        word = Word(0., end, " yes", 1.)
        return iter([Segment(1, 0, 0., end, word.word, [7], -.1, 1., .1, [word], 0., "en")]), info


class Endpoints(unittest.TestCase):
    def test_one_decode_and_confirmation_only_updates_prompt_once(self):
        model = Fixture()
        with model.stream(**CONFIG, condition_on_previous_text=True, initial_prompt=[3], prefix="x") as stream:
            update = stream.feed(MAYBE)
            self.assertFalse(update.committed)
            self.assertEqual(stream.pending_endpoint, (0, 35*512))
            self.assertEqual((stream.endpoint_previews, stream.endpoint_reuses), (1, 0))
            self.assertEqual(model.last, ([3], "x", None, 35*512))
            # Mutating a displayed list must not change a final or a prompt.
            update.preview[0].tokens.append(9)
            update.preview[0].words.clear()
            self.assertFalse(stream.feed(bytes(3200)).committed)
            result = stream.feed(REST, allow_preview=False)
            self.assertEqual((stream.endpoint_reuses, model.calls), (1, 1))
            self.assertEqual(result.committed[0].tokens, [7])
            self.assertEqual(len(result.committed[0].words), 1)
            self.assertFalse(result.preview)
            self.assertIsNone(stream.pending_endpoint)
            last = stream.feed(VOICE, final=True)
            self.assertEqual([r.id for r in last.committed], [2])
            self.assertEqual(model.last[:3], ([3, 7], None, "en"))
            self.assertEqual(model.calls, 2)

    def test_resume_before_real_pause_requires_new_full_decode(self):
        data = MAYBE + VOICE + REST
        with Fixture().stream(chunk_length=4., vad_parameters=VAD) as plain:
            expected = plain.feed(data, final=True).committed
        for allow in (True, False):
            model = Fixture()
            with model.stream(**CONFIG) as stream:
                old = stream.feed(MAYBE)
                self.assertTrue(old.preview)
                stream.feed(VOICE, allow_preview=allow)
                result = stream.feed(REST, final=True)
                self.assertEqual(result.committed, expected)
                self.assertEqual((model.calls, stream.endpoint_reuses), (2, 0))
                self.assertGreater(result.committed[0].end, old.preview[0].end)

    def test_reset_cancellation_session_isolation_and_sequence_rejection(self):
        model = Fixture()
        with model.stream(**CONFIG, require_offsets=True) as a, model.stream(**CONFIG) as b:
            a.feed(MAYBE, start_sample=0)
            with self.assertRaises(ValueError):
                a.feed(MAYBE, start_sample=0)
            with self.assertRaises(ValueError):
                a.flush(end_sample=0)
            self.assertIsNotNone(a.pending_endpoint)
            b.feed(MAYBE, final=True)
            self.assertEqual((b.endpoint_reuses, model.calls), (0, 2))
            a.flush(end_sample=len(MAYBE)//2)
            self.assertEqual((a.endpoint_reuses, model.calls), (1, 2))
            a.reset()
            self.assertEqual((a.endpoint_previews, a.endpoint_reuses), (0, 0))
            a.feed(MAYBE, start_sample=0)
            a.close()
            self.assertIsNone(a.pending_endpoint)
            a.reset()
            a.feed(MAYBE, final=True, start_sample=0)
            self.assertEqual((a.endpoint_reuses, model.calls), (0, 4))

    def test_weak_language_and_budget_exhaustion_never_enter_history(self):
        weak = Fixture(confidence=.1)
        with weak.stream(**CONFIG, language_lock_threshold=.7) as stream:
            self.assertFalse(stream.feed(MAYBE).preview)
            self.assertIsNone(stream.pending_endpoint)
            self.assertTrue(stream.flush().committed)
            self.assertEqual((stream.endpoint_previews, weak.calls), (0, 2))
        for count in (1, 2):
            model = Fixture(failures=count)
            with model.stream(**CONFIG, max_preview_tokens=24, max_new_tokens=24) as stream:
                self.assertFalse(stream.feed(MAYBE).preview)
                self.assertIsNone(stream.pending_endpoint)
                self.assertEqual(stream.preview_exhaustions, 1)
                if count == 1:
                    self.assertTrue(stream.flush().committed)
                else:
                    with self.assertRaises(TokenLimitError):
                        stream.flush()
                self.assertEqual((stream.endpoint_reuses, model.calls), (0, 2))

    def test_additional_preview_can_exhaust_full_context_but_final_remains_strict(self):
        for strategy in (dict(first_preview_interval=.5), dict(endpoint_preview_delay=.1)):
            options = dict(chunk_length=4., vad_parameters=VAD, preview_interval=3., **strategy)
            for failures in (1, 2):
                with self.subTest(strategy=strategy, failures=failures):
                    model = Fixture(failures=failures)
                    with model.stream(**options) as stream:
                        self.assertFalse(stream.feed(MAYBE).preview)
                        self.assertEqual(stream.preview_exhaustions, 1)
                        self.assertIsNone(stream.pending_endpoint)
                        if failures == 1:
                            self.assertTrue(stream.flush().committed)
                        else:
                            with self.assertRaises(TokenLimitError):
                                stream.flush()
                        self.assertEqual((stream.endpoint_reuses, model.calls), (0, 2))
        with Fixture(failures=1).stream(preview_interval=.5) as stream:
            with self.assertRaises(TokenLimitError):
                stream.feed(MAYBE)

    def test_unfinished_endpoint_keeps_the_previous_full_display(self):
        model = Fixture()
        with model.stream(**CONFIG, first_preview_interval=.5) as stream:
            initial = stream.feed(VOICE)
            self.assertTrue(initial.preview)
            model.failures = 1
            follow = stream.feed(MAYBE[len(VOICE):])
            self.assertEqual(initial.preview, follow.preview)
            self.assertIsNone(stream.pending_endpoint)
            self.assertEqual(stream.preview_exhaustions, 1)
            final = stream.feed(REST)
            self.assertTrue(final.committed)
            self.assertFalse(final.preview)
            self.assertEqual((model.calls, stream.endpoint_reuses), (3, 0))

    def test_first_preview_needs_speech_and_respects_congestion(self):
        model = Fixture()
        with model.stream(chunk_length=4., preview_interval=2., first_preview_interval=.5,
                          vad_parameters=VAD) as stream:
            self.assertFalse(stream.feed(bytes(6*RATE)).preview)
            self.assertEqual(stream.preview_rounds, 0)
            self.assertFalse(stream.feed(VOICE[:6400]).preview)
            self.assertFalse(stream.feed(VOICE[6400:], allow_preview=False).preview)
            self.assertTrue(stream.feed(bytes(3200)).preview)
            self.assertEqual(stream.preview_rounds, 1)
            self.assertTrue(stream.feed(REST).committed)
            self.assertTrue(stream.feed(VOICE).preview)
            self.assertEqual((stream.preview_rounds, stream.endpoint_reuses), (2, 0))

    def test_preview_selector_declines_without_copying_or_consuming(self):
        from unittest.mock import patch
        segmenter = StreamSegmenter(4., True, VAD)
        self.assertFalse(list(segmenter.push(MAYBE)))
        before = segmenter.pending
        with patch.object(segmenter, "_copy", side_effect=AssertionError):
            self.assertIsNone(segmenter.preview(select=lambda spans: not spans))
        self.assertEqual(before, segmenter.pending)
        self.assertEqual(segmenter.preview(), list(segmenter.push(b"", final=True)))

    def test_reject_mismatched_options_preserve_standalone_previews(self):
        model = Fixture()
        for opts in (dict(first_preview_interval=0), dict(first_preview_interval=3.1),
                     dict(endpoint_preview_delay=True), dict(endpoint_preview_delay=float("nan")),
                     dict(preview_interval=None), dict(max_preview_tokens=60),
                     dict(vad_filter=False, vad_parameters=None), dict(temperature=(0., .2)),
                     dict(max_preview_tokens=60, max_new_tokens=64)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                model.stream(**{**CONFIG, **opts})
        with model.stream(preview_interval=2., first_preview_interval=1., temperature=(0., .2),
                          max_preview_tokens=60, max_new_tokens=64) as stream:
            self.assertIsNone(stream.pending_endpoint)
        with model.stream(**CONFIG, max_new_tokens=64, beam_size=5) as stream:
            stream.feed(MAYBE)
            stream.flush()
            self.assertEqual(stream.endpoint_reuses, 1)


    def test_normal_period_after_first_active_preview(self):
        with Fixture().stream(chunk_length=10, vad_filter=False, preview_interval=3.,
                              first_preview_interval=1.2) as stream:
            self.assertTrue(stream.feed(bytes(2*19200)).preview)
            self.assertEqual(stream.preview_rounds, 1)
            stream.feed(bytes(2*(3*RATE-1)))
            self.assertEqual(stream.preview_rounds, 1)
            self.assertTrue(stream.feed(bytes(2)).preview)
            self.assertEqual(stream.preview_rounds, 2)

    def test_hour_of_alternating_voice_and_silence_has_one_slot(self):
        import gc
        import tracemalloc

        model = Fixture()
        count, samples, accepted, peak = 1407, 0, 0, 0
        own_trace = not tracemalloc.is_tracing()
        with model.stream(**CONFIG, require_offsets=True, max_feed_samples=len(MAYBE)//2) as stream:
            if own_trace:
                tracemalloc.start()
                self.addCleanup(tracemalloc.stop)
            for i in range(count):
                origin = samples
                for part, allow in ((MAYBE, i % 7 != 0), (REST, False)):
                    update = stream.feed(part, start_sample=samples, allow_preview=allow)
                    samples += len(part)//2
                    self.assertEqual(update.samples, samples)
                    peak = max(peak, stream.pending_samples)
                    self.assertLessEqual(stream.pending_samples, stream.pending_limit_samples)
                    for row in update.committed:
                        accepted += 1
                        self.assertEqual(row.id, accepted)
                        self.assertLessEqual(round(row.start*RATE), origin)
                        self.assertGreaterEqual(round(row.end*RATE), origin + len(VOICE)//2)
                self.assertIsNone(stream.pending_endpoint)
                if own_trace and i in (49, count-1):
                    gc.collect()
                    current, high = tracemalloc.get_traced_memory()
                    if i == 49:
                        warm = current
                    else:
                        self.assertLess(current, warm + (1 << 20))
                        self.assertLess(high, 8 << 20)
            self.assertGreaterEqual(samples, RATE*3600)
            self.assertFalse(stream.flush(end_sample=samples).committed)
            self.assertEqual(stream.pending_samples, 0)
            self.assertEqual((model.calls, accepted, peak), (count, count, 23040))
            self.assertEqual(stream.endpoint_previews, count - (count+6)//7)
            self.assertEqual(stream.endpoint_reuses, stream.endpoint_previews)


class EarlyPause(unittest.TestCase):
    def test_first_usable_valley_has_both_shoulders_and_retains_the_tail(self):
        from test_whisper_boundaries import two_pauses

        pcm = two_pauses()
        for vad in (False, True):
            expected = None
            for packet in (1600, 739, 32000, len(pcm)):
                with self.subTest(vad=vad, packet=packet):
                    s = StreamSegmenter(2., vad, pause_lookback_ms=1000, early_pause=True)
                    parts = []
                    for i in range(0, len(pcm), packet):
                        parts.extend(s.push(memoryview(pcm[i:i+packet])))
                        self.assertLessEqual(s.pending, s.buffer_limit)
                        self.assertEqual(s.samples, min(len(pcm), i+packet))
                        if i == 22400 and packet == 1600:
                            self.assertEqual(len(parts), 1)
                        s.preview()
                    parts.extend(s.push(b"", final=True))
                    self.assertEqual(len(parts), 2)
                    self.assertTrue(18240 < parts[1][0] < 21760)
                    self.assertEqual(parts[1][0], len(parts[0][1])//2)
                    self.assertEqual(b"".join(blob for _, blob in parts), pcm.tobytes())
                    if expected is not None:
                        self.assertEqual(parts, expected)
                    expected = parts
                    s.reset()
                    self.assertEqual(list(s.push(memoryview(pcm), final=True)), parts)

    def test_minimum_duration_does_not_filter_the_continuation_twice(self):
        from test_whisper_boundaries import tone

        pcm = tone(4*RATE)
        pcm[18720:24160] = 0
        pcm[32000:] = 0
        opts = dict(min_silence_duration_ms=750, min_speech_duration_ms=600, speech_pad_ms=200)
        for packet in (709, 32000, len(pcm)):
            s = StreamSegmenter(2.5, True, opts, pause_lookback_ms=1250, early_pause=True)
            parts = []
            for i in range(0, len(pcm), packet):
                parts.extend(s.push(memoryview(pcm[i:i+packet])))
            parts.extend(s.push(b"", final=True))
            self.assertEqual(len(parts), 2)
            self.assertTrue(18720 < parts[1][0] < 24160)
            self.assertGreaterEqual(parts[1][0]+len(parts[1][1])//2, 32000)

    def test_no_false_pause_when_too_short_or_loud(self):
        from test_whisper_boundaries import tone

        for vad in (False, True):
            pcm = tone(2*RATE)
            pcm[20000:21120] = 0
            s = StreamSegmenter(2., vad, pause_lookback_ms=1000, early_pause=True)
            self.assertFalse(list(s.push(memoryview(pcm))))
            self.assertEqual(list(s.push(b"", final=True)), [(0, pcm.tobytes())])
            for opts in (dict(early_pause=True), dict(early_pause=1, pause_lookback_ms=1000)):
                with self.assertRaises(ValueError):
                    StreamSegmenter(2., vad, **opts)

    def test_evidence_requires_trailing_samples_and_a_declared_policy(self):
        from test_whisper_boundaries import two_pauses

        pcm = two_pauses().tobytes()
        cfg = Settings("projected", "cpu", "float32", "wer", "off", preview_ms=0, window_ms=2000,
                       pause_lookback_ms=1000, early_pause=True)
        clips = [[len(pcm)//2, 2, 6]]

        def plan(settings):
            return plan_for(settings, clips, "en", "wsp-"+"a"*64, "b"*64, "c"*64)

        with Fixture().stream(**cfg.options("en", None)) as stream:
            events, scores = replay(cfg, clips, stream, pcm, [["yes", "yes"]], lambda: None)
        self.assertEqual(review(plan(cfg), events, scores)["segments"], 2)
        with self.assertRaises(ValueError):
            review(plan(replace(cfg, early_pause=False)), events, scores)
        first = next(row for row in events if row["commits"])
        first["pending"] = 3999
        with self.assertRaises(ValueError):
            review(plan(cfg), events, scores)
        for bad in (dict(early_pause=1), dict(pause_lookback_ms=0), dict(vad="silero")):
            with self.assertRaises(ValueError):
                replace(cfg, **bad)


class EndpointEvidence(unittest.TestCase):
    def test_reuse_proof_tampering_and_declared_guards(self):
        settings = Settings("projected", "cpu", "float32", "wer", "acoustic", window_ms=4000,
                            preview_ms=3000, first_preview_ms=700, endpoint_preview_ms=100,
                            min_silence_ms=800, speech_pad_ms=160)
        pcm = MAYBE + REST
        clips = [[len(pcm)//2, 1, 3]]
        plan = plan_for(settings, clips, "en", "wsp-"+"a"*64, "b"*64, "c"*64)
        with Fixture().stream(**settings.options("en", None)) as stream:
            events, scores = replay(settings, clips, stream, pcm, [["yes"]], lambda: None)
        out = review(plan, events, scores)
        self.assertEqual((out["endpoint_previews"], out["endpoint_reuses"]), (1, 1))
        self.assertEqual(out["quality"]["words"]["errors"], 0)
        from probe_whisper_endpoint_reuse import observe, check_edits
        trace = dict(events=events)
        rows = observe(Fixture(), pcm, settings, trace, settings.options("en", None))
        got = check_edits(rows, settings, clips, [["yes"]], out["quality"])
        self.assertEqual(got["words"]["continuous_errors"], 0)
        with self.assertRaises(ValueError):
            check_edits(rows, settings, clips, [["no"]], out["quality"])
        begin = next(i for i, event in enumerate(events) if event["endpoint"])
        hit = next(i for i, event in enumerate(events) if event["reused"])
        for i, key, value in ((0, "reused", True), (hit, "reused", 1), (begin, "endpoint", [0, 1]),
                              (begin, "endpoint", [0, events[begin]["samples"]]), (begin+1, "endpoint", [1, 3])):
            tampered = copy.deepcopy(events)
            tampered[i][key] = value
            with self.subTest(i=i, key=key), self.assertRaises(ValueError):
                review(plan, tampered, scores)
        for opts in (dict(max_preview_tokens=12), dict(max_new_tokens=0), dict(vad="off"),
                     dict(first_preview_ms=3500), dict(endpoint_preview_ms=-1), dict(preview_ms=0)):
            with self.assertRaises(ValueError):
                replace(settings, **opts)

    def test_only_opted_in_previews_can_discard_incomplete_hypotheses(self):
        cfg = Settings("projected", "cpu", "float32", "wer", "acoustic", window_ms=4000,
                       min_silence_ms=800, speech_pad_ms=160, preview_ms=3000)
        pcm = MAYBE + REST
        clips = [[len(pcm)//2, 1, 3]]

        def plan(settings):
            return plan_for(settings, clips, "en", "wsp-"+"a"*64, "b"*64, "c"*64)

        for settings in (replace(cfg, endpoint_preview_ms=100), replace(cfg, first_preview_ms=600)):
            with Fixture(failures=1).stream(**settings.options("en", None)) as stream:
                events, scores = replay(settings, clips, stream, pcm, [["yes"]], lambda: None)
            result = review(plan(settings), events, scores)
            self.assertEqual((result["preview_exhaustions"], result["quality"]["words"]["errors"]), (1, 0))
            with self.assertRaises(ValueError):
                review(plan(cfg), events, scores)

    def test_compare_requires_common_inputs_and_separates_capture_wait_from_decoding(self):
        from compare_whisper_streams import compare
        from measure_whisper_stream import audit
        from models.whisper.shape import emit, identity

        def make(folder, cfg, code="f", *, tail=0):
            folder.mkdir()
            pcm = MAYBE + REST
            clips = [[len(pcm)//2, 1, 3]]
            plan = plan_for(cfg, clips, "en", "wsp-"+"a"*64, "b"*64, "c"*64)
            with Fixture().stream(**cfg.options("en", None)) as stream:
                events, scores = replay(cfg, clips, stream, pcm, [["yes"]], lambda: None)
            if tail:
                commit = next(e["commits"][0] for e in events if e["commits"])
                commit[-1][-1][2] -= tail
            binding = dict(model_id=plan["model_id"], device="cpu", dtype="float32", cache_key="d"*64,
                           probe_sha256="e"*64, tool_sha256=code*64, vad=None)
            emit(folder / "plan.json", plan)
            emit(folder / "trace.json", dict(plan_sha256=identity(plan), binding=binding,
                                             events=events, scores=scores))
            audit(folder, publish=True)
            return folder

        settings = Settings("projected", "cpu", "float32", "wer", "acoustic", window_ms=4000,
                            preview_ms=3000, min_silence_ms=800, speech_pad_ms=160)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = make(root/"old", settings)
            new = make(root/"new", replace(settings, endpoint_preview_ms=100))
            result = compare(old, new)
            self.assertTrue(result["passed"])
            self.assertEqual(result["trial"]["reused"], 1)
            timing = result["trial"]["segment_end_ms"]
            self.assertEqual(timing["held"]["n"], 1)
            self.assertAlmostEqual(timing["delivered"]["p50"],
                                   sum(timing[k]["p50"] for k in ("held", "queue", "call")))
            altered = make(root/"changed", replace(settings, max_new_tokens=32))
            with self.assertRaises(ValueError):
                compare(old, altered, allow_code_change=True)
            early = make(root/"early", replace(settings, pause_lookback_ms=1000, early_pause=True))
            with self.assertRaises(ValueError):
                compare(old, early)
            with self.assertRaises(ValueError):
                compare(old, new, compare_pauses=True)
            self.assertTrue(compare(old, early, compare_pauses=True)["passed"])
            gap = make(root/"gap", settings, tail=1600)
            self.assertEqual(compare(gap, gap)["trial"]["unassigned_tail_ms"]["max"], 100.)
            self.assertFalse(compare(gap, gap, max_unassigned_tail_ms=99)["passed"])
            self.assertTrue(compare(gap, gap, max_unassigned_tail_ms=100)["passed"])
            with self.assertRaises(ValueError):
                compare(old, new, max_unassigned_tail_ms=-1)
            legacy = make(root/"legacy", settings, "1")
            with self.assertRaises(ValueError):
                compare(legacy, new)
            self.assertIsNone(compare(legacy, new, allow_code_change=True)["paired_ms"])

    def test_isolated_script_starts_outside_the_checkout(self):
        with TemporaryDirectory() as work:
            tool = str(ROOT / "tools/measure_whisper_stream.py")
            start = subprocess.run([sys.executable, "-IBS", tool, "run", "--help"], cwd=work,
                                   text=True, capture_output=True, check=True)
            self.assertIn("--endpoint-preview-ms", start.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
