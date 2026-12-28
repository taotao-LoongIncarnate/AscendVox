"""A bounded, opt-in retry of unassigned speech after early end of text."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools"), str(ROOT / "tests")]

from test_whisper_endpoints import CONFIG, MAYBE, RATE, REST, Fixture, Word
from audio.vad import sustained_activity
from models.whisper.search import TokenLimitError
from whisper_eval.sdk_stream import Settings, plan_for, replay, review

VOICE = np.rint(5000*np.sin(2*np.pi*220*np.arange(RATE)/RATE)).astype("<i2").tobytes()
GUARD = dict(vad_filter=False, retry_tail_ms=500)


class EarlyEOS(Fixture):
    """Complete a single word at 200 ms, irrespective of the rest of the input."""

    def __init__(self, *, fail=None, empty=None, end=.2, **options):
        super().__init__(**options)
        self.fail, self.empty, self.end, self.seen = fail, empty, end, []

    def transcribe(self, data, **options):
        result, info = super().transcribe(data, **options)
        if not len(data):
            return result, info
        self.seen.append((self.last, options))
        if self.calls == self.fail:
            raise TokenLimitError("fixture")
        if self.calls == self.empty:
            return iter(()), info
        row = next(result)
        return iter([replace(row, words=[replace(row.words[0], end=min(row.end, self.end))])]), info


class TailPolicy(unittest.TestCase):
    def test_one_extra_per_window_and_history_advances_in_order(self):
        model = EarlyEOS()
        with model.stream(**GUARD, chunk_length=1, condition_on_previous_text=True,
                          initial_prompt=[3], prefix="once") as stream:
            result = stream.feed(VOICE*2, final=True)
        self.assertEqual(model.calls, 4)
        self.assertEqual([last for last, _ in model.seen],
                         [([3], "once", None, RATE), ([3, 7], None, "en", 12800),
                          ([3, 7, 7], None, "en", RATE), ([3, 7, 7, 7], None, "en", 12800)])
        self.assertTrue(all(opts["word_timestamps"] and opts["without_timestamps"]
                            and opts["timestamp_mode"] == "alignment" for _, opts in model.seen))
        self.assertEqual(result.tail_retries, ((1, 3200, 16000), (3, 19200, 32000)))
        self.assertEqual([(r.id, r.seek, r.start, r.end) for r in result.committed],
                         [(1, 0, 0., .2), (2, 20, .2, 1.), (3, 100, 1., 1.2), (4, 120, 1.2, 2.)])
        self.assertEqual([r.words[0].end for r in result.committed], [.2, .4, 1.2, 1.4])
        self.assertEqual([r.text for r in result.committed], [" yes"]*4)

    def test_silence_after_a_final_phoneme_does_not_inflate_the_evidence(self):
        suffixes = [bytes(2*RATE), np.full(RATE, 8000, dtype="<i2").tobytes(),
                    np.random.default_rng(12).integers(-500, 500, RATE, dtype="<i2").tobytes(),
                    VOICE[:2*1535], VOICE[:2*6000]+bytes(2*RATE)]
        click = bytearray(2*RATE)
        click[211] = 35
        suffixes.append(click)
        for tail in suffixes:
            self.assertFalse(sustained_activity(tail, 8000))
            model = EarlyEOS()
            with model.stream(**GUARD) as stream:
                result = stream.feed(VOICE[:6400]+tail, final=True)
            self.assertFalse(result.tail_retries)
            self.assertEqual(model.calls, 1)
        # A long internal gap is not itself a reason to drop the next phrase.
        self.assertTrue(sustained_activity(bytes(2*RATE)+VOICE[:3072], 8000))

    def test_short_zero_uncertain_and_default_have_no_retries(self):
        for model, data, opts in ((EarlyEOS(), VOICE[:18000], GUARD),
                                  (EarlyEOS(end=0), VOICE, GUARD),
                                  (EarlyEOS(confidence=.3), VOICE, dict(GUARD, language_lock_threshold=.8)),
                                  (EarlyEOS(), VOICE, dict(vad_filter=False))):
            with model.stream(**opts) as stream:
                update = stream.feed(data, final=True)
            self.assertEqual((update.tail_retries, model.calls), ((), 1))
        self.assertNotIn("timestamp_mode", model.seen[0][1])

    def test_bad_policies_rejected_before_consuming_pcm(self):
        for k in (-1, True, 1, 95, 1000, 100.5, None):
            with self.assertRaises(ValueError):
                EarlyEOS().stream(chunk_length=1, retry_tail_ms=k)
            with self.assertRaises(ValueError):
                Settings("projected", "cpu", "float32", "wer", "off", window_ms=1000, retry_tail_ms=k)
        for k, v in (("word_timestamps", False), ("without_timestamps", False),
                     ("timestamp_mode", "tokens"), ("timestamp_mode", "window")):
            with self.assertRaises(ValueError):
                EarlyEOS().stream(**GUARD, **{k: v})

    def test_empty_retry_does_not_erase_first_pass_or_its_context(self):
        model = EarlyEOS(empty=2)
        with model.stream(**GUARD, condition_on_previous_text=True, chunk_length=1) as stream:
            final = stream.feed(VOICE*2, final=True)
        self.assertEqual([(r.id, r.end) for r in final.committed], [(1, 1.), (2, 1.2), (3, 2.)])
        self.assertEqual(final.tail_retries, ((1, 3200, 16000), (2, 19200, 32000)))
        self.assertEqual(model.seen[2][0][0], [7])

    def test_no_retry_during_preview_and_failure_is_final(self):
        for fail in (None, 2):
            model = EarlyEOS(fail=fail)
            with model.stream(**CONFIG, retry_tail_ms=500) as stream:
                live = stream.feed(MAYBE)
                self.assertEqual((model.calls, len(live.preview), live.tail_retries), (1, 1, ()))
                live.preview[0].words.clear()
                if fail:
                    with self.assertRaises(TokenLimitError):
                        stream.feed(REST, final=True)
                    with self.assertRaises(ValueError):
                        stream.flush()
                    stream.reset()
                    self.assertEqual(len(stream.feed(VOICE, final=True).committed), 2)
                else:
                    final = stream.feed(REST, final=True)
                    self.assertEqual((model.calls, stream.endpoint_reuses), (2, 1))
                    self.assertEqual(final.tail_retries, ((1, 3200, 35*512),))
                    self.assertEqual(len(final.committed), 2)
                    self.assertTrue(all(row.words for row in final.committed))

    def test_one_hour_releases_each_retry_and_bounds_prompt(self):
        model = EarlyEOS()
        # The detector is tested separately. Reuse a single caller-owned
        # packet to exercise a full hour of stream state and numbering.
        with patch("models.whisper.streaming.sustained_activity", lambda pcm, minimum: True):
            with model.stream(**GUARD, condition_on_previous_text=True, max_feed_samples=30*RATE) as stream:
                packet = VOICE*30
                count = 0
                for i in range(120):
                    update = stream.feed(packet, start_sample=i*30*RATE, final=i == 119)
                    self.assertLessEqual(stream.pending_samples, stream.pending_limit_samples)
                    self.assertEqual(len(update.committed), 2*len(update.tail_retries))
                    self.assertLessEqual(len(stream._history or []), model.max_length//2-1)
                    count += len(update.committed)
                    model.seen.clear()
                self.assertEqual((update.samples, count, model.calls), (3600*RATE, 240, 240))


class TailEvidence(unittest.TestCase):
    def run_case(self, retry=500, **changes):
        cfg = Settings("projected", "cpu", "float32", "wer", "acoustic", window_ms=4000,
                       preview_ms=3000, endpoint_preview_ms=100, min_silence_ms=800, speech_pad_ms=160,
                       retry_tail_ms=retry, **changes)
        pcm = MAYBE + REST
        clips = [[len(pcm)//2, 2, 6]]
        plan = plan_for(cfg, clips, "en", "wsp-"+"a"*64, "b"*64, "c"*64)
        with EarlyEOS().stream(**cfg.options("en", None)) as stream:
            events, scores = replay(cfg, clips, stream, pcm, [["yes", "yes"]], lambda: None)
        trace = dict(events=events, scores=scores, binding={})
        return plan, trace, review(plan, events, scores)

    def test_duplicate_text_not_deleted_and_receipt_matches_actual_replay(self):
        from probe_whisper_endpoint_reuse import observe
        plan, trace, report = self.run_case()
        self.assertEqual((report["tail_retries"], report["tail_additions"]), (1, 1))
        self.assertEqual((report["retried_samples"], report["endpoint_reuses"]), (35*512-3200, 1))
        self.assertEqual(report["quality"]["words"]["errors"], 0)
        self.assertEqual(report["boundaries"]["repeat_candidates"]["words"]["units"], 1)
        cfg = Settings(**plan["settings"])
        final = observe(EarlyEOS(), MAYBE+REST, cfg, trace, cfg.options("en", None))
        self.assertEqual([r.text for r in final], [" yes", " yes"])

    def test_bad_retry_parent_interval_count_or_policy(self):
        plan, trace, _ = self.run_case()
        index = next(i for i, e in enumerate(trace["events"]) if e["tail_retries"])
        good = trace["events"][index]["tail_retries"][0]
        _, split, end = good
        for bad in ([], [good, good], [[True, split, end]], [[2, split, end]], [[1, split-1, end]],
                    [[1, split, end-1]], [[1, split, end], [2, split+1000, end]]):
            events = deepcopy(trace["events"])
            events[index]["tail_retries"] = bad
            with self.assertRaises(ValueError):
                review(plan, events, trace["scores"])
        for change in (0, 1000):
            invalid = deepcopy(plan)
            invalid["settings"]["retry_tail_ms"] = change
            with self.assertRaises(ValueError):
                review(invalid, trace["events"], trace["scores"])

    def test_comparison_binds_parent_windows_and_preserves_failed_controls(self):
        from compare_whisper_streams import compare
        first, second = self.run_case(0), self.run_case()
        self.assertNotIn("retry_tail_ms", first[0]["settings"])
        self.assertNotIn("tail_retries", first[2])
        with patch("compare_whisper_streams.collect", side_effect=[first, second]):
            out = compare("base", "trial", compare_tails=True)
        self.assertTrue(out["same_parent_windows"] and out["quality_nonregression"] and out["passed"])
        self.assertFalse(out["same_commit_metadata"] or out["same_edit_counts"])
        with patch("compare_whisper_streams.collect", side_effect=[second, first]):
            out = compare("base", "trial", compare_tails=True)
        self.assertFalse(out["quality_nonregression"] or out["passed"])
        for other in (self.run_case(500, beam_size=2), self.run_case(500, first_preview_ms=800)):
            with patch("compare_whisper_streams.collect", side_effect=[first, other]):
                with self.assertRaises(ValueError):
                    compare("base", "trial", compare_tails=True)
        with self.assertRaises(ValueError):
            compare("base", "trial", compare_pauses=True, compare_tails=True)


class ScoredEOS(EarlyEOS):
    """Both passes are equally weak. Only an optional retry can be filtered."""

    def __init__(self, probability=.9, score=-1.2, **opts):
        super().__init__(**opts)
        self.probability, self.score = probability, score

    def transcribe(self, data, **options):
        rows, info = super().transcribe(data, **options)
        info.transcription_options.log_prob_threshold = options.get("log_prob_threshold", -1.)
        return (replace(r, no_speech_prob=self.probability, avg_logprob=self.score) for r in rows), info


class RetryConfidence(unittest.TestCase):
    def test_two_hours_of_alternating_decisions_keep_only_the_current_check(self):
        model = ScoredEOS()
        packet = VOICE*30
        count = 0
        with patch("models.whisper.streaming.sustained_activity", lambda pcm, minimum: True):
            with model.stream(**GUARD, retry_no_speech_threshold=.6, condition_on_previous_text=True,
                              max_feed_samples=30*RATE, require_offsets=True) as stream:
                for i in range(240):
                    model.score = -.2 if i % 2 else -1.2
                    update = stream.feed(packet, start_sample=i*30*RATE, final=i == 239)
                    self.assertEqual(update.tail_checks, ((count+1, .9, model.score),))
                    self.assertEqual([r.id for r in update.committed], list(range(count+1, count+2+i%2)))
                    self.assertEqual(stream.pending_samples, 0)
                    self.assertLessEqual(len(stream._history or []), model.max_length//2-1)
                    count += len(update.committed)
                    model.seen.clear()
        self.assertEqual((update.samples, count, model.calls), (7200*RATE, 360, 480))

    def test_weak_first_pass_is_preserved_and_rejected_tail_cannot_change_context(self):
        model = ScoredEOS()
        with model.stream(**GUARD, retry_no_speech_threshold=.6, chunk_length=1,
                          condition_on_previous_text=True, initial_prompt=[3], prefix="once") as stream:
            self.assertEqual(stream.retry_thresholds, (.6, -1.))
            final = stream.feed(VOICE*2, final=True)
            self.assertEqual([r.id for r in final.committed], [1, 2])
            self.assertEqual([r.end for r in final.committed], [1., 2.])
            self.assertEqual(final.tail_retries, ((1, 3200, 16000), (2, 19200, 32000)))
            self.assertEqual(final.tail_checks, ((1, .9, -1.2), (2, .9, -1.2)))
            self.assertEqual(model.seen[2][0][:3], ([3, 7], None, "en"))
            self.assertTrue(all("no_speech_threshold" not in options for _, options in model.seen))
            stream.reset()
            self.assertEqual(stream.flush().tail_checks, ())

    def test_thresholds_and_log_probability_exception(self):
        for probability, score, limit, added in ((.6, -2., -1., True), (.9, -.5, -1., True),
                                                 (.9, -1., -1., False), (.9, -1., -2., True),
                                                 (.9, -.5, None, False)):
            model = ScoredEOS(probability, score)
            with model.stream(**GUARD, retry_no_speech_threshold=.6, log_prob_threshold=limit) as stream:
                self.assertEqual(stream.retry_thresholds, (.6, limit))
                final = stream.feed(VOICE, final=True)
            self.assertEqual(final.tail_checks, ((1, probability, score),))
            self.assertEqual(len(final.committed), 1+added)
        with ScoredEOS().stream(**GUARD) as stream:
            self.assertIsNone(stream.retry_thresholds)
            result = stream.feed(VOICE, final=True)
            self.assertEqual((len(result.committed), result.tail_checks), (2, ()))
        with ScoredEOS(empty=2).stream(**GUARD, retry_no_speech_threshold=.6) as stream:
            self.assertEqual(stream.feed(VOICE, final=True).tail_checks, ((1, None, None),))

    def test_configuration_before_feed_and_invalid_scores(self):
        for threshold in (False, -.1, 1.01, float("nan"), float("inf"), "0.6"):
            with self.assertRaises(ValueError):
                ScoredEOS().stream(**GUARD, retry_no_speech_threshold=threshold)
            with self.assertRaises(ValueError):
                Settings("projected", "cpu", "float32", "wer", "off", retry_tail_ms=500,
                         retry_no_speech_threshold=threshold)
        with self.assertRaises(ValueError):
            ScoredEOS().stream(retry_no_speech_threshold=.6)
        with self.assertRaises(ValueError):
            Settings("projected", "cpu", "float32", "wer", "off", retry_no_speech_threshold=.6)
        for bad in (ScoredEOS(float("nan")), ScoredEOS(score=float("inf"))):
            with bad.stream(**GUARD, retry_no_speech_threshold=.6) as stream:
                with self.assertRaises(ValueError):
                    stream.feed(VOICE, final=True)

    def case(self, threshold=.6, retry=500, **fixture):
        cfg = Settings("projected", "cpu", "float32", "wer", "acoustic", window_ms=4000,
                       preview_ms=3000, endpoint_preview_ms=100, min_silence_ms=800, speech_pad_ms=160,
                       retry_tail_ms=retry, retry_no_speech_threshold=threshold)
        pcm = MAYBE+REST
        clips = [[len(pcm)//2, 1, 3]]
        plan = plan_for(cfg, clips, "en", "wsp-"+"a"*64, "b"*64, "c"*64)
        with ScoredEOS(**fixture).stream(**cfg.options("en", None)) as stream:
            events, scores = replay(cfg, clips, stream, pcm, [["yes"]], lambda: None)
        return plan, dict(events=events, scores=scores, binding={}), review(plan, events, scores)

    def test_receipt_distinguishes_filtered_accepted_and_empty(self):
        from compare_whisper_streams import compare
        from probe_whisper_endpoint_reuse import observe
        control = self.case(None)
        self.assertNotIn("retry_no_speech_threshold", control[0]["settings"])
        self.assertNotIn("tail_checks", control[1]["events"][0])
        self.assertNotIn("tail_checked", control[2])
        trial = self.case()
        self.assertEqual(trial[0]["decoding"]["retry_log_prob_threshold"], -1.)
        with patch("compare_whisper_streams.collect", side_effect=[control, trial]):
            result = compare("control", "trial", compare_tails=True)
        self.assertTrue(result["passed"] and result["same_parent_windows"] and result["same_retry_windows"])
        self.assertEqual((result["trial"]["filtered"], result["trial"]["checked"]), (1, 1))
        self.assertEqual(result["per_clip_changes"]["words"]["fewer_errors"], 1)
        observe_only = self.case(1.)
        with patch("compare_whisper_streams.collect", side_effect=[control, observe_only]):
            result = compare("control", "trial", compare_tails=True)
        self.assertTrue(result["passed"] and result["same_commit_metadata"] and result["same_edit_counts"])
        self.assertEqual((result["trial"]["filtered"], result["trial"]["checked"]), (0, 1))
        shifted = self.case(end=.21)
        with patch("compare_whisper_streams.collect", side_effect=[control, shifted]):
            result = compare("control", "trial", compare_tails=True)
        self.assertTrue(result["same_parent_windows"] and result["quality_nonregression"])
        self.assertFalse(result["passed"] or result["same_retry_windows"])
        with patch("compare_whisper_streams.collect", side_effect=[self.case(None, retry=0), trial]):
            with self.assertRaises(ValueError):
                compare("control", "trial", compare_tails=True)
        for fixture, counts in (({}, (1, 1, 0)), (dict(score=-.2), (1, 0, 1)), (dict(empty=2), (0, 0, 0))):
            plan, trace, report = self.case(**fixture)
            self.assertEqual(report["endpoint_reuses"], 1)
            self.assertEqual((report["tail_checked"], report["tail_filtered"], report["tail_additions"]), counts)
            cfg = Settings(**plan["settings"])
            # The empty fixture fires on one absolute call, not on both replays.
            if not fixture.get("empty"):
                rows = observe(ScoredEOS(**fixture), MAYBE+REST, cfg, trace, cfg.options("en", None))
                self.assertEqual(len(rows), 1+counts[-1])
        zero_plan, _, _ = self.case(0.)
        self.assertIn("retry_no_speech_threshold", zero_plan["settings"])

    def test_fewer_errors_can_coexist_with_more_deletions(self):
        from compare_whisper_streams import clip_changes
        first = [[10, 0, 6, 6, 1], [69, 2, 19, 8, 6]]
        second = [[11, 1, 0, 4, 0], [70, 3, 0, 6, 0]]
        counts = clip_changes([first, first, second], [second, first, first])
        for unit in ("words", "chars"):
            self.assertEqual(counts[unit], dict(fewer_errors=1, same_errors=1, more_errors=1,
                                                more_deletions=1, additional_deletions=1,
                                                more_deletions_with_ambiguity=1))

    def test_changed_guard_or_scores_cannot_reverse_a_decision(self):
        from whisper_eval.sdk_stream import LEGACY
        plan, trace, _ = self.case()
        hit = next(i for i, e in enumerate(trace["events"]) if e["tail_retries"])
        for row in ([], [[1, .6, -1.2]], [[1, .9, -.9]], [[2, .9, -1.2]], [[1, .9, None]],
                    [[1, 1.2, -1.2]], [[1, True, -1.2]], [[1, .9, float("nan")]], [[1, .9, -1.2]]*2):
            events = deepcopy(trace["events"])
            events[hit]["tail_checks"] = row
            with self.assertRaises(ValueError):
                review(plan, events, trace["scores"])
        for key, value in (("settings", {"retry_no_speech_threshold": 1.}),
                           ("decoding", {"retry_log_prob_threshold": -2.})):
            invalid = deepcopy(plan)
            invalid[key].update(value)
            with self.assertRaises(ValueError):
                review(invalid, trace["events"], trace["scores"])
        with self.assertRaises(ValueError):
            review(dict(plan, schema=LEGACY), trace["events"], trace["scores"])
        plan, trace, _ = self.case(score=-.2)
        trace["events"][hit]["tail_checks"] = [[1, None, None]]
        with self.assertRaises(ValueError):
            review(plan, trace["events"], trace["scores"])

    def test_invalid_retry_update_does_not_publish_a_partial_decision(self):
        cfg = Settings("projected", "cpu", "float32", "wer", "off", window_ms=1000,
                       preview_ms=0, retry_tail_ms=500, retry_no_speech_threshold=.6)
        clips = [[RATE, 1, 3]]
        plan = plan_for(cfg, clips, "en", "wsp-"+"a"*64, "b"*64, "c"*64)
        with ScoredEOS().stream(**cfg.options("en", None)) as stream:
            feed = stream.feed

            def broken(*args, **opts):
                result = feed(*args, **opts)
                return replace(result, tail_retries=None) if result.tail_retries else result

            with patch.object(stream, "feed", side_effect=broken):
                events, scores = replay(cfg, clips, stream, VOICE, [["yes"]], lambda: None)
        report = review(plan, events, scores)
        self.assertEqual((report["error"], report["tail_checked"], scores), ("invalid_update", 0, None))
        self.assertEqual(events[-1]["tail_checks"], [])

    def test_reference_preserves_unspaced_word_groups(self):
        from types import SimpleNamespace as Record
        from probe_whisper_tail_reference import score
        row = Record(text=" 测试", words=[Word(0., .1, " 测", .8), Word(.1, .2, "试", .9)])
        result = score([(0, RATE, row)], [["测", "试"]], [0])
        self.assertEqual([result[k]["errors"] for k in ("words", "chars")], [0, 0])
        row.words.pop()
        with self.assertRaises(ValueError):
            score([(0, RATE, row)], [["测", "试"]], [0])
        row = Record(text="one two", words=[Word(0., .1, "one", .8), Word(.1, .2, "two", .9)])
        self.assertEqual(score([(0, RATE, row)], [["one", "two"]], [0])["words"]["errors"], 0)

    def test_reference_silence_option_covers_all_upstream_passes(self):
        from types import SimpleNamespace as Record
        from unittest.mock import Mock
        from probe_whisper_tail_reference import inspect_windows
        cfg = Settings("projected", "cpu", "float32", "wer", "off")
        for threshold in (None, .6):
            upstream = Mock()
            rows = [Record(seek=k, words=[Record(end=.2)]) for k in (0, 100, 300)]
            upstream.transcribe.return_value = iter(rows), None
            routes, maximum = inspect_windows(upstream, [(0, VOICE*4)], "en", [], cfg, 2000,
                                              no_speech=threshold)
            opts = upstream.transcribe.call_args.kwargs
            self.assertEqual((opts["no_speech_threshold"], opts["log_prob_threshold"]), (threshold, -1.))
            self.assertEqual([len(routes[k]) for k in ("first", "native", "one_resume")], [1, 3, 2])
            self.assertEqual(maximum, 3800.)

    def test_speech_probe_preserves_failures_counts_and_private_groups(self):
        from probe_whisper_tail_guard import probe
        cfg = Settings("projected", "cpu", "float32", "wer", "off",
                       retry_tail_ms=2000, retry_no_speech_threshold=.6)
        data = (VOICE*4, [[RATE, 1, 3]]*4, "en", [["yes"]]*4, "a"*64, [0, 0, 1, 1])
        model = ScoredEOS(empty=3, fail=4)
        with model.stream(**cfg.options("en", None)) as stream:
            result = probe(model, cfg, stream.retry_thresholds, "en", data, 36)
        self.assertEqual(result, dict(attenuation_db=36, exhausted=1, empty=1, scored=3, reference=3,
                                      errors_before=1, errors_after=3, filtered=2, useful_lost=2,
                                      clusters_filtered=1))
        model = ScoredEOS(score=-.1)
        with model.stream(**cfg.options("en", None)) as stream:
            result = probe(model, replace(cfg, metric="cer"), stream.retry_thresholds, "en",
                           data[:-1]+(None,), 0)
        self.assertEqual((result["reference"], result["errors_after"], result["clusters_filtered"]), (12, 0, None))

    def test_speech_probe_rejects_invalid_inputs_without_importing_the_inference_stack(self):
        import json
        import subprocess
        result = subprocess.run(
            [sys.executable, "-IBS", str(ROOT/"tests/probe_whisper_tail_guard.py"),
             "--registered", "private-model", "--expect-id", "private-id",
             "--manifest", "private-manifest", "--references", "private-references",
             "--device", "cpu", "--metric", "wer", "--retry-no-speech-threshold", "nan"],
            capture_output=True, text=True, timeout=15)
        self.assertEqual((result.returncode, result.stdout), (2, ""))
        self.assertEqual(json.loads(result.stderr), dict(result="rejected", phase="input", category="ValueError"))


class AlignedWindows(unittest.TestCase):
    def test_complementary_mute_edges_require_matching_flat_guards(self):
        from models.whisper.transcription import _word_windows
        a, b = RATE, 2*RATE
        pcm = np.zeros(3*RATE, dtype="<i2")
        pcm[a:b] = 73
        # The half-step rounds down on both edges. The following samples
        # overshoot in opposite directions on the original recording clock.
        pcm[a-1] = pcm[b-1] = 36
        pcm[a+1], pcm[b+1] = 83, -10
        spans = [(a, b)]
        def keep(x):
            return _word_windows(x, spans, 1, continuous=True)[0]

        self.assertEqual(keep(pcm), [])
        self.assertEqual(keep(-pcm), [])
        self.assertEqual(_word_windows(pcm, spans, 1)[0], spans)  # explicit clip
        for point in (a-80, a+1, a+48, a+400, b-40, b+80):
            with self.subTest(point=point):
                changed = pcm.copy()
                changed[point] += 1
                self.assertEqual(keep(changed), spans)
        pcm[a+1], pcm[b+1] = 273, -200
        self.assertEqual(keep(pcm), spans)  # paired impulses, not step ringing

    def test_word_timing_skips_only_whole_constant_windows(self):
        from contextlib import nullcontext
        from threading import RLock
        from types import SimpleNamespace as Record
        from models.whisper import transcription as tr

        # Keep the actual window selection, history, numbering and time offsets.
        # Only the neural network and the local word alignment are replaced.
        model = tr.WhisperDecoder.__new__(tr.WhisperDecoder)
        model._gate, model._closed = RLock(), False
        model._languages, model.is_multilingual, model.max_length = ("en",), False, 32
        model.calibration, model._ctx = None, Record(spec={})
        model._owner = Record(np=np, torch=Record(inference_mode=nullcontext),
                              vocab={"<|startofprev|>": 11}, whisper_prompts={"en": (1, 2)},
                              suppress=[], first=[], eos=10, tok=Record(decode=lambda *a, **k: " yes"))
        decoded = Record(tokens=[7], avg_logprob=-.2, temperature=0., no_speech_prob=.1,
                         retry_no_repeat_ngram_size=0)
        weak = np.arange(RATE, dtype="<i2") % 2
        muted = np.zeros(RATE, dtype="<i2")
        pcm = np.concatenate((muted, weak, weak, muted, muted + 17, weak))
        word = dict(word=" yes", start=.1, end=.9, probability=.8)
        with patch.object(tr, "_encode_spans", return_value=[1, 2, 3]) as encoder, \
             patch.object(tr, "_decode", return_value=[decoded]) as decoder, \
             patch.object(tr, "align_parts", return_value=[[word]]):
            parts, info = model._transcribe(pcm, language="en", chunk_length=1, batch_size=3,
                                           word_timestamps=True, initial_prompt=[4])
            rows = list(parts)
            self.assertEqual((info.duration, info.duration_after_vad), (6., 6.))
            self.assertEqual(encoder.call_args.args[2], [(RATE, 2*RATE), (2*RATE, 3*RATE), (5*RATE, 6*RATE)])
            self.assertEqual([call.args[2][0] for call in decoder.call_args_list],
                             [[11, 4, 1, 2], [11, 4, 7, 1, 2], [1, 2]])
            self.assertEqual([(r.id, r.seek, r.words[0].start) for r in rows],
                             [(1, 100, 1.1), (2, 200, 2.1), (3, 500, 5.1)])
            empty, info = model._transcribe(muted, word_timestamps=True)
            self.assertEqual((list(empty), info.language, info.duration_after_vad), ([], "und", 1.))
            self.assertEqual(encoder.call_count, 1)

    def test_existing_encoder_and_local_frame_span_are_reused(self):
        from types import SimpleNamespace as Record
        from models.whisper.transcription import _parts, _validate_options, TranscriptionOptions
        opts = TranscriptionOptions(1, "transcribe", True, False, None, None, 30., True, "en", 1.,
                                    timestamp_mode="alignment")
        _validate_options(opts, 448, False)
        with self.assertRaises(ValueError):
            _validate_options(replace(opts, word_timestamps=False), 448, False)
        state = object()
        owner = Record(tok=Record(decode=lambda ids, **kw: " yes"), fe=Record(hop_length=160))
        decoded = Record(tokens=[7], avg_logprob=-.2, temperature=0., no_speech_prob=.2, retry_no_repeat_ngram_size=0)
        captured = []

        def attach(windows, tokenizer, encoded, frames, prepend, append, last):
            captured.append((encoded, frames, last))
            section = windows[0][0]
            self.assertEqual((section["seek"], section["start"], section["tokens"]), (0, 0., [7]))
            section["words"] = [dict(word=" yes", start=.04, end=.2, probability=.7)]

        model = Record(is_multilingual=False, add_word_timestamps=attach)
        with patch("models.whisper.transcription.Tokenizer"):
            row, = _parts(owner, state, bytes(2*32007), 123, "en", decoded, opts, None, 5, model=model)
        self.assertEqual(captured, [(state, 200, 0.)])
        self.assertEqual(row.retry_no_repeat_ngram_size, 0)
        self.assertEqual((row.id, row.start, row.end), (6, 123/RATE, (123+32007)/RATE))
        self.assertEqual((row.words[0].start, row.words[0].end), ((123+640)/RATE, (123+3200)/RATE))


if __name__ == "__main__":
    unittest.main()
