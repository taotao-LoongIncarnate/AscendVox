"""Chunk-independent PCM accounting and per-recording stream lifecycle."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT / "app"))
from faster_whisper import Segment, StreamUpdate, WhisperModel, WhisperStream, Word
from audio.vad import StreamSegmenter, segments
from models.whisper.search import TokenLimitError


def pieces(data):
    rng = np.random.default_rng(43)
    offset = 0
    while offset < len(data):
        size = int(rng.integers(1, 3100))
        yield memoryview(data[offset:offset + size])
        offset += size


def collect(chunks, cap=30., **opts):
    buffer = StreamSegmenter(cap, **opts)
    result = []
    count = 0
    for chunk in chunks:
        count += memoryview(chunk).nbytes // 2
        result.extend(buffer.push(chunk))
        assert buffer.pending < buffer.buffer_limit
        assert buffer.samples == count
    result.extend(buffer.push(b"", final=True))
    assert buffer.pending == 0 and buffer.samples == count
    return result


class Audio(unittest.TestCase):
    def test_sample_clock_with_a_one_sample_tail(self):
        x = np.arange(2 * 30 * 16000 + 1).astype("<i2")
        rows = collect(pieces(x), vad_filter=False)
        self.assertEqual([a for a, _ in rows], [0, 480000, 960000])
        self.assertEqual(b"".join(raw for _, raw in rows), x.tobytes())
        self.assertEqual(rows, collect([x.tobytes()], vad_filter=False))

    def test_independent_endpoints_and_silence(self):
        x = np.zeros(20 * 16000, dtype="<i2")
        tone = np.rint(10000 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000))
        for a in (16000, 240001, len(x) - len(tone)):
            x[a:a + len(tone)] = tone
        opts = dict(vad_filter=True, vad_parameters=dict(min_silence_duration_ms=300,
                    min_speech_duration_ms=120, speech_pad_ms=80))
        rows = collect(pieces(x), cap=5, **opts)
        self.assertEqual(rows, collect([x.tobytes()], cap=5, **opts))
        self.assertEqual(len(rows), 3)
        keep = np.zeros(len(x), dtype=bool)
        for start, pcm in rows:
            end = start + len(pcm) // 2
            self.assertEqual(pcm, x[start:end].tobytes())
            self.assertFalse(keep[start:end].any())
            keep[start:end] = True
        self.assertTrue(keep[x != 0].all())
        self.assertFalse(keep[32000+3200:240001-3200].any())
        self.assertEqual(collect([bytes(len(x) * 2)], cap=5, **opts), [])

    def test_non_aligned_padding_preserves_next_grid_and_long_turn(self):
        x = np.zeros(42 * 16000, dtype="<i2")
        for a, n in ((1689, 20000), (66002, 17300), (145001, 460800)):
            x[a:a+n] = np.rint(5000 * np.sin(2 * np.pi * 400 * np.arange(n) / 16000))
        rows = collect(pieces(x), vad_filter=True)
        offline = segments(x.tobytes())
        self.assertEqual(len(rows), 3)
        self.assertEqual([(a, a + len(raw) // 2) for a, raw in rows], offline)

    def test_only_pause_padding_can_wait_beyond_limit(self):
        # A near-limit turn leaves a 160 ms pause. Its symmetric end margin
        # needs more real samples. No synthesized padding and no double-use.
        t = np.arange(30 * 16000) / 16000
        tone = np.rint(14000 * np.sin(2*np.pi*360*t)).astype("<i2")
        uninterrupted = StreamSegmenter(30., True)
        self.assertEqual(list(uninterrupted.push(memoryview(tone))), [(0, tone.tobytes())])
        padded = tone.copy()
        padded[:6656] = padded[-2560:] = 0
        vad = StreamSegmenter(30., True)
        self.assertEqual(list(vad.push(memoryview(padded))), [])
        self.assertTrue(vad.cap < vad.next_probe <= vad.buffer_limit <= vad.cap + 8000)
        stream = Fixture().stream()
        self.assertFalse(stream.feed(padded).committed)
        self.assertGreater(stream._buffer.next_probe, stream._buffer.cap)
        stream.close()
        self.assertEqual((stream._buffer.pending, stream._buffer._pad_until), (0, 0))
        stream.reset()
        self.assertEqual(stream.feed(bytes(32000), final=True), StreamUpdate((), (), 16000, True))
        silence = np.zeros(2*16000, dtype="<i2")
        raw = np.concatenate([padded, silence])
        outputs = list(vad.push(memoryview(silence), final=True))
        self.assertEqual([(k, k+len(v)//2) for k, v in outputs], segments(raw.tobytes()))
        self.assertEqual(vad.samples, len(raw))
        vad.reset()
        self.assertEqual(list(vad.push(memoryview(padded))), [])
        clipped = list(vad.push(b"", final=True))
        self.assertEqual([(k, k+len(v)//2) for k, v in clipped], segments(padded.tobytes()))
        self.assertEqual(vad.pending, 0)
        vad.reset()
        resume = np.concatenate([padded, tone[:20000]])
        rows = collect(pieces(resume), vad_filter=True)
        covered = np.zeros(len(resume), dtype=bool)
        for a, block in rows:
            b = a + len(block) // 2
            self.assertTrue(block == resume[a:b].tobytes())
            self.assertFalse(covered[a:b].any())
            covered[a:b] = True
            self.assertLessEqual(b-a, 480000)
        self.assertTrue(covered[resume != 0].all())

    def test_continuous_speech_and_interval_cap(self):
        x = np.rint(10000 * np.sin(2 * np.pi * 400 * np.arange(9*16000) / 16000)).astype("<i2")
        rows = collect(pieces(x), vad_filter=True, vad_parameters=dict(max_speech_duration_s=2.))
        self.assertEqual([a for a, _ in rows], list(range(0, len(x), 32000)))
        self.assertEqual(b"".join(raw for _, raw in rows), x.tobytes())


class Fixture:
    stream = WhisperModel.stream
    transcribe_stream = WhisperModel.transcribe_stream
    max_length = 16
    model_id = "verified"
    supported_languages = ("en", "zh")

    def __init__(self):
        self.seen = []
        self.fail = False

    def _check(self):
        return self

    def transcribe(self, audio, **params):
        opts = NS(initial_prompt=params.get("initial_prompt"), temperatures=(0.,),
                  suppress_tokens=(), multilingual=params.get("multilingual"),
                  prompt_reset_on_temperature=.5)
        language = params.get("language") or ("en" if len(audio) < 4000 else "zh")
        info = NS(transcription_options=opts, language=language,
                  language_probability=.35 if len(audio) < 4000 else .90)
        if not len(audio):
            return iter(()), info
        self.seen.append((params.get("initial_prompt"), params.get("prefix"), params.get("language")))
        if self.fail:
            raise RuntimeError("decoder failure")
        token = len(audio) // 1000
        word = Word(0, len(audio) / 16000, str(token), .9)
        row = Segment(1, 0, 0., word.end, word.word, [token], -.1, 1., .1, [word], 0., language)
        return iter([row]), info


class Session(unittest.TestCase):
    def test_confidence_waits_only_for_previews_and_never_seeds_a_wrong_prompt(self):
        m = Fixture()
        sample = np.arange(2000, dtype="<i2")
        with m.stream(chunk_length=.25, vad_filter=False, language_lock_threshold=.9,
                      preview_interval=.125, condition_on_previous_text=True,
                      initial_prompt=[1], prefix="hi") as stream:
            self.assertFalse(stream.feed(sample).preview)
            self.assertIsNone(stream._language)
            first = stream.feed(sample).committed
            self.assertEqual([(row.id, row.language) for row in first], [(1, "zh")])
            self.assertEqual(stream._language, "zh")
            self.assertEqual(stream.feed(sample, final=True).committed[0].language, "zh")
            self.assertEqual(m.seen, [([1], "hi", None)] * 2 + [([1, 4], None, "zh")])
            stream.reset()
            self.assertFalse(stream.feed(sample).preview)
            self.assertEqual(stream.flush().committed[0].language, "en")

        # A VAD turn or a hard window can be shorter than a reliable prefix.
        # Do not drop confirmed words, but never extrapolate this language.
        m = Fixture()
        with m.stream(vad_filter=False, chunk_length=.125, language_lock_threshold=.9,
                      condition_on_previous_text=True, initial_prompt=[1]) as stream:
            self.assertEqual(stream.feed(sample).committed[0].language, "en")
            self.assertIsNone(stream._language)
            stream.feed(np.tile(sample, 2), final=True)
            self.assertEqual(m.seen, [([1], None, None)] + [(None, None, None)] * 2)

    def test_constant_signal_and_fixed_language_paths(self):
        m = Fixture()
        sample = np.arange(4000, dtype="<i2")
        opts = dict(chunk_length=.25, vad_filter=False, language_lock_threshold=.9,
                    initial_prompt=[7], prefix="hi")
        with m.stream(**opts) as stream:
            self.assertEqual(stream.feed(bytes(8000)), StreamUpdate((), (), 4000, False))
            self.assertEqual(stream.feed(np.full(4000, 12, dtype=np.int16)),
                             StreamUpdate((), (), 8000, False))
            row, = stream.feed(sample).committed
            self.assertEqual((row.id, row.seek, row.start, row.language), (1, 50, .5, "zh"))
            self.assertEqual(m.seen, [([7], "hi", None)])
            self.assertFalse(stream.feed(bytes(8000), final=True).committed)
        for kwargs in (dict(language="en"), dict(multilingual=True)):
            with m.stream(**opts, **kwargs) as stream:
                self.assertTrue(stream.feed(bytes(8000), final=True).committed)
        m.supported_languages = ("en",)
        with m.stream(**opts) as stream:
            self.assertTrue(stream.feed(bytes(8000), final=True).committed)

    def test_weak_preview_does_not_run_the_lazy_decoder(self):
        model = Fixture()
        original = model.transcribe
        calls = []

        def low(audio, **options):
            rows, info = original(audio, **options)
            def consume():
                calls.append(len(audio))
                yield from rows
            return consume(), info

        sample = np.arange(2000, dtype=np.int16)
        with patch.object(model, "transcribe", side_effect=low), model.stream(
                language_lock_threshold=.9, preview_interval=.125, vad_filter=False) as stream:
            self.assertEqual(stream.feed(sample).preview, ())
            self.assertEqual(calls, [])
            self.assertTrue(stream.feed(sample).preview)
            self.assertEqual(calls, [4000])
            self.assertIsNone(stream._language)
            stream.close()
            self.assertEqual(calls, [4000])

    def test_oversized_chunks_yield_early_and_subtitle_close_cancels(self):
        from faster_whisper.utils import iter_subtitles
        # A stream may receive one multi-second buffer even when the active
        # model window is short. Closing after one cue must not decode its tail.
        data = bytes(12 * 32000)
        for chunks in (data, [memoryview(data)], [np.frombuffer(data, dtype="<i2")]):
            m = Fixture()
            stream = m.stream(vad_filter=False, chunk_length=.1)
            with patch.object(m, "stream", return_value=stream):
                captions = iter_subtitles(m.transcribe_stream(chunks), "srt")
                self.assertEqual(next(captions), "1\n00:00:00,000 --> 00:00:00,100\n1\n\n")
                self.assertEqual(len(m.seen), 1)
                captions.close()
                self.assertEqual(len(m.seen), 1)
                self.assertEqual(stream._buffer.pending, 0)
                with self.assertRaisesRegex(ValueError, "closed"):
                    stream.flush()

    def test_one_hour_of_unaligned_packets_keeps_exact_clock_and_bounded_pending_audio(self):
        # No real model or one-hour allocation. Force 120 window crossings
        # at different positions within the same small reusable input buffer.
        chunk = np.arange(16001, dtype="<i2")
        total, cap = 3600*16000 + 257, 30*16000
        right = count = 0
        with Fixture().stream(vad_filter=False, require_offsets=True,
                              max_feed_samples=len(chunk), preview_interval=4.33) as stream:
            self.assertEqual(stream.pending_limit_samples, cap)
            for i, start in enumerate(range(0, total, len(chunk))):
                if i % 257 == 0:
                    with self.assertRaisesRegex(ValueError, "start_sample"):
                        stream.feed(chunk, start_sample=start+1)
                reply = stream.feed(chunk[:total-start], start_sample=start, allow_preview=bool(i%7))
                self.assertEqual(reply.samples, min(start+len(chunk), total))
                self.assertEqual(stream.pending_samples, reply.samples % cap)
                for row in reply.committed:
                    count += 1
                    self.assertEqual((row.id, row.start, row.end), (count, right/16000, (right+cap)/16000))
                    right += cap
                for row in reply.preview:
                    self.assertEqual((row.id, row.start), (count+1, right/16000))
                    self.assertLessEqual(row.end, reply.samples/16000)
            end = stream.flush(end_sample=total)
            self.assertEqual(end.samples, total)
            self.assertTrue(end.final)
            self.assertFalse(end.preview)
            self.assertEqual(len(end.committed), 1)
            last, = end.committed
            self.assertEqual((count, last.id, last.start, last.end), (120, 121, 3600., total/16000))
            self.assertEqual(last.words[-1].end, total/16000)
            self.assertGreater(stream.preview_rounds, 500)
            self.assertEqual(stream.pending_samples, 0)

    def test_exact_sample_clock_for_adjacent_subsecond_cues(self):
        from faster_whisper.utils import render_subtitles
        from models.whisper.alignment import on_timeline
        for step in (1600, 8001, 16320):
            m = Fixture()
            data = bytes(2 * 120 * step)
            opts = dict(vad_filter=False, chunk_length=step/16000)
            whole = list(m.transcribe_stream(data, **opts))
            again = list(Fixture().transcribe_stream(pieces(np.frombuffer(data, dtype="<i2")), **opts))
            self.assertEqual(whole, again)
            self.assertEqual(len(whole), 120)
            for i, row in enumerate(whole):
                start, end = i * step / 16000, (i+1) * step / 16000
                self.assertEqual((row.start, row.end), (start, end))
                self.assertEqual((row.words[0].start, row.words[0].end), (start, end))
                clock = on_timeline([dict(start=0., end=step/16000)], i*step)[0]
                self.assertEqual((clock["start"], clock["end"]), (start, end))
            for ext in ("srt", "vtt"):
                self.assertEqual(render_subtitles(whole, ext).count("-->"), 120)

    def test_only_commits_can_condition_later_decodes(self):
        m = Fixture()
        with m.stream(vad_filter=False, chunk_length=.5, preview_interval=.125,
                      condition_on_previous_text=True, initial_prompt=[5], prefix="hi") as stream:
            self.assertIsInstance(stream, WhisperStream)
            a = stream.feed(np.zeros(2000, dtype=np.int16))
            self.assertIsInstance(a, StreamUpdate)
            self.assertEqual((a.committed, a.preview[0].language, a.samples), ((), "en", 2000))
            b = stream.feed(bytes(2000))
            self.assertEqual(a.preview, b.preview)
            c = stream.feed(bytes(10000))
            self.assertEqual((c.committed[0].tokens, c.preview, c.samples), ([8], (), 8000))
            c.committed[0].tokens.append(999)
            d = stream.feed(bytes(4000))
            self.assertEqual((d.preview[0].id, d.preview[0].seek), (2, 50))
            self.assertEqual((d.preview[0].start, d.preview[0].words[0].end), (.5, .625))
            e = stream.flush()
            self.assertEqual((e.committed, e.preview, e.samples, e.final), (d.preview, (), 10000, True))
            self.assertEqual(m.seen, [([5], "hi", None)] * 2 + [([5, 8], None, "zh")] * 2)
            with self.assertRaisesRegex(ValueError, "closed"):
                stream.flush()
            stream.reset()
            self.assertEqual(stream.feed(b"", final=True), StreamUpdate((), (), 0, True))

    def test_interleaved_and_cancelled(self):
        m = Fixture()
        a = m.stream(vad_filter=False, chunk_length=.25, language="de")
        b = m.stream(vad_filter=False, chunk_length=.5)
        self.assertEqual(a.feed(bytes(16000)).samples, 8000)
        self.assertEqual(b.feed(bytes(2000)).samples, 1000)
        self.assertEqual(b.flush().committed[0].language, "en")
        self.assertEqual(a.feed(bytes(8000)).committed[0].language, "de")
        a.feed(bytes(5000))
        a.close()
        with self.assertRaises(ValueError):
            a.flush()
        a.reset()
        self.assertEqual(a.feed(bytes(1000), final=True).samples, 500)
        self.assertEqual(len(m.seen), 5)
        rows = list(m.transcribe_stream([bytes(10000), bytes(10000)], vad_filter=False, chunk_length=.25))
        self.assertEqual([(r.id, r.start, r.end) for r in rows], [(1, 0., .25), (2, .25, .5), (3, .5, .625)])

    def test_text_context_and_multiple_provisional_parts(self):
        model = Fixture()
        model._ctx, model.eos = NS(spec={}), 100
        model.tok = NS(encode=lambda text, **kwargs: NS(ids=[6] if text == " seed" else [9]))
        session = model.stream(vad_filter=False, chunk_length=.25, preview_interval=.125,
                               condition_on_previous_text=True, initial_prompt="seed")
        self.assertEqual(session.feed(bytes(8000)).committed[0].id, 1)
        intervals = [(4000, bytes(2000)), (5300, bytes(1400))]
        with patch.object(session._buffer, "preview", return_value=intervals):
            update = session.feed(bytes(4000))
        self.assertEqual([x.id for x in update.preview], [2, 3])
        self.assertTrue(all(x[0] == [6, 4] for x in model.seen[1:]))
        self.assertEqual(session.flush().committed[0].id, 2)
        self.assertEqual(model.seen[-1][0], [6, 4])

    def test_cancel_clears_acoustic_state_and_provisional_words(self):
        model = Fixture()
        session = model.stream(vad_filter=True, preview_interval=.25)
        tone = .2 * np.sin(2 * np.pi * 440 * np.arange(8000) / 16000)
        update = session.feed(tone)
        self.assertTrue(update.preview)
        self.assertFalse(update.committed)
        self.assertIsNotNone(session._buffer._stats)
        session.close()
        self.assertIsNone(session._buffer._stats)
        self.assertEqual((session._buffer.pending, session._preview), (0, ()))
        with self.assertRaisesRegex(ValueError, "closed"):
            session.flush()
        session.reset()
        update = session.feed(bytes(32000), final=True)
        self.assertEqual(update, StreamUpdate((), (), 16000, True))
        self.assertEqual(len(model.seen), 1)

    def test_packet_and_clock_rejections_never_consume_or_erase_pending_audio(self):
        m = Fixture()
        with m.stream(vad_filter=False, chunk_length=.25, max_feed_samples=2000,
                      require_offsets=True, preview_interval=.125) as stream:
            self.assertEqual((stream.pending_samples, stream.pending_limit_samples), (0, 4000))
            packet = np.arange(2000, dtype="<i2")
            with self.assertRaisesRegex(ValueError, "start_sample"):
                stream.feed(packet)
            first = stream.feed(packet, start_sample=0)
            self.assertTrue(first.preview)
            for offset in (None, True, 0, 1999, 2001, 2000.):
                with self.assertRaisesRegex(ValueError, "start_sample"):
                    stream.feed(packet, start_sample=offset, final=True)
            with self.assertRaisesRegex(ValueError, "start_sample"):
                stream.flush(end_sample=1999)
            for packet_type in (np.ones(2001, np.float32), bytes(4002), memoryview(bytes(4002)).cast("h")):
                with patch("models.whisper.streaming.pcm16", side_effect=AssertionError), \
                        self.assertRaisesRegex(ValueError, "max_feed_samples"):
                    stream.feed(packet_type, start_sample=2000)
            self.assertEqual(stream.pending_samples, 2000)
            self.assertEqual(stream.feed(b"", start_sample=2000), first)
            self.assertEqual(stream.feed(packet, start_sample=2000).committed[0].id, 1)
            self.assertEqual(stream.flush(end_sample=4000), StreamUpdate((), (), 4000, True))
            self.assertEqual(stream.pending_samples, 0)
            stream.reset()
            self.assertEqual(stream.feed(packet, start_sample=0, final=True).samples, 2000)

    def test_deferred_previews_do_not_defer_commits_or_advance_preview_clock(self):
        m = Fixture()
        opts = dict(vad_filter=False, chunk_length=.5, preview_interval=.125, require_offsets=True)
        with m.stream(**opts) as stream:
            packet = bytes(4000)
            with self.assertRaisesRegex(ValueError, "allow_preview"):
                stream.feed(packet, start_sample=0, allow_preview=1)
            first = stream.feed(packet, start_sample=0)
            self.assertEqual(stream.preview_rounds, 1)
            self.assertTrue(first.preview)
            second = stream.feed(packet, start_sample=2000, allow_preview=False)
            self.assertEqual(second.preview, first.preview)
            self.assertEqual(second.samples, 4000)
            self.assertEqual(len(m.seen), 1)
            refreshed = stream.feed(bytes(2), start_sample=4000)
            self.assertNotEqual(refreshed.preview, first.preview)
            self.assertEqual(stream.preview_rounds, 2)
            confirmed = stream.feed(bytes(7998), start_sample=4001, allow_preview=False)
            self.assertEqual((len(confirmed.committed), confirmed.preview), (1, ()))
            self.assertEqual(len(m.seen), 3)
            self.assertEqual(stream.flush(end_sample=8000).samples, 8000)
            self.assertEqual(stream.preview_rounds, 2)
            stream.reset()
            self.assertEqual(stream.preview_rounds, 0)
            self.assertEqual(stream.feed(bytes(16000), start_sample=0,
                                         allow_preview=False).committed, confirmed.committed)

    def test_preview_token_budget_does_not_truncate_or_replace_confirmations(self):
        m = Fixture()
        original = m.transcribe

        def incomplete(pcm, **opts):
            if len(pcm) == 2000 and opts.get("max_new_tokens") == 3:
                def failed():
                    raise TokenLimitError("test")
                    yield
                return failed(), original(pcm, **opts)[1]
            return original(pcm, **opts)

        opts = dict(vad_filter=False, chunk_length=.25, preview_interval=.0625, max_preview_tokens=3)
        with patch.object(m, "transcribe", side_effect=incomplete), m.stream(**opts) as stream:
            packet = bytes(2000)
            first = stream.feed(packet)
            self.assertEqual(stream.feed(packet).preview, first.preview)
            self.assertEqual((stream.preview_rounds, stream.preview_exhaustions), (2, 1))
            self.assertNotEqual(stream.feed(packet).preview, first.preview)
            confirmed = stream.feed(packet)
            self.assertEqual((confirmed.committed[0].text, confirmed.preview), ("4", ()))
            # A single call can both commit the previous turn and fail to
            # finish a provisional tail. The confirmed prefix must survive.
            next_turn = stream.feed(bytes(12000))
            self.assertEqual((next_turn.committed[0].id, next_turn.preview), (2, ()))
            self.assertEqual(stream.preview_exhaustions, 2)
            tail = stream.flush().committed[0]
            self.assertEqual((tail.id, tail.text), (3, "2"))
            stream.reset()
            self.assertEqual((stream.preview_rounds, stream.preview_exhaustions), (0, 0))

    def test_discard_the_entire_multi_span_preview(self):
        model = Fixture()
        original = model.transcribe
        opts = dict(vad_filter=False, chunk_length=.5, preview_interval=.125, max_preview_tokens=3)
        with model.stream(**opts) as stream:
            previous = stream.feed(bytes(4000)).preview

            def incomplete(data, **kw):
                if len(data) == 500:
                    raise TokenLimitError("test")
                return original(data, **kw)

            with patch.object(stream._buffer, "preview", return_value=[(0, bytes(2000)), (1000, bytes(1000))]), \
                    patch.object(model, "transcribe", side_effect=incomplete):
                event = stream.feed(bytes(4000))
            self.assertEqual(event.preview, previous)
            self.assertEqual(stream.preview_exhaustions, 1)
            self.assertEqual(stream.flush().committed[0].text, "4")

    def test_multi_temperature_exhaustion_is_a_runtime_error_with_a_stable_message(self):
        from models.whisper.transcription import _decode
        opts = NS(temperatures=(0., .2), retry_no_repeat_ngram_size=0)
        with patch("models.whisper.transcription._beam", return_value=[None]) as search:
            with self.assertRaisesRegex(TokenLimitError, "row 0 reached the token limit before EOS at every temperature"):
                _decode(None, None, [[]], opts, None, None, None, [16000])
            self.assertEqual(search.call_count, 2)
        self.assertTrue(issubclass(TokenLimitError, RuntimeError))

    def test_budget_only_catches_a_typed_provisional_limit(self):
        model = Fixture()
        for bad in (dict(max_preview_tokens=1), dict(preview_interval=.1, max_preview_tokens=True),
                    dict(preview_interval=.1, max_preview_tokens=0),
                    dict(preview_interval=.1, max_preview_tokens=17),
                    dict(preview_interval=.1, max_new_tokens=2, max_preview_tokens=3)):
            with self.assertRaisesRegex(ValueError, "max_preview_tokens"):
                model.stream(**bad)
        for budget, final, error in ((None, False, TokenLimitError), (3, True, TokenLimitError),
                                     (3, False, RuntimeError)):
            stream = model.stream(vad_filter=False, preview_interval=.1, max_preview_tokens=budget)
            with patch.object(model, "transcribe", side_effect=error("decoder row 0 reached the token limit before EOS")):
                with self.assertRaises(error):
                    stream.feed(bytes(3200), final=final)
            with self.assertRaisesRegex(ValueError, "closed"):
                stream.flush()

    def test_max_packet_split_on_iterator_and_optional_offsets(self):
        m = Fixture()
        with m.stream(vad_filter=False) as stream:
            with self.assertRaisesRegex(ValueError, "start_sample"):
                stream.feed(bytes(10), start_sample=1)
            self.assertEqual(stream.feed(bytes(10), start_sample=0).samples, 5)
            self.assertEqual(stream.flush().samples, 5)
        for invalid in (True, 1.0, 0, -1, 480001):
            with self.assertRaisesRegex(ValueError, "max_feed_samples"):
                m.stream(max_feed_samples=invalid)
        with self.assertRaisesRegex(ValueError, "require_offsets"):
            m.stream(require_offsets=1)
        data = np.arange(8001, dtype="<i2")
        opts = dict(vad_filter=False, chunk_length=.25)
        expected = list(m.transcribe_stream(data, **opts))
        self.assertEqual(expected, list(m.transcribe_stream(data, max_feed_samples=317, **opts)))
        self.assertEqual(expected, list(m.transcribe_stream([memoryview(data)], max_feed_samples=317, **opts)))
        with self.assertRaisesRegex(ValueError, "explicit offsets"):
            list(m.transcribe_stream(data, require_offsets=True, **opts))

    def test_rejected_inputs_and_failed_decode(self):
        m = Fixture()
        for bad in [dict(chunk_length=31), dict(preview_interval=0.), dict(preview_interval=2.,
                    vad_parameters=dict(max_speech_duration_s=1.)), dict(clip_timestamps="0,3"),
                    dict(batch_size=2), dict(language_detection_segments=2), dict(repeat_initial_prompt=True),
                    *(dict(language_lock_threshold=x) for x in (True, -.1, 1.1, float("nan"), "0.5"))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.stream(**bad)
        stream = m.stream(vad_filter=False, chunk_length=.25)
        for bad in [b"1", np.array([np.nan]), np.ones((1, 2)), np.ones(1, dtype=np.uint8)]:
            with self.assertRaises(ValueError):
                stream.feed(bad)
        self.assertEqual(stream.feed(b"").samples, 0)
        with stream._gate, self.assertRaisesRegex(RuntimeError, "concurrent"):
            stream.feed(b"")
        m.fail = True
        with self.assertRaisesRegex(RuntimeError, "decoder failure"):
            stream.feed(bytes(8000))
        with self.assertRaisesRegex(ValueError, "closed"):
            stream.feed(bytes(2))
        stream.reset()
        stream.feed(bytes(500))
        m.model_id = "different"
        with self.assertRaisesRegex(ValueError, "identity"):
            stream.feed(bytes(2))
        self.assertEqual(stream._buffer.pending, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
