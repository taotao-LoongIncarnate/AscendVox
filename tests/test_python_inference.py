"""Python API regression, including seeded local Transformers networks on CPU."""
from dataclasses import asdict, replace
from importlib.util import find_spec
import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT / "app"))
from faster_whisper import BatchedInferencePipeline, WhisperModel, TranscriptionOptions, decode_audio
from models.whisper.alignment import _dtw, align_parts, prompt_for
from models.whisper.input_files import model_files
from models.whisper.features import MelWindows
from models.whisper.search import Hypothesis, _advance, _banned, search
from models.whisper.timestamps import TimestampGrid, TimestampRules
from models.whisper.transcription import (_decode, _encode, _masks, _parts, _prompt, _text_tokens,
                                           _validate_options)
from whisper_fixture import audio_at, checkpoint

TORCH = find_spec("torch") is not None
STACK = TORCH and all(find_spec(k) is not None for k in ("transformers", "safetensors", "tokenizers"))
DEFAULT = TranscriptionOptions(1, "transcribe", False, False, None, 8, 30., True, "en", 1.)


class Contracts(unittest.TestCase):
    def test_merge_punctuations_preserves_receiver_time_and_order(self):
        from faster_whisper.transcribe import merge_punctuations
        words = [dict(word=w, tokens=[i], start=i, end=i + 1, probability=.1 * i)
                 for i, w in enumerate([" (", "“", " hello", ",", " world", "!", "？"])]
        merge_punctuations(words, "(“", ",!？")
        self.assertEqual([w["word"] for w in words], ["", " (“", " hello,", "", " world!？", "", ""])
        self.assertEqual([w["tokens"] for w in words], [[], [0, 1], [2, 3], [], [4, 5, 6], [], []])
        self.assertTrue(all((w["start"], w["end"], w["probability"]) == (i, i + 1, .1*i)
                            for i, w in enumerate(words)))
        self.assertIsNone(merge_punctuations([], "(", ")"))

    def test_upstream_positional_and_legacy_beam_size(self):
        # The names are independent of the wrapper's implementation.
        positional = (
            "log_progress", "beam_size", "best_of", "patience", "length_penalty", "repetition_penalty",
            "no_repeat_ngram_size", "temperature", "compression_ratio_threshold", "log_prob_threshold",
            "no_speech_threshold", "condition_on_previous_text", "prompt_reset_on_temperature",
            "initial_prompt", "prefix", "suppress_blank", "suppress_tokens", "without_timestamps",
            "max_initial_timestamp", "word_timestamps", "prepend_punctuations", "append_punctuations",
            "multilingual", "vad_filter", "vad_parameters", "max_new_tokens", "chunk_length",
            "clip_timestamps", "hallucination_silence_threshold", "hotwords",
            "language_detection_threshold", "language_detection_segments",
        )
        batch = (*positional[:-3], "batch_size", *positional[-3:])
        model = object.__new__(WhisperModel)
        batched = BatchedInferencePipeline(model)
        with patch("sdk.whisper.transcribe", side_effect=lambda m, x, opts: opts):
            options = model.transcribe(None, "en", "transcribe", 3)
            self.assertEqual((options["log_progress"], options["beam_size"]), (False, 3))
            options = model.transcribe(None, "en", "transcribe", True, beam_size=2)
            self.assertEqual((options["log_progress"], options["beam_size"]), (True, 2))
            for api, names in ((model, positional), (batched, batch)):
                with self.subTest(api=type(api).__name__):
                    supplied = [False, *range(1, len(names))]
                    options = api.transcribe(None, "en", "transcribe", *supplied)
                    self.assertEqual(len(names), 32 if api is model else 33)
                    self.assertEqual([options[k] for k in names], supplied)
                    with self.assertRaisesRegex(TypeError, "multiple values"):
                        api.transcribe(None, "en", "transcribe", True, 3, beam_size=5)
                    with self.assertRaisesRegex(TypeError, "too many"):
                        api.transcribe(None, "en", "transcribe", *supplied, 0)

    def test_timestamp_request_and_batch_defaults(self):
        model = object.__new__(WhisperModel)
        batch = BatchedInferencePipeline(model)
        with patch("sdk.whisper.transcribe", side_effect=lambda m, x, opts: opts):
            for api in (model, batch):
                self.assertEqual(api.transcribe(None)["timestamp_mode"], "window")
                self.assertEqual(api.transcribe(None, without_timestamps=True)["timestamp_mode"], "window")
                self.assertEqual(api.transcribe(None, without_timestamps=False)["timestamp_mode"], "tokens")
                self.assertEqual(api.transcribe(None, max_initial_timestamp=0.)["timestamp_mode"], "tokens")
                self.assertFalse(api.transcribe(None, timestamp_mode="tokens")["without_timestamps"])
                old = api.transcribe(None, timestamp_mode="window", without_timestamps=False)
                self.assertEqual(old["timestamp_mode"], "window")
            opts = batch.transcribe(None)
            self.assertTrue(opts["without_timestamps"])
            self.assertEqual(opts["vad_parameters"], dict(min_silence_duration_ms=160))
            self.assertFalse(opts["condition_on_previous_text"])
            self.assertTrue(opts["repeat_initial_prompt"])
            self.assertIsNone(opts["clip_timestamps"])
            self.assertIsNone(batch.transcribe(None, vad_filter=False)["vad_parameters"])
            self.assertEqual(batch.transcribe(None, vad_parameters={})["vad_parameters"], {})

    def test_speech_prefix_limit_and_language_vote(self):
        from contextlib import nullcontext
        from models.whisper.transcription import _speech_prefix
        voice = np.arange(500000, dtype="<i2")
        data = _speech_prefix(voice.tobytes(), [(25, 53), (341, 500000)], 1)
        np.testing.assert_array_equal(np.frombuffer(data, dtype="<i2"),
                                      np.r_[voice[25:53], voice[341:]][:480000])
        model = object.__new__(WhisperModel)
        model._closed = False
        model._owner = NS(torch=NS(inference_mode=nullcontext))
        model._languages = ["en", "fr"]
        scores = [[("en", .6), ("fr", .4)], [("en", .56), ("fr", .44)], [("fr", .86), ("en", .14)]]
        with patch("models.whisper.transcription._languages", side_effect=[[x] for x in scores]):
            self.assertEqual(model._identify(iter("abc"), False, 3, .9), ("en", .6, scores[0], "a"))
        with patch("models.whisper.transcription._languages", side_effect=[[x] for x in scores]) as infer:
            self.assertEqual(model._identify(iter("abc"), False, 3, .5), ("en", .6, scores[0], "a"))
            self.assertEqual(infer.call_count, 1)

        with patch("models.whisper.transcription._languages", side_effect=[[x] for x in scores]):
            language, score, ranking, _ = model._identify(iter("abc"), False, 3, None)
            self.assertEqual(language, "fr")
            self.assertAlmostEqual(score, (.4 + .44 + .86) / 3)
            self.assertEqual(ranking[0], (language, score))

    def test_tokenizer_preserves_lexical_extensions_and_shifted_timestamp_ids(self):
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import get_suppressed_tokens
        tokens = {"<|startoftranscript|>": 21, "<|endoftext|>": 20, "<|startofprev|>": 22,
                  "<|nocaptions|>": 25, "<|notimestamps|>": 26, "<|0.00|>": 31, "<|1.00|>": 110}
        raw = NS(token_to_id=tokens.get, decode=lambda ids, **kwargs: "".join(
                 {1: "item", 120: " extra"}.get(i, "") for i in ids))
        tok = Tokenizer(raw, False)
        self.assertEqual((tok.no_speech, tok.timestamp_begin, tok.sot_sequence), (25, 31, [21]))
        self.assertEqual(tok.decode([31, 1, 120, 110]), "item extra")
        self.assertEqual(tok.decode_with_timestamps([31, 1, 120, 110]), "<|0.00|>item extra<|1.00|>")
        supplied = [9]
        self.assertEqual(get_suppressed_tokens(tok, supplied), (9, 21, 22, 25))
        self.assertEqual(supplied, [9])
        with self.assertRaisesRegex(ValueError, "English-only"):
            Tokenizer(raw, False, "translate", "fr")

    def test_remaining_context_tracks_actual_prompt_groups(self):
        from contextlib import nullcontext
        from threading import RLock
        model = object.__new__(WhisperModel)
        model._closed, model._gate, model.max_length = False, RLock(), 448
        model._owner = NS(torch=NS(inference_mode=nullcontext),
                          whisper_prompts={"en": (2, 4)}, vocab={"<|startofprev|>": 9},
                          tok=NS(decode=lambda ids, **kw: " accepted"))
        groups = []

        def accept(owner, states, prompts, opts, mask, first, grid, lengths):
            groups.append((len(prompts), len(prompts[0]), opts.max_new_tokens))
            return [Hypothesis([7], -.2, .01, 0.) for p in prompts]

        def run(opts):
            groups.clear()
            with patch("models.whisper.transcription._encode_spans", return_value=np.zeros((3, 1, 1))), \
                 patch("models.whisper.transcription._decode", side_effect=accept):
                rows = list(model._generate(bytes(6), [(0, 1), (1, 2), (2, 3)], None,
                            opts, 3, [], [], None, [5], [], [], None))
            self.assertEqual(len(rows), 3)
        opts = replace(DEFAULT, max_new_tokens=None)
        run(opts)
        self.assertEqual(groups, [(1, 4, 444), (2, 2, 446)])
        run(replace(opts, condition_on_previous_text=True))
        self.assertEqual(groups, [(1, 4, 444), (1, 5, 443), (1, 6, 442)])
        run(replace(opts, max_new_tokens=256))
        self.assertEqual(groups, [(1, 4, 256), (2, 2, 256)])
        self.assertIsNone(opts.max_new_tokens)

    def test_files_are_data_only_and_temporary(self):
        stream = io.BytesIO(b"payload")
        payload = {"config.json": b"{}", "model.bin": stream, "vocabulary.txt": bytearray(b"stub")}
        with model_files(payload) as path:
            self.assertEqual({p.name for p in path.iterdir()}, set(payload))
            self.assertEqual((path / "model.bin").read_bytes(), b"payload")
        self.assertFalse(path.exists())
        self.assertEqual(stream.tell(), 0)
        self.assertFalse(stream.closed)
        for files in [{}, {"../model.bin": b"bad"}, {"m.py": b"pass"}, {"m.pt": b"pickle"},
                      {"model.bin": b""}, {"config.json": io.StringIO("{}")},
                      {"m.safetensors": "not bytes"}]:
            with self.subTest(keys=list(files)), self.assertRaises(ValueError):
                with model_files(files):
                    self.fail("invalid files= input reached registration")

    def test_templates_context_and_control_injection(self):
        owner = NS(vocab={"<|transcribe|>": 13, "<|translate|>": 14, "<|startofprev|>": 16},
                   whisper_prompts={"en": (12, 15, 17, 13, 18)}, eos=10, lexical_tokens={21})
        self.assertEqual(prompt_for(owner, "en", "translate"), [12, 15, 17, 14, 18])
        self.assertEqual(_prompt(owner, "en", DEFAULT, 20, [1, 2, 3, 4, 5], [], [7, 8], None),
                         [16, 7, 8, 2, 3, 4, 5, 12, 15, 17, 13, 18])
        self.assertEqual(_prompt(owner, "en", DEFAULT, 20, [], [2], [3], None),
                         [12, 15, 17, 13, 18, 2])
        self.assertEqual(_prompt(owner, "en", DEFAULT, 30, [], [2]*25, [3], None),
                         [12, 15, 17, 13, 18] + [2]*14)
        with self.assertRaisesRegex(ValueError, "prefix too long"):
            _prompt(owner, "en", DEFAULT, 20, [], [2]*25, [], None)
        with self.assertRaises(ValueError):
            _prompt(owner, "en", DEFAULT, 14, [1], [], [], None)
        for bad in ([12], [-1], [True], [8], [10]):
            with self.assertRaises(ValueError):
                _text_tokens(owner, {"special_below_eos": [8]}, bad, "initial_prompt")
        self.assertEqual(_text_tokens(owner, {}, [1, 21], "initial_prompt"), [1, 21])
        owner.gen = {"is_multilingual": False}
        owner.whisper_prompts = {"en": (12, 18)}
        self.assertEqual(prompt_for(owner, "en", "transcribe"), [12, 18])
        for request in [("fr", "transcribe"), ("en", "translate")]:
            with self.assertRaises(ValueError):
                prompt_for(owner, *request)

    def test_masks_and_ngrams(self):
        owner = NS(vocab=range(16), eos=10, lexical_tokens={15}, first=[1, 10],
                   suppress=[3, 4, 11, 12, 13, 14], gen={"suppress_tokens": [3, 4]})
        opts = replace(DEFAULT, suppress_tokens=(7,), suppress_blank=False)
        mask, first = _masks(owner, {"special_below_eos": [4]}, opts, None)
        self.assertEqual(mask, [4, 7, 11, 12, 13, 14])
        self.assertEqual(first, [10])
        self.assertEqual(_banned([2, 3, 4, 2, 3, 5, 2, 3], 3), {4, 5})
        self.assertEqual(_banned([2, 3, 4], 1), {2, 3, 4})
        self.assertEqual(_banned([2], 2), set())

    def test_guard_only_retries_unfinished_rows(self):
        owner = NS(tok=NS(decode=lambda ids, **kw: "ordinary"))
        opts = replace(DEFAULT, retry_no_repeat_ngram_size=6)
        _validate_options(opts, 446, True)
        good = Hypothesis([1, 1, 1], -2., .4, 0.)
        repaired = Hypothesis([9], -.5, .1, 0.)
        with patch("models.whisper.transcription._beam", side_effect=[[good, None, good], [repaired]]) as beam:
            rows = _decode(owner, np.array([7, 8, 9]), [[2], [3], [4]], opts, [1], [5], None, [10]*3)
        self.assertEqual(rows, [good, replace(repaired,retry_no_repeat_ngram_size=6), good])
        self.assertEqual(beam.call_count, 2)
        self.assertEqual(beam.call_args.args[1].tolist(), [8])
        self.assertEqual(beam.call_args.args[2], [[3]])
        self.assertEqual(beam.call_args.args[3],replace(DEFAULT,no_repeat_ngram_size=6))
        self.assertEqual(beam.call_args.args[4:6], ([1],[5]))
        with patch("models.whisper.transcription._beam", side_effect=[[good,None], [None]]) as beam:
            with self.assertRaisesRegex(RuntimeError,"row 1 .*before EOS"):
                _decode(owner,np.array([1,2]),[[2],[3]],opts,[],[],None,[10]*2)
            self.assertEqual(beam.call_count,2)
        for result in ([good], RuntimeError("compute failure")):
            with patch("models.whisper.transcription._beam", side_effect=[result]) as beam:
                if isinstance(result,list):
                    self.assertEqual(_decode(owner,np.array([1]),[[2]],opts,[],[],None,[10]),result)
                else:
                    with self.assertRaisesRegex(RuntimeError,"compute failure"):
                        _decode(owner,np.array([1]),[[2]],opts,[],[],None,[10])
                self.assertEqual(beam.call_count,1)
        for override in [dict(beam_size=2),dict(no_repeat_ngram_size=2),dict(timestamp_mode="tokens"),
                         dict(temperatures=(0.,0.6)),dict(retry_no_repeat_ngram_size=True),
                         dict(retry_no_repeat_ngram_size=-1),dict(retry_no_repeat_ngram_size=257)]:
            with self.subTest(override=override),self.assertRaises(ValueError):
                _validate_options(replace(opts,**override),446,True)

    def test_thresholds_fail_closed(self):
        for params in [dict(no_repeat_ngram_size=True), dict(repetition_penalty=0),
                       dict(temperatures=(math.nan,)), dict(temperatures=()), dict(patience=0),
                       dict(word_timestamps=1), dict(beam_size=17), dict(no_speech_threshold=-1),
                       dict(hallucination_silence_threshold=1), dict(timestamp_mode="tokens"),
                       dict(language_detection_threshold=2), dict(max_new_tokens=447)]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                _validate_options(replace(DEFAULT, **params), 446, True)

    def test_temperature_retries_only_weak_rows(self):
        opts = replace(DEFAULT, temperatures=(0., .2), no_speech_threshold=.6)
        owner = NS(tok=NS(decode=lambda ids, **kw: "ok"))
        results = [[Hypothesis([1], -.1, .1, 0.), Hypothesis([2], -2., .1, 0.),
                    Hypothesis([3], -2., .9, 0.)], [Hypothesis([4], -.2, .1, .2)]]
        with patch("models.whisper.transcription._beam", side_effect=results) as beam:
            rows = _decode(owner, np.array([7, 8, 9]), [[2], [3], [4]], opts, [], [], None, [10] * 3)
        self.assertEqual([(x.tokens, x.temperature) for x in rows], [([1], 0.), ([4], .2), ([3], 0.)])
        self.assertEqual(beam.call_args.args[1].tolist(), [8])

    def test_exhausted_quality_retries_reset_context_without_replacing_winning_tokens(self):
        opts = replace(DEFAULT, temperatures=(0., .2, .6), log_prob_threshold=-1.)
        owner = NS(tok=NS(decode=lambda ids, **kw: "ok" if ids != [3] else "loop " * 30))
        results = [[Hypothesis([1], -1.05, .1, 0.), Hypothesis([2], -.1, .1, 0.)],
                   [Hypothesis([3], -.1, .1, .2)], [Hypothesis([4], -1.5, .1, .6)]]
        with patch("models.whisper.transcription._beam", side_effect=results) as beam:
            rows = _decode(owner, np.array([7, 8]), [[2], [3]], opts, [], [], None, [10] * 2)
        self.assertEqual(rows, [Hypothesis([1], -1.05, .1, .6), Hypothesis([2], -.1, .1, 0.)])
        self.assertEqual([call.args[1].tolist() for call in beam.call_args_list], [[7, 8], [7], [7]])
        self.assertGreater(rows[0].temperature, opts.prompt_reset_on_temperature)

    def test_silence_early_exit_is_distinct_from_final_skip(self):
        from models.whisper.transcription import _silent
        owner = NS(tok=NS(decode=lambda ids, **kw: "loop " * 30 if ids == [1] else "ok"))
        for threshold in (None, -1.):
            opts = replace(DEFAULT, temperatures=(0., .6), no_speech_threshold=.6,
                           log_prob_threshold=threshold)
            weak = Hypothesis([1], -1., .8, 0.)
            recovered = Hypothesis([2], -.2, .8, .6)
            self.assertTrue(_silent(weak, opts))
            with patch("models.whisper.transcription._beam", side_effect=[[weak], [recovered]]):
                row, = _decode(owner, np.array([7]), [[2]], opts, [], [], None, [10])
            self.assertEqual(row, recovered)
            self.assertEqual(_silent(row, opts), threshold is None)

    def test_later_incomplete_retry_does_not_leak_partial_tokens(self):
        opts = replace(DEFAULT, temperatures=(0., .8))
        owner = NS(tok=NS(decode=lambda ids, **kw: "ok"))
        complete = Hypothesis([1], -1.4, .1, 0.)
        with patch("models.whisper.transcription._beam", side_effect=[[complete], [None]]):
            row, = _decode(owner, np.array([7]), [[2]], opts, [], [], None, [10])
        self.assertEqual(row, replace(complete, temperature=.8))

    def test_dtw_matches_independent_cell_recurrence(self):
        # The optimized DP uses prefix maxima. Check it against a scalar
        # predecessor table, including the infeasible all-positive case.
        rng = np.random.default_rng(176)
        for frames in (2, 4, 17):
            for boundaries in ([], [2, 4], [1, 2, 3, 4]):
                for _ in range(10):
                    cost = rng.normal(size=(5, frames))
                    cost[-1] = np.abs(cost[-1])
                    prev = np.zeros(frames)
                    parents = {}
                    for i in range(len(cost)):
                        current = np.full(frames, -np.inf)
                        for j in range(frames):
                            choices = []
                            if j:
                                choices.append((prev[j-1], (i-1, j-1)))
                            if i not in boundaries or len(boundaries) >= frames:
                                choices.append((prev[j], (i-1, j)))
                            if j:
                                choices.append((current[j-1], (i, j-1)))
                            if choices:
                                best, parents[i, j] = max(choices, key=lambda x: x[0])
                                current[j] = best + cost[i, j]
                        prev = current
                    i, j = len(cost) - 1, frames - 1
                    expected = [0] * len(cost)
                    while i >= 0:
                        expected[i] = j
                        i, j = parents[i, j]
                    np.testing.assert_array_equal(_dtw(cost, boundaries), expected)

    def test_fixed_dtw_matches_closed_endpoint_paths(self):
        # A separate scalar recurrence checks the raw alignment's fixed first
        # frame and unmodified terminal scores, including negative tails.
        rng = np.random.default_rng(823)
        for frames in (1, 2, 3, 22):
            for n in (2, 5, 18):
                for _ in range(10):
                    scores = rng.normal(size=(n, frames))
                    dp = np.full((n+1, frames+1), -np.inf)
                    dp[0, 0] = 0
                    previous = {}
                    for i in range(1, n+1):
                        for j in range(1, frames+1):
                            p = max(((i-1, j-1), (i, j-1), (i-1, j)), key=lambda p: dp[p])
                            dp[i, j] = dp[p] + scores[i-1, j-1]
                            previous[i, j] = p
                    cuts = [0] * n
                    while i > 0:
                        cuts[i-1] = j - 1
                        i, j = previous[i, j]
                    np.testing.assert_array_equal(_dtw(scores, closed=True), cuts)

    def test_clip_pair_grammar(self):
        owner = NS(eos=10, vocab={f"<|{i//50}.{2*(i%50):02}|>": 9_000-i for i in range(1501)})
        grid = TimestampGrid(owner)
        ids = [9000, 9010, 8990, 8980, 4, 8960]
        self.assertEqual(grid.text(ids), [9010, 4])
        self.assertEqual([(a, b) for a, b, _, _ in grid.split(ids, 12_501)], [(0, 3200), (6400, 12501)])
        for bad in [[7, 9000], [9000, 8999], [9000, 3, 9000], [9000, 3], [8990, 3, 8999]]:
            with self.assertRaises(ValueError):
                list(grid.split(bad, 16000))


class RowCache:
    """Check both acoustic ownership and hypothesis order at every decode."""
    def __init__(self, sources):
        self.acoustic = sources
        self.history = [[] for _ in sources]
        self.reorders = []
        self.self_attention_cache = NS(reorder_cache=self.reorder_text)

    def reorder_text(self, parents):
        self.history = [self.history[i][:] for i in parents.tolist()]
        self.reorders.append("text")

    def reorder_cache(self, parents):
        self.reorder_text(parents)
        self.acoustic = [self.acoustic[i] for i in parents.tolist()]
        self.reorders.append("both")


def scripted(tokens, silence="<|nocaptions|>", timestamps=False):
    """Prescribe a logit winner for each source and step. Use real torch operators."""
    import torch
    vocab = {"<|startoftranscript|>": 2, silence: 3}
    if timestamps:
        vocab.update({f"<|{i//50}.{2*(i%50):02}|>": 18+i for i in range(1501)})
    owner = NS(torch=torch, device="cpu", eos=1, vocab=vocab, widths=[])

    def decoder(input_ids, encoder_hidden_states, past_key_values, **kwargs):
        groups = encoder_hidden_states[:, 0, 0].tolist()
        owner.widths.append(len(groups))
        logits = torch.full((*input_ids.shape, 1520 if timestamps else 18), -30.)
        if past_key_values is None:
            owner.cache = RowCache(groups)
            for row, prompt in enumerate(input_ids.tolist()):
                logits[row, prompt.index(2), 3] = 100.
        else:
            assert past_key_values.acoustic == groups, "cross KV belongs to another recording"
            for row, token in zip(past_key_values.history, input_ids.tolist(), strict=True):
                row.extend(token)
        for i, source in enumerate(groups):
            pos = len(owner.cache.history[i])
            target = tokens[source]
            logits[i, -1, target[pos] if pos < len(target) else 1] = 90.
        return NS(last_hidden_state=logits, past_key_values=owner.cache)

    owner.model = NS(model=NS(decoder=decoder), proj_out=lambda x: x)
    return owner


@unittest.skipUnless(TORCH, "CPU torch required for controlled cache trajectories")
class Search(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def test_staggered_eos_and_both_silence_aliases(self):
        paths = [[6], [7, 8, 9], [8, 7]]
        for width, name in [(1, "<|nocaptions|>"), (3, "<|nospeech|>")]:
            owner = scripted(paths, name)
            state = owner.torch.arange(3)[:, None, None]
            prompts = [[2, 4], [2, 4], [2, 4]] if width == 1 else [[5, 2, 4, 6, 7, 8]] * 3
            rows = search(owner, state, prompts, replace(DEFAULT, beam_size=width), [], [], 0.)
            self.assertEqual([r.tokens for r in rows], paths)
            self.assertTrue(all(r.no_speech_prob > .99 for r in rows))
            self.assertIn("both", owner.cache.reorders)
            if width == 1:
                self.assertEqual(owner.widths, [3, 3, 2, 1])

    def test_permute_self_only_and_compact_both(self):
        owner = scripted([])
        cache = RowCache([0, 0, 1, 1])
        cache.history = [[11], [12], [13], [14]]
        state = owner.torch.tensor([0, 0, 1, 1])
        same, sources = _advance(owner, cache, state, [0, 0, 1, 1], [1, 1, 3, 2])
        self.assertIs(same, state)
        self.assertEqual(cache.reorders, ["text"])
        self.assertEqual(cache.history, [[12], [12], [14], [13]])
        compact, sources = _advance(owner, cache, same, sources, [3, 2])
        self.assertEqual((compact.tolist(), sources, cache.acoustic), ([1, 1], [1, 1], [1, 1]))
        self.assertEqual(cache.reorders[-1], "both")
        self.assertEqual(cache.history, [[13], [14]])

    def test_sampled_best_of_and_missing_eos(self):
        owner = scripted([[5, 6]])
        hs = owner.torch.zeros((1, 1, 1), dtype=owner.torch.long)
        row, = search(owner, hs, [[2, 4]], replace(DEFAULT, best_of=3), [], [], .1)
        self.assertEqual((owner.widths, row.tokens, row.temperature), ([1, 3, 3], [5, 6], .1))
        with self.assertRaisesRegex(RuntimeError, "before EOS"):
            search(owner, hs, [[2, 4]], replace(DEFAULT, max_new_tokens=1), [], [], 0.)
        with self.assertRaisesRegex(ValueError, "masked"):
            search(owner, hs, [[2, 4]], DEFAULT, list(range(18)), [], 0.)

    def test_only_unfinished_rows_retry_and_final_failure_has_original_index(self):
        targets = [[5], [7, 8], [6]]
        opts = replace(DEFAULT, max_new_tokens=1, temperatures=(0., .2), best_of=1)
        owner = scripted(targets)
        owner.tok = NS(decode=lambda ids, **kw: "ok")
        hs = owner.torch.arange(3)[:, None, None]
        args = (owner, hs, [[2, 4]] * 3, opts, [], [], None, [100] * 3)
        with self.assertRaisesRegex(RuntimeError, "row 1 .*before EOS at every temperature"):
            _decode(*args)
        self.assertEqual(owner.widths, [3, 3, 1, 1])
        owner.widths.clear()
        decode = owner.model.model.decoder

        def recover(**kwargs):
            if kwargs["past_key_values"] is None and owner.widths:
                targets[1] = [9]
            return decode(**kwargs)

        with patch.object(owner.model.model, "decoder", side_effect=recover):
            rows = _decode(*args)
        self.assertEqual(owner.widths, [3, 3, 1, 1])
        self.assertEqual([(x.tokens, x.temperature) for x in rows], [([5], 0.), ([9], .2), ([6], 0.)])

    def test_timestamp_prefix_opens_only_its_own_row(self):
        owner = scripted([[6, 28], [18, 7, 29]], timestamps=True)
        owner.tok = NS(decode=lambda ids, **kw: "".join(map(str, ids)))
        owner.vocab["<|notimestamps|>"] = 4
        owner.whisper_prompts = {"en": (2, 4)}
        hs = owner.torch.arange(2)[:, None, None]
        grid = TimestampGrid(owner)
        opts = replace(DEFAULT, timestamp_mode="tokens", without_timestamps=False)
        prompt = _prompt(owner, "en", opts, 448, [], [5], [8], grid)
        self.assertEqual(prompt, [2, 18, 5])
        rows = _decode(owner, hs, [prompt, [2, 10, 11]], opts, [], [], grid, [16000, 16000])
        self.assertEqual([r.tokens for r in rows], [[18, 6, 28], [18, 7, 29]])
        self.assertEqual([grid.text(r.tokens) for r in rows], [[6], [7]])

    def test_timestamp_pairs_timing_and_lexical_extensions(self):
        tokens = [18, 6, 28, 36, 1519, 49]
        owner = scripted([tokens], timestamps=True)
        owner.tok = NS(decode=lambda ids, **kw: "".join(map(str, ids)))
        hs = owner.torch.zeros((1, 1, 1), dtype=owner.torch.long)
        grid = TimestampGrid(owner)
        rules = TimestampRules(owner, grid, [16000], 0.)
        opts = replace(DEFAULT, timestamp_mode="tokens", without_timestamps=False)
        row, = search(owner, hs, [[2, 4]], opts, [], [], 0., rules)
        self.assertEqual(row.tokens, tokens)
        parts = _parts(owner, hs, bytes(32000), 16000, "en", row, opts, grid, 12)
        self.assertEqual([(p.id, p.start, p.end, p.text) for p in parts],
                         [(13, 1., 1.2, "6"), (14, 1.36, 1.62, "1519")])


@unittest.skipUnless(STACK, "requires the CPU PyTorch and Transformers stack")
class Networks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        cls.resources = TemporaryDirectory(prefix="whisper-tests-")
        cls.addClassCleanup(cls.resources.cleanup)
        cls.root = Path(cls.resources.name)
        audio_at(cls.root / "clips")
        cls.clip = cls.root / "clips/sample-0.wav"
        cls.audio = decode_audio(cls.clip)
        cls.models = {}
        for lang in ("english", "multi"):
            path = cls.root / lang
            checkpoint(path, english=lang == "english")
            model = WhisperModel(path, device="cpu", registry=cls.root / "registry", cpu_threads=1)
            cls.models[lang] = model
            cls.addClassCleanup(model.close)

    def test_in_memory_checkpoint_matches_directory(self):
        source = self.root / "english"
        files = {p.name: io.BytesIO(p.read_bytes()) for p in source.iterdir()}
        expected = self.models["english"].model_id
        with WhisperModel("test", device="cpu", cpu_threads=1, files=files,
                          registry=self.root / "memory", expected_id=expected) as model:
            self.assertEqual(model.model_id, expected)
            row, = model.transcribe(self.audio, beam_size=1, max_new_tokens=8)[0]
            self.assertEqual(row.tokens, [400])
        self.assertTrue(all(f.tell() == 0 for f in files.values()))

    def test_live_preview_and_progressive_file(self):
        model = self.models["english"]
        opts = dict(vad_filter=False, chunk_length=.5, beam_size=1, word_timestamps=True,
                    max_new_tokens=8)
        with model.stream(preview_interval=.25, **opts) as session:
            a = session.feed(self.audio[:4000])
            self.assertEqual((a.preview[0].tokens, a.samples, a.final), ([400], 4000, False))
            b = session.feed(self.audio[4000:12000])
            self.assertEqual((b.committed[0].tokens, b.samples), ([400], 12000))
            self.assertTrue(.5 <= b.preview[0].start <= b.preview[0].end <= .75)
            c = session.feed(self.audio[12000:], final=True)
            self.assertEqual((c.preview, c.samples, c.final), ((), 16000, True))
            rows = [*b.committed, *c.committed]
            self.assertEqual([row.id for row in rows], [1, 2])
            for i, row in enumerate(rows):
                word, = row.words
                self.assertTrue(i * .5 <= word.start <= word.end <= (i + 1) * .5)
        self.assertEqual(list(model.transcribe_stream(self.clip, **opts)), rows)
        with model.stream() as session:
            self.assertFalse(session.feed(bytes(32000), final=True).committed)

    def test_single_teacher_forcing_for_two_pairs(self):
        from audio.decode import pcm16
        model = self.models["english"]
        owner = model._check()
        raw = pcm16(self.audio)
        with owner.torch.inference_mode():
            state = _encode(owner, raw)
        lengths = []

        def capture(module, args, kwargs):
            lengths.append(kwargs["input_ids"].shape[1])

        hook = owner.model.model.decoder.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            rows = align_parts(owner, raw, "en", [((0, 8000), [400]), ((8000, 16000), [400])],
                               task="transcribe", encoded=state,
                               prepend_punctuations="", append_punctuations="")
        finally:
            hook.remove()
        self.assertEqual(lengths, [4])
        for i, row in enumerate(rows):
            word, = row
            self.assertTrue(.5*i <= word["start"] < word["end"] <= .5*(i+1))

    def test_timestamp_pair_excludes_trailing_punctuation_pause(self):
        from audio.decode import pcm16
        owner = self.models["english"]._check()
        grid = TimestampGrid(owner)
        raw = pcm16(self.audio)
        with owner.torch.inference_mode():
            state = _encode(owner, raw)
        # Two words, an internal apostrophe, and two consecutive final marks.
        ids = [400, owner.vocab[","], 400, *[owner.vocab[k] for k in "'s!?"]]
        opts = replace(DEFAULT, word_timestamps=True, without_timestamps=False, timestamp_mode="tokens")

        def decode(cuts, options=opts, clock=grid):
            tokens = [grid.ids[0], *ids, grid.ids[50]] if clock else ids
            with patch("models.whisper.alignment._dtw", return_value=np.array(cuts)):
                row, = _parts(owner, state, raw, 16000, "en", Hypothesis(tokens, -.1, .1, 0.), options, clock, 0)
            self.assertEqual((row.text, row.tokens), (" test, test's!?", tokens))
            return row

        path = [0, 8, 13, 20, 21, 26, 28, 37]
        timed = decode(path)
        self.assertEqual([(w.word, w.start, w.end) for w in timed.words],
                         [(" test,", 1., 1.16), (" test's!?", 1.26, 1.52)])
        self.assertEqual(timed.end, 1.52)
        window = decode(path, replace(opts, timestamp_mode="window"), None)
        self.assertEqual([w.end for w in window.words], [1.26, 1.74])
        self.assertEqual([w.probability for w in window.words], [w.probability for w in timed.words])
        self.assertEqual(decode(path, replace(opts, append_punctuations="")).words, window.words)
        # Retain ties at the start and the single mandatory step at the end.
        for comma in (0, 12):
            self.assertEqual(decode([0, comma, *path[2:]]).words[0].end, 1.26)

    def test_public_tokenizer_validates_registered_prompt(self):
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import get_suppressed_tokens
        model = self.models["multi"]
        t = Tokenizer(model.hf_tokenizer, True, "translate", "zh")
        self.assertEqual(model.get_prompt(t, [], without_timestamps=True),
                         [*t.sot_sequence, t.no_timestamps])
        words = t.encode(" 语音 🙂")
        self.assertEqual(t.decode(words), " 语音 🙂")
        pieces, groups = t.split_to_word_tokens(words)
        self.assertEqual("".join(pieces), " 语音 🙂")
        self.assertEqual(sum(groups, []), words)
        prompt = model.get_prompt(t, [400], prefix="first", hotwords="ignored")
        self.assertEqual(prompt, [t.sot_prev, 400, *t.sot_sequence, t.timestamp_begin, *t.encode(" first")])
        self.assertIn(t.no_speech, get_suppressed_tokens(t, [-1]))
        with self.assertRaises(ValueError):
            model.get_prompt(t, [t.eot])
        with self.assertRaises(ValueError):
            model.get_prompt(t, [], hotwords="<|startoftranscript|>")
        english = self.models["english"]
        e = Tokenizer(english.hf_tokenizer, False)
        self.assertEqual(english.get_prompt(e, []), [e.sot])
        self.assertEqual(e.no_speech, english.hf_tokenizer.token_to_id("<|nocaptions|>"))
        with self.assertRaises(ValueError):
            model.get_prompt(e, [])
        t.language_code = "en"
        with self.assertRaises(ValueError):
            model.get_prompt(t, [])

    def test_public_extractor_and_encoder(self):
        from audio.decode import pad_or_trim
        from faster_whisper.feature_extractor import FeatureExtractor

        model = self.models["multi"]
        original = model._check().fe
        fe = model.feature_extractor
        raw = self.audio.astype(np.float32)
        if self.audio.dtype.kind != "f":
            raw /= 32768
        expected = FeatureExtractor(feature_size=80)(raw)
        self.assertEqual(expected.shape, (80, 101))
        np.testing.assert_array_equal(fe(raw, chunk_length=5), expected)
        self.assertEqual((fe.n_samples, fe.nb_max_frames), (80000, 500))
        self.assertEqual((original.n_samples, original.nb_max_frames), (480000, 3000))
        self.assertFalse(np.shares_memory(fe.mel_filters, original.mel_filters))
        self.assertEqual(model.detect_language(features=expected)[0], "en")
        mel = pad_or_trim(expected)
        first = model.encode(mel)
        batch = model.encode(np.stack((mel, mel)))
        self.assertEqual(tuple(first.shape), (1, 1500, model._ctx.geom.d_model))
        self.assertEqual(tuple(batch.shape), (2, 1500, model._ctx.geom.d_model))
        self.assertFalse(first.requires_grad)
        np.testing.assert_allclose(batch[0].float().cpu().numpy(), first[0].float().cpu().numpy(),
                                   atol=.005, rtol=0)
        for bad in (expected, np.zeros((128, 3000)), np.zeros((0, 80, 3000)),
                    np.zeros((17, 80, 3000)), np.full((80, 3000), np.inf), mel.astype(np.int16)):
            with self.assertRaises(ValueError):
                model.encode(bad)

    def test_find_alignment_raw_paths_and_lexical_probabilities(self):
        from audio.decode import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        for name, model in self.models.items():
            english = name == "english"
            tok = Tokenizer(model.hf_tokenizer, not english, "transcribe", "en" if english else "zh")
            ids = tok.encode(" yes, a") if english else tok.encode("你好🙂")
            mel = pad_or_trim(model.feature_extractor(self.audio)[:, :100])
            states = model.encode(np.stack([mel, mel]))
            owner = model._check()
            inputs = []

            def capture(module, args, kwargs):
                inputs.append(kwargs["input_ids"].cpu().tolist())

            hook = owner.model.model.decoder.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                rows = model.find_alignment(tok, [ids, [400]], states, [100, 3])
            finally:
                hook.remove()
            self.assertEqual(inputs, [[[*tok.sot_sequence, tok.no_timestamps, *seq, tok.eot]]
                                      for seq in (ids, [400])])
            self.assertEqual(rows[0], model.find_alignment(tok, [ids], states[:1], 100)[0])
            self.assertEqual(rows[0][0]["start"], 0)
            self.assertEqual([w["word"] for w in rows[0]], tok.split_to_word_tokens(ids)[0])
            self.assertEqual(sum((w["tokens"] for w in rows[0]), []), ids)
            self.assertTrue(all(0 <= w["start"] <= w["end"] < 1 and 0 <= w["probability"] <= 1
                                for w in rows[0]))
            self.assertTrue(all(a["end"] == b["start"] for a, b in zip(rows[0], rows[0][1:])))
            self.assertEqual((rows[1][0]["start"], rows[1][0]["end"]), (0, 0))
            self.assertEqual(model.find_alignment(tok, [[]], states[:1], 50), [[]])
            self.assertEqual(model.find_alignment(tok, [], states, 50), [])
            self.assertEqual(len(model.find_alignment(tok, [[400]], states[:1], 6, 1)), 1)
            with owner.torch.inference_mode():
                x = owner.torch.tensor(inputs[1], device=owner.device)
                dec = owner.model.model.decoder(input_ids=x, encoder_hidden_states=states[1:],
                                                use_cache=False, return_dict=True)
                logits = owner.model.proj_out(dec.last_hidden_state[:, -3:-2]).float()[0, 0]
                expected = owner.torch.softmax(logits[:tok.eot], dim=-1)[400].item()
            self.assertAlmostEqual(rows[1][0]["probability"], expected, places=5)

    def test_decode_caller_features_and_single_complete_hypothesis(self):
        from audio.decode import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import get_compression_ratio
        for model in self.models.values():
            tok = Tokenizer(model.hf_tokenizer, model.is_multilingual, "transcribe", "en")
            features = model.feature_extractor(self.audio)
            mel = pad_or_trim(features[:, :-1])
            state = model.encode(mel)
            prompt = model.get_prompt(tok, [], without_timestamps=True)
            result, avg, temp, ratio = model.generate_with_fallback(state, prompt, tok, DEFAULT)
            self.assertEqual((result.sequences_ids, result.sequences, temp), ([[400]], [["Ġtest"]], 0.))
            self.assertEqual((result.scores, result.logits), ([avg * 2], []))
            self.assertTrue(0 <= result.no_speech_prob <= 1)
            self.assertEqual(ratio, get_compression_ratio("test"))
            with patch.object(model, "encode", side_effect=AssertionError("encoded twice")):
                row, = model.generate_segments(features, tok, DEFAULT, False, encoder_output=state)
            self.assertEqual((row.tokens, row.words, row.seek, row.language), ([400], None, 0, "en"))
            self.assertEqual(row.end, (features.shape[1]-1) * model.feature_extractor.time_per_frame)
            # Ensure the iterator uses frame offsets and durations, as in upstream 1.2.1.
            for frames in (481, 585):
                source = np.zeros((model._ctx.geom.num_mel_bins, frames + 1), np.float32)
                segment, = model.generate_segments(source, tok, DEFAULT, False)
                self.assertEqual(segment.end, frames * .01)
                self.assertNotEqual(segment.end, frames / 100)
            self.assertEqual(row.avg_logprob, avg)
            self.assertEqual(row.compression_ratio, ratio)
            with patch.object(model, "encode", wraps=model.encode) as call:
                opts = replace(DEFAULT, clip_timestamps=".29,.87", chunk_length=.29)
                rows = list(model.generate_segments(np.zeros((80, 88), np.float32), tok, opts, False))
            self.assertEqual(call.call_count, 2)
            self.assertEqual([(r.id, r.seek, r.start, r.end) for r in rows],
                             [(1, 29, 29 * .01, 29 * .01 + 29 * .01),
                              (2, 58, 58 * .01, 58 * .01 + 29 * .01)])
            self.assertEqual(list(model.generate_segments(np.zeros((80, 1), np.float32), tok, DEFAULT, False)), [])

    def test_feature_batch_clocks_and_words(self):
        from audio.decode import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        for model in self.models.values():
            tok = Tokenizer(model.hf_tokenizer, model.is_multilingual, "transcribe", "en")
            pipe = BatchedInferencePipeline(model)
            mel = pad_or_trim(model.feature_extractor(self.audio)[:, :-1])
            features = np.stack([mel, mel])
            metadata = [dict(offset=.125, duration=.75), dict(offset=3.25, duration=1.)]
            options = replace(DEFAULT, multilingual=model.is_multilingual)
            states, out = pipe.generate_segment_batched(features, tok, options)
            self.assertEqual(tuple(states.shape), (2, 1500, model._ctx.geom.d_model))
            self.assertEqual([r["tokens"] for r in out], [[400], [400]])
            self.assertTrue(all(set(r) == {"tokens", "avg_logprob", "no_speech_prob"} for r in out))
            rows = pipe.forward(features, tok, metadata, options)
            self.assertEqual([(r["seek"], r["start"], r["end"], r["text"]) for r, in rows],
                             [(12, .125, .875, " test"), (325, 3.25, 4.25, " test")])
            self.assertTrue(all("words" not in r for r, in rows))
            with_words = replace(options, word_timestamps=True)
            rows = pipe.forward(features, tok, metadata, with_words)
            self.assertEqual([r["words"][0]["word"] for r, in rows], [" test", " test"])
            self.assertEqual(pipe.last_speech_timestamp, rows[-1][-1]["end"])
            for (row,), meta in zip(rows, metadata, strict=True):
                self.assertGreaterEqual(row["start"], meta["offset"])
                self.assertLessEqual(row["end"], meta["offset"] + meta["duration"])
            item, = model.generate_segments(model.feature_extractor(self.audio), tok, with_words, False)
            self.assertEqual((item.words[0].word, item.words[0].end), (" test", item.end))

    def test_feature_entry_points_reject_control_injection_and_bad_metadata(self):
        from audio.decode import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        model = self.models["multi"]
        tok = Tokenizer(model.hf_tokenizer, True, "transcribe", "en")
        pipe = BatchedInferencePipeline(model)
        mel = pad_or_trim(model.feature_extractor(self.audio)[:, :-1])
        state = model.encode(mel)
        prompt = model.get_prompt(tok, [], without_timestamps=True)
        for invalid in ([], [tok.eot], [100]+prompt, [tok.sot_prev, tok.sot_lm]+prompt,
                        prompt+[tok.sot], prompt+[tok.sot_lm], prompt[:-1], prompt+[True], prompt+[-1]):
            with self.assertRaises(ValueError):
                model.generate_with_fallback(state, invalid, tok, DEFAULT)
        with self.assertRaises(ValueError):
            model.generate_with_fallback(state, prompt, tok, replace(DEFAULT, task="translate"))
        with self.assertRaises(ValueError):
            model.generate_with_fallback(state, prompt, tok, replace(DEFAULT, language="fr"))
        with self.assertRaises(ValueError):
            model.generate_with_fallback(state[0], prompt, tok, DEFAULT)
        with self.assertRaises(ValueError):
            model.generate_with_fallback(state, prompt, tok, {})
        for invalid in (mel[None], mel.astype(np.int32), mel[:, :0], np.full_like(mel, np.nan)):
            with self.assertRaises(ValueError):
                list(model.generate_segments(invalid, tok, DEFAULT, False))
        with self.assertRaises(ValueError):
            list(model.generate_segments(mel[:, :2], tok, replace(DEFAULT, word_timestamps=True), False))
        pipe.last_speech_timestamp = 1.5
        for invalid in (None, [], [{}], [dict(offset=0, duration=31)], [dict(offset=-1, duration=1)],
                        [dict(offset=0, duration=.01)], [dict(offset=np.inf, duration=1)]):
            with self.assertRaises(ValueError):
                pipe.forward(mel[None], tok, invalid, replace(DEFAULT, word_timestamps=True))
            self.assertEqual(pipe.last_speech_timestamp, 1.5)
        with self.assertRaises(ValueError):
            pipe.generate_segment_batched(mel, tok, DEFAULT)

    def test_add_word_timestamps_updates_a_nested_batch_in_place(self):
        from audio.decode import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        for model in self.models.values():
            tok = Tokenizer(model.hf_tokenizer, model.is_multilingual, "transcribe", "en")
            mel = pad_or_trim(model.feature_extractor(self.audio)[:, :100])
            states = model.encode(np.stack([mel, mel]))
            first = dict(start=0., end=1., seek=0, tokens=[tok.timestamp_begin, 400, tok.timestamp_begin + 50])
            empty = dict(start=1., end=1., seek=0, tokens=[tok.eot, tok.sot])
            last = dict(start=2.5, end=2.53, seek=250, tokens=[400])
            windows = [[first, empty], [last]]
            raw, = model.find_alignment(tok, [[400]], states[:1], 100)
            end = model.add_word_timestamps(windows, tok, states, [100, 3], "(", ")", 0.)
            self.assertEqual(first["tokens"], [tok.timestamp_begin, 400, tok.timestamp_begin + 50])
            self.assertEqual(first["words"][0]["word"], tok.decode([400]))
            self.assertAlmostEqual(first["words"][0]["probability"], raw[0]["probability"])
            self.assertEqual(first["start"], first["words"][0]["start"])
            self.assertEqual(first["end"], first["words"][0]["end"])
            self.assertEqual(empty["words"], [])
            self.assertEqual((last["start"], last["end"], end), (2.5, 2.5, 2.5))
            self.assertEqual(last["words"][0]["start"], last["words"][0]["end"])
            self.assertIsNone(model.add_word_timestamps([], tok, states, 100, "(", ")", 0.))

    def test_add_word_timestamps_rejects_partial_updates(self):
        from audio.decode import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        model = self.models["multi"]
        tok = Tokenizer(model.hf_tokenizer, True, "transcribe", "en")
        foreign = Tokenizer(self.models["english"].hf_tokenizer, False)
        states = model.encode(pad_or_trim(model.feature_extractor(self.audio)))
        row = dict(start=0., end=1., seek=0, tokens=[400])
        first = dict(row)
        for bad in (dict(row, seek=1), dict(row, seek=-1), dict(row, start=1.1),
                    dict(row, tokens=[True]), dict(row, tokens=[-1]), dict(row, tokens=[10**7]),
                    dict(row, start=float("nan")), first, {}, [dict(row)]):
            with self.assertRaises(ValueError):
                model.add_word_timestamps([[first, bad]], tok, states, 100, "(", ")", 0.)
            self.assertEqual(row, first)
        with self.assertRaises(ValueError):
            model.add_word_timestamps([[first]], foreign, states, 100, "(", ")", 0.)
        with patch.object(model._check(), "special_below_eos", frozenset({400})):
            with self.assertRaises(ValueError):
                model.find_alignment(tok, [[400]], states, 100)
            only_control = dict(row)
            self.assertEqual(model.add_word_timestamps([[only_control]], tok, states, 100, "(", ")", .3), .3)
            self.assertEqual(only_control["words"], [])
        second = dict(row)
        valid = [dict(word=" test", tokens=[400], probability=.7, start=0., end=.2)]
        with patch.object(model, "find_alignment", return_value=[valid, []]), self.assertRaises(RuntimeError):
            model.add_word_timestamps([[first], [second]], tok, states, 100, "(", ")", 0.)
        self.assertEqual(first, row)
        self.assertEqual(second, row)

    def test_find_alignment_rejects_invalid_batches_before_decoding(self):
        from audio.decode import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        model = self.models["multi"]
        t = Tokenizer(model.hf_tokenizer, True, "transcribe", "en")
        foreign = Tokenizer(self.models["english"].hf_tokenizer, False)
        state = model.encode(pad_or_trim(model.feature_extractor(self.audio)))
        for tokens in ([400], [[t.sot]], [[t.eot]], [[-1]], [[True]], [[400] * model.max_length]):
            with self.assertRaises(ValueError):
                model.find_alignment(t, tokens, state, 100)
        for count in (0, 1, 3001, True, 99.5, [], [20, 60]):
            with self.assertRaises(ValueError):
                model.find_alignment(t, [[400]], state, count)
        for width in (False, 0, -1, 4, 1.5):
            with self.assertRaises(ValueError):
                model.find_alignment(t, [[400]], state, 100, width)
        for bad in (state.float(), state[0], state[:, :-1], state.cpu().numpy(),
                    state.repeat(2, 1, 1), state.clone().fill_(float("nan"))):
            with self.assertRaises(ValueError):
                model.find_alignment(t, [[400]], bad, 100)
        with self.assertRaises(ValueError):
            model.find_alignment(foreign, [[400]], state, 100)

    def test_vad_language_only_uses_joined_speech(self):
        from audio.decode import pcm16
        from audio.vad import segments
        import models.whisper.transcription as tx

        model = self.models["multi"]
        tone = .25 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
        wave = np.r_[tone, np.zeros(16000), tone]
        params = dict(min_silence_duration_ms=300, speech_pad_ms=60)
        data = pcm16(wave)
        spans = segments(data, True, params)
        self.assertEqual(len(spans), 2)
        speech = b"".join(data[2*a:2*b] for a, b in spans)
        with patch.object(tx, "_encode_many", wraps=tx._encode_many) as run:
            code = model.detect_language(wave, vad_filter=True, vad_parameters=params)
            self.assertEqual(run.call_args.args[1], [speech])
            self.assertEqual(code[0], "en")
            run.reset_mock()
            rows, info = model.transcribe(wave, vad_filter=True, vad_parameters=params,
                                          max_new_tokens=8, beam_size=1)
            self.assertEqual(run.call_args.args[1], [speech])
            self.assertEqual(info.language, "en")
            self.assertEqual([(r.start, r.end) for r in rows], [(a/16000, b/16000) for a, b in spans])
            self.assertEqual([call.args[1][0] for call in run.call_args_list[1:]],
                             [data[2*a:2*b] for a, b in spans])

    def test_mel_padded_short_batch_language_and_vad(self):
        from audio.decode import pcm16
        model = self.models["multi"]
        opts = dict(feature_padding="faster_whisper")
        self.assertEqual(model.detect_language(self.audio, **opts)[0], "en")
        rows, info = model.transcribe(self.audio[:159], **opts)
        self.assertEqual((list(rows), info.duration_after_vad, info.language), ([], 0., "und"))
        with self.assertRaisesRegex(ValueError, "feature_padding"):
            model.transcribe(self.audio, feature_padding="unknown")
        owner = model._check()
        windows = MelWindows(owner.fe, pcm16(self.audio), True)
        encoded = windows.row(0, 16000)
        self.assertEqual(encoded.shape, (80, 3000))
        self.assertFalse(encoded[:, 100:].any())
        self.assertTrue(windows.row(0, 16000, detect=True)[:, 100].any())
        rows, info = BatchedInferencePipeline(model).transcribe(
            self.audio, clip_timestamps=[0, .25, .5, 1], batch_size=2, beam_size=1,
            language="en", max_new_tokens=8, **opts)
        self.assertEqual([r.tokens for r in rows], [[400], [400]])
        self.assertEqual(info.transcription_options.feature_padding, "faster_whisper")
        tone = .25 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
        wave = np.r_[tone, np.zeros(16000), tone]
        opts.update(language="en", max_new_tokens=8, beam_size=1, vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=300, speech_pad_ms=60))
        rows, _ = model.transcribe(wave, condition_on_previous_text=False, **opts)
        expected = [(row.start, row.end, row.tokens) for row in rows]
        self.assertEqual(len(expected), 2)
        live = [(row.start, row.end, row.tokens) for row in model.transcribe_stream(wave, **opts)]
        self.assertEqual(live, expected)

    def test_real_families_and_attention_alignment(self):
        for lang, model in self.models.items():
            self.assertEqual(model.is_multilingual, lang == "multi")
            self.assertEqual(model.detect_language(self.audio)[0], "en")
            self.assertEqual(model.detect_language(features=np.zeros((80, 500), np.float32))[0], "en")
            with self.assertRaises(ValueError):
                model.detect_language(features=np.zeros((128, 500), np.float32))
            rows, info = model.transcribe(self.audio, beam_size=3, word_timestamps=True, max_new_tokens=8)
            row, = rows
            self.assertEqual((info.language, row.language, row.tokens, row.text), ("en", "en", [400], " test"))
            self.assertTrue(0 <= row.start <= row.end <= 1)
            self.assertEqual(row.words[0].word, row.text)
            self.assertTrue(0 <= row.words[0].probability <= 1)
        for opts in [dict(task="translate"), dict(multilingual=True), dict(language="de")]:
            with self.assertRaises(ValueError):
                self.models["english"].transcribe(self.audio, **opts)

    def test_real_batched_beams_and_clips(self):
        model = self.models["multi"]
        clips = [{"start": 0., "end": .25}, {"start": .5, "end": 1.}]
        kwargs = dict(language="en", task="translate", clip_timestamps=clips, beam_size=3, max_new_tokens=8)
        seen = []

        def record(module, args, kwargs):
            seen.append(kwargs["input_ids"].shape[0])

        hook = model._owner.model.model.decoder.register_forward_pre_hook(record, with_kwargs=True)
        self.addCleanup(hook.remove)
        rows, info = BatchedInferencePipeline(model).transcribe(self.audio, batch_size=2, **kwargs)
        result = list(rows)
        self.assertEqual(info.duration_after_vad, .75)
        self.assertIsNone(info.vad_options)
        self.assertEqual([(r.start, r.end, r.tokens) for r in result], [(0., .25, [400]), (.5, 1., [400])])
        self.assertEqual(seen[:2], [2, 6])
        hook.remove()
        serial, _ = model.transcribe(self.audio, condition_on_previous_text=False, **kwargs)
        for batch, single in zip(result, serial, strict=True):
            self.assertEqual(batch.text, single.text)
            self.assertAlmostEqual(batch.avg_logprob, single.avg_logprob, places=5)

    def test_empty_vad_and_lazy_close(self):
        model = self.models["english"]
        rows, info = model.transcribe(np.zeros(32000, np.float32), vad_filter=True)
        self.assertEqual((list(rows), info.language, info.duration_after_vad), ([], "und", 0.))
        json.dumps(asdict(info), allow_nan=False)
        with WhisperModel(model.model_path, device="cpu", cpu_threads=1) as fresh:
            rows, _ = fresh.transcribe(self.audio, language="en", chunk_length=.5, beam_size=1,
                                       batch_size=2, condition_on_previous_text=False)
            self.assertEqual(next(rows).tokens, [400])
        with self.assertRaisesRegex(ValueError, "closed"):
            next(rows)

    def test_cli_matches_registered_owner(self):
        from transcribe_file import main
        model = self.models["english"]
        run = self.root / "run"
        previous = os.umask(0o077)
        try:
            self.assertEqual(main(["--registered", model.model_path, "--expect-id", model.model_id,
                                   "--device", "cpu", "--run", str(run), "--audio", str(self.clip),
                                   "--batch-size", "2", "--no-context", "--clip-timestamps", "0,.3,.7",
                                   "--word-timestamps", "--temperature", "0,0.2",
                                   "--feature-padding", "faster_whisper", "--compute-type", "float32",
                                   "--cpu-threads", "1",
                                   "--repeat-initial-prompt", "--prepend-punctuations", "“",
                                   "--append-punctuations", "。,", "--log-prob-threshold", "none",
                                   "--subtitles", "both"]), 0)
        finally:
            os.umask(previous)
        result = json.loads((run / "transcript.json").read_bytes())
        loaded = json.loads((run / "loaded.json").read_bytes())
        self.assertEqual((loaded["dtype"], loaded["device"], loaded["model_id"]),
                         ("float32", "cpu", model.model_id))
        self.assertGreater(loaded["probes"], 0)
        self.assertEqual(result["model_id"], model.model_id)
        self.assertEqual([row["tokens"] for row in result["segments"]], [[400], [400]])
        self.assertEqual(result["info"]["transcription_options"]["temperatures"], [0., .2])
        self.assertEqual(result["info"]["transcription_options"]["feature_padding"], "faster_whisper")
        options = result["info"]["transcription_options"]
        self.assertEqual((options["prepend_punctuations"], options["append_punctuations"]), ("“", "。,"))
        self.assertTrue(options["repeat_initial_prompt"])
        self.assertIsNone(options["log_prob_threshold"])
        self.assertEqual(options["timestamp_mode"], "window")
        for kind in ("srt", "vtt"):
            path = run / f"transcript.{kind}"
            body = path.read_text(encoding="utf-8")
            self.assertEqual((body.count("-->"), body.count("test")), (2, 2))
            self.assertEqual(body.startswith("WEBVTT"), kind == "vtt")
            self.assertEqual(path.stat().st_mode & 0o077, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
