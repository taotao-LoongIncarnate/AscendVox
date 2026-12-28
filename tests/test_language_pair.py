"""An optional label resolver must leave the baseline transcript and language prompt untouched."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT / "app"))
from faster_whisper import WhisperModel
from models.whisper import language_pair as pair
from models.whisper.transcription import Segment, Word


class FakeOwner:
    """A language head with an uninformative top label and useful alternatives."""
    supported_languages = ["en", "zh", "yue"]
    compute_type = "float16"
    is_multilingual = True
    calibration = None
    model_id = "test-version"
    device = "cpu"
    fit_language_pair = WhisperModel.fit_language_pair
    language_pair = WhisperModel.language_pair
    stream = WhisperModel.stream

    def __init__(self, directory):
        self.model_path = str(directory / "model")
        self._ctx = SimpleNamespace(plan={})
        self._gate = threading.RLock()
        self.closed = self.detections = self.transcripts = 0

    def _check(self):
        if self.closed:
            raise ValueError("closed")
        return self

    def rank(self, data):
        first = int(data[0])
        if first == 0:
            return [("en",.97),("zh",.02),("yue",.01)]
        if first < 0:
            return [("zh",.99),("en",.009),("yue",.001)]
        return [("zh",.98),("yue",.018),("en",.002)]

    def detect_language(self, audio, **kwargs):
        self._check()
        self.detections += 1
        self.padding = kwargs["feature_padding"]
        rank = self.rank(audio)
        return *rank[0], rank

    def transcribe(self, audio, **kwargs):
        self._check()
        self.transcripts += 1
        self.options = kwargs
        rank = self.rank(audio)
        self.info = SimpleNamespace(language=rank[0][0],language_probability=rank[0][1],all_language_probs=rank)
        return iter(["original"]), self.info


class StreamOwner(FakeOwner):
    decoded = "zh"
    reject_tail = False

    def transcribe(self, audio, **options):
        rank = self.rank(audio) if len(audio) else []
        opts = SimpleNamespace(temperatures=(0.,), initial_prompt=None, suppress_tokens=(),
                               multilingual=options["multilingual"], log_prob_threshold=-1.)
        info = SimpleNamespace(language=rank[0][0] if rank else "und", language_probability=rank[0][1] if rank else 0.,
                               all_language_probs=rank, transcription_options=opts)
        if not len(audio):
            return iter(()), info
        self.options = options
        self.transcripts += 1
        end = len(audio) / 16000
        skip = self.reject_tail and end == 2.5
        word = Word(0, .5 if end == 3 else end, "fixture", .8)
        row = Segment(1, 0, 0, end, word.word, [1], -2. if skip else -.1, 1., .95 if skip else .02,
                      [word], 0., self.decoded)
        return iter([row]), info


class LanguagePairTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.target = self.root / "pair.json"
        self.model = FakeOwner(self.root)
        self.pair = ("zh", "yue")

    @staticmethod
    def audio(first):
        return np.arange(first, first+320, dtype=np.int16)

    def samples(self):
        return [(lang, self.audio(i*sign)) for i in range(1,9)
                for lang,sign in (("zh",-1), ("yue",1))]

    def fit(self):
        return self.model.fit_language_pair(self.pair, iter(self.samples()), self.target,
                                            feature_padding="faster_whisper")

    def stream_fixture(self):
        self.model = StreamOwner(self.root)
        resolver = self.model.language_pair(self.target, sha256=self.fit())
        audio = np.rint(8000 * np.cos(2*np.pi * 240 * np.arange(48000)/16000)).astype("<i2")
        return resolver, audio

    def test_stream_only_labels_commits_and_keeps_model_outputs(self):
        resolver, audio = self.stream_fixture()

        def run(owner, **options):
            with owner.stream(chunk_length=3, vad_filter=False, preview_interval=1., **options) as stream:
                return stream.feed(audio[:16000]), stream.feed(audio[16000:]), stream.flush()

        baseline = run(self.model, multilingual=True, feature_padding=resolver.padding)
        self.assertFalse(hasattr(baseline[1], "labels"))
        preview, result, tail = run(resolver)
        self.assertEqual((preview.preview, result.committed, tail.committed),
                         (baseline[0].preview, baseline[1].committed, baseline[2].committed))
        self.assertTrue(preview.preview)
        self.assertEqual((preview.labels, tail.labels), ((), ()))
        label, = result.labels
        self.assertEqual((label.segment_id, label.evidence, label.detected_language, label.detected_probability,
                          label.segment_language, label.language), (1, (0, 48000), "zh", .98, "zh", "yue"))
        self.assertEqual((self.model.transcripts, self.model.detections), (4, 16))
        self.assertTrue(self.model.options["multilingual"])
        self.assertIsNone(self.model.options["language"])

    def test_stream_retry_labels_keep_actual_detection_scope(self):
        resolver, audio = self.stream_fixture()
        with resolver.stream(vad_filter=False, retry_tail_ms=2000, retry_no_speech_threshold=.6) as stream:
            update = stream.feed(audio, final=True)
            self.assertEqual([(s.id, s.end) for s in update.committed], [(1, .5), (2, 3.)])
            self.assertEqual([(s.segment_id, s.evidence) for s in update.labels],
                             [(1, (0, 48000)), (2, (8000, 48000))])
            self.model.reject_tail = True
            stream.reset()
            update = stream.feed(audio, final=True)
            self.assertEqual(len(update.tail_checks), 1)
            self.assertEqual(len(update.labels), 1)
            self.assertEqual(update.committed[0].end, 3.)

    def test_stream_abstains_without_rewriting_language(self):
        resolver, audio = self.stream_fixture()
        for options in (dict(language="zh"), dict(multilingual=False), dict(language_lock_threshold=.75),
                        dict(feature_padding="waveform"), dict(condition_on_previous_text=True)):
            with self.assertRaises(ValueError):
                resolver.stream(**options)
        self.model.decoded = "en"
        with resolver.stream(chunk_length=3, vad_filter=False) as stream:
            update = stream.feed(np.concatenate([audio, audio[:16000]]), final=True)
        self.assertEqual([s.status for s in update.labels], ["language_mismatch", "short"])
        self.assertTrue(all(s.language is None and s.segment_language == "en" for s in update.labels))

    def test_calibrated_label_preserves_prompt_and_iterator(self):
        pin = self.fit()
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o600)
        self.assertEqual(pin,hashlib.sha256(self.target.read_bytes()).hexdigest())
        profile = json.loads(self.target.read_bytes())
        self.assertNotIn(str(self.root),str(profile))
        self.assertEqual(profile["training_errors_before"],{"zh":0,"yue":8})
        self.assertEqual(profile["training_errors_after"],{"zh":0,"yue":0})
        obj = self.model.language_pair(self.target,sha256=pin)
        self.assertEqual(self.model.detections,16)
        rows,info,result = obj.transcribe(self.audio(50),beam_size=3)
        self.assertEqual((self.model.detections, self.model.transcripts),(16,1))
        self.assertIs(info,self.model.info)
        self.assertEqual((info.language,info.language_probability),("zh",.98))
        self.assertEqual((result.language,result.prompt_language,result.prompt_probability),("yue","zh",.98))
        self.assertGreater(result.score,0)
        self.assertEqual(list(rows),["original"])
        self.assertEqual(self.model.options["beam_size"],3)
        self.assertIsNone(self.model.options["language"])
        self.assertEqual(self.model.options["feature_padding"],"faster_whisper")
        expected = obj.detect_language(self.audio(-50))
        self.assertLess(expected.score,0)
        self.assertEqual(expected.language,"zh")
        self.assertEqual(self.model.padding,"faster_whisper")
        other = obj.detect_language(self.audio(0))
        self.assertEqual(other.language,"en")
        self.assertIsNone(other.score)
        with self.assertRaises(ValueError):
            self.fit()

    def test_closed_pair_routes_outside_top_choice_and_preserves_open_evidence(self):
        class OutsideTop(FakeOwner):
            def rank(self, samples):
                # Even the best in-pair posterior is always yue.
                if samples[0] < 0:
                    return [("en", .97), ("yue", .029), ("zh", .001)]
                return [("en", .97), ("yue", .02), ("zh", .01)]

            def transcribe(self, audio, **kwargs):
                self.transcripts += 1
                self.options = kwargs
                return iter([kwargs["language"]]), SimpleNamespace(language=kwargs["language"])

        self.model = OutsideTop(self.root)
        # Automatic label profiles cannot repair an out-of-pair top choice.
        with self.assertRaises(ValueError):
            self.fit()
        pin = self.model.fit_language_pair(self.pair, self.samples(), self.target, closed_set=True)
        with self.assertRaises(ValueError):
            self.model.language_pair(self.target, sha256=pin)
        resolver = self.model.language_pair(self.target, sha256=pin, closed_set=True)
        self.assertEqual(resolver.detect_language(self.audio(-50)).language, "zh")
        before = self.model.detections
        rows, info, decision = resolver.transcribe(self.audio(50), beam_size=1)
        self.assertEqual((self.model.detections-before, self.model.transcripts), (1, 1))
        self.assertEqual((decision.detected_language, decision.detected_probability), ("en", .97))
        self.assertEqual((decision.language, decision.prompt_language, decision.prompt_probability),
                         ("yue", "yue", .02))
        self.assertEqual((list(rows), info.language, self.model.options["language"]), (["yue"], "yue", "yue"))
        with self.assertRaises(ValueError):
            resolver.transcribe(self.audio(50), language="zh")
        with self.assertRaises(ValueError):
            resolver.detect_language(np.zeros(320, dtype=np.int16))
        with self.assertRaises(ValueError):
            resolver.stream()

    def test_label_profile_cannot_change_the_prompt_by_load_option(self):
        pin = self.fit()
        with self.assertRaises(ValueError):
            self.model.language_pair(self.target, sha256=pin, closed_set=True)

    def test_distribution_and_binding_guards(self):
        pin = self.fit()
        for key,value in (("device","npu"), ("compute_type","float32"), ("model_id","other"),
                          ("calibration",True), ("supported_languages",["zh","en"])):
            old = getattr(self.model,key)
            setattr(self.model,key,value)
            with self.assertRaises(ValueError):
                self.model.language_pair(self.target,sha256=pin)
            setattr(self.model,key,old)
        self.model._ctx.plan["sdk_npu_layout"]={"layout":"nd"}
        with self.assertRaises(ValueError):
            self.model.language_pair(self.target,sha256=pin)
        self.model._ctx.plan.clear()
        doc = json.loads(self.target.read_bytes())
        for patch in (dict(extra="token"),dict(weights=[float("nan")]*3),dict(midpoint=[1]),
                      dict(weights=[0,0,0]),dict(pair=["zh","zh"]),dict(counts={"zh":8,"yue":1})):
            self.target.write_text(json.dumps(dict(doc,**patch)))
            with self.assertRaises(ValueError):
                self.model.language_pair(self.target,sha256=hashlib.sha256(self.target.read_bytes()).hexdigest())
        with self.assertRaises(ValueError):
            self.model.language_pair(self.target,sha256=pin)
        valid = self.model.rank(self.audio(-1))
        for rank in (valid[::-1], valid[:2], valid[:2]+valid[:1], [(k,v/2) for k,v in valid]):
            with self.assertRaises(ValueError):
                pair.vector(rank, sorted(self.model.supported_languages))

    def test_reject_unreliable_or_repeated_data(self):
        examples = self.samples()
        bad = [examples[:-1], examples+examples[:1], [("en",self.audio(19))]+examples,
               [(lang,self.audio(i+1)) for i,(lang,_) in enumerate(examples)],
               examples+[("zh",np.zeros(1000,dtype=np.int16))]]
        for rows in bad:
            with self.assertRaises(ValueError):
                self.model.fit_language_pair(self.pair, rows, self.target)
            self.assertFalse(self.target.exists())
        with self.assertRaises(ValueError):
            self.model.fit_language_pair(("zh","de"),examples,self.target)
        with self.assertRaises(ValueError):
            self.model.fit_language_pair(self.pair,examples,Path(self.model.model_path)/"inside")
        self.model.closed=True
        with self.assertRaises(ValueError):
            self.fit()

    def test_explicit_options_do_not_silently_change_the_detector(self):
        obj = self.model.language_pair(self.target,sha256=self.fit())
        for kw in ({"language":"zh"},{"feature_padding":"waveform"},{"vad_filter":True},
                   {"multilingual":True},{"language_detection_segments":2},{"clip_timestamps":[0,1]}):
            with self.assertRaises(ValueError):
                obj.transcribe(self.audio(7),**kw)
        for length in (0,159,480001):
            with self.assertRaises(ValueError):
                obj.detect_language(np.zeros(length,dtype=np.int16))
        self.assertEqual(self.model.transcripts,0)


if __name__ == "__main__":
    unittest.main()
