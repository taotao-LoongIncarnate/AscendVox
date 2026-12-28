"""Local ASR checker tests. Optional real model case uses a generated non-speech waveform."""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unicodedata
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_asr_check as check

MODEL = None
if "--model-dir" in sys.argv:
    index = sys.argv.index("--model-dir")
    MODEL = Path(sys.argv[index + 1])
    del sys.argv[index:index + 2]


class ASRCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.input = self.d / "requests"
        self.row = dict(id="private-clip", language="zh", reference="早上好！",
                        candidate={"wav": "a.wav", "hypothesis": "stale"},
                        baseline={"wav": "b.wav"})
        self.audio("a.wav", 1)
        self.audio("b.wav", 2)

    def audio(self, name, first, rate=24000):
        with wave.open(str(self.d / name), "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            f.writeframes(bytes((first, 0))*rate)

    def write(self, *rows):
        self.input.write_text("\n".join(map(json.dumps, rows)))

    def test_naijavox_language_specific_word_scoring(self):
        from tools.cv2_naija import NaijaVox
        class Read:
            units = NaijaVox.units

            def __call__(self, pcm, lang):
                return "Ẹ káàbọ̀" if lang == "yo" else "How far"
        self.write(dict(self.row, language="yo", reference="Ẹ káàbọ̀!"),
                   dict(self.row, language="pcm", id="pidgin", reference="How now?"))
        result = check.evaluate(self.input, Read())["groups"]
        self.assertEqual(result["yo"]["candidate"]["wer"], 0.)
        self.assertEqual(result["pcm"]["candidate"]["wer"], .5)

    def test_khaya_languages_use_separate_word_scores(self):
        from tools.cv2_khaya import Khaya, PREFIXES
        class Read:
            units = Khaya.units

            def __call__(self, pcm, lang):
                return "A B" if lang == "tw" else "A"
        self.write(*(dict(self.row, language=lang, id=lang, reference="A B") for lang in ("tw", "ee", "fat")))
        result = check.evaluate(self.input, Read())["groups"]
        self.assertEqual({key: g["candidate"]["wer"] for key, g in result.items()}, {"ee": .5, "fat": .5, "tw": 0.})
        self.assertEqual([PREFIXES[k] for k in ("tw", "ee", "en", "fat")], [2, 5, 6, 7])

    def test_language_split_and_blind_pairing(self):
        self.write(self.row, dict(self.row, id="second", language="en", reference="One, TWO three."))
        read = {("zh", 1): "早好", ("zh", 2): "早上好", ("en", 1): "", ("en", 2): "ONE Two"}
        result = check.evaluate(self.input, lambda pcm, lang: read[lang, pcm[0]],
                                max_cer=.5, max_wer=.9, max_regression_pp=50)
        self.assertFalse(result["quality_approved"])
        self.assertEqual(result["clips"], 2)
        zh, en = result["groups"]["zh"], result["groups"]["en"]
        self.assertEqual(zh["candidate"]["cer"], 1/3)
        self.assertEqual(zh["baseline"]["cer"], 0)
        self.assertEqual(zh["candidate"]["audio_s"], 1)
        self.assertEqual(zh["failed_checks"], [])
        self.assertEqual(en["candidate"]["wer"], 1)
        self.assertEqual(en["candidate"]["empty_hypotheses"], 1)
        self.assertEqual(en["baseline"]["wer"], 1/3)
        self.assertEqual(en["failed_checks"], ["wer", "regression_pp"])

    def test_report_is_aggregate_only(self):
        self.write(self.row)
        out = io.StringIO()
        with patch.object(check, "LocalWhisper") as loader, redirect_stdout(out):
            loader.return_value.versions = {"test": True}
            loader.return_value.return_value = "private transcript"
            code = check.main([str(self.input), "--model-dir", "unused", "--max-cer", "0"])
        self.assertEqual(code, 1)
        report = json.loads(out.getvalue())
        self.assertEqual(report["metric_scope"], "asr_only")
        for private in ("private", "a.wav", "stale", str(self.d), self.row["reference"]):
            self.assertNotIn(private, json.dumps(report, ensure_ascii=False))

    def test_word_rate_review_uses_audio_only_and_keeps_the_raw_gate(self):
        self.write(dict(self.row, language="en", reference="hello from Accra"))
        for name, head in (("a.wav", 1), ("b.wav", 2)):
            with wave.open(str(self.d / name), "wb") as f:
                f.setparams((1, 2, 24000, 0, "NONE", ""))
                f.writeframes(bytes((head, 0))*48000 + bytes(960) + bytes((3, 0))*48000)

        def read(pcm, lang):
            if len(pcm) == 192960:
                return "hello" if pcm[0] == 1 else "hello from Accra today yes"
            self.assertEqual(len(pcm), 96480)
            return "hello" if pcm[0] == 1 else "from Accra"

        group = check.evaluate(self.input, read, review_word_rate=True, max_wer=.5)["groups"]["en"]
        self.assertEqual(group["failed_checks"], ["wer"])
        self.assertEqual(group["candidate"]["rate_splits"], 1)
        self.assertEqual(group["candidate"]["review_wer"], 0.)
        self.assertEqual(group["baseline"]["rate_splits"], 0)
        self.assertEqual(group["baseline"]["review_wer"], group["baseline"]["wer"])

    def test_optional_variant_fold_does_not_change_raw_gate(self):
        self.write(dict(self.row, reference="中文测试"))
        result = check.evaluate(self.input, lambda pcm, lang: "中文測試", max_cer=.1,
                                zh_t2s=lambda s: s.replace("測試", "测试"))
        group = result["groups"]["zh"]
        self.assertEqual(group["candidate"]["cer"], .5)
        self.assertEqual(group["candidate"]["t2s_cer"], 0)
        self.assertEqual(group["failed_checks"], ["cer"])

    def test_ja_ko_nfc_character_errors_are_gated_separately(self):
        self.write(dict(self.row, language="ja", reference="きょうはガイド。"),
                   dict(self.row, id="second", language="ko", reference="안녕하세요. 반갑습니다."))
        read = {("ja", 1): "きょうはカ\u3099イト\u3099", ("ja", 2): "きょうはガイド",
                ("ko", 1): "안녕 하세요반갑다", ("ko", 2): "안녕하세요반갑습니다"}
        result = check.evaluate(self.input, lambda pcm, lang: unicodedata.normalize("NFD", read[lang, pcm[0]]),
                                max_cer=.15, max_regression_pp=15, zh_t2s=lambda _: self.fail("not Chinese"))
        ja, ko = result["groups"]["ja"], result["groups"]["ko"]
        self.assertEqual((ja["unit"], ja["candidate"]["units"], ja["candidate"]["cer"]), ("char", 7, 0))
        self.assertFalse(ja["failed_checks"])
        self.assertEqual((ko["unit"], ko["candidate"]["units"], ko["candidate"]["cer"]), ("char", 10, .2))
        self.assertEqual(ko["baseline"]["cer"], 0)
        self.assertEqual(ko["failed_checks"], ["cer", "regression_pp"])
        self.assertNotIn("t2s_cer", ja["candidate"])
        self.assertNotIn("wer", ko["candidate"])

    def test_ja_orthography_is_not_phonetic_normalization(self):
        self.write(dict(self.row, language="ja", reference="今日"))
        result = check.evaluate(self.input, lambda pcm, lang: "きょう", max_cer=1.)
        self.assertEqual(result["groups"]["ja"]["candidate"]["cer"], 3/2)
        self.assertEqual(result["groups"]["ja"]["failed_checks"], ["cer"])
        for lang in ("ja", "ko"):
            self.write(dict(self.row, language=lang, unit="word"))
            self.assertRaises(ValueError, check.evaluate, self.input, None)

    def test_invalid_or_incomplete_manifest(self):
        unpaired = dict(self.row, id="other")
        del unpaired["baseline"]
        for rows in ([], [self.row, self.row], [self.row, unpaired], [dict(self.row, reference="...")],
                     [dict(self.row, language="unknown")], [dict(self.row, unit="word")]):
            self.write(*rows)
            self.assertRaises(ValueError, check.evaluate, self.input, None)
        self.write(unpaired)
        for kwargs in (dict(max_regression_pp=0), dict(max_wer=1.), dict(max_cer=float("nan"))):
            self.assertRaises(ValueError, check.evaluate, self.input, None, **kwargs)

    def test_reject_invalid_audio(self):
        self.write(self.row)
        self.audio("a.wav", 1, 16000)
        self.assertRaises(ValueError, check.evaluate, self.input, None)
        a = self.d / "a.wav"
        a.write_bytes((self.d / "b.wav").read_bytes()[:-2])
        self.assertRaises(ValueError, check.evaluate, self.input, None)
        a.unlink()
        a.symlink_to(self.d / "b.wav")
        self.assertRaises(ValueError, check.evaluate, self.input, None)

    def test_model_pins_before_framework_import(self):
        path = self.d / "model"
        path.mkdir()
        for name in check.FILES:
            (path / name).write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "digest"):
            check.LocalWhisper(path)
        (path / "adapter_config.json").write_bytes(b"{}")
        self.assertRaises(ValueError, check.verify, path)

    @unittest.skipUnless(MODEL, "local Whisper small not requested")
    def test_local_whisper(self):
        with wave.open(str(self.d / "a.wav"), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            wav.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i*.02 + 1e-6*i*i)))
                                     for i in range(24000)))
        del self.row["baseline"]
        references = {"zh": "早上好", "ja": "おはよう", "ko": "안녕하세요", "en": "Good morning"}
        self.write(*(dict(self.row, id=lang, language=lang, reference=ref) for lang, ref in references.items()))
        result = check.evaluate(self.input, check.LocalWhisper(MODEL))
        for lang in references:
            self.assertEqual(result["groups"][lang]["candidate"]["audio_s"], 1)
        self.assertFalse(result["quality_approved"])


if __name__ == "__main__":
    unittest.main()
