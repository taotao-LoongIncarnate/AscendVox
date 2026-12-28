"""Synthetic transaction probes and a stand-in ASR. No speech, accounts or model files."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline import tts
from tools import cv2_asr_check as asr, cv2_dictation as deck, cv2_transactions as tx


class Transactions(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.root = self.work / "batch"
        tx.generate(self.root)
        self.refs = self.root / "references.jsonl"
        self.rows = [json.loads(line) for line in self.refs.read_bytes().splitlines()]

    def test_blind_values_each_listener_gets_one_channel_per_script(self):
        forms = deck.design()
        key = dict(schema=deck.SCHEMA, study='test', codec='mulaw', forms=forms,
                   references=deck.files.digest(tx._references()))
        mapping = self.work / "key.json"
        mapping.write_bytes(deck.files.pack(key))
        received = []
        for name, rows in forms.items():
            self.assertEqual(len(set(r["index"] for r in rows)), 8)
            self.assertEqual({(p.market, p.kind == "money", row["phone"]) for row in rows
                              for p in [tx.PROBES[row["index"]]]},
                             {(market, money, phone) for market in ("ng", "gh")
                              for money in (False, True) for phone in (False, True)})
            answers = [dict(plays=1, unsure=not i, value=tx.PROBES[r["index"]].source)
                       for i, r in enumerate(rows)]
            out = self.work / (name+".json")
            out.write_bytes(deck.files.pack(dict(schema=deck.SCHEMA, study='test', form=name, answers=answers)))
            received.append(out)
        report = deck.score(mapping, received)
        self.assertEqual(len(report["paired"]), 16)
        self.assertEqual(sum(row["status"] == "numbers_match" for row in report["rows"]), 28)
        self.assertFalse(report["quality_approved"])

    def test_mobile_form_scores_opus_as_a_separate_condition(self):
        import base64
        import io
        from audio.opus import OpusUnavailable
        try:
            wide, phone = deck._mobile_pair(b"\x10\x00" * 6000, "mulaw")
        except OpusUnavailable:
            self.skipTest("Opus encoder unavailable")
        self.assertIn(b"OpusHead", base64.b64decode(wide)[:64])
        with wave.open(io.BytesIO(base64.b64decode(phone)), "rb") as sound:
            self.assertEqual((sound.getframerate(), sound.getnframes()), (8000, 2000))
        key = dict(schema=deck.MOBILE, study="trial", forms=deck.design(), codec="mulaw",
                   reference_codec="opus", references=deck.files.digest(tx._references()))
        mapping = self.work / "key.json"
        mapping.write_bytes(deck.files.pack(key))
        rows = key["forms"]["A"]
        answers = [dict(plays=1, unsure=False, value=tx.PROBES[r["index"]].source) for r in rows]
        answer = self.work / "answer.json"
        answer.write_bytes(deck.files.pack(dict(schema=deck.MOBILE, study="trial", form="A", answers=answers)))
        report = deck.score(mapping, [answer])
        self.assertEqual({k: v["numbers_match"] for k, v in report["counts"].items()}, {"opus": 4, "mulaw": 4})

    def test_ussd_preserves_repeated_digits_and_markers_in_both_channels(self):
        from models.cosyvoice2.text import normalize
        folder = self.work / "short"
        tx.generate(folder, voice="b", stream=True, short_codes=True)
        probes = tx.identify((folder / "references.jsonl").read_bytes())
        answers = {}
        for probe, line in zip(probes, (folder / "orders.jsonl").read_bytes().splitlines(), strict=True):
            prompt = json.loads(line)["text"]
            actual = normalize(prompt, language="en")
            self.assertEqual(actual, probe.frame.format(probe.reading))
            answers[probe.id] = actual
            self.assertEqual(deck._classify(probe, dict(plays=1, unsure=False, value=probe.source))[0],
                             "numbers_match")
        self.assertEqual(tx.score(answers, short_codes=True)["counts"]["numbers_match"], 16)
        p = probes[1]
        for wrong in ("*0000*17#", "*000*17", "00017", "*00*17#"):
            self.assertEqual(tx._identifier(p, [wrong])[0], "content_mismatch")
        pairs = [(row["index"], row["phone"]) for rows in deck.design(probes).values() for row in rows]
        self.assertCountEqual(pairs, [(i, f) for i in range(16) for f in (False, True)])

    def test_mixed_traffic_pairs_all_voices_with_the_same_orders(self):
        from tools.cv2_capacity import workload
        target = self.work / "mix"
        tx.traffic(target, ["a", "b"])
        stream = [json.loads(x) for x in workload(target / "stream.jsonl")]
        offline = [json.loads(x) for x in (target / "offline.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(stream), 64)
        self.assertEqual([dict(x, stream=True) for x in offline], stream)
        for a, b in zip(stream[:32], stream[32:], strict=True):
            self.assertNotEqual(a["voice"], b["voice"])
            self.assertEqual(dict(a, voice=b["voice"]), b)

    def test_market_amount_date_and_code_contrasts_are_per_clip_and_per_channel(self):
        from tools import cv2_market_values as values

        for i in range(16):
            with wave.open(str(self.work / f"{i:06d}.wav"), "wb") as out:
                out.setparams((1, 2, 24000, 0, "NONE", ""))
                out.writeframes(bytes([i, 0]) * 160)

        def rank(pcm, phrases):
            self.assertEqual(len(set(phrases)), 4)
            self.assertEqual(phrases, values.alternatives(pcm[0] // 2)[2])
            if pcm[-1]:
                return 2, 4.25
            return (0, 3.5) if pcm[0] % 2 == 0 else (None, None)

        result = values.compare(self.work, 2, rank, {"native": bytes, "phone": lambda pcm: pcm + b"\1"})
        self.assertEqual(result["counts"], {"native": {"target": 8, "ambiguous": 8}, "phone": {"foil": 16}})
        self.assertEqual(result["rows"][-1]["expected"], "zero three one nine")
        self.assertIsNone(result["rows"][-1]["results"]["native"]["selected"])
        self.assertEqual(result["rows"][0]["results"]["phone"]["selected"],
                         "twenty cedis and fifty pesewas on the second of march two thousand and twenty seven")
        self.assertFalse(result["quality_approved"])

    def test_first_reply_fields_do_not_inherit_the_amount_result(self):
        from tools import cv2_market_values as values

        path = self.work / "refund.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 24000, 0, "NONE", ""))
            out.writeframes(bytes(960))

        for market, script in (("ng", "ade your refund is twenty naira and five kobo"),
                               ("gh", "ama your refund is thirty five cedis and fifty pesewas")):
            def score(pcm, phrases):
                self.assertEqual(phrases[0], script)
                self.assertEqual(len(set(phrases)), 11)
                costs = dict.fromkeys(phrases, 7.)
                refs = values.refund_phrases(market)
                costs[script] = 2.
                costs[refs["name"][1]] = 1.
                costs[refs["major_unit"][2]] = 0.
                costs[refs["minor_unit"][1]] = 2.
                return list(costs.values())

            report = values.refund(path, market, score, {"native": bytes})
            self.assertFalse(report["quality_approved"])
            row = report["results"]["native"]
            self.assertEqual(row["amount"]["status"], "target")
            self.assertEqual(row["name"]["status"], "omitted")
            self.assertEqual(row["major_unit"]["status"], "other_market")
            self.assertEqual(row["minor_unit"]["status"], "ambiguous")
            self.assertIsNone(row["minor_unit"]["margin"])

    def test_phone_decode(self):
        for codec, expected in (("mulaw", (-32124, 0, 32124, 0)), ("alaw", (-5504, -848, 5504, 848))):
            self.assertEqual(tuple(tx._expand(i, codec) for i in (0, 127, 128, 255)), expected)
        with self.assertRaises(ValueError):
            tx.reread(self.root, None, codec="other")

    def test_offline_stream_separation_and_reference_roundtrip(self):
        live = self.work / "live"
        tx.generate(live, stream=True)
        self.assertEqual(self.refs.read_bytes(), (live / self.refs.name).read_bytes())
        self.assertEqual(len(asr._jobs(self.refs)), 16)
        self.assertEqual(len(tts._read(self.root / "orders.jsonl", {"a"})[1]), 16)
        offline = (self.root / "orders.jsonl").read_bytes().splitlines()
        streaming = (live / "orders.jsonl").read_bytes().splitlines()
        original = {}
        for row, body, stream in zip(self.rows, offline, streaming, strict=True):
            request = json.loads(body)
            self.assertEqual(set(request), {"text", "voice", "mode", "seed", "speed", "stream"})
            self.assertEqual(dict(request, stream=True), json.loads(stream))
            self.assertEqual(request["mode"], "cross_lingual")
            original[row["id"]] = request["text"]
        for versions in (original, {r["id"]: r["reference"] for r in self.rows}):
            report = tx.score(versions)
            self.assertEqual(report["counts"]["numbers_match"], 16)
            self.assertEqual(report["markets"]["gh"]["numbers_match"], 8)
            self.assertFalse(report["quality_approved"])
            self.assertTrue(report["human_review_required"])

    def test_matched_values_do_not_override_currency_status_or_polarity(self):
        readings = {
            "ng-payment": "We received your payment of 12,450 naira and 75 kobo for the delivery.",
            "gh-payment": "Your mobile money payment of 1205.4 Ghana cedis was successful.",
            "ng-change": "The change due is fifty naira.",
            "gh-change": "The balance left on the card is five kobo.",
            "gh-refund": "We sent a payment of GHS 81.01 to your mobile money wallet.",
            "ng-declined": "Your payment of ₦1,200 was declined. You were charged.",
            "gh-pending": "Your payment of 2500 is still pending. Please do not pay again.",
            "ng-refund": "Your refund of NGN 2006.50 has been credited to your wallet.",
        }
        report = tx.score(readings)
        self.assertEqual(report["counts"], dict(numbers_match=2, unit_uncertain=3, content_mismatch=3, needs_review=8))
        self.assertEqual(report["missing"], 8)

    def test_local_currency_modifiers(self):
        probe = tx.Probe("ng-refund", "Adé, your refund is {}.", "₦20.05", "twenty naira and five kobo", 2005)
        def check(value):
            return tx._classify(probe, probe.frame.format(value))[0]
        self.assertEqual(check("20 Nigerian naira and 5 kobo"), "numbers_match")
        self.assertEqual(check("twenty nine Nigerian naira and five kobo"), "content_mismatch")
        self.assertNotEqual(check("twenty Ghanaian naira and five kobo"), "numbers_match")
        self.assertEqual(check("20 Ghanaian cedis and 5 pesewas"), "unit_uncertain")

    def test_leading_zeros_letters_homophones_and_cli_missing_rows(self):
        source = self.work / "asr.jsonl"
        output = self.work / "report.json"
        samples = {"ng-phone": "The test phone number is 0000-240-0608.",
                   "ng-otp": "The test O.T.P. is zero for six two zero six. Do not share it.",
                   "gh-otp": "The test OTP is 700690. Keep it private.",
                   "ng-tracking": "The tracking code for your parcel is MG-0083.",
                   "gh-tracking": "Your parcel has tracking code G H zero three seven two.",
                   "gh-order": "Order number 90418 is ready for collection."}
        source.write_bytes(b"".join(tx._json(dict(id=k, hypothesis=v)) for k, v in samples.items()))
        with redirect_stdout(StringIO()):
            self.assertEqual(tx.main(["score", "--asr", str(source), "--output", str(output)]), 0)
        result = output.read_text()
        self.assertNotIn("700690", result)
        rows = {r["id"]: r["status"] for r in json.loads(result)["rows"]}
        self.assertEqual(rows["ng-phone"], "numbers_match")
        self.assertEqual(rows["gh-tracking"], "numbers_match")
        self.assertEqual(rows["ng-otp"], "needs_review")
        for key in ("gh-otp", "ng-tracking", "gh-order"):
            self.assertEqual(rows[key], "content_mismatch")
        source.write_bytes(source.read_bytes()*2)
        self.assertRaises(ValueError, tx._load, source)

    def test_reread_supplies_only_pcm_and_language_and_preserves_failures(self):
        audio = self.root / "audio"
        audio.mkdir()
        data = random.Random(0).randbytes(24000)
        for i, rate in ((0, 24000), (1, 16000), (2, 24000)):
            with wave.open(str(audio / f"{i:06d}.wav"), "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(data)
        called = []

        def recognize(pcm, lang):
            called.append((pcm, lang))
            if len(called) == 2:
                raise RuntimeError("not retained")
            return self.rows[0]["reference"]

        report = tx.reread(self.root, recognize)
        self.assertEqual(called, [(data, "en")]*2)
        self.assertEqual(report["missing"], 15)
        self.assertEqual([r["reason"] for r in report["rows"][:4]],
                         ["amount_and_currency", "invalid_wav", "asr_error", "missing_wav"])


if __name__ == "__main__":
    unittest.main()
