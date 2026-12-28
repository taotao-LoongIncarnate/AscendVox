"""Standard-library pronunciation examples, no model or audio required."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cosyvoice2.pronunciation import load_lexicon, optional_lexicon
from models.cosyvoice2.stream_text import fragments
from models.cosyvoice2.text import SPECIAL, Text, normalize


class Pronunciation(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "words.json"

    def load(self, entries):
        data = json.dumps(entries, ensure_ascii=False).encode()
        self.path.write_bytes(data)
        pin = sha256(data).hexdigest()
        lex = load_lexicon(self.path, sha256=pin)
        self.assertEqual(lex.sha256, pin)
        return lex

    def test_optional(self):
        self.assertIsNone(optional_lexicon(None))
        with self.assertRaises(ValueError):
            optional_lexicon(None, "0" * 64)
        lex = self.load({"VoxBay": "Vox Bay"})
        self.assertEqual(optional_lexicon(self.path, lex.sha256).apply("VoxBay"), "Vox Bay")

    def test_longest_case_exact_and_non_recursive(self):
        lex = self.load({"Vox": "Bay", "Vox Bay": "Harbor", "Bay": "Port"})
        self.assertEqual(lex.apply("Vox Bay, Vox, Bay, vox, Vox Bayview."),
                         "Harbor, Bay, Port, vox, Bay Bayview.")
        self.path.write_text("{}")
        self.assertEqual(lex.apply("Vox"), "Bay")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_lexicon(self.path, lex.sha256)

    def test_boundaries_and_marks(self):
        lex = self.load({"Voxa": "Vox Ah", "Aɖe": "Spoken", "Áma": "Demo", "乐港": "悦港", "美": "美丽"})
        self.assertEqual(lex.apply("Voxa, Aɖe, Áma 和乐港站。"), "Vox Ah, Spoken, Demo 和悦港站。")
        s = "ƑVoxa Voxaŋ Voxá Voxa’s É-Voxa VoxaBay Aɖɛ Áma"
        self.assertEqual(lex.apply(s), s)
        self.assertEqual(lex.apply("美，三十美元。"), "美丽，三十美元。")
        self.assertEqual(lex.apply("行き先は乐港です"), "行き先は悦港です")

    def test_controlled_and_opaque_text(self):
        lex = self.load({"Voxa": "Demo", "noise": "sound", "strong": "firm", "breath": "air"})
        self.assertEqual(lex.apply("<strong>Voxa</strong>[breath] [noise]"), "<strong>Demo</strong>[breath] [noise]")
        for tag in SPECIAL:
            self.assertEqual(lex.apply(tag), tag)
        raw = "Voxa<|endofprompt|>Voxa"
        self.assertEqual(lex.apply(raw), raw)
        opaque = "https://example.net/?q=Voxa Voxa@example.org @Voxa #Voxa Voxa_ABC /Voxa/ Voxa-007 A.Voxa"
        self.assertEqual(lex.apply(opaque), opaque)

    def test_transaction_order(self):
        lex = self.load({"Voxa": "Vóxa", "GH": "Demo", "G": "Gee", "H": "Hey", "OTP": "Code",
                         "Tracking": "Delivery", "code": "Word"})
        msg = "Voxa, pay GH₵35.50 or ₦50. Tracking code GH-0372. OTP is 0012."
        for raw in (msg, normalize(msg)):
            self.assertEqual(lex.apply(raw), raw.replace("Voxa", "Vóxa"))
        class Plain(Text):
            def __init__(self):
                self.lexicon = lex

            encode = staticmethod(list)

        target = Plain()
        self.assertEqual("".join(next(target.segments(msg, limit=256))), normalize(msg).replace("Voxa", "Vóxa"))
        self.assertEqual("".join(next(target.segments(msg, frontend=False))), msg)
        self.assertEqual("".join(target.incremental(["Vox", "a"])), "Voxa")
        self.assertIn("thirty-five cedis", lex.apply(normalize(msg)))

    def test_split_names_and_transaction_fields(self):
        lex = self.load({"Vox": "Bay", "Vox Bay": "Harbor", "Bay": "Port", "Voxa": "Vo Xa",
                         "乐港": "悦港", "G": "Gee", "H": "Hey", "code": "word",
                         "No": "Nope", "Ver": "Other", "strong": "firm", "Ama": "Ah Mah"})
        for lang, raw in (
            ("en", "Visit Vox Bay today. Vox, call Ama for a ₦20.05 refund."),
            ("en", "Your tracking code GH0407 is ready. Pay GH₵35.50 to Voxa."),
            ("en", "No. GH0407. Ver. GH0407. Vox Bay! Look up Voxa@example.org."),
            ("en", "Vox Bay and <strong>Voxa</strong> [Voxa, Vox]. [Voxa]"),
            ("en", "https://example.com/Voxa, Vox Bay. See Voxa and Voxa's shop"),
            ("zh", "乐港，您的包裹到乐港站了，运费35.50元。"),
        ):
            expected = lex.apply(normalize(raw, language=lang))
            for cut in range(len(raw) + 1):
                normalized = fragments((raw[:cut], raw[cut:]), lang)
                self.assertEqual("".join(lex.spoken_chunks(normalized)), expected, (raw, cut))

    def test_stream_releases_ordinary_prefix_and_finished_clause(self):
        lex = self.load({"Vox Bay": "Harbor", "Bay": "Port", "Wellington": "Town"})

        def incoming():
            yield "Welcome to "
            yield "Vox "
            yield "Bay, "
            raise AssertionError("looked past the pause")

        spoken = lex.spoken_chunks(fragments(incoming(), "en"))
        self.assertEqual([next(spoken) for _ in range(3)], ["Welcome", " to", " Harbor,"])

    def test_invalid_entries(self):
        for bad in (b'{"X":"Y","X":"Z"}', b'[]', b'{}', b'{"X":3}', b'{"X":"[noise]"}',
                    b'{"<strong>":"X"}', b'{"X":"Y1"}', b'{"GHS":"price"}', b'{"cedis":"naira"}',
                    b'{"zero":"oh"}', b'{"GH-0372":"demo"}', b'{"X":"\\n"}'):
            self.path.write_bytes(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_lexicon(self.path)


if __name__ == "__main__":
    unittest.main()
