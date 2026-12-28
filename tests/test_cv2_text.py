"""Offline normalization contracts. Optionally verify against pinned local BPE and upstream."""
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace
import unicodedata
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.cosyvoice2.text import SPECIAL, Text, normalize
from models.cosyvoice2.stream_text import fragments


def _option(name):
    if name in sys.argv:
        index = sys.argv.index(name)
        del sys.argv[index]
        return Path(sys.argv.pop(index)).resolve(strict=True)


MODEL = _option("--model-dir")
SOURCE = _option("--upstream")
if SOURCE and not MODEL:
    raise SystemExit("--upstream requires --model-dir")

# Synthetic transcripts. Covers the unextended upstream fallback and intentional changes.
SAME = {
    " 你 好（甲）². ": "你好甲平方。",
    "The result is 21.": "The result is twenty-one.",
    "Count 1234 tests.": "Count one thousand, two hundred and thirty-four tests.",
    "We have 1001 apples.": "We have one thousand and one apples.",
    "[breath]继续。": "[breath]继续。",
    "Hello<|endofprompt|> 21": "Hello<|endofprompt|> 21",
}
CHANGED = {
    "重3.50kg，涨幅12.5%。": "重三点五零千克，涨幅百分之十二点五。",
    "价格为￥1,234.05。": "价格为一千二百三十四元零五分。",
    "2024年02月29日09:05开门。": "二零二四年二月二十九日九点零五分开门。",
    "At 09:05 the fare is $1.50.": "At nine oh five the fare is one dollar and fifty cents.",
    "Temperature -5°C, humidity 80%.": "Temperature minus five degrees Celsius, humidity eighty percent.",
    "Use v2.1.0 and Python 3.12.": "Use v2.1.0 and Python 3.12.",
    "现在是3.14米。Version 2.5.": "现在是三点一四米。Version 2.5.",
    "今日は1.5度です。": "今日は1.5度です。",
}
BOUNDARIES = {
    "请读，<strong>3.14</strong>。": "请读，<strong>三点一四</strong>。",
    "请读，<strong>Run 3 km</strong>。": "请读，<strong>Run three kilometers</strong>。",
    "请读，[breath]12.5%。": "请读，[breath]百分之十二点五。",
    "第 <strong>2</strong> 个，另有 2 名学员。": "第<strong>二</strong>个，另有两名学员。",
    "编号为<strong>123456</strong>，读出3。": "编号为<strong>123456</strong>，读出三。",
    "电话 1234 5678，另有 2 台设备。": "电话1234 5678，另有两台设备。",
    "温度，−5°C，＋3°F，－2℃。": "温度，负五摄氏度，正三华氏度，负二摄氏度。",
    "−5 °C and ＋2 °F.": "minus five degrees Celsius and plus two degrees Fahrenheit.",
    "Total −$ 5.50.": "Total minus five dollars and fifty cents.",
    "时间０9:０5，2024年0２月2９日。": "时间０9:０5，2024年0２月2９日。",
}


STREAM_READINGS = [
    ("en-GH", "Ama, collect GHc 20.05 on 02/03/2027. Ref: GH-0407."),
    ("en-NG", "Adé, send ngn 2.5k to 0803 002 0407 by 09-04-2027."),
    ("en", "Ama, your refund is GH₵35.50. Check your wallet."),
    ("en", "Adé, please pay NGN 20,001.05 and collect 2 kg of rice."),
    ("en", "Your payment reference is GH0407. Dial *123*0040# now."),
    ("en", "Call +233 200 555 0100 tomorrow at 10:15. Your OTP is 003412."),
    ("en", "We received 25 GHS on 2026-12-25 in Accra."),
    ("zh", "您已购买2张车票，价格为35.50元。请于2027年3月2日出发。"),
]


class Normalization(unittest.TestCase):
    def test_stream_readings_are_independent_of_fragment_boundaries(self):
        for language, plain in STREAM_READINGS:
            expected = list(fragments([plain], language))
            self.assertEqual("".join(expected), normalize(plain, language=language))
            self.assertEqual(list(fragments(iter(plain), language)), expected)
            for cut in range(1, len(plain)):
                self.assertEqual(list(fragments((plain[:cut], plain[cut:]), language)), expected)

    def test_stream_releases_words_before_finishing_a_number(self):
        progress = []
        def incoming():
            yield "Your balance is GH₵35."
            progress.append("tail")
            yield "50."
        words = fragments(incoming(), "en")
        self.assertEqual("".join(next(words) for _ in range(3)), "Your balance is")
        self.assertEqual(progress, [])
        self.assertEqual("".join(words), " thirty-five cedis and fifty pesewas.")
        self.assertEqual(progress, ["tail"])
    def test_known_cases(self):
        for text, expected in {**SAME, **CHANGED, **BOUNDARIES}.items():
            with self.subTest(case=text):
                self.assertEqual(normalize(text), expected)
                self.assertEqual(normalize(expected), expected)

    def test_controls_ignore_tag_spelling_but_keep_raw_bypass(self):
        for tag in SPECIAL:
            with self.subTest(tag=tag):
                s = "请读，" + tag + "3.5。"
                expected = s if tag.startswith("<|") else s.replace("3.5", "三点五")
                self.assertEqual(normalize(s), expected)
                self.assertEqual(normalize(s, language="raw"), s)
                self.assertEqual(normalize("今日は" + s), "今日は" + s)
                self.assertEqual(normalize("한글 " + s), "한글 " + s)
        self.assertEqual(normalize("昨天，<laughter>2.5</laughter>。"), "昨天，<laughter>二点五</laughter>。")
        self.assertEqual(normalize("Read <strong>3.5</strong>."), "Read <strong>three point five</strong>.")

    def test_uncertain_numbers_stay_whole(self):
        for raw in ("Code is 12 34.", "电话1234 5678", "编号为123456", "版本号是3.14", "2×3=6", "3÷5",
                    "10±3%", "1−2", "3–5", "√2", "2^3", "−+12", "１２3", "1２3", "3.１４",
                    "１2,345.67", "０9:０5", "2024年1２月3日", "١2٠", "3−5°C"):
            with self.subTest(raw=raw):
                self.assertEqual(normalize(raw), raw)
        self.assertEqual(normalize("价格3.14，另有2个。"), "价格三点一四，另有两个。")
        self.assertEqual(normalize("2个和第2个， 2 份和第 2 份。"), "两个和第二个，两份和第二份。")

    def test_language_choice_and_raw_boundaries(self):
        self.assertEqual(normalize(" 12.05 ", language="zh"), "十二点零五")
        self.assertEqual(normalize(" 12.05 ", language="en"), "twelve point zero five")
        for s in (" 12.05 ", "你好。", "<strong>2.00</strong>"):
            self.assertEqual(normalize(s, language="raw"), s)
        for s in ("  hello<|endofprompt|> 12  ", "佢今日買咗3件衫。", "侬好，2只。", "こんにちは、3.5杯です。",
                  "한글 5개", "Пример 3.5", "Mañana 5", "星期日の日付2025年"):
            self.assertEqual(normalize(s), s)
        self.assertEqual(normalize("全程2km。Run 3 km.单价$1。"), "全程二千米。Run three kilometers.单价一美元。")
        with self.assertRaises(ValueError):
            normalize("case", language="guess")

    def test_cardinals(self):
        for number, expected in (("0", "零"), ("10", "十"), ("19", "十九"), ("107", "一百零七"),
                                 ("1010", "一千零一十"), ("10,010", "一万零一十"),
                                 ("100,001,007", "一亿零一千零七"), ("100100000", "一亿零一十万"),
                                 ("-10.050", "负十点零五零"), ("+7.0%", "正百分之七点零"), ("1‰", "千分之一")):
            self.assertEqual(normalize(number, language="zh"), expected)
        self.assertEqual(normalize("第2件和2张票"), "第二件和两张票")
        self.assertEqual(normalize("1st 2nd 3rd 4th 11th 20th 21st 52nd 11st"),
                         "first second third fourth eleventh twentieth twenty-first fifty-second 11st")

    def test_english_identifiers_keep_leading_zeros(self):
        for text, spoken in (
            ("Your OTP is 700609.", "Your OTP is seven zero zero six zero nine."),
            ("Verification code: 0007!", "Verification code: zero zero zero seven!"),
            ("Order number 006317", "Order number zero zero six three one seven"),
            ("Tracking code GH-0372.", "Tracking code G H zero three seven two."),
            ("The phone number is 000 506 0809.", "The phone number is zero zero zero, five zero six, zero eight zero nine."),
            ("Phone number 0000 240 0608.", "Phone number zero zero, zero zero, two four zero, zero six zero eight."),
            ("Mobile number +2330000000", "Mobile number plus two three three zero zero zero zero zero zero zero"),
        ):
            self.assertEqual(normalize(text), spoken)
            self.assertEqual(normalize(text, language="raw"), text)
        self.assertEqual(normalize("Order number 3.14"), "Order number 3.14")
        self.assertEqual(normalize("OTP is 18/12"), "OTP is 18/12")
        self.assertEqual(normalize("We sent 700609."), "We sent seven hundred thousand, six hundred and nine.")

    def test_dial_strings_and_mobile_money(self):
        for raw, expected in (
            ("Dial *000*02#.", "Dial star zero zero zero star zero two hash."),
            ("USSD code is *000#.", "USSD code is star zero zero zero hash."),
            ("Call us on +233 012340567.", "Call us on plus two three three, zero one two three four zero five six seven."),
            ("Phone number +234 012-034-0506.", "Phone number plus two three four, zero one two, zero three four, zero five zero six."),
            ("Payment reference GH-0407.", "Payment reference G H zero four zero seven."),
            ("Account number 00341207.", "Account number zero zero three four one two zero seven."),
        ):
            self.assertEqual(normalize(raw), expected)
            self.assertEqual(normalize(raw, language="raw"), raw)
        for raw in ("*000*02#", "Dial *000**1#", "https://x.invalid/*100*12#", "2*31", "ID +233 012340567"):
            self.assertEqual(normalize(raw), raw)

    def test_day_first_dates_prices_and_labelled_numbers_are_opt_in(self):
        rows = [
            ("en-GH", "Ama, collect GHc 20.05 on 02/03/2027.",
             "Ama, collect twenty cedis and five pesewas on the second of March, two thousand and twenty-seven."),
            ("en-NG", "Adé, your refund is ngn 2.5k by 02-03-2027.",
             "Adé, your refund is two thousand, five hundred naira by the second of March, two thousand and twenty-seven."),
            ("en-GH", "Send gh₵20.05 to 0240000000.",
             "Send twenty cedis and five pesewas to zero two four, zero zero zero, zero zero, zero zero."),
            ("en-NG", "Send ₦2.50 to 0803 002 0407.",
             "Send two naira and fifty kobo to zero eight zero three, zero zero two, zero four zero seven."),
            ("en-GH", "Your verification code is 120-031.", "Your verification code is one two zero, zero three one."),
            ("en-NG", "Account No. 001 203 4000. Ref: NG-0017.",
             "Account No. zero zero one, two zero three, four zero zero zero. Ref: N G zero zero one seven."),
            ("en-GH", "Dial *000*2*0100*0012034000#.",
             "Dial star zero zero zero star two star zero one zero zero star zero zero one two zero three four zero zero zero hash."),
            ("en-NG", "Your service fee is NGN1.25k.", "Your service fee is one thousand, two hundred and fifty naira."),
        ]
        for language, raw, expected in rows:
            with self.subTest(raw=raw):
                self.assertEqual(normalize(raw, language=language), expected)
                self.assertEqual("".join(fragments(iter(raw), language)), expected)
                self.assertEqual(normalize(raw, language="raw"), raw)
        for raw in ("31/02/2027", "29/02/2027", "NGN2.345k", "GHC12.50", "2.5k", "X/03/04/2028",
                    "https://demo.invalid/02/03/2027", "build 03/04/2027", "ref: 23/03/2027", "Dial *000**2#"):
            self.assertEqual(normalize(raw, language="en-GH"), raw)
        self.assertEqual(normalize("02/03/2027", language="en"), "02/03/2027")
        self.assertEqual(normalize("02/03/2027"), "02/03/2027")
        self.assertEqual(normalize("Send to 08030020407.", language="en-GH"), "Send to 08030020407.")

    def test_calendar_and_clock(self):
        self.assertEqual(normalize("预约2024/2/29，9:05:03出发，10:00到达。"),
                         "预约二零二四年二月二十九日，九点零五分零三秒出发，十点整到达。")
        self.assertEqual(normalize("2024-02-29 at 10:05"), "February twenty-ninth, two thousand and twenty-four at ten oh five")
        self.assertEqual(normalize("下月是2025年1月，2月3号见。"), "下月是二零二五年一月，二月三号见。")
        for bad in ("0000-01-01", "2025-02-29", "2025年2月29日", "2021-13-01", "12/01/2025", "09:60",
                    "24:00", "11:10:61", "2:3", "2026-02/03", "10/12"):
            self.assertEqual(normalize(bad), bad)

    def test_units_and_currency(self):
        self.assertEqual(normalize("容量500mL，面积15m²，速度10km/h，-1.5℃。"),
                         "容量五百毫升，面积十五平方米，速度十千米每小时，负一点五摄氏度。")
        self.assertEqual(normalize("1 kg or 2.5 kg, 1 m² or 4 m², 1°F, 5 km/h"),
                         "one kilogram or two point five kilograms, one square meter or four square meters, "
                         "one degree Fahrenheit, five kilometers per hour")
        self.assertEqual(normalize("预算￥12.30元，零头0.05元，总计CNY 12.35。"),
                         "预算十二元三角，零头五分，总计十二元三角五分。")
        self.assertEqual(normalize("$1.01, €3, GBP 1.02, 10 USD"), "one dollar and one cent, three euros, "
                         "one pound and two pence, ten dollars")
        for value in ("¥20", "2.5nonsense", "5G", "3MBps", "$1.999", "-+12", "1,23.5", "12,34,567"):
            self.assertEqual(normalize(value), value)

    def test_nigeria_and_ghana_payments(self):
        for raw, spoken in [
            ("₦2,350.50", "two thousand, three hundred and fifty naira and fifty kobo"),
            ("NGN 1.01", "one naira and one kobo"),
            ("GH₵85.25", "eighty-five cedis and twenty-five pesewas"),
            ("1.01 GHS", "one cedi and one pesewa"),
            ("GH¢ 0.1", "ten pesewas"), ("₦0.05", "five kobo"), ("₵50", "fifty cedis")]:
            self.assertEqual(normalize("Fare is " + raw + "."), "Fare is " + spoken + ".")

    def test_identifiers_remain_opaque(self):
        for value in ("v1.2.3", "version 2.0", "AV23", "API 4.0", "00045", "00000000000000000X",
                      "000000000000000000", "192.0.2.7:443", "user42@host.invalid",
                      "https://host.invalid:8443/a/2.50?x=3&y=5", "https://样例.测试/路径/2", "000 0000 0000", "12-34-56",
                      "0x1ff", "1e-3", "#42", "3/4", "5+7", "1.2.3", "v1.2-beta.3"):
            self.assertEqual(normalize(value), value)
            self.assertIn(value, normalize("保留" + value + "，增加3个。"))
        self.assertEqual(normalize("编号321，序号321，型号A123，身份证号码00000000000000000X。"),
                         "编号321，序号321，型号A123，身份证号码00000000000000000X。")

    def test_bounded_hostile_inputs(self):
        for raw in (None, 1, "\x00", "\ud800", "A" * 1_000_001):
            with self.assertRaises(ValueError):
                normalize(raw)
        for raw in ("1" * 1_000_000, "1," * 100_000 + "1", "a" * 100_000 + "@host.invalid",
                    "<strong>" * 10_000, "0." * 50_000 + "1"):
            self.assertEqual(normalize(raw), raw)


class Segments(unittest.TestCase):
    def setUp(self):
        self.t = Text.__new__(Text)
        self.t.encode = lambda s: list(map(ord, s))

    def parts(self, s, limit=80, frontend=False):
        groups = list(self.t.segments(s, frontend=frontend, limit=limit))
        self.assertTrue(groups and all(0 < len(ids) <= limit for ids in groups))
        pieces = ["".join(map(chr, ids)) for ids in groups]
        if not frontend:
            self.assertEqual("".join(pieces), s)
        return pieces

    def test_explicit_language_with_accented_name(self):
        sentence = "Adé, your refund is ₦20.05. Your OTP is 0071."
        self.assertEqual(self.parts(sentence, frontend=True), [sentence])
        pieces = self.t.segments(sentence, language="en", limit=100)
        self.assertEqual("".join(chr(c) for group in pieces for c in group),
                         "Adé, your refund is twenty naira and five kobo. Your OTP is zero zero seven one.")
        self.assertEqual(list(self.t.segments("12", language="zh")), [list(map(ord, "十二。"))])
        with self.assertRaises(ValueError):
            list(self.t.segments(sentence, False, language="en"))

    def test_lexicon_after_money_expansion(self):
        class Names:
            def apply(self, text):
                return text.replace("VoxBay", "Vox Bay")

        self.t.lexicon = Names()
        self.assertEqual(self.parts("VoxBay paid ₦25.", frontend=True), ["Vox Bay paid twenty-five naira."])
        self.assertEqual(self.parts("VoxBay paid ₦25."), ["VoxBay paid ₦25."])

    def test_boundaries_and_raw_controls(self):
        for control in SPECIAL:
            pieces = self.parts("甲" * 76 + control + "乙" * 100)
            self.assertTrue(any(control in part for part in pieces))
        marked = "<strong>一句话</strong>"
        pieces = self.parts("甲" * 72 + marked + "乙" * 130)
        self.assertTrue(any(marked in part for part in pieces))
        pieces = self.parts("甲" * 60 + "。”" + "乙" * 180)
        self.assertTrue(pieces[0].endswith("。”"))
        self.assertTrue(self.parts("a" * 79 + "e\u0301" + "b" * 160)[1].startswith("e\u0301"))
        self.assertTrue(self.parts("甲" * 73 + "v1.2.345" + "乙" * 99)[1].startswith("v1.2.345"))
        self.parts("甲" * 100_000)
        for bad in (0, True, -1, 257):
            with self.assertRaises(ValueError):
                self.parts("hi", limit=bad)
        with self.assertRaises(ValueError):
            self.parts("[laughter]abc", limit=3)

    def test_prompt_target_and_incremental(self):
        self.assertEqual(normalize("已售2张票"), "已售两张票")
        self.assertEqual(self.parts("已售2张票", frontend=True), ["已售两张票。"])
        self.assertEqual(self.parts("已售2张票"), ["已售2张票"])
        self.assertEqual(self.parts("<|endofprompt|> 3", frontend=True), ["<|endofprompt|> 3"])
        self.assertEqual(self.parts("今日は5日です", frontend=True), ["今日は5日です"])
        self.assertEqual(list(self.t.incremental(iter(["2", " kg"]))), list(map(ord, "2 kg")))
        for chunks in ([], [None], ["x" * 4097], ["x" * 257], [""] * 4097 + ["end"]):
            with self.assertRaises(ValueError):
                list(self.t.incremental(iter(chunks)))

    def test_balanced_tails_must_respect_fitting_scopes(self):
        for opening, closing in (("<strong>", "</strong>"), ("<laughter>", "</laughter>")):
            for middle in ("甲"*42, "乙"*15+"<strong>"+"丙"*18+"</strong>"+"丁"*6):
                marked = opening + middle + closing
                text = marked + "尾"*(95 - len(marked))
                self.assertTrue(any(marked in s for s in self.parts(text)))
                self.assertTrue(any(marked in s for s in self.parts("前"+text, frontend=True)))
            long = opening + "甲"*200 + closing
            parts = self.parts(long)
            self.assertTrue(any(opening in s for s in parts))
            self.assertTrue(any(closing in s for s in parts))
        self.assertEqual(self.parts("[breath]xy", limit=8), ["[breath]", "xy"])

    def test_emoji_clusters_at_boundaries(self):
        for glyph in ("🫶🏽", "👩🏽‍🎤", "🇨🇳", "🌫️"):
            pieces = self.parts("甲"*79 + glyph + "乙"*100)
            self.assertTrue(any(glyph in s for s in pieces))
        self.assertTrue(self.parts("甲"*77 + "🇨🇳🇬🇧" + "乙"*100)[1].startswith("🇬🇧"))


@unittest.skipUnless(MODEL, "requires --model-dir")
class Vocabulary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from models.cosyvoice2.inventory import inspect_model
        from tokenizers.decoders import ByteLevel
        cls.model = inspect_model(MODEL)
        cls.text = Text(cls.model)
        cls.text.bpe.decoder = ByteLevel()

    def test_preview_matches_actual_frontend_chunks(self):
        from sdk.cosyvoice2 import CosyVoice2
        text = Text(self.model, lexicon=SimpleNamespace(apply=lambda s: s.replace("ABC", "A B C")))
        model = SimpleNamespace(_frontends=lambda acoustic: (None, text))
        sample = "Adé, collect NGN 2.5k from ABC by 02/03/2027. " * 6
        result = CosyVoice2.preview_text(model, sample, text_language="en-NG")
        parts = result["segments"]
        self.assertGreater(len(parts), 1)
        self.assertTrue(result["lexicon"])
        self.assertIn("A B C", "".join(row["text"] for row in parts))
        self.assertIn("naira", parts[0]["text"])
        rows = list(text.segments(sample, language="en-NG"))
        self.assertEqual(rows, [text.encode(row["text"]) for row in parts])
        self.assertEqual(list(map(len, rows)), [row["tokens"] for row in parts])

    def test_bpe_for_split_amounts(self):
        for language, plain in STREAM_READINGS:
            text = fragments(iter(plain), language)
            got = list(self.text.incremental(text))
            self.assertEqual(got, self.text.encode(normalize(plain, language=language)))

    def test_reassembly(self):
        for sample in (("e\u0301𠀀日文。🫶🏽[breath]Now 2.50 kg. " * 250), "汉" * 10_000, "A" * 10_000,
                       "今天走3km，价格12元。Go 2 miles. " * 250, " ".join(SPECIAL) * 50):
            ids = list(self.text.segments(sample, False))
            self.assertTrue(all(0 < len(row) <= 80 for row in ids))
            rebuilt = "".join(self.text.bpe.decode(row, skip_special_tokens=False) for row in ids)
            self.assertEqual(rebuilt, unicodedata.normalize("NFC", sample))
            for i, tag in enumerate(SPECIAL):
                self.assertEqual(sum(row.count(151643 + i) for row in ids), sample.count(tag))

    def test_actual_scope_budgets_and_clusters(self):
        for tag in ("strong", "laughter"):
            for length in (55, 70, 77, 78, 79, 150):
                mark = f"<{tag}>" + "汉"*length + f"</{tag}>"
                sample = mark + "词" * max(10, 86-length)
                ids = list(self.text.segments(sample, True, limit=80))
                self.assertTrue(all(0 < len(row) <= 80 for row in ids))
                pieces = [self.text.bpe.decode(row, skip_special_tokens=False) for row in ids]
                self.assertEqual("".join(pieces), sample + "。")
                self.assertEqual(any(mark in piece for piece in pieces), len(self.text.encode(mark)) <= 80)
        for glyph in ("👋🏾", "🇨🇳", "🫶🏽", "👩🏽‍🎤"):
            for left in range(73, 81):
                ids = self.text.segments("汉"*left + glyph + "尾"*120, False)
                self.assertTrue(any(glyph in self.text.bpe.decode(row, skip_special_tokens=False) for row in ids))

    def test_controls_straddling_character_window(self):
        for i, tag in enumerate(SPECIAL):
            for visible in range(1, len(tag)):
                sample = "A"*(80*8-visible) + tag + "尾"*100
                ids = list(self.text.segments(sample, False, 80))
                self.assertTrue(all(0 < len(row) <= 80 for row in ids))
                self.assertEqual(sum(row.count(151643 + i) for row in ids), 1)
                rebuilt = "".join(self.text.bpe.decode(row, skip_special_tokens=False) for row in ids)
                self.assertEqual(rebuilt, sample)

    @unittest.skipUnless(SOURCE, "requires --upstream")
    def test_reference(self):
        from tools.cv2_parity import _upstream
        _upstream(SOURCE)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1", HF_HOME=tmp, XDG_CACHE_HOME=tmp, CUDA_VISIBLE_DEVICES=""):
            import inflect
            from cosyvoice.cli.frontend import CosyVoiceFrontEnd
            from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
            from transformers import AutoTokenizer
            from functools import partial
            safe = partial(AutoTokenizer.from_pretrained, local_files_only=True, trust_remote_code=False)
            with patch.object(AutoTokenizer, "from_pretrained", safe):
                tokenizer = get_qwen_tokenizer(str(MODEL / "CosyVoice-BlankEN"), skip_special_tokens=True)
            ref = SimpleNamespace(tokenizer=tokenizer, inflect_parser=inflect.engine(),
                                  text_frontend="", allowed_special="all")
            for raw, expected in {**SAME, **CHANGED}.items():
                upstream = CosyVoiceFrontEnd.text_normalize(ref, raw, split=False)
                self.assertEqual(upstream == expected, raw in SAME)
            for raw in {**SAME, **CHANGED, **BOUNDARIES}:
                for s in (raw, normalize(raw)):
                    self.assertEqual(tokenizer.encode(s), self.text.encode(s))
            run = "汉" * 800 + "。"
            original = CosyVoiceFrontEnd.text_normalize(ref, run, split=True)
            self.assertGreater(max(len(tokenizer.encode(s)) for s in original), 80)
            self.assertLessEqual(max(map(len, self.text.segments(run))), 80)


if __name__ == "__main__":
    unittest.main(verbosity=2)
