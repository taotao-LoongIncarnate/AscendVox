"""Small, independent checks of the 24-to-8 kHz streaming phone path."""
from math import cos, pi
from pathlib import Path
from random import Random
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    arg = sys.argv.index("--stage")
    ROOT = Path(sys.argv[arg+1]).resolve(strict=True)
    del sys.argv[arg:arg+2]
sys.path.insert(0, str(ROOT / "app" if (ROOT / "app/core").is_dir() else ROOT))

from audio.telephony import CODECS, TelephonyEncoder, _alaw, _mulaw, _TAPS
from audio.keypad import SpokenAmount, SpokenKeypad
from sdk.tts_frames import telephony_frames


def pcm(samples):
    return struct.pack(f"<{len(samples)}h", *samples)


def encoded(codec, parts):
    stream = TelephonyEncoder(codec)
    return b"".join(stream.feed(part) for part in parts) + stream.finish()


class Telephony(unittest.TestCase):
    def test_keypad_preserves_repeats_and_matches_whole_encoding(self):
        keys = {key: bytes(960) + pcm([n * 1500, -n * 1500] * (500 + n))
                for n, key in enumerate("01*#+", 1)}
        for codec in CODECS:
            bank = SpokenKeypad(keys, codec=codec)
            for sequence in ("*001#", "+01 001"):
                pcm24 = bank.pcm(sequence)
                stream = bank.telephony(sequence)
                self.assertEqual(b"".join(telephony_frames(stream, pad_final=False)), encoded(codec, pcm24))
            zero = b"".join(bank.pcm("0"))
            self.assertEqual(b"".join(bank.pcm("00")), zero + bytes(48 * 80) + zero)
            self.assertEqual(b"".join(bank.pcm("0-0")), zero + bytes(48 * 220) + zero)
            with self.assertRaises(ValueError):
                bank.telephony("0009")

    def test_spoken_amount_units_and_local_playback(self):
        clip = pcm([3000, -3000] * 100)
        gh = dict.fromkeys(SpokenAmount.vocabulary("GHS"), clip)
        bank = SpokenAmount(gh, currency="GHS")
        self.assertEqual(bank.plan(minor_units=0), (("0", "cedis"),))
        self.assertEqual(bank.plan(minor_units=1), (("1", "pesewa"),))
        self.assertEqual(bank.plan(minor_units=101), (("1", "cedi"), ("and", "1", "pesewa")))
        self.assertEqual(bank.plan(minor_units=120540), (
            ("1", "thousand"), ("2", "hundred", "and", "5", "cedis"), ("and", "40", "pesewas")))
        for codec in CODECS:
            bank = SpokenAmount(dict(gh, **{"205": clip}), currency="GHS", codec=codec)
            self.assertEqual(bank.plan(minor_units=120540)[1], ("205", "cedis"))
            audio = bank.telephony(minor_units=120540)
            self.assertEqual(b"".join(telephony_frames(audio, pad_final=False)),
                             encoded(codec, bank.pcm(minor_units=120540)))
        ng = SpokenAmount(dict.fromkeys(SpokenAmount.vocabulary("NGN"), clip), currency="NGN")
        self.assertEqual(ng.plan(minor_units=2005), (("20", "naira"), ("and", "5", "kobo")))
        self.assertEqual(ng.plan(minor_units=100010000),
                         (("1", "million"), ("1", "hundred", "naira")))
        incomplete = SpokenAmount({"1": clip, "naira": clip}, currency="NGN")
        for invalid in (101, -1, 1.01, True):
            with self.assertRaises(ValueError):
                incomplete.telephony(minor_units=invalid)

    def test_g711_codewords(self):
        # Independent 16-bit G.711 vectors, including the asymmetry around zero.
        samples = [-32768, -8448, -1040, -32, -1, 0, 1, 4, 16, 32, 1040, 8448, 32767]
        self.assertEqual(bytes(map(_mulaw, samples)), bytes.fromhex("00 1f 4d 7b 7e ff ff fe fd fb cd 9f 80"))
        self.assertEqual(bytes(map(_alaw, samples)), bytes.fromhex("2a 35 65 54 55 d5 d5 d5 d4 d7 e5 b5 aa"))
        self.assertEqual(encoded("mulaw", [bytes(960)]), b"\xff" * 160)
        self.assertEqual(encoded("alaw", [bytes(960)]), b"\xd5" * 160)

    def test_arbitrary_packets_against_direct_fir(self):
        rng = Random(125)
        signal = [rng.randrange(-32768, 32768) for _ in range(1486)]
        source = pcm(signal)
        parts = [source[i:i+37] for i in range(0, len(source), 37)]
        # Full convolution, without packed digits or phase decomposition.
        padded = [0] * 60 + signal + [0] * 60
        expected = []
        for start in range(0, len(signal), 3):
            acc = sum(x * k for x, k in zip(padded[start:start+len(_TAPS)], _TAPS))
            expected.append(max(-32768, min(32767, (acc + 2**23) >> 24)))
        references = {"pcm_s16le": pcm(expected), "mulaw": bytes(map(_mulaw, expected)),
                      "alaw": bytes(map(_alaw, expected))}
        for codec in CODECS:
            self.assertEqual(encoded(codec, [source]), references[codec])
            self.assertEqual(encoded(codec, parts), references[codec])

    def test_band_edges(self):
        # Without an anti-alias filter, 4600 Hz folds to the exact passband test tone.
        for frequency in (3400, 4600):
            samples = [round(20000 * cos(2*pi*frequency*i/24000)) for i in range(2400)]
            output = struct.unpack("<800h", encoded("pcm_s16le", [pcm(samples)]))
            peak = max(map(abs, output[20:-20]))
            if frequency == 3400:
                self.assertLess(abs(peak - 20000), 20)
            else:
                self.assertLess(peak, 10)

    def test_lookahead_and_tail(self):
        for count in (0, 1, 2, 3, 59, 60, 61, 62, 63):
            stream = TelephonyEncoder("pcm_s16le")
            first = stream.feed(bytes(count * 2))
            self.assertEqual(len(first), 2 if count > 60 else 0)
            self.assertEqual(len(first + stream.finish()), 2 * ((count + 2) // 3))
        broken = TelephonyEncoder("mulaw")
        broken.feed(b"\x00")
        self.assertRaises(ValueError, broken.finish)


if __name__ == "__main__":
    unittest.main()
