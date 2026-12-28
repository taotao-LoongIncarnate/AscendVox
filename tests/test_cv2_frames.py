"""Synthetic telephony payloads, no device or connection needed."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    arg = sys.argv.index("--stage")
    ROOT = Path(sys.argv[arg+1]).resolve(strict=True)
    del sys.argv[arg:arg+2]
sys.path.insert(0, str(ROOT / "app" if (ROOT / "app/core").is_dir() else ROOT))

from sdk.tts_frames import telephony_frames


class Frames(unittest.TestCase):
    def test_normal_end_and_silence(self):
        for codec, zero in (("mulaw", b"\xff"), ("alaw", b"\xd5"), ("pcm_s16le", b"\0\0")):
            size = 160 * len(zero)
            raw = bytes(range(83)) * (4 * len(zero))
            chunks = [raw[:1], b"", raw[1:7], raw[7:]]
            frames = list(telephony_frames(chunks, codec=codec))
            self.assertEqual([len(x) for x in frames], [size] * 3)
            self.assertEqual(b"".join(frames), raw + zero * 148)
            short = list(telephony_frames(chunks, codec=codec, pad_final=False))
            self.assertEqual(b"".join(short), raw)
            self.assertEqual(len(short[-1]), 12 * len(zero))
            self.assertEqual(list(telephony_frames([raw[:size]], codec=codec)), [raw[:size]])
        self.assertEqual(list(telephony_frames([], codec="alaw")), [])

    def test_stream_format_and_early_delivery(self):
        class Call:
            codec = "alaw"
            sample_rate = 8000

            def __iter__(self):
                yield b"a" * 81
                raise ConnectionError("interrupted")

        packets = telephony_frames(Call(), frame_ms=10)
        self.assertEqual(next(packets), b"a" * 80)
        self.assertRaises(ConnectionError, next, packets)
        self.assertRaises(ValueError, next, telephony_frames(Call(), codec="mulaw"))
        Call.sample_rate = 24000
        self.assertRaises(ValueError, next, telephony_frames(Call()))

    def test_partial_pcm_sample(self):
        self.assertRaises(ValueError, next, telephony_frames([b"\0"], codec="pcm_s16le"))


if __name__ == "__main__":
    unittest.main()
