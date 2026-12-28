"""Exercise the request-wide leading-silence gate without a model or device."""
from contextlib import closing
from itertools import cycle
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True) / "app"
    del sys.argv[i:i + 2]
sys.path.insert(0, str(ROOT))

from models.cosyvoice2.onset import trim_leading, validate_trim


class Source:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.closed = self.pulled = 0

    def __iter__(self):
        return self

    def __next__(self):
        chunk = next(self.chunks)
        self.pulled += 1
        return chunk

    def close(self):
        self.closed += 1


class Contract(unittest.TestCase):
    def test_limits(self):
        for ms in [0, 1, 2000]:
            self.assertEqual(validate_trim(ms), ms)
        for invalid in [True, False, -1, 2001, 1.0, None, "0"]:
            with self.assertRaisesRegex(ValueError, "trim_leading_ms"):
                validate_trim(invalid)

    def test_disabled_no_observation_or_read_ahead(self):
        packets = [object(), object()]
        source = Source(packets)
        with closing(trim_leading(source, trace=self.fail)) as out:
            self.assertIs(next(out), packets[0])
            self.assertEqual(source.pulled, 1)
        self.assertEqual(source.closed, 1)
        source = Source(packets)
        self.assertEqual(list(trim_leading(source, 0, trace=self.fail)), packets)
        self.assertEqual(source.closed, 1)

    def test_closed_on_empty_invalid_or_error(self):
        def broken():
            raise RuntimeError("producer failed")
            yield
        for ms in (0, 1):
            empty = Source([])
            self.assertEqual(list(trim_leading(empty, ms)), [])
            self.assertEqual(empty.closed, 1)
            source = Source(broken())
            with self.assertRaisesRegex(RuntimeError, "producer failed"):
                list(trim_leading(source, ms))
            self.assertEqual(source.closed, 1)
        invalid = Source([object()])
        with self.assertRaises(ValueError):
            list(trim_leading(invalid, 1.0))
        self.assertEqual((invalid.closed, invalid.pulled), (1, 0))


try:
    import torch
except ImportError:
    torch = None


def packets(audio, widths):
    start = 0
    for width in cycle(widths):
        if start >= audio.shape[1]:
            break
        yield {"tts_speech": audio[:, start:start + width]}
        start += width


def waveform(*pieces):
    # Durations in ms and levels expressed in PCM16 units.
    return torch.cat([torch.full((1, ms * 24), level / 32768.) for ms, level in pieces], dim=1)


@unittest.skipUnless(torch, "numerical checks need PyTorch")
class Numeric(unittest.TestCase):
    def check_signal(self, signal, *, cut_ms, reason, observed_ms, limit=2000):
        from sdk.cosyvoice2 import _pcm
        initial = signal.clone()
        pcm = b"".join(_pcm(packets(initial, [initial.shape[1]])))
        for widths in ([signal.shape[1]], [960], [1, 478, 481, 47, 3841]):
            events = []
            output = list(trim_leading(packets(signal, widths), limit, trace=events.append))
            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertGreaterEqual(event.pop("seconds"), 0)
            self.assertEqual(event, dict(event="onset", max_ms=limit, reason=reason,
                                         observed_samples=24 * observed_ms, removed_samples=24 * cut_ms))
            self.assertTrue(all(c["tts_speech"].numel() for c in output))
            audio = torch.cat([c["tts_speech"] for c in output], dim=1)
            self.assertTrue(torch.equal(signal, initial))
            self.assertTrue(torch.equal(audio, initial[:, cut_ms * 24:]))
            self.assertEqual(b"".join(_pcm(c for c in output)), pcm[cut_ms * 48:])

    def test_keep_weak_onset_and_all_later_pauses(self):
        # Confirmed at 460 ms, preroll counted from 360 ms, not 420 ms.
        audio = waveform((360, 0.125), (60, -45.75), (40, 520.25), (900, 0),
                         (120, 40000), (220, 0))
        for limit in (1, 139, 200, 2000):
            self.check_signal(audio, cut_ms=min(200, limit), limit=limit,
                              reason="confirmed", observed_ms=460)

    def test_early_noise_or_breath_is_protected(self):
        self.check_signal(waveform((120, 0), (20, -34), (1100, 0), (400, 1000)),
                          cut_ms=0, reason="early", observed_ms=140)
        audio = waveform((360, 0), (100, -500))
        audio[0, 20 * 24] = -131 / 32768.  # peak only, far below the RMS trigger
        self.check_signal(audio, cut_ms=0, reason="early", observed_ms=40)

    def test_pcm_rounding_near_weak_threshold(self):
        self.check_signal(waveform((20, 32.5), (340, 0), (40, 500)),
                          cut_ms=200, reason="confirmed", observed_ms=400)
        self.check_signal(waveform((20, 32.51), (340, 0), (40, 500)),
                          cut_ms=0, reason="early", observed_ms=20)

    def test_fail_open_without_confirmation(self):
        self.check_signal(waveform((360, 0), (20, 1000), (400, 0), (120, 2000)),
                          cut_ms=0, reason="uncertain", observed_ms=560)
        self.check_signal(waveform((360, 0), (39, 1000)), cut_ms=0, reason="eof", observed_ms=399)
        self.check_signal(waveform((19, 0)), cut_ms=0, reason="eof", observed_ms=19)
        self.check_signal(waveform((5000, 0)), cut_ms=0, reason="limit", observed_ms=2180)

    def test_latest_window_and_cutoff(self):
        self.check_signal(waveform((2160, 0), (160, 40), (40, -32768), (100, 0)),
                          cut_ms=2000, reason="confirmed", observed_ms=2360)
        self.check_signal(waveform((2180, 0), (200, 1000)),
                          cut_ms=0, reason="limit", observed_ms=2180)

    def test_close_before_tail_and_after_trace_error(self):
        signal = waveform((360, 0), (40, 600), (500, 0))
        for fail in (False, True):
            source = Source(packets(signal, [960]))
            observed = []

            def callback(event):
                observed.append(event)
                if fail:
                    raise RuntimeError("trace failed")

            with closing(trim_leading(source, 2000, trace=callback)) as out:
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "trace failed"):
                        next(out)
                else:
                    samples = next(out)["tts_speech"]
                    self.assertEqual(samples.untyped_storage().nbytes(), samples.numel() * samples.element_size())
                self.assertEqual(source.pulled, 10)
                self.assertEqual(len(observed), 1)
            self.assertEqual(source.closed, 1)

    def test_stream_keeps_playback_reserve_without_waiting(self):
        from models.cosyvoice2.onset import trim_leading
        audio = waveform((640, 0), (80, 2048))
        def render():
            yield {"tts_speech": audio}
            raise AssertionError("unexpected wait for another render")
        events = []
        chunks = trim_leading(render(), 750, trace=events.append, stream=True)
        first = next(chunks)["tts_speech"]
        chunks.close()
        self.assertTrue(torch.equal(first, audio[:, 320 * 24:]))
        self.assertEqual(events[0]["reason"], "playback_reserve")
        self.assertEqual(events[0]["removed_samples"], 320 * 24)
        with closing(trim_leading(render(), 750, stream=True, duplex=True)) as live:
            self.assertTrue(torch.equal(next(live)["tts_speech"], audio))
        audio = waveform((640, 0), (480, 2048))
        with closing(trim_leading(render(), 750, stream=True, duplex=True)) as live:
            self.assertTrue(torch.equal(next(live)["tts_speech"], audio[:, 160 * 24:]))

    def test_engine_only_once_and_bypass_vc(self):
        from threading import Lock
        from types import SimpleNamespace
        from models.cosyvoice2.engine import Engine
        from sdk.cosyvoice2 import _pcm

        engine = Engine.__new__(Engine)
        engine._users = 0
        engine.duplex_hops = ()
        engine.closed = engine._stopped = False
        engine._lifecycle = Lock()
        audio = waveform((400, 0), (60, 1024))
        original = b"".join(_pcm(packets(audio, [3840])))
        for stream in (True, False):
            widths = [3840] if stream else [audio.shape[1]]

            def produce(row, *, stream):
                yield from packets(audio, widths)
                yield from packets(audio, widths)  # second segment keeps its pause

            engine._run = produce
            for mode, limit, cut in [("vc", 2000, 0), ("zero_shot", 0, 0), ("instruct2", 2000, 60 if stream else 240)]:
                events = []
                engine.trace = events.append
                engine.trim_leading_ms = limit
                row = SimpleNamespace(mode=mode)
                self.assertEqual(b"".join(_pcm(engine.run(row, stream=stream))), original[cut * 48:] + original)
                self.assertEqual([e["removed_samples"] for e in events], [cut * 24] if cut else [])
                self.assertEqual(engine._users, 0)


if __name__ == "__main__":
    unittest.main()
