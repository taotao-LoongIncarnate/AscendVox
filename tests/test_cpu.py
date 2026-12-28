"""NumPy CPU tests using synthetic PCM, real local HTTP and simulated neural inference."""
from contextlib import nullcontext
from pathlib import Path
import os
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
PACKAGES = ROOT / "app" if (ROOT / "app/core").is_dir() else ROOT
sys.path[:0] = [str(PACKAGES), str(ROOT/"app"), str(ROOT/"tools")]
import test_registered as fixtures
import check_registered_loopback as loop
from audio.decode import pcm16
from audio.telephony import PhoneDecoder
from audio.vad import segments
from faster_whisper import BatchedInferencePipeline, WhisperModel, decode_audio
from faster_whisper.ascend import ShortSession
from faster_whisper.vad import get_speech_timestamps
from models.whisper.alignment import on_timeline
from models.whisper.search import Hypothesis
from sdk import open_whisper
from sdk.ascend import ShortSession as SharedSession
from sdk.whisper import Backend
sys.path.insert(0, str(ROOT / "tests"))
from test_language_pair import LanguagePairTests
from test_whisper_endpoints import Endpoints, EarlyPause, EndpointEvidence
from test_whisper_tails import TailPolicy, TailEvidence, RetryConfidence, AlignedWindows
from test_silero import FakeSession, Silero  # Include detector regression cases in the NumPy gate.


class Telephony(unittest.TestCase):
    def test_all_g711_codes_and_independent_zero_insert_filter(self):
        import hashlib
        import math
        # Exhaustive CPython audioop vectors in little endian, including both mu-law zeros.
        pins = {"pcma": "e04788d110e58ff8c70c93b8480190d973e3b67876b6119abbaec766cc75c174",
                "pcmu": "3dab54339e520bb2c924826e3b72a917a2b612e9fd12fc867500f1d983a75827"}
        kernel = np.zeros(129, np.int64)
        kernel[64] = 1 << 20
        for i in range(-63, 64, 2):
            x = math.pi * i / 2
            window = .42 + .50 * math.cos(x / 32) + .08 * math.cos(x / 16)
            kernel[i + 64] = round((1 << 20) * math.sin(x) / x * window)
        for codec, digest in pins.items():
            raw = bytes(range(256))
            actual = PhoneDecoder(codec, backend="python").feed(raw, final=True)
            even = np.frombuffer(actual, "<i2")[::2]
            self.assertEqual(hashlib.sha256(even.tobytes()).hexdigest(), digest)
            padded = np.zeros(2*len(even), np.int64)
            padded[::2] = even
            filtered = np.convolve(padded, kernel, "same")
            rounded = np.sign(filtered) * ((np.abs(filtered)+(1 << 19)) >> 20)
            expected = np.clip(rounded, -32768, 32767).astype("<i2").tobytes()
            self.assertEqual(actual, expected)
            self.assertEqual(PhoneDecoder("s16le").feed(even.tobytes(), final=True), expected)

    def test_phone_boundaries_offsets_and_tail(self):
        rng = np.random.default_rng(447)
        for codec in ("pcma", "pcmu", "s16le"):
            width = 2 if codec == "s16le" else 1
            raw = rng.bytes(7999 * width)
            ref = PhoneDecoder(codec, backend="python")
            whole = ref.feed(raw, final=True)
            for backend in ("numpy", "python"):
                decoder = PhoneDecoder(codec, backend=backend)
                parts = []
                start = 0
                for stop in (1, 31, 32, 33, 56, 160, 320, 3301, 7999):
                    parts.append(decoder.feed(raw[width*start:width*stop], start_sample=start))
                    self.assertEqual(decoder.samples_out, max(0, stop-32)*2)
                    self.assertEqual(decoder.samples_in, stop)
                    start = stop
                parts.append(decoder.feed(b"", final=True, start_sample=start))
                self.assertEqual(b"".join(parts), whole)
                self.assertEqual(decoder.clipped, ref.clipped)
                self.assertEqual(decoder.samples_out, start*2)
                with self.assertRaisesRegex(ValueError, "closed"):
                    decoder.feed(b"", final=True)

    def test_phone_missing_or_repeated_frame_not_consumed(self):
        phone = PhoneDecoder("s16le")
        self.assertEqual(phone.feed(b"xy", start_sample=0), b"")
        for data, start in ((b"xy", 0), (b"xy", 2), (b"y", 1), (b"xy"*8001, 1)):
            with self.assertRaises(ValueError):
                phone.feed(data, start_sample=start)
            self.assertEqual(phone.samples_in, 1)
        last = phone.feed(b"", start_sample=1, final=True)
        self.assertEqual(len(last), 4)
        self.assertEqual(last[:2], b"xy")


class CPU(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.ModelBoundary()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    def test_pcm_vad_and_timeline(self):
        samples = np.arange(40000, dtype=np.int16)
        self.assertEqual(pcm16(samples), samples.astype("<i2").tobytes())
        self.assertEqual(segments(pcm16(samples), False, max_seconds=1),
                         [(0, 16000), (16000, 32000), (32000, 40000)])
        self.assertEqual(get_speech_timestamps(np.zeros(16000, np.float32)), [])
        self.assertEqual(len(decode_audio(self.case.cal/"w1.wav")), 32000)
        self.assertEqual(on_timeline([dict(word="x",start=0.,end=.5)], 16000)[0]["end"], 1.5)
        with self.assertRaises(ValueError):
            decode_audio(np.array([np.nan], dtype=np.float32))

    def test_fp32_reference_preserves_exact_registered_values(self):
        from model_runtime import parameter_probe
        raw=np.array([0.,-0.,0.25,-123.0625,0.000003,65504.],dtype="<f2")
        wide=raw.astype("<f4")
        for dtype,data in (("float16",raw),("float32",wide)):
            self.assertEqual(parameter_probe(raw.tobytes(),data.tobytes(),dtype,len(raw),"test"),raw.tobytes())
        wide[2]=np.nextafter(wide[2],np.float32(1))
        self.assertEqual(wide.astype("<f2").tobytes(),raw.tobytes())
        with self.assertRaisesRegex(ValueError,"readback"):
            parameter_probe(raw.tobytes(),wide.tobytes(),"float32",len(raw),"test")
        for device in ("auto","unknown","cuda"):
            with self.assertRaisesRegex(ValueError,"explicit"):
                WhisperModel("tiny",device=device,compute_type="float32")
        for device in ("cpu","npu","npu:0","910B3"):
            with self.assertRaisesRegex(ValueError,"calibration"):
                WhisperModel("tiny",device=device,compute_type="float32",calibration_manifest="not-used")

    def test_python_adapter_with_simulated_encoder_and_beam(self):
        import model_runtime, model_registry
        def prepare(ctx, *, sdk=False,npu_layout=None):
            self.assertIsNone(npu_layout)
            self.assertTrue(sdk)
            ctx.cache_key = "cpu-test"
            return ctx
        owner = NS(device="cpu", tok=NS(decode=lambda *a,**kw:"ok"),
                   vocab=range(51866), eos=50257, first=[220,50257], suppress=[12],
                   torch=NS(inference_mode=nullcontext))
        def search_batch(owner, states, *args):
            return [Hypothesis([223], -.1, .01, 0.) for _ in states]
        card = self.case.card
        card["spec"]["lexical_extensions"] = []  # Real registrations store token IDs.
        with patch.object(model_registry, "registration_path", return_value=self.case.snap.parent), \
                patch.object(model_registry, "verify", return_value=(card, self.case.snap)), \
                patch.object(model_runtime.Binding, "prepare_inputs", prepare), \
                patch.object(model_runtime.Binding, "begin"), \
                patch.object(model_runtime, "sdk_owner", return_value=owner), \
                patch("models.whisper.transcription._encode_many", side_effect=lambda m,group: list(group)), \
                patch("models.whisper.transcription._beam", side_effect=search_batch), \
                patch.object(Backend, "transcribe", wraps=Backend.transcribe) as called:
            with open_whisper(self.case.root/card["model_id"], device="cpu") as model:
                self.assertIsInstance(model, WhisperModel)
                for api in (model, BatchedInferencePipeline(model)):
                    rows, info = api.transcribe(np.zeros(32000, np.int16), language="fr",
                                                vad_filter=False, chunk_length=1,
                                                condition_on_previous_text=False)
                    self.assertEqual([r.text for r in rows], ["ok", "ok"])
                    self.assertEqual((info.language, info.duration), ("fr", 2.0))
                with self.assertRaises(ValueError):
                    model.transcribe(np.zeros(1), language="unknown")
                self.assertEqual(called.call_count, 3)

                # Deliberately use two non-adjacent turns. Decoding must stay on
                # the input clock regardless of batching or VAD metadata.
                values = np.array([0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0], dtype="<i2")
                audio = np.repeat(values * 20000, 512)
                vad = dict(silero_model="local.onnx", speech_pad_ms=0, min_silence_duration_ms=64)
                opts = dict(language="fr", vad_filter=True, vad_parameters=vad,
                            condition_on_previous_text=False)
                with patch("audio.silero.load_model", return_value=FakeSession()):
                    for api in (model, BatchedInferencePipeline(model)):
                        rows, info = api.transcribe(audio, **opts)
                        self.assertEqual([(s.start, s.end) for s in rows], [(.032, .096), (.192, .288)])
                        self.assertEqual(info.duration_after_vad, .16)
                        self.assertEqual(info.vad_options.backend, "silero_v6")
                        self.assertEqual(info.vad_options.max_speech_duration_s, 30.)
                        self.assertFalse(hasattr(info.vad_options, "silero_model"))
                        with self.assertRaisesRegex(ValueError, "Silero"):
                            api.transcribe(audio, clip_timestamps=[0, .3], **opts)

    def test_two_listeners_real_transport_mock_decoder(self):
        self.assertIs(ShortSession, SharedSession)
        ports = loop.allocate()
        bound = self.case.plan("short144")
        cfg = NS(queue_size=32, batch_size=16, wait_ms=0, request_timeout=5, port=ports[0])
        ctrl = loop.serve.Controller(cfg)
        data = bound.data.warm[0]
        env = dict(ASR_HTTP773="on", ASR812_PORT_B=str(ports[1]), ASR812_FALLBACK="0", SPEC9_MAX="12")
        with patch.dict(os.environ, env), bound.scope(), patch.object(loop.serve,"LocalServer",loop.local_http.LocalServer):
            loop.http773.install(loop.serve)
            loop.routes(ctrl, bound)
            worker = threading.Thread(target=loop.emulate, args=(ctrl, 250), daemon=True)
            worker.start()
            try:
                with loop.serve.LocalServer(ctrl, ports[0]) as server:
                    listener = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
                    listener.start()
                    try:
                        checked = loop.verify_filters(ports, bound, data.lang, data.pcm)
                        self.assertGreaterEqual(checked, 12)
                    finally:
                        server.shutdown()
                        listener.join(3)
            finally:
                with ctrl.gate:
                    ctrl.stop.set()
                    ctrl.gate.notify_all()
                worker.join(3)
                ctrl.replies.drain()
        self.assertFalse(worker.is_alive() or ctrl.queue or ctrl.active)
        self.assertEqual(ctrl.stats["admitted"], 4)
        print("Two listeners: 4 successful HTTP calls,", checked, "expected rejections, 3 invalid routes caught.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
