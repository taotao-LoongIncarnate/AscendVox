"""Run with -B -S for contracts, or in the inference environment for numeric checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from queue import Full
import sys
import threading
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True) / "app"
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT))

from core.batching.streams import StreamBatcher
from models.cosyvoice2.adapter import CosyVoice2Adapter, Synthesis, catalog
from models.cosyvoice2.requests import validate_request
from models.cosyvoice2.text import Text, normalize
from sdk import Client, ModelRef, Runtime, Unsupported
from sdk.cosyvoice2 import CosyVoice2


class Contract(unittest.TestCase):
    def test_streaming_dictionary_is_explicit(self):
        from models.cosyvoice2.pronunciation import load_lexicon
        model = CosyVoice2.__new__(CosyVoice2)
        model._closed, model.ref, model._options = False, None, {}
        model.client = SimpleNamespace(run=lambda ref, call, row: list(row.text))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "names.json"
            path.write_text('{"Vox Bay":"Harbor"}')
            model._lexicon = load_lexicon(path)
        prompt = SimpleNamespace(speech=(1,))
        chunks = ["Your parcel is in Vox", " Bay. Pay GH", "₵3", "5.50."]

        def speak(lang):
            return model._infer("cross_lingual", iter(chunks), prompt, True, 1, True, 7, text_language=lang)

        self.assertEqual(speak("auto"), chunks)
        self.assertEqual("".join(speak("en")), "Your parcel is in Harbor. Pay thirty-five cedis and fifty pesewas.")

    def test_live_vocoder_shapes_use_only_the_required_partial_groups(self):
        from models.cosyvoice2.limits import hift_shapes
        frames = (44, 64, 80, 108)
        baseline = hift_shapes(frames, 4)
        dense = hift_shapes(frames, 4, live_frames={64, 80, 224})
        self.assertEqual(dense[:len(baseline)], baseline)
        self.assertEqual(dense[len(baseline):], ((2, 64), (2, 80), (3, 64), (3, 80)))
        self.assertEqual(hift_shapes(frames, 2, live_frames={64}), hift_shapes(frames, 2))
        self.assertNotIn((3, 500), hift_shapes((500,), 4, live_frames={500}))

    def test_flow_graph_registry(self):
        ref = ModelRef("cosyvoice2", "id", "weights", "cfg", "npu:0", "bf16")
        backend = SimpleNamespace(model=ref, max_batch=2, flow_graphs=[True], flow_batch_size=4,
                                  flow_graph_precision="fp16", flow_encoder_graph=True, fast_decode=True,
                                  hift_graphs={(4, 108): True}, prefill_lengths=(115,), profile="graph", reason="pinned")
        ops = catalog("npu:0", "bf16", 2, True, graph=True, flow_graphs=True, hift_graphs=True, prefill_graphs=True,
                      flow_graph_precision="fp16", flow_batch_size=4, flow_encoder_graph=True, fast_decode=True)
        client = Client(Runtime(ops).register(CosyVoice2Adapter(ref, backend)))
        item = Synthesis("hello", None, "zero_shot", 99)
        plan = client.plan(ref, "online", item, profile="graph", width=2)
        self.assertIn("npu_fused_infer_attention_score", str(plan.kernels))
        self.assertIn("npu_fusion_attention", str(plan.kernels))
        self.assertIn("cfm.fp16", str(plan.kernels))
        self.assertIn("encoder.fp32", str(plan.kernels))
        self.assertIn("hift.fp32", str(plan.kernels))
        self.assertIn("npu_add_rms_norm", str(plan.kernels))
        self.assertIn("npu_rotary_mul", str(plan.kernels))
        backend.flow_batch_size = 2
        self.assertIn("cfm.fp16", str(client.plan(ref, "offline", item, profile="graph", width=2).kernels))
        backend.flow_batch_size = 3
        with self.assertRaises(Unsupported):
            client.plan(ref, "offline", item, profile="graph", width=2)

    def test_registry(self):
        ref = ModelRef("cosyvoice2", "id", "w", "cfg", "cpu", "fp32")
        backend = SimpleNamespace(model=ref, max_batch=1, profile="eager", reason="cpu",
                                  run=lambda item, stream: (item.text, stream))
        client = Client(Runtime(catalog("cpu", "fp32", 1, False)).register(CosyVoice2Adapter(ref, backend)))
        item = Synthesis("Hello", None, "zero_shot", 42)
        self.assertEqual(client.online(ref, item), ("Hello", True))
        self.assertEqual(client.offline(ref, item), ("Hello", False))
        plan = client.plan(ref, "online", item)
        self.assertIn("fused: cpu", plan.rejected)
        self.assertEqual(plan.profile, "eager")
        self.assertEqual(len(plan.kernels), 3)
        for changed in (dict(weights="new"), dict(device="npu:0"), dict(calibration="bad"), dict(config="new")):
            with self.assertRaises(Unsupported):
                client.online(replace(ref, **changed), item)
        for args in (dict(width=2), dict(profile="fused")):
            with self.assertRaises(Unsupported):
                client.offline(ref, item, **args)
        with self.assertRaises(Unsupported):
            client.transcribe(ref, item)

    def test_file_publication(self):
        from sdk.cosyvoice2 import _new_file
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "s.wav"
            with self.assertRaises(RuntimeError):
                with _new_file(dest) as stream:
                    stream.write(b"not ready")
                    self.assertFalse(dest.exists())
                    raise RuntimeError("cancelled")
            self.assertFalse(list(Path(root).iterdir()))
            with self.assertRaises(FileExistsError):
                with _new_file(dest) as stream:
                    stream.write(b"not ours")
                    dest.write_bytes(b"first")
            self.assertEqual(dest.read_bytes(), b"first")
            with self.assertRaises(FileExistsError):
                with _new_file(dest):
                    self.fail()
            other = Path(root) / "out.wav"
            with _new_file(other) as stream:
                stream.write(b"new")
            self.assertEqual(other.read_bytes(), b"new")
            self.assertEqual(other.stat().st_mode & 0o777, 0o600)

    def test_warmup_before_readiness(self):
        from sdk.cosyvoice2 import _warmup_requests
        model = CosyVoice2.__new__(CosyVoice2)
        model.list_available_spks = lambda: ["test"]
        seeds, closed = [], []

        def synthesize(**kwargs):
            seeds.append(kwargs["seed"])
            try:
                yield bytes(4800)
                yield bytes(9600)
            finally:
                closed.append(True)

        model.synthesize = synthesize
        row = dict(voice="test", text="read aloud", stream=True)
        for rows in [[], [row] * 65, [row, dict(row, text="")], [dict(row, voice="unknown")]]:
            self.assertRaises(ValueError, model.warmup, rows)
        self.assertFalse(seeds)
        result = model.warmup([row, dict(row, seed=26)], workers=2)
        self.assertEqual(sorted(seeds), [0, 26])
        self.assertNotIn("seed", row)
        self.assertEqual((result["requests"], result["audio_s"], len(closed)), (2, .6, 2))
        for parts in [[], [b""], [b"odd"], [bytes(100), b""]]:
            model.synthesize = lambda **kwargs: (x for x in parts)
            self.assertRaises(RuntimeError, model.warmup, [row])
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "warmup.jsonl"
            file.write_text('\n{"voice":"test"}\n\n')
            self.assertEqual(list(_warmup_requests(file)), [{"voice":"test"}])
            for data in ('{"a":1,"a":2}', 'x' * (2**20+1)):
                file.write_text(data)
                self.assertRaises(ValueError, list, _warmup_requests(file))

    def test_only_request_audio_uses_the_accelerated_frontend(self):
        model = CosyVoice2.__new__(CosyVoice2)
        model._voices, model._lock, model._closed = {}, threading.Lock(), False
        model.model = SimpleNamespace(
            text=SimpleNamespace(encode=lambda text: [len(text)]),
            request_frontend=SimpleNamespace(extract=lambda ids, wav: ("device", wav)),
            frontend=SimpleNamespace(extract=lambda ids, wav: ("host", wav)))
        self.assertEqual(model._prompt("", "hello", "a", False), ("device", "a"))
        self.assertTrue(model.add_zero_shot_spk("hello", "a", "saved"))
        self.assertEqual(model._prompt("saved", "", None, False), ("host", "a"))
        model.model.request_frontend = None
        self.assertEqual(model._prompt("", "hello", "b", False), ("host", "b"))

    def test_strict_options(self):
        for mode in ("load_jit", "load_trt", "load_vllm"):
            with self.assertRaises(Unsupported):
                CosyVoice2("missing", **{mode: True})
        for options in (dict(stream=True, speed=1.1), dict(seed=True), dict(mode="instruct2"), dict(seed=-1)):
            with self.assertRaises(ValueError):
                validate_request(dict(text="word", voice="one", **options), ["one"])

    def test_voice_pack_snapshot_publication_and_cli(self):
        from sdk.cosyvoice2 import _load_configured_voices, _parser
        from io import StringIO
        from contextlib import redirect_stderr
        api = CosyVoice2.__new__(CosyVoice2)
        api._closed, api._lock = False, threading.Lock()
        api._voices = {"demo": 1, "saved": 2}
        def save(inv, entries, output):
            self.assertEqual(entries, {"saved": 2})
            output.write(b"serialized")
            return "d" * 64
        def load(inv, path, *, sha256):
            self.assertEqual(sha256, "d" * 64)
            return {"new": 3, "other": 4}
        from models.cosyvoice2.voice_pack import pack_path
        module = SimpleNamespace(save_pack=save, read_pack=load, pack_path=pack_path)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"models.cosyvoice2.voice_pack": module}):
            path = Path(tmp) / "features.safetensors"
            api.inventory = SimpleNamespace(root=Path(tmp) / "model")
            api.inventory.root.mkdir()
            for names in ([], ["demo", "demo"], ["missing"], "saved", [1]):
                self.assertRaises(ValueError, api.save_voice_pack, path, names)
            self.assertFalse(path.exists())
            self.assertRaises(ValueError, api.save_voice_pack, path.with_suffix(".pt"), ["saved"])
            self.assertRaises(ValueError, api.save_voice_pack, api.inventory.root / path.name, ["saved"])
            self.assertEqual(api.save_voice_pack(path, ["saved"]), "d" * 64)
            self.assertEqual(path.read_bytes(), b"serialized")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertRaises(FileExistsError, api.save_voice_pack, path, ["saved"])
            cli = ["serve", "--model-dir", str(api.inventory.root), "--voice-pack", str(path),
                   "--voice-pack-sha256", "d" * 64]
            args = _parser().parse_args(cli)
            with redirect_stderr(StringIO()):
                self.assertRaises(SystemExit, _parser().parse_args, cli + ["--voices", "other"])
            api._voices["other"] = 5
            self.assertRaises(ValueError, _load_configured_voices, api, args)
            self.assertNotIn("new", api._voices)
            self.assertEqual(api._voices.pop("other"), 5)
            _load_configured_voices(api, args)
            self.assertEqual(api._voices, dict(demo=1, saved=2, new=3, other=4))
            api._closed = True
            self.assertRaises(RuntimeError, _load_configured_voices, api, args)
            self.assertRaises(RuntimeError, api.save_voice_pack, path)

    def test_bounded_text(self):
        self.assertEqual(normalize(" 你 好（甲）². "), "你好甲平方。")
        self.assertEqual(normalize("Hello<|endofprompt|>!"), "Hello<|endofprompt|>!")
        t = Text.__new__(Text)
        t.encode = lambda x: list(map(ord, x))
        text = "汉" * 76 + "[laughter]" + "a" * 199 + "，结束。"
        segments = list(t.segments(text, frontend=False))
        self.assertTrue(all(0 < len(s) <= 80 for s in segments))
        self.assertEqual("".join(map(chr, sum(segments, []))), text)
        self.assertEqual(len(segments[0]), 76)
        with self.assertRaises(ValueError):
            list(t.segments("！！"))
        reads = []
        def source():
            for x in "ab":
                reads.append(x)
                yield x
        tts = t.incremental(source())
        self.assertEqual(next(tts), ord("a"))
        self.assertEqual(reads, ["a"])

    def test_microbatch_respects_row_end_and_cancellation(self):
        calls = []
        def make(rows):
            calls.append(rows)
            yield rows
            yield [v if v != "a" else None for v in rows]
            yield [v if v != "a" else None for v in rows]
        batcher = StreamBatcher(make, 2, wait=.5)
        self.addCleanup(batcher.close)
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(lambda x: list(batcher.stream(x)), "ab")), [["a"], ["b"] * 3])
        self.assertEqual(len(calls), 1)
        event = threading.Event()
        release = threading.Event()
        def blocked(rows):
            try:
                yield rows
                release.wait(3)
                yield rows
            finally:
                event.set()
        with closing(StreamBatcher(blocked, 1)) as b:
            with closing(b.stream(9)) as st:
                self.assertEqual(next(st), 9)
            release.set()
            self.assertTrue(event.wait(3))
        with self.assertRaises(RuntimeError):
            list(b.stream(1))

    def test_worker_failure_and_queue_limits(self):
        def bad(rows):
            yield rows
            raise ValueError("backend failed")
        with closing(StreamBatcher(bad, 1)) as b:
            with self.assertRaisesRegex(ValueError, "backend failed"):
                list(b.stream(2))
        resume = threading.Event()
        finished = threading.Event()
        def too_many(rows):
            try:
                yield rows
                resume.wait(3)
                yield rows
                yield rows
            finally:
                finished.set()
        with closing(StreamBatcher(too_many, 1, output_limit=1)) as b:
            with closing(b.stream(3)) as st:
                self.assertEqual(next(st), 3)
                resume.set()
                self.assertTrue(finished.wait(3))
                with self.assertRaises(Full):
                    list(st)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "numerical checks need PyTorch")
class Numeric(unittest.TestCase):
    def test_real_fourier(self):
        from models.cosyvoice2.hift import Fourier16
        bank = Fourier16()
        audio = torch.randn(2, 1, 4800)
        spectrum = bank(audio)
        target = torch.stft(audio.squeeze(1), 16, 4, window=torch.hann_window(16), return_complex=True)
        torch.testing.assert_close(spectrum, torch.cat((target.real, target.imag), 1), atol=3e-6, rtol=1e-5)
        expected = bank.inverse(spectrum)
        torch.testing.assert_close(expected, audio[:, 0], atol=1e-6, rtol=1e-5)
        gain = bank.overlap_gain(audio.shape[-1] // 4 + 1)
        with patch.object(bank, "overlap_gain", side_effect=AssertionError):
            self.assertTrue(torch.equal(bank.inverse(spectrum, gain), expected))

    def test_boundaries(self):
        from models.cosyvoice2.engine import _segments
        from models.cosyvoice2.flow import chunk_mask, relative_shift
        for end in (1, 40, 41, 42, 90, 91, 92, 310):
            results = list(_segments(range(end), 87, True, 25))
            self.assertTrue(results[-1][-1])
            self.assertEqual(results[-1][0], list(range(end)))
            self.assertEqual([len(x) for x, _, final in results if not final],
                             [i for i in (41, 91, 191, 291) if end >= i])
            self.assertEqual(sum(len(x) - k - (0 if f else 3) for x, k, f in results), end)
        chunks = list(_segments(range(270), 87, True, 25, 22, (18, 18, 36)))
        self.assertEqual([len(x) for x, _, final in chunks if not final], [25, 43, 61, 97, 147, 247])
        self.assertEqual(sum(len(x) - k - (0 if f else 3) for x, k, f in chunks), 270)
        self.assertIsNone(chunk_mask(10, 0, "cpu"))
        for hop in range(1, 5):
            for prompt in range(1, 12):
                first, _, done = next(_segments(range(32), prompt, True, hop))
                self.assertFalse(done)
                self.assertGreater(2 * (len(first) - 3), 8)
                self.assertEqual((len(first) - 3 + prompt) % hop, 0)
        mask = chunk_mask(10, 3, "cpu")
        self.assertTrue(mask[4, 5] and not mask[4, 6])
        v = torch.arange(45).view(1, 1, 5, 9)
        expected = torch.stack([v[0, 0, i, 4-i:9-i] for i in range(5)])
        torch.testing.assert_close(relative_shift(v)[0, 0], expected)

    def test_cached_positions_equal_true_lengths(self):
        from models.cosyvoice2.flow import TokenEncoder, positions
        obj = SimpleNamespace(relative=positions(128, torch.zeros(1)))
        for n in (1, 2, 15, 33, 64, 121, 128, 130):
            x = torch.zeros(1, n, 1)
            self.assertTrue(torch.equal(TokenEncoder._positions(obj, x), positions(n, x)))

    def test_instruction_capacity_is_per_request(self):
        from models.cosyvoice2.engine import Engine
        engine = Engine.__new__(Engine)
        engine.decoder = SimpleNamespace(slot=SimpleNamespace(capacity=4096))
        engine.continuous = False
        calls = []

        def stream(item, *, solo=False):
            calls.append((len(item[0]), len(item[1]), solo))
            return iter([1])

        engine.batcher = SimpleNamespace(stream=stream)
        for prefix, text in [(2600, 1), (0, 80), (1024, 80), (2600, 80)]:
            row = Synthesis("x", None, "instruct2", 0, instruction=(1,) * prefix)
            ids = engine._tokens(row, [2] * text)
            if prefix == 2600 and text == 80:
                self.assertRaisesRegex(ValueError, "context", list, ids)
            else:
                self.assertEqual(list(ids), [1])
        self.assertEqual(calls, [(1, 2600, False), (80, 0, False), (80, 1024, False)])

    def test_feature_alignment(self):
        from models.cosyvoice2.frontend import _matcha, _whisper, Prompt
        signal = torch.linspace(-1, 1, 16000)[None]
        self.assertEqual(_whisper(signal).shape, (1, 128, 100))
        self.assertEqual(_matcha(torch.randn(1, 24000)).shape, (1, 50, 80))
        p = Prompt((1, 2), (1,), torch.ones(1, 2, 80), torch.ones(1, 192))
        roundtrip = Prompt.from_table(p.to_table())
        self.assertEqual(p.text, roundtrip.text)
        with self.assertRaises(ValueError):
            replace(p, speech=(6561,))
        with self.assertRaises(ValueError):
            replace(p, mel=torch.zeros(1, 3, 80))

    def test_input_resampling(self):
        from models.cosyvoice2.frontend import _resample
        signal = torch.randn(1, 44100)
        with self.assertRaisesRegex(ValueError, "unsupported resampling ratio"):
            _resample(signal, 47999, 16000)
        self.assertIs(_resample(signal, 16000, 16000), signal)
        try:
            from torchaudio.transforms import Resample
        except (ImportError, OSError):
            self.skipTest("needs torchaudio")
        torch.testing.assert_close(_resample(signal, 44100, 16000), Resample(44100, 16000)(signal), rtol=0, atol=0)

    def test_profiles(self):
        from models.cosyvoice2.engine import _resolve
        for profile in ("graph", "fused", "unknown"):
            with self.assertRaises(Unsupported):
                _resolve("cpu", "auto", profile)
        model = ModelRef("cosyvoice2", "id", "w", "cfg", "npu:0", "bf16")
        backend = SimpleNamespace(model=model, max_batch=2, profile="graph", reason="pinned")
        for enabled in (False, True):
            cat = catalog("npu:0", "bf16", 2, True, graph=enabled)
            client = Client(Runtime(cat).register(CosyVoice2Adapter(model, backend)))
            item = Synthesis("Hello", None, "zero_shot", 42)
            if enabled:
                plan = client.plan(model, "online", item, profile="graph", width=2)
                self.assertEqual(plan.profile, "graph")
                self.assertIn("torch_npu.NPUGraph", plan.kernels)
            else:
                with self.assertRaises(Unsupported):
                    client.plan(model, "online", item, profile="graph", width=2)

    def test_base_format_requires_explicit_fresh_process(self):
        from models.cosyvoice2 import engine
        from sdk.cosyvoice2 import use_npu_base_format
        npu = SimpleNamespace(config=SimpleNamespace(allow_internal_format=True), is_initialized=lambda: True)
        with patch.dict(sys.modules, torch_npu=object()), patch.object(torch, "npu", npu, create=True), \
                patch.object(engine, "_BASE_FORMAT", False), patch.object(engine, "_resolve") as resolve:
            self.assertRaises(Unsupported, use_npu_base_format, "cpu")
            self.assertRaises(Unsupported, use_npu_base_format, "npu:0")
            resolve.assert_not_called()
            self.assertTrue(npu.config.allow_internal_format)
            self.assertFalse(engine.base_format_selected())
            npu.is_initialized = lambda: False
            use_npu_base_format("npu:0")
            resolve.assert_called_once_with("npu:0", "auto", "auto")
            self.assertFalse(npu.config.allow_internal_format)
            self.assertTrue(engine.base_format_selected())

    def _model(self):
        from models.cosyvoice2.llm import Qwen, Geometry, EOS
        g = Geometry(layers=2, queries=4, kv=2, head=4, hidden=32, vocab=64)
        rng = torch.Generator().manual_seed(14)
        weights = {}
        def put(name, *shape):
            weights[name] = torch.randn(*shape, generator=rng) * .2
        put("llm_embedding.weight", 2, g.dim)
        put("llm.model.model.embed_tokens.weight", g.vocab, g.dim)
        weights["llm.model.lm_head.weight"] = weights["llm.model.model.embed_tokens.weight"]
        put("speech_embedding.weight", EOS + 3, g.dim)
        put("llm_decoder.weight", EOS + 3, g.dim)
        put("llm_decoder.bias", EOS + 3)
        put("llm.model.model.norm.weight", g.dim)
        for l in range(g.layers):
            base = f"llm.model.model.layers.{l}."
            for key in ("input_layernorm", "post_attention_layernorm"):
                put(base + key + ".weight", g.dim)
            for k in "qkvo":
                d = g.kv * g.head if k in "kv" else g.dim
                put(base + f"self_attn.{k}_proj.weight", d, g.dim)
                if k != "o":
                    put(base + f"self_attn.{k}_proj.bias", d)
            for k in ("gate", "up"):
                put(base + f"mlp.{k}_proj.weight", g.hidden, g.dim)
            put(base + "mlp.down_proj.weight", g.dim, g.hidden)
        return Qwen(weights, shape=g), weights, g, rng

    def test_reference_logits_equal_free_prefixes(self):
        model, _, _, _ = self._model()
        text, speech = [4, 1], [203, 19, 19, 0]
        full = model.forced_logits(text, speech)
        self.assertEqual(len(full), len(speech) + 1)
        for i, logits in enumerate(full):
            prefix = model.prefix(text, (), speech[:i]).unsqueeze(0)
            expected = model(prefix, model.cache(prefix.shape[1]))[0]
            torch.testing.assert_close(logits, expected)

    def test_vocoder_phase(self):
        from models.cosyvoice2.hift import _last_axis_phase
        rng = torch.Generator().manual_seed(49)
        for length in (76, 108, 208, 3168):
            cycles = torch.rand(2, length, 9, generator=rng) * .15
            torch.testing.assert_close(_last_axis_phase(cycles), cycles.cumsum(1))

    def test_fused_graph_step(self):
        from models.cosyvoice2.decode_graph import DecodeGraph
        from models.cosyvoice2.llm import _norm, _rotary

        def attention(q, k, v, *, num_heads, num_key_value_heads, input_layout, atten_mask, scale):
            self.assertEqual(input_layout, "BNSD")
            expand = num_heads // num_key_value_heads
            return (torch.nn.functional.scaled_dot_product_attention(
                q, k.repeat_interleave(expand, 1), v.repeat_interleave(expand, 1), attn_mask=~atten_mask,
                scale=scale),)

        def add_norm(x, y, weight, *, epsilon):
            self.assertEqual(epsilon, 1e-6)
            return _norm(x+y, weight, False), None, x+y

        ops = SimpleNamespace(npu_add_rms_norm=add_norm, npu_rotary_mul=_rotary,
                              npu_fused_infer_attention_score=attention)
        model, _, g, rng = self._model()
        model.fast_decode = True
        graph = DecodeGraph(model, 2, (6, 12))
        actual, ref = graph.start(model, 12, (0, 2)), model.cache(12, (0, 2))
        x = torch.randn(2, 12, g.dim, generator=rng)
        for cache in (actual, ref):
            model(x[:, :4], cache)
        with patch.dict(sys.modules, {"torch_npu": ops}):
            for t in range(4, 12):
                token = x[:, t:t+1]
                torch.testing.assert_close(graph.step(model, token, actual), model(token, ref), atol=3e-6, rtol=1e-4)
        graph.close()

    def test_qwen_cache_and_batch(self):
        from models.cosyvoice2.llm import Qwen
        model, weights, g, rng = self._model()
        x = torch.randn(2, 10, g.dim, generator=rng)
        grouped = model.cache(10, (0, 3))
        for a, b in ((0, 6), (6, 7), (7, 9), (9, 10)):
            result = model(x[:, a:b], grouped)
            for row, pad in enumerate((0, 3)):
                gold = model(x[row:row+1, pad:b], model.cache(10))
                torch.testing.assert_close(result[row], gold[0], atol=3e-6, rtol=1e-4)
        with self.assertRaises(ValueError):
            model(x[:, :1], grouped)
        with self.assertRaises(ValueError):
            Qwen(weights, shape=g)(x[:, :1], grouped)


    @torch.inference_mode() if torch else (lambda f: f)
    def test_graph_cache_replay(self):
        from models.cosyvoice2.decode_graph import DecodeGraph
        from models.cosyvoice2.llm import Qwen
        model, weights, g, rng = self._model()
        decoder = DecodeGraph(model, 3, (6, 14))
        # Poison the unused lanes. A request following a cancellation must
        # overwrite them even when the logical batch becomes smaller.
        decoder.slot.storage.fill_(float("nan"))
        old = None
        for pads in ((2, 0, 1), (0,), (0, 2)):
            cache = decoder.start(model, 14, pads)
            x = torch.randn(len(pads), 14, g.dim, generator=rng)
            if old is not None:
                with self.assertRaises(ValueError):
                    decoder.step(model, x[:, :1], old)
                with self.assertRaises(ValueError):
                    model(x[:, :1], old)
            base = model.cache(14, pads)
            model(x[:, :4], base)
            model(x[:, :4], cache)
            for index in range(4, 14):
                new = x[:, index:index+1]
                result = decoder.step(model, new, cache)
                expected = model(new, base)
                torch.testing.assert_close(result, expected, atol=3e-6, rtol=1e-4)
                torch.testing.assert_close(cache.storage[..., :index+1, :],
                                           base.storage[..., :index+1, :], atol=3e-6, rtol=1e-4)
            old = cache
            old.size = 5
        with self.assertRaises(ValueError):
            decoder.start(Qwen(weights, shape=g), 12, (0,))
        with self.assertRaises(ValueError):
            decoder.start(model, 15, (0,))
        with self.assertRaises(ValueError):
            decoder.start(model, 12, (0,) * 4)
        decoder.close()
        self.assertIsNone(old.storage)
        with self.assertRaises(ValueError):
            model(x[:, :1], old)
        with self.assertRaises(ValueError):
            decoder.start(model, 12, (0,))

    def test_detect_broadcast_of_first_lane_position(self):
        from models.cosyvoice2.decode_graph import _check_columns
        columns = [2, 3, 4, 5]
        kv = torch.zeros(2, 2, 4, 2, 6, 4)
        for lane, pos in enumerate(columns):
            kv[:, :, lane, :, pos] = lane + 1
        _check_columns(kv, columns)
        kv[:, :, 2, :, 2] = 1
        self.assertRaises(RuntimeError, _check_columns, kv, columns)
        kv[:, :, 2, :, 2] = 0
        kv[:, :, 1, :, 3] = float("nan")
        self.assertRaises(RuntimeError, _check_columns, kv, columns)

    def test_stale_prefill_cannot_corrupt_new_rows(self):
        from models.cosyvoice2.decode_graph import DecodeGraph
        model, _, g, rng = self._model()
        decoder = DecodeGraph(model, 1, (8,))
        old = decoder.start(model, 8, (0,))
        live = decoder.start(model, 8, (0,))
        x = torch.randn(1, 3, g.dim, generator=rng)
        model(x, live)
        snapshot = live.storage.clone()
        self.assertRaises(ValueError, model, -x, old)
        self.assertTrue(torch.equal(live.storage, snapshot))
        decoder.close()
        self.assertRaises(ValueError, model, x, live)

    @torch.inference_mode() if torch else (lambda f: f)
    def test_ready_streams_have_independent_kv(self):
        from models.cosyvoice2.decode_graph import IncrementalGraph, _Step
        model, _, g, rng = self._model()
        decoder = IncrementalGraph(model, (12, 24), ready_width=4)
        self.addCleanup(decoder.close)
        caches = [model.cache(24) for _ in range(6)]
        refs = [model.cache(24) for _ in caches]

        def prefix(i, n):
            x = torch.randn(1, n, g.dim, generator=rng)
            model(x, caches[i])
            model(x, refs[i])

        def check(group):
            steps = [_Step(torch.randn(1, 1, g.dim, generator=rng), caches[i], None) for i in group]
            actual = decoder.ready._batch(model, steps)
            for i, step, scores in zip(group, steps, actual):
                torch.testing.assert_close(scores, model(step.inputs, refs[i]), atol=3e-6, rtol=1e-4)
                self.assertEqual(caches[i].size, refs[i].size)
                n = refs[i].size
                torch.testing.assert_close(caches[i].storage[..., :n, :], refs[i].storage[..., :n, :],
                                           atol=3e-6, rtol=1e-4)

        for i in range(6):
            prefix(i, i + 1)
        check([0, 1, 2, 3])
        prefix(3, 3)
        check([4, 3, 2])
        check([5, 1, 3, 0])
        with decoder.session() as one:
            x = torch.randn(1, 1, g.dim, generator=rng)
            torch.testing.assert_close(one.step(model, x, caches[0]), model(x, refs[0]), atol=3e-6, rtol=1e-4)
        check([0, 3])
        self.assertEqual(decoder.ready.active, 0)

        # Synchronous bursts drive both queued and longer-context single steps.
        barrier = threading.Barrier(6)
        inputs = torch.randn(6, 7, 1, 1, g.dim, generator=rng)

        @torch.inference_mode()
        def run(i):
            with decoder.session() as session:
                barrier.wait(timeout=30)
                return [session.step(model, x, caches[i]) for x in inputs[i]]

        with ThreadPoolExecutor(6) as pool:
            streams = list(pool.map(run, range(6)))
        for i, scores in enumerate(streams):
            for x, result in zip(inputs[i], scores):
                torch.testing.assert_close(result, model(x, refs[i]), atol=3e-6, rtol=1e-4)
        self.assertFalse(decoder.ready.pending)
        self.assertEqual(decoder.ready.active, 0)

    def test_live_prefill_preserves_independent_prefixes_and_continuations(self):
        from models.cosyvoice2.decode_graph import IncrementalGraph, PrefillGraph
        model, _, shape, rng = self._model()
        executor = IncrementalGraph(model, (32,))
        self.addCleanup(executor.close)
        graph = PrefillGraph(model, 5, offset=21)
        executor.prefills[21, 5] = graph
        calls = []

        def replay():
            # Execute the same attention span in software, using the staging
            # storage, so stale left context changes both scores and KV.
            graph.cache.size = 21
            graph.output = model(graph.inputs, graph.cache)
            calls.append(1)
        graph.graph = SimpleNamespace(replay=replay, reset=lambda: None)
        for n in (21, 21, 19):
            src = torch.randn(1, n + 6, shape.dim, generator=rng)
            cache, ref = model.cache(32), model.cache(32)
            model(src[:, :n], cache)
            model(src[:, :n], ref)
            tail = src[:, n:n+5]
            scores = executor.prefill(model, tail, cache)
            self.assertTrue(torch.equal(scores, model(tail, ref)))
            self.assertEqual(cache.size, n+5)
            self.assertTrue(torch.equal(cache.storage[..., :cache.size, :], ref.storage[..., :cache.size, :]))
            torch.testing.assert_close(executor.step(model, src[:, -1:], cache), model(src[:, -1:], ref),
                                       atol=3e-6, rtol=1e-4)
        self.assertEqual(len(calls), 2)

    def test_incremental_context_switch(self):
        from models.cosyvoice2.decode_graph import IncrementalGraph
        model, _, g, rng = self._model()
        executor = IncrementalGraph(model, (8, 24))
        self.addCleanup(executor.close)
        caches = [model.cache(24), model.cache(24)]
        refs = [model.cache(24), model.cache(24)]
        for row, length in ((0, 3), (0, 1), (0, 1), (1, 5), (1, 1), (0, 1),
                            (0, 5), (0, 1), (1, 1), (1, 1), (0, 1), (1, 1), (1, 5), (0, 1), (1, 1)):
            tokens = torch.randn(1, length, g.dim, generator=rng)
            cache = caches[row]
            actual = (model(tokens, cache) if length != 1 else executor.step(model, tokens, cache))
            expected = model(tokens, refs[row])
            torch.testing.assert_close(actual, expected, atol=3e-6, rtol=1e-4)
            torch.testing.assert_close(cache.storage[..., :cache.size, :], refs[row].storage[..., :cache.size, :],
                                       atol=3e-6, rtol=1e-4)
            if length == 1:
                # Row 0 skips the boundary in a prefill. Row 1 steps right
                # through it. Switching between buckets keeps both owners.
                limit = 8 if cache.size <= 8 else 24
                view = executor.decoders[limit].current
                self.assertEqual(view.storage.shape[-2], limit)
                self.assertIs(executor.residents[limit](), cache)
                if caches[0].size == 13 and caches[1].size == 8:
                    self.assertIs(executor.residents[8](), caches[1])
                    self.assertIs(executor.residents[24](), caches[0])
        with self.assertRaises(ValueError):
            executor.start(model, 25, [0])

    @torch.inference_mode() if torch else (lambda f: f)
    def test_continuous_mixed_step_measured_once(self):
        from contextlib import nullcontext
        from models.cosyvoice2.engine import Engine
        engine = Engine.__new__(Engine)
        engine._select_device = lambda: None
        engine._event = lambda *a, **kw: None
        engine._count_lock, engine.lm_lock = threading.Lock(), threading.Lock()
        engine._counts = {"decode": {}}
        engine.lm = engine.decoder = engine.decode_stream = None
        run = SimpleNamespace(close=lambda: None, step=lambda *a: {})
        with patch.object(torch, "npu", SimpleNamespace(stream=lambda s: nullcontext()), create=True), \
                patch("models.cosyvoice2.engine.ContinuousDecode", return_value=run):
            with engine._continuous() as step:
                step([0, 1], {0: (), 1: ()})
                step([0, 1], {})
                step([1, 2], {2: ()})
                step([1], {})
        self.assertEqual(engine.execution_counts(reset=True)["decode"],
                         {"prefill/2": 1, "prefill/1": 1, "replay/2": 1, "replay/1": 2, "join/1/1": 1})
        self.assertEqual(engine.execution_counts()["decode"], {})

    def test_fixed_graph_groups_only_prefill_and_keeps_output_order(self):
        from models.cosyvoice2.decode_graph import ContinuousDecode, DecodeGraph
        model, _, _, _ = self._model()
        rows = [([1], [2] * n, [], torch.Generator().manual_seed(i)) for i, n in enumerate((2, 6, 2))]
        def advance(logits, history, rng, length):
            lane = rng.initial_seed()
            if len(history) > lane:
                return None
            history.append(lane + 1)
            return history[-1]
        with closing(DecodeGraph(model, 3, (64,))) as slot, patch.object(model, "advance", advance), \
                patch.object(model, "forward", wraps=model.forward) as forward:
            output = list(ContinuousDecode.batch(model, slot, rows))
            self.assertEqual([tuple(c.args[0].shape[:2]) for c in forward.call_args_list], [(2, 5), (1, 9)])
            self.assertEqual(output, [[1, 2, 3], [None, 2, 3], [None, None, 3]])
            self.assertIsNone(slot.current)

    def test_continuous_noncontiguous_reuse_preserves_private_kv(self):
        self._check_reuse(adaptive=False)

    def test_continuous_narrow_and_expand_preserves_private_kv(self):
        self._check_reuse(adaptive=True)

    def _check_reuse(self, *, adaptive):
        from models.cosyvoice2.decode_graph import ContinuousDecode, DecodeGraph
        model, _, _, _ = self._model()
        # Graphs loaded in inference mode may first be used by a different worker.
        with torch.inference_mode():
            decoder = DecodeGraph(model, 4, (12, 128), token_input=True, adaptive=adaptive)
        self.addCleanup(decoder.close)
        run = ContinuousDecode(model, decoder)
        self.addCleanup(run.close)
        expected, emitted = {}, {}

        def verify(logits, history, rng, length):
            ref, ids, n = expected[rng]
            torch.testing.assert_close(logits, ref, atol=3e-6, rtol=1e-4)
            self.assertEqual(history, ids)
            self.assertEqual(n, length)
            chosen = (rng.initial_seed() + len(history) * 31) % 6500
            history.append(chosen)
            emitted[rng] = chosen
            return chosen

        data = {}
        with patch.object(model, "advance", side_effect=verify):
            for step, (lanes, new) in enumerate([
                    ((0, 1, 2, 3), {0: 5, 1: 1, 2: 14, 3: 4}), ((0, 1, 2, 3), {}),
                    ((1, 2, 3), {2: 2}), ((0, 1, 3), {0: 12, 3: 5}),
                    ((0, 1), {}), ((0, 1, 2, 3), {2: 1, 3: 7}), ((0, 1, 2, 3), {}),
                    ((2, 3), {3: 6}), ((2, 3), {}), ((2, 3), {}),
                    ((3,), {}), ((1, 3), {1: 2}), ((3, 0, 1), {0: 4})]):
                arrivals = {}
                for lane in lanes:
                    if lane in new:
                        with torch.inference_mode():
                            if lane in run.state:
                                run.kv.storage[:, :, run.rows[lane]].fill_(float("nan"))
                        rng = torch.Generator().manual_seed(123 + step * 8 + lane)
                        text = [lane + 2] * (1 + lane % 2)
                        arrivals[lane] = (text, [4], [11] * new[lane], rng)
                        cache = model.cache(128)
                        x = model.prefix(*arrivals[lane][:3]).unsqueeze(0)
                        history = []
                        data[lane] = rng, cache, history, len(text)
                    else:
                        rng, cache, history, _ = data[lane]
                        history.append(emitted[rng])
                        x = model.speech(model._ids([[history[-1]]]))
                    expected[rng] = model(x, cache)[0], list(history), data[lane][-1]
                actual = run.step(lanes, arrivals)
                width = (1 << (len(lanes) - 1).bit_length()) if adaptive else 4
                self.assertEqual(run.active.width, width)
                expected_kv = run.active.compact if step in (2, 7, 8) else run.active.slot
                self.assertIs(run.kv, expected_kv)
                for lane in lanes:
                    rng, cache, _, _ = data[lane]
                    self.assertEqual(actual[lane], emitted[rng])
                    row = run.rows[lane]
                    stored = run.kv.storage[:, :, row:row+1]
                    torch.testing.assert_close(stored[..., :cache.size, :], cache.storage[..., :cache.size, :],
                                               atol=3e-6, rtol=1e-4)
                    self.assertTrue(torch.isfinite(stored).all())
        decoder.start(model, 32, (0,))
        self.assertRaises(ValueError, run.step, (0,), {})

    def test_continuous_terminal_error_and_context_are_local(self):
        from models.cosyvoice2.decode_graph import ContinuousDecode, DecodeGraph
        from models.cosyvoice2.llm import EOS
        model, _, _, rng = self._model()
        decoder = DecodeGraph(model, 3, (24,))
        self.addCleanup(decoder.close)
        run = ContinuousDecode(model, decoder)
        row = ([1], [], [], rng)
        invalid = ([1, 2], [], [], rng)
        with patch("models.cosyvoice2.llm.sample", side_effect=[1, RuntimeError("bad"), 2, 3, EOS, 4]):
            result = run.step((0, 1, 2), {0: row, 1: invalid, 2: row})
            self.assertEqual(result[0], 1)
            self.assertIsInstance(result[1], ValueError)
            self.assertIsInstance(result[2], RuntimeError)
            self.assertEqual(run.step((0, 2), {2: row}), {0: 2, 2: 3})
            self.assertEqual(run.step((0, 2), {}), {0: None, 2: 4})
        self.assertRaises(ValueError, run.step, (0, 2), {})
        self.assertRaises(ValueError, run.step, (0, 0), {0: row})
        run.close()
        self.assertIsNone(run.cache.storage)
        self.assertRaises(ValueError, run.step, (0,), {0: row})

    def test_bad_arrival_does_not_advance_or_discard_other_lanes(self):
        from models.cosyvoice2.decode_graph import ContinuousDecode, DecodeGraph
        model, _, g, rng = self._model()
        with closing(DecodeGraph(model, 2, (64,))) as slot, closing(ContinuousDecode(model, slot)) as run:
            row = ([1], [], [], rng)
            with patch("models.cosyvoice2.llm.sample", return_value=7):
                self.assertEqual(run.step((0,), {0: row}), {0: 7})
                for key in (True, 1.0):
                    self.assertRaises(ValueError, run.step, (0, 1), {key: row})
                self.assertEqual(run.state[0][-1], [7])
                for invalid in (([g.vocab], [], [], rng), ([1], [False], [], rng), ([1], [], [-1], rng),
                                ([1], [], [6561], rng), ([1], [], [], None), None):
                    out = run.step((0, 1), {1: invalid})
                    self.assertEqual(out[0], 7)
                    self.assertIsInstance(out[1], ValueError)

    def test_cancelling_a_replay_stops_the_following_prefill(self):
        from core.batching.streams import cancellation
        from models.cosyvoice2.decode_graph import ContinuousDecode, DecodeGraph
        model, _, _, rng = self._model()
        row = ([1], [], [], rng)
        stop = threading.Event()
        with closing(DecodeGraph(model, 2, (64,))) as slot, closing(ContinuousDecode(model, slot)) as run:
            with patch("models.cosyvoice2.llm.sample", return_value=2):
                run.step((0,), {0: row})
            replay = slot._replay
            def abort(*args):
                result = replay(*args)
                stop.set()
                return result
            with cancellation(stop, float("inf")), patch.object(slot, "_replay", abort), \
                    patch.object(run, "_prefill") as prefill, patch.object(model, "advance") as sample:
                self.assertRaises(TimeoutError, run.step, (0, 1), {1: row})
                prefill.assert_not_called()
                sample.assert_not_called()

    def test_packed_acoustic_attention_preserves_axes_and_mask(self):
        from models.cosyvoice2.flow import FlowAttention
        from torch import nn
        layer = FlowAttention.__new__(FlowAttention)
        nn.Module.__init__(layer)
        layer.norm = nn.LayerNorm(256)
        layer.qkv = nn.Linear(256, 1536, bias=False)
        layer.out = nn.Linear(512, 256)
        layer.ff = nn.Identity()
        layer.packed_attention = layer.attention = None
        x = torch.randn(4, 17, 256)
        mask = torch.ones(4, 1, 17, 17, dtype=torch.bool)
        mask[::2, :, :, -3:] = False
        base = layer(x, mask)

        def packed(q, k, v, forbidden):
            self.assertEqual(tuple(q.shape), (4, 17, 512))
            tensors = [a.view(4, 17, 8, 64).transpose(1, 2) for a in (q, k, v)]
            z = nn.functional.scaled_dot_product_attention(*tensors, attn_mask=~forbidden)
            return z.transpose(1, 2).reshape(4, 17, 512)

        layer.packed_attention = packed
        torch.testing.assert_close(layer(x, ~mask), base)

    def test_prompt_history_replays_only_visible_chunks(self):
        from models.cosyvoice2.flow import FlowAttention, chunk_mask
        from models.cosyvoice2.flow_prefix import History
        from torch import nn
        attention = FlowAttention.__new__(FlowAttention)
        nn.Module.__init__(attention)
        attention.norm = nn.LayerNorm(256)
        attention.qkv = nn.Linear(256, 1536, bias=False)
        attention.out = nn.Linear(512, 256)
        attention.ff = nn.Identity()
        attention.packed_attention = attention.attention = None
        # Two CFG rows. Only the first two chunks are fixed.
        x = torch.randn(2, 29, 256)
        mask = chunk_mask(29, 8, "cpu")
        full = attention(x, mask)
        tape = History(16)
        prefix = attention(x[:, :16], mask[:16, :16], tape)
        tape.pad(prefix.transpose(1, 2))
        replay = History(16, torch.cat(tape.parts, 1))
        suffix = attention(x[:, 16:], mask[16:], replay)
        torch.testing.assert_close(replay.pad(suffix.transpose(1, 2)), full[:, 14:].transpose(1, 2),
                                   rtol=1e-5, atol=2e-6)

    def test_bistream_graph_matches_forced_schedule(self):
        from models.cosyvoice2.decode_graph import IncrementalGraph
        from models.cosyvoice2.llm import EOS, FILL
        model, _, _, rng = self._model()
        executor = IncrementalGraph(model)
        self.addCleanup(executor.close)
        seen = []
        def consume():
            for i in range(10):
                seen.append(i)
                yield i
        with patch("models.cosyvoice2.llm.sample", side_effect=[3, 4, FILL, 6, FILL, 7, EOS]):
            stream = model.bistream(consume(), (), (), rng, decoder=executor)
            self.assertEqual(next(stream), 3)
            self.assertEqual(len(seen), 5)
            self.assertEqual(list(stream), [4, 6, 7])
        with patch("models.cosyvoice2.llm.sample", side_effect=[5, 6, EOS]):
            stream = model.bistream(iter([1]), [2], [4] * 87, rng, decoder=executor)
            self.assertEqual(list(stream), [5, 6])

    def test_bistream_final_context_replays_last_fill_input(self):
        from models.cosyvoice2.llm import EOS, FILL
        model, _, _, rng = self._model()
        seen = []
        handle = model.register_forward_pre_hook(lambda m, args: seen.append(args[0].clone()))
        self.addCleanup(handle.remove)
        for extra in range(5):
            seen.clear()
            with patch("models.cosyvoice2.llm.sample", side_effect=[2, FILL, 7, FILL, 6, EOS]):
                tokens = list(model.bistream(iter(range(10 + extra)), (), (), rng))
            self.assertEqual(tokens, [2, 7, 6])
            self.assertEqual([v.shape[1] for v in seen], [6, 1, 5, 1, 2 + extra, 1])
            self.assertTrue(torch.equal(seen[-2][0, :1], model.speech.weight[7:8]))
            self.assertTrue(torch.equal(seen[-2][0, 1:-1], model.text.weight[10:10+extra]))
            self.assertTrue(torch.equal(seen[-2][0, -1:], model.tasks[1:]))
        seen.clear()
        # An early learned FILL can follow a multi-token prefill directly.
        with patch("models.cosyvoice2.llm.sample", side_effect=[FILL, 5, EOS]):
            self.assertEqual(list(model.bistream(iter(range(5)), (), (), rng)), [5])
        self.assertTrue(torch.equal(seen[0], seen[1][:, :-1]))
        seen.clear()
        # Forced fill after the final 15-token budget must not draw a sample.
        with patch("models.cosyvoice2.llm.sample", side_effect=[11] * 15 + [EOS]) as mock:
            self.assertEqual(list(model.bistream(iter(range(5)), (), (), rng)), [11] * 15)
        self.assertEqual(mock.call_count, 16)
        self.assertTrue(torch.equal(seen[-1][:, :1], seen[-2]))

    def test_short_bistream_does_not_allocate_full_context(self):
        from models.cosyvoice2.llm import EOS
        model, _, _, rng = self._model()
        with patch.object(model, "cache", wraps=model.cache) as alloc, \
             patch("models.cosyvoice2.llm.sample", side_effect=[7, 8, EOS]):
            self.assertEqual(list(model.bistream(iter([2]), [1], [3]*87, rng)), [7, 8])
        self.assertEqual([x.args[0] for x in alloc.call_args_list], [111])

    def test_closed_input_stops_before_requesting_more_text(self):
        from models.cosyvoice2.engine import Engine
        engine = Engine.__new__(Engine)
        engine.closed = False
        source = iter((1, 2))
        it = engine._input(source)
        self.assertEqual(next(it), 1)
        engine.closed = True
        self.assertRaises(RuntimeError, next, it)
        self.assertEqual(next(source), 2)

    def test_lazy_frontend_is_shared_only_within_a_live_instance(self):
        from models.cosyvoice2.engine import Engine
        engine = Engine.__new__(Engine)
        engine.closed = False
        engine._lifecycle = threading.Lock()
        engine._frontend = None
        engine._inventory = object()
        engine.text = SimpleNamespace(encode=lambda text: [1, 2])
        model = CosyVoice2.__new__(CosyVoice2)
        model._voices, model._lock = {"saved": object()}, threading.Lock()
        model._closed = False
        model._infer = lambda *args, text_language: (text_language, *args)
        model.model = engine
        with patch("models.cosyvoice2.engine.AcousticFrontend") as loader:
            with patch.object(engine.text, "encode", return_value=[1, 2]) as encode:
                values = model.inference_instruct2("text", "instruction", None, "saved", text_language="en")
                self.assertEqual(values[0], "en")
                self.assertEqual(values[-1], [1, 2])
                tagged = "instruction<|endofprompt|>"
                encode.assert_called_once_with(tagged)
                model.inference_instruct2("text", tagged, None, "saved")
                encode.assert_called_with(tagged)
                model.inference_instruct2("text", "instruction", None, "saved", text_frontend=False)
                encode.assert_called_with("instruction")
            loader.assert_not_called()
            loader.side_effect = [ValueError("frontend changed"), object()]
            with self.assertRaisesRegex(ValueError, "frontend changed"):
                model._frontends()
            self.assertIsNone(engine._frontend)
            with ThreadPoolExecutor(max_workers=4) as pool:
                instances = list(pool.map(lambda _: engine.frontend, range(20)))
            self.assertEqual(loader.call_count, 2)
            loader.assert_called_with(engine._inventory)
            self.assertTrue(all(item is instances[0] for item in instances))
            engine.closed = True
            self.assertRaises(RuntimeError, getattr, engine, "frontend")

    def test_engine_cleanup_and_conflicts(self):
        from models.cosyvoice2.engine import Engine
        base = dict(device="cpu", precision="auto", profile="auto", max_batch=1, batch_wait_ms=2.)
        with self.assertRaisesRegex(Unsupported, "npu_prompts"):
            Engine(None, **base, npu_prompts=True)
        for opts in (dict(w8a8=True), dict(calibration="wrong"), dict(skip_layers=[1]),
                     dict(flow_graph_frames=[256]), dict(flow_encoder_graph=True), dict(calibration_sha256="a"*64)):
            with self.assertRaises(ValueError):
                Engine(None, **base, **opts)

        engine = Engine.__new__(Engine)
        engine._users = engine.trim_leading_ms = 0
        engine.closed = engine._released = engine._stopped = False
        engine._lifecycle = threading.Lock()
        engine.device = torch.device("cpu")
        engine.batcher = SimpleNamespace(close=lambda: None)
        engine.decode_stream = engine.decoder = engine.incremental = engine.acoustic = None
        engine.flow_graphs = []
        engine._frontend, engine.text, engine.lm = object(), object(), object()
        engine._run = lambda row, stream: iter([row])
        work = engine.run("sample", stream=True)
        pending = engine.run("later", stream=False)
        self.assertEqual(next(work), "sample")
        engine.close()
        self.assertIsNotNone(engine.lm)
        with self.assertRaises(RuntimeError):
            next(pending)
        work.close()
        self.assertTrue(engine._released)
        self.assertIsNone(engine.lm)
        self.assertIsNone(engine._frontend)
        self.assertIsNone(engine._inventory)
        self.assertRaises(RuntimeError, getattr, engine, "frontend")
        self.assertIsNone(engine.text)
        engine.close()

    def test_graph_lowering(self):
        from models.cosyvoice2.flow_graph import MatrixConv, _attention
        for kernel in (1, 3, 4, 5):
            layer = torch.nn.Conv1d(8, 19, kernel)
            x = torch.randn(2, 8, 31)
            graph_conv = MatrixConv(layer)
            torch.testing.assert_close(graph_conv(x), layer(x), atol=1e-6, rtol=1e-5)
            if kernel in (1, 3):
                original = graph_conv(torch.nn.functional.pad(x, (kernel-1, 0)))
                frames = graph_conv.frames_first(x.transpose(1, 2).contiguous())
                torch.testing.assert_close(frames, original.transpose(1, 2), atol=1e-6, rtol=1e-5)
        with self.assertRaises(ValueError):
            MatrixConv(torch.nn.Conv1d(8, 4, 3, stride=2))
        q, k, v = torch.randn(3, 2, 8, 20, 64)
        mask = torch.arange(20)[None, :] <= torch.arange(20)[:, None]
        torch.testing.assert_close(_attention(q, k, v, mask),
                                   torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask),
                                   atol=2e-6, rtol=1e-5)

    def test_flow_graph_masks(self):
        from models.cosyvoice2.flow_graph import FlowGraph, frame_buckets
        from models.cosyvoice2.flow import chunk_mask
        self.assertEqual(frame_buckets([33, 34]), (33, 34))
        for frames in ((32, 32), (32, 33), (256, 257), (256, 128), (16,), (4096,), 80, (True,)):
            with self.assertRaises(ValueError):
                frame_buckets(frames)

        def estimator(pair, context, time, mask):
            # Each row sees just its unmasked keys. A future or stale key
            # entering the mean changes the result for an earlier chunk.
            weights = mask.float() / mask.sum(-1, keepdim=True)
            return (pair + context[:, :80]) @ weights.t() + time

        flow = SimpleNamespace(estimator=estimator, times=torch.tensor([0.1, 0.5]),
                               noise=torch.zeros(1), deltas=[0.3, 0.7])
        graph = FlowGraph(flow, 64)
        last = None
        for n, chunk in ((54, 0), (15, 6), (64, 0), (4, 1)):
            x = torch.randn(1, 80, n)
            context = torch.randn(2, 240, n)
            mask = chunk_mask(n, chunk, "cpu")
            result = graph.solve(flow, x, context, mask)
            if last:
                torch.testing.assert_close(*last)
            last = result, result.clone()
            valid = torch.ones(n, n, dtype=torch.bool) if mask is None else mask
            for t, dt in zip(flow.times, flow.deltas):
                a, b = estimator(torch.cat((x, x)), context, t, valid).chunk(2)
                x = x + dt * (1.7 * a - 0.7 * b)
            torch.testing.assert_close(result, x, rtol=1e-5, atol=3e-6)
        with self.assertRaises(ValueError):
            graph.solve(SimpleNamespace(estimator=None), x, context, mask)
        graph.close()
        with self.assertRaises(ValueError):
            graph.solve(flow, x, context, mask)

    def test_two_step_condition_only_start_and_midpoint_origin(self):
        from models.cosyvoice2.flow import Flow
        from models.cosyvoice2.flow_graph import FlowGraph
        from models.cosyvoice2.limits import flow_nodes

        batches = []

        def velocity(x, ctx, t, mask):
            batches.append(len(x))
            return .25*x + ctx[:, :80] + t

        rows = [(torch.full((1, 80, n), float(i)), torch.full((2, 240, n), float(i+1)), None)
                for i, n in ((1, 29), (3, 14))]
        for mode in ("fsu", "fsu-mid"):
            _, t, _ = flow_nodes(2, mode)
            mid = mode == "fsu-mid"
            flow = SimpleNamespace(estimator=velocity, first_unguided=True, midpoint=mid,
                                   times=torch.tensor([0., t]), noise=torch.zeros(1),
                                   deltas=[t, 1. if mid else 1.-t])
            graph = FlowGraph(flow, 32, width=2)
            for x, ctx, mask in rows:
                ctx[1].fill_(-.5)
                y = x + t*(.25*x + ctx[:1, :80])
                v = .25*y + t + 1.7*ctx[:1, :80] - .7*ctx[1:, :80]
                expected = x+v if mid else y+(1.-t)*v
                batches.clear()
                torch.testing.assert_close(Flow.solve(flow, x, ctx, mask), expected)
                self.assertEqual(batches, [1, 2])
                batches.clear()
                torch.testing.assert_close(graph.solve_many(flow, [(x, ctx, mask), rows[0]])[0], expected)
                self.assertEqual(batches, [2, 4])
            graph.close()
            with self.assertRaises(ValueError):
                flow_nodes(3, mode)

    def test_multistep_velocity_is_local_to_each_solve(self):
        from models.cosyvoice2.flow import Flow
        from models.cosyvoice2.flow_graph import FlowGraph
        from models.cosyvoice2.limits import flow_nodes, MULTISTEP_WEIGHTS

        def estimate(x, ctx, t, mask):
            return .2 * x + ctx[:, :80] + t

        times = torch.tensor(flow_nodes(4, "multistep")[:-1])
        flow = SimpleNamespace(estimator=estimate, first_unguided=False, multistep=True,
                               times=times, noise=torch.zeros(1), deltas=MULTISTEP_WEIGHTS)
        graph = FlowGraph(flow, 32, width=2)
        rows = [(torch.full((1, 80, n), x), torch.ones(2, 240, n), None)
                for x, n in ((1., 11), (-.5, 31))]
        for x, ctx, _ in rows:
            ctx[1].fill_(-.2)
        # Poison persistent scratch after a differently ordered batch.
        graph.solve_many(flow, rows[::-1])
        graph.velocity.fill_(float("nan"))
        outputs = graph.solve_many(flow, rows)
        for (x, ctx, mask), result in zip(rows, outputs):
            expected, prior = x, 0.
            for t, (dt, beta, gain) in zip(times, MULTISTEP_WEIGHTS):
                v = .2 * expected + t + 1.84
                expected = expected + (dt + gain)*v + 1.2*beta - gain*prior
                prior = v
            torch.testing.assert_close(result, expected)
            torch.testing.assert_close(Flow.solve(flow, x, ctx, mask), expected)
        graph.close()

    def test_ragged_cfg_batch(self):
        from models.cosyvoice2.flow_graph import FlowGraph, graph_options
        from models.cosyvoice2.flow import chunk_mask
        for frames, width, precision in [([], 2, "fp32"), ([], 1, "fp16"), ([64], True, "fp32"),
                                         ([64], 3, "fp16"), ([64], 1, "fp8")]:
            with self.assertRaises(ValueError):
                graph_options(frames, width, precision)

        def reference(x, context, time, mask):
            if mask.ndim == 4:
                mask = mask[:, 0]
            a = mask.float() / mask.sum(-1, keepdim=True)
            return (x + context[:, :80]) @ a.transpose(-1, -2) + time

        def half(x, context, time, forbidden):
            self.assertEqual((x.dtype, context.dtype, time.dtype), (torch.half,) * 3)
            self.assertTrue((~forbidden).any(-1).all())
            return reference(x.float(), context.float(), time.float(), ~forbidden).half()

        gen = torch.Generator().manual_seed(123)
        flow = SimpleNamespace(estimator=reference, noise=torch.zeros(1), times=torch.tensor([.3, .5]),
                               deltas=[.6, .4])
        rows = [(torch.randn(1, 80, n, generator=gen), torch.randn(2, 240, n, generator=gen),
                 chunk_mask(n, chunk, "cpu")) for n, chunk in ((23, 0), (64, 15), (17, 10), (1, 0))]
        single = FlowGraph(flow, 64)
        answers = [single.solve(flow, *row) for row in rows]
        for precision, compute in [("fp32", reference), ("fp16", half)]:
            graph = FlowGraph(flow, 64, compute=compute, width=4, precision=precision)
            for ids in [(3, 1, 0, 2), (0,), (1, 2, 3), (2, 0)]:
                batch = graph.solve_many(flow, [rows[i] for i in ids])
                self.assertEqual(len(batch), len(ids))
                graph.solve_many(flow, [rows[1]])
                for result, i in zip(batch, ids):
                    self.assertEqual(result.dtype, torch.float32)
                    tol = .005 if precision == "fp16" else 1e-5
                    torch.testing.assert_close(result, answers[i], atol=tol, rtol=tol)
            for bad in ([], rows + rows, [(torch.empty(1, 80, 0), *rows[0][1:])]):
                with self.assertRaises(ValueError):
                    graph.solve_many(flow, bad)

    def test_acoustic_batch_isolation(self):
        from models.cosyvoice2.engine import Engine, _Audio
        from models.cosyvoice2.flow_graph import FlowGraph

        def prepare(ids, speech, mel, embedding, final):
            if ids[0, 0] == 0:
                raise ValueError("bad prefix")
            n = mel.shape[1] + 2 * (ids.shape[1] - (0 if final else 3))
            return torch.full((1, 80, n), ids[0, 0].item()), torch.zeros(2, 240, n), None

        flow = SimpleNamespace(estimator=lambda x, *args: x * 0, noise=torch.zeros(1),
                               times=torch.tensor([.1]), deltas=[1.0], prepare=prepare,
                               solve=lambda x, *args: x + 1)
        engine = Engine.__new__(Engine)
        events = []
        engine._count_lock = threading.Lock()
        engine._counts = {name: {} for name in ("decode", "flow", "hift")}
        engine.device = torch.device("cpu")
        engine.flow = flow
        engine.trace = events.append
        engine.flow_graph_precision = "fp32"
        engine.flow_graphs = [FlowGraph(flow, 32, width=w) for w in (1, 4)]
        def vocode(group, mels, results):
            for (i, _, _), mel in zip(group, mels):
                results[i] = (mel.shape[-1], int(mel[0, 0, 0]))
        engine._vocode_group = vocode
        rows = [_Audio([key] * n, offset, end, (torch.zeros(1, p), torch.zeros(1, p*2, 80), None),
                       None, None, 1.) for key, n, p, end, offset in (
                           (3, 12, 4, False, 2), (2, 20, 3, True, 4),
                           (0, 9, 1, False, 1), (7, 10, 0, True, 0))]
        result = engine._render(rows)
        self.assertEqual((result[0], result[1], result[3]), ((14, 3), (32, 3), (20, 7)))
        self.assertIsInstance(result[2], ValueError)
        self.assertEqual([(e["batch"], e["graph_batch"]) for e in events], [(2, 4), (1, None)])
        self.assertTrue(events[-1]["fallback"])
        self.assertEqual(engine.execution_counts(reset=True)["flow"], {"fp32/32/4/2": 1, "fp32/0/1/1": 1})
        self.assertEqual(engine.execution_counts()["flow"], {})
        with patch.object(flow, "solve", side_effect=ValueError("failed oversize row")):
            result = engine._render(rows)
        self.assertEqual((result[0], result[3]), ((14, 3), (20, 7)))
        self.assertIsInstance(result[1], ValueError)
        with patch.object(engine.flow_graphs[1], "solve_many", side_effect=ValueError("private text")):
            result = engine._render(rows)
        self.assertEqual(result[1], (32, 3))
        self.assertIsInstance(result[0], RuntimeError)
        self.assertIsNot(result[0], result[3])
        self.assertNotIn("private", str(result[0]))

    def test_ras_keeps_ties_and_random_draws(self):
        from models.cosyvoice2.llm import EOS, sample

        def original(logits, history, generator, suppress_eos):
            scores = logits.float().log_softmax(0)
            if suppress_eos:
                scores[EOS] = -torch.inf
            probs, order = scores.softmax(0).sort(descending=True, stable=True)
            length = min(25, 1 + int((probs[:25].cumsum(0) < .8).sum()))
            idx = int(probs[:length].multinomial(1, True, generator=generator))
            token = int(order[idx])
            if token in history[-10:]:
                scores[token] = -torch.inf
                token = int(scores.softmax(0).multinomial(1, True, generator=generator))
            return token

        data = torch.randn(128, EOS+3, generator=torch.Generator().manual_seed(7)) * 2
        data[:8] = 0
        data[8:16, ::3] = 20
        data[16:30, 0] = 50
        data[30:40, EOS] = 30
        data[40:56, 61:87] = 40  # tie straddling the candidate limit
        data[56:72, 50:195:13] = 30  # an entire tie fits above the 26th rank
        data[72:80, :24] = 20
        data[72:80, 1::31] = 19  # a tie below the sampled group
        for dtype in (torch.float32, torch.bfloat16, torch.half):
            a, b = [torch.Generator().manual_seed(17) for _ in range(2)]
            history = []
            for i, logits in enumerate(data.to(dtype)):
                expected = original(logits, history, a, i % 2 == 0)
                self.assertEqual(sample(logits, history, b, suppress_eos=i % 2 == 0), expected)
                history.append(expected)
            self.assertTrue(torch.equal(a.get_state(), b.get_state()))
        with self.assertRaises(RuntimeError):
            sample(torch.full_like(logits, torch.nan), [], b)

    def test_streaming_overlap_preserves_gain_and_both_endpoints(self):
        from models.cosyvoice2.engine import Engine, _Audio, SAMPLES, _overlap_window
        engine = Engine.__new__(Engine)
        engine.fade = _overlap_window()
        up, down = engine.fade.chunk(2)
        self.assertTrue(torch.equal(up + down, torch.ones_like(up)))
        self.assertTrue((up[1:] >= up[:-1]).all())
        old = torch.full((1, SAMPLES), 0.99)
        job = _Audio([], 0, True, (), None, (None, None, old), 1.0)
        new = torch.full((1, SAMPLES + 1), 0.99)
        same, _ = engine._finish_audio(None, new.clone(), None, job)
        torch.testing.assert_close(same, new, rtol=0, atol=1e-7)
        joined, _ = engine._finish_audio(None, -new, None, job)
        self.assertEqual(joined[0, 0].item(), old[0, 0].item())
        self.assertEqual(joined[0, -2].item(), joined[0, -1].item())
        self.assertLessEqual(joined.abs().max().item(), old.max().item())

    def test_offline_vocoder_owns_graph_output_and_keeps_row_errors_local(self):
        from contextlib import nullcontext
        from models.cosyvoice2.engine import Engine

        engine = Engine.__new__(Engine)
        engine.acoustic_stream = object()
        ordering = []
        ready = threading.Event()
        event = SimpleNamespace(record=lambda stream: ordering.append(stream))
        stage = SimpleNamespace(wait_event=lambda e: ordering.append(e),
                                synchronize=lambda: ordering.append("synced"))
        engine._vocoder_stream = stage
        npu = SimpleNamespace(Event=lambda: event, stream=lambda _: nullcontext())

        def vocode(rows, mels, results):
            if not ready.wait(5):
                raise TimeoutError()
            for (i, _, _), mel in zip(rows, mels):
                results[i] = mel.item() if i == 2 else ValueError("bad row")

        engine._vocode_group = vocode
        borrowed = torch.tensor([3., 7.])
        output = [None, "another group", None]
        with patch.object(torch, "npu", npu, create=True), ThreadPoolExecutor(1) as pool:
            engine._vocoder_pool = pool
            engine._submit_vocoder([(2, None, None), (0, None, None)], borrowed, output)
            borrowed.zero_()
            ready.set()
            self.assertEqual(output[2].resolve(), 3.)
            self.assertRaisesRegex(ValueError, "bad row", output[0].resolve)
            self.assertEqual(output[1], "another group")
            self.assertEqual(ordering, [engine.acoustic_stream, event, "synced"])
            self.assertRaisesRegex(Unsupported, "stream=False", next, engine.run(None, stream=True))

    def test_async_vocoder_draws_follow_each_stream(self):
        from models.cosyvoice2.engine import _Audio, HOP, OVERLAP
        from models.cosyvoice2.hift import HiFT
        generators = [torch.Generator().manual_seed(i) for i in range(3)]
        reference = [torch.Generator().manual_seed(i) for i in range(3)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for length, offset, final in [(25, 0, False), (75, 22, False), (83, 72, True)]:
                previous = (None,) if offset else None
                jobs = [_Audio(list(range(length)), offset, final, (), g, previous, 1.)
                        for g in generators]
                pending = [row.start_noise(pool) for row in jobs]
                frames = (length - offset - (0 if final else 3)) * 2 + (OVERLAP if offset else 0)
                for i in (2, 0, 1):
                    expected = HiFT._noise(1, frames * HOP, reference[i])
                    actual = HiFT._noise(1, frames * HOP, pending[i].rng)
                    self.assertTrue(torch.equal(expected, actual))
                    self.assertTrue(torch.equal(generators[i].get_state(), reference[i].get_state()))
            self.assertIs(replace(jobs[0], speed=1.1).start_noise(pool).rng, generators[0])
            self.assertIs(replace(jobs[0], prefix=list(range(500))).start_noise(pool).rng, generators[0])

    def test_vocoder_rng_overlap_and_row_storage(self):
        from models.cosyvoice2.engine import Engine, _Audio, SAMPLES, HOP, OVERLAP
        from models.cosyvoice2.hift import HiFT
        rng = torch.Generator().manual_seed(9)
        reference = torch.Generator().manual_seed(9)
        for n in (350, 2400, 181):
            torch.rand(1, 9, generator=reference)
            noise = torch.empty(1, 9, n).transpose(1, 2).normal_(generator=reference)
            torch.randn((1, n, 1), generator=reference)
            self.assertTrue(torch.equal(noise, HiFT._noise(1, n, rng)))
            self.assertTrue(torch.equal(reference.get_state(), rng.get_state()))
        engine = Engine.__new__(Engine)
        engine.trace = None
        engine._record = lambda *args: None
        engine.fade = torch.cat((torch.ones(SAMPLES), torch.zeros(SAMPLES)))
        batches = []

        def hift(mel, rng, prev):
            batches.append(tuple(mel.shape))
            x = mel[:, 0].repeat_interleave(HOP, -1)
            return x, x[:, None]

        engine.hift = hift
        prev = (torch.full((1, 80, OVERLAP), 9.), torch.zeros(1, 1, SAMPLES), torch.zeros(1, SAMPLES))
        rows = [_Audio([], 0, done, (), None, state, 1.) for done, state in
                [(True, None), (False, None), (True, prev), (False, None)]]
        mels = [torch.full((1, 80, m), float(i)) for i, m in enumerate([14, 20, 12, 20])]
        output = [None] * 4
        engine._vocode_group([(i, j, None) for i, j in enumerate(rows)], mels, output)
        self.assertEqual(batches, [(1, 80, 14), (3, 80, 20)])
        audio = [a for a, _ in output]
        self.assertEqual([a.numel() // HOP for a in audio], [14, 12, 20, 12])
        self.assertEqual(len({a.untyped_storage().data_ptr() for a in audio}), 4)
        self.assertTrue(torch.all(audio[2][:, :SAMPLES] == 9))
        self.assertTrue(torch.all(audio[2][:, SAMPLES:] == 2))
        self.assertIsNone(output[0][1])
        for i in (1, 3):
            self.assertTrue(all(torch.all(t == i) for t in output[i][1]))

    def test_qwen_row_failure(self):
        from models.cosyvoice2.llm import EOS
        model, _, _, rng = self._model()
        rows = [([1], [], [], rng), ([1, 2], [], [], rng)]
        with patch("models.cosyvoice2.llm.sample", side_effect=[RuntimeError("invalid logits"), 1, 2, EOS]):
            result = list(model.generate(rows))
        self.assertIsInstance(result[0][0], RuntimeError)
        self.assertEqual([row[1] for row in result], [1, 2])
        with patch("models.cosyvoice2.llm.sample", return_value=1):
            steps = list(model.generate(rows[:1]))
            self.assertEqual(len(steps), 21)
            self.assertIsInstance(steps[-1][0], RuntimeError)


if __name__ == "__main__":
    unittest.main(verbosity=2)
