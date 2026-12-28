"""CPU numerics and an opt-in synthetic Ascend graph replay check for W8A8."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--stage", type=Path)
parser.add_argument("--model-dir", type=Path, help="optional real CPU fixed-token evaluation")
parser.add_argument("--calibration", type=Path)
parser.add_argument("--skip-layers", nargs="+", type=int, default=[])
parser.add_argument("--device", default="cpu")
parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
opts, extra = parser.parse_known_args()
if opts.model_dir and opts.device != "cpu":
    parser.error("--model-dir is for the CPU reference evaluation only")
if (opts.calibration or opts.skip_layers) and not opts.model_dir:
    parser.error("--calibration and --skip-layers require --model-dir")
sys.argv[1:] = extra
sys.path.insert(0, str(ROOT if opts.stage is None else opts.stage.resolve(strict=True) / "app"))

try:
    import torch
except ImportError:
    if opts.device != "cpu" or opts.model_dir:
        raise
    torch = None

if torch is not None:
    from core.runtime import Unsupported
    from models.cosyvoice2.quantization import (
        DTYPES, W8A8Linear, apply_w8a8, calibration_bytes, projections, read_calibration,
    )


def tiny():
    torch.manual_seed(751)
    lm = torch.nn.Module()
    lm.owner = object()
    layers = []
    for _ in range(3):
        layer = torch.nn.Module()
        layer.qkv = torch.nn.Linear(32, 48)
        layer.ff = torch.nn.Linear(32, 64, bias=False)
        layer.down = torch.nn.Linear(64, 32, bias=False)
        layer.out = torch.nn.Linear(32, 32, bias=False)
        layers.append(layer)
    lm.layers = torch.nn.ModuleList(layers)
    return lm.eval()


def scales(lm):
    return {k: torch.ones(op.in_features) * (1/2 if k.endswith("ff") else 1.)
            for k, op in projections(lm)}


@unittest.skipUnless(torch, "requires PyTorch")
class QuantTests(unittest.TestCase):
    def setUp(self):
        self.inv = SimpleNamespace(model_id="cv2-unit")
        self.lm = tiny()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.safetensors"

    def write(self):
        self.path.write_bytes(calibration_bytes(self.lm, self.inv, "bf16", scales(self.lm),
                                                corpus_id="7" * 64, rows=2, tokens=20))
        return dict(calibration=self.path, precision="bf16", simulate=True)

    def test_integer_math(self):
        for dtype in DTYPES.values():
            model = self.lm.layers[1].qkv
            with torch.no_grad():
                model.weight[2].zero_()
            gain = torch.linspace(-2, 2, 32).round().exp2()
            layer = W8A8Linear(model, dtype, gain=gain, simulate=True)
            expected_scale = layer.scale.clone()
            layer.to(dtype=dtype)
            self.assertEqual(layer.weight.dtype, torch.int8)
            self.assertEqual(layer.scale.dtype, torch.float32)
            self.assertTrue(torch.equal(layer.scale, expected_scale))
            self.assertEqual(layer.scale[2], 1.)
            x = torch.randn(2, 3, 32, dtype=dtype).transpose(0, 1)
            x[1, 0].zero_()
            y = layer(x)
            z = x.flatten(0, 1).float() * gain
            scale = z.abs().amax(1, keepdim=True) / 127
            scale[scale == 0] = 1
            a = (z / scale).round().int()
            w = (model.weight / gain / layer.scale[:, None]).round().int()
            expected = ((a @ w.t()).float() * layer.scale * scale).to(dtype) + model.bias.to(dtype)
            self.assertTrue(torch.equal(y, expected.view_as(y)))
            self.assertTrue(torch.isfinite(y).all())
            baseline = model(x.float())
            self.assertLess(float((y.float()-baseline).detach().norm() / baseline.detach().norm()), .06)
            torch.testing.assert_close(layer(x[:1, :1]), y[:1, :1])

    def test_explicit_execution(self):
        from core.graph import Slots
        old = self.lm.owner
        slots, previous = Slots(), torch.zeros(1)
        binding = slots.claim(old, previous)
        native = W8A8Linear(self.lm.layers[0].qkv, torch.bfloat16)
        with self.assertRaises(Unsupported):
            native(torch.ones(1, 32, dtype=torch.bfloat16))
        for skip in ((0, 1, 2), (3,), (1, 1), (-1,), (False,), "1"):
            with self.assertRaises(ValueError):
                apply_w8a8(self.lm, self.inv, precision="bf16", simulate=True, skip_layers=skip)
        with self.assertRaises(Unsupported):
            apply_w8a8(self.lm, self.inv, precision="fp32", simulate=True)
        self.assertEqual(len(list(projections(self.lm))), 12)
        slots.verify(self.lm.owner, previous, binding)
        id1 = apply_w8a8(self.lm, self.inv, precision="bf16", simulate=True, skip_layers=(1,))
        with self.assertRaises(ValueError):
            slots.verify(self.lm.owner, previous, binding)
        self.assertIsInstance(self.lm.layers[1].out, torch.nn.Linear)
        self.assertIsInstance(self.lm.layers[0].out, W8A8Linear)
        self.assertEqual(sum(isinstance(m, W8A8Linear) for m in self.lm.modules()), 8)
        self.assertNotEqual(id1, apply_w8a8(tiny(), self.inv, precision="bf16", simulate=True))
        with self.assertRaises(ValueError):
            apply_w8a8(self.lm, self.inv, precision="bf16", simulate=True)

    def test_calibration(self):
        config = self.write()
        gain, digest = read_calibration(self.lm, self.inv, "bf16", self.path)
        self.assertEqual(len(digest), 64)
        self.assertTrue(torch.equal(gain["2.ff"], scales(self.lm)["2.ff"]))
        calibrated = apply_w8a8(self.lm, self.inv, **config)
        self.assertIsNotNone(self.lm.layers[0].ff.gain)
        self.assertIsNone(self.lm.layers[0].out.gain)
        self.assertEqual(apply_w8a8(tiny(), self.inv, **config), calibrated)
        self.assertNotEqual(apply_w8a8(tiny(), self.inv, precision="bf16", simulate=True), calibrated)

    def test_identity_and_validation(self):
        config = self.write()
        with self.assertRaises(ValueError):
            apply_w8a8(self.lm, self.inv, **config, expected_sha256="0" * 64)
        with self.assertRaises(ValueError):
            apply_w8a8(self.lm, SimpleNamespace(model_id="different"), **config)
        with self.assertRaises(ValueError):
            apply_w8a8(self.lm, self.inv, **dict(config, precision="fp16"))
        changed = tiny()
        with torch.no_grad():
            changed.layers[1].down.weight[0, 0] += .125
        with self.assertRaises(ValueError):
            apply_w8a8(changed, self.inv, **config)
        raw = self.path.read_bytes()
        for data in (b"x", b"z"*64, raw[:-1], raw[:-4]+bytes(4), raw.replace(b"cv2-unit", b"cv2-test")):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                apply_w8a8(self.lm, self.inv, **config)
        self.assertEqual(len(list(projections(self.lm))), 12)
        for value in (float("nan"), 0., .9, 128.):
            gains = scales(self.lm)
            gains["1.ff"][0] = value
            with self.assertRaises(ValueError):
                calibration_bytes(self.lm, self.inv, "bf16", gains, corpus_id="0"*64, rows=1, tokens=3)

    @unittest.skipIf(opts.stage, "CPU calibration builder tested with source checkout")
    def test_gain_fit(self):
        from tools.cv2_calibrate import Observation, fit, gain_for
        observations = {}
        for key, layer in projections(self.lm):
            obs = Observation(8)
            values = torch.randn(5, 8, layer.in_features)
            values[..., 0] *= 40
            obs(layer, (values[:2],))
            obs(layer, (values[2:],))
            self.assertEqual(obs.count, 40)
            self.assertEqual(obs.values.shape, (8, layer.in_features))
            torch.testing.assert_close(obs.peak, values.abs().amax((0, 1)))
            observations[key] = obs
        fitted, result = fit(self.lm, observations, "bf16", "auto")
        self.assertLessEqual(result["selected_relative_l2"], result["unit_relative_l2"])
        self.assertEqual(len(fitted), 12)
        self.assertEqual(sum(result["choices"].values()), 12)
        self.assertLess(result["choices"].get("unit", 0), 12)
        z = torch.zeros(3)
        torch.testing.assert_close(gain_for(z, z, .5), torch.ones(3))

    @unittest.skipIf(opts.stage, "CPU calibration builder tested with source checkout")
    def test_corpus(self):
        from tools.cv2_calibrate import examples
        corpus = self.path.with_suffix(".jsonl")
        corpus.write_text('{"text":"ok"}\n', encoding="utf-8")
        self.assertEqual(examples(corpus), [{"text": "ok", "seed": 0, "text_frontend": True}])
        for raw in ('{}', '{"text":""}', '{"text":"a","text":"b"}', '{"text":"a","seed":true}',
                    '{"text":"a","prompt_wav":"x"}', '{"text":"a","prompt_text":"a","prompt_wav":"../bad"}',
                    '{"text":"b","unexpected":1}', '{"text":"b","instruct_text":""}'):
            corpus.write_text(raw + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                examples(corpus)

    @unittest.skipUnless(opts.model_dir, "specify --model-dir for a real, fixed-token CPU evaluation")
    def test_real_projections(self):
        from models.cosyvoice2.inventory import inspect_model
        from models.cosyvoice2.weights import load_state
        from models.cosyvoice2.llm import Qwen, EOS
        from models.cosyvoice2.text import Text

        inv = inspect_model(opts.model_dir)
        tokenizer = Text(inv)
        sentences = ("雨过天晴，我们出去散步吧。", "A quiet morning in the city.",
                     "今日は公園に行きます。", "우리 함께 산책해요.")
        entries = [next(tokenizer.segments(sentence)) for sentence in sentences]

        def replay(model, ids, forced):
            cache = model.cache(len(ids)+20)
            x = model.prefix(ids, [], []).unsqueeze(0)
            logs, tokens = [], []
            for i in range(17):
                logits = model(x, cache).float()
                self.assertTrue(torch.isfinite(logits).all())
                logs.append(logits)
                token = int(logits[0, :EOS].argmax()) if forced is None else forced[i]
                tokens.append(token)
                x = model.speech.weight[token:token+1].unsqueeze(0)
            return torch.cat(logs), tokens

        with torch.inference_mode():
            lm = Qwen({k: v.float() for k, v in load_state(inv, "llm").items()}).eval()
            full = [replay(lm, ids, None) for ids in entries]
            source = torch.cat([r[0] for r in full])
            qid = apply_w8a8(lm, inv, precision=opts.precision, calibration=opts.calibration,
                             skip_layers=opts.skip_layers, simulate=True)
            candidate = torch.cat([replay(lm, ids, row[1])[0] for ids, row in zip(entries, full)])
            error = candidate - source
            probs = source.log_softmax(-1)
            kl = (probs.exp() * (probs - candidate.log_softmax(-1))).sum(-1)
            report = dict(model_id=inv.model_id, execution="cpu_integer_simulation", quantization_id=qid,
                          precision=opts.precision, skip_layers=opts.skip_layers, clips=len(full),
                          scored_steps=len(source), agreement=int((candidate.argmax(1) == source.argmax(1)).sum()),
                          mean_kl_nats=float(kl.mean()), relative_l2=float(error.norm()/source.norm()),
                          max_absolute=float(error.abs().max()))
            print(json.dumps(report, allow_nan=False))
            inv.verify()

    @unittest.skipIf(opts.device == "cpu", "specify --device npu:0 to test native W8A8")
    def test_device_graph(self):
        import torch_npu
        device = torch.device(opts.device)
        torch.npu.set_device(device)
        dtype = DTYPES[opts.precision]
        stream = torch.npu.Stream(device=device)
        rng = torch.Generator().manual_seed(167)
        with torch.inference_mode(), torch.npu.stream(stream):
            for cols, rows, bias in ((896, 1152, True), (896, 896, False), (896, 9728, False), (4864, 896, False)):
                linear = torch.nn.Linear(cols, rows, bias=bias).eval()
                gain = torch.randint(-2, 3, (cols,), generator=rng).float().exp2() if cols == 896 else None
                cpu = W8A8Linear(linear, dtype, gain=gain, simulate=True)
                native = W8A8Linear(linear, dtype, gain=gain).to(device=device, dtype=dtype)
                for shape in ((1, 1, cols), (2, 5, cols)):
                    x = torch.randn(shape, generator=rng).to(dtype)
                    static = x.to(device)
                    native(static)
                    stream.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        out = native(static)
                    try:
                        for values in (x, x.flip(-1), torch.zeros_like(x)):
                            static.copy_(values)
                            graph.replay()
                            actual = out.cpu()
                            eager = native(static).cpu()
                            expected = cpu(values)
                            self.assertEqual(actual.dtype, dtype)
                            self.assertTrue(torch.isfinite(actual).all())
                            self.assertTrue(torch.equal(actual, eager))
                            self.assertLess(float((actual.float()-expected.float()).norm()
                                                  / expected.float().norm().clamp_min(1e-6)), .015)
                    finally:
                        stream.synchronize()
                        graph.reset()


if __name__ == "__main__":
    unittest.main(verbosity=2)
