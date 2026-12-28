"""Adversarial tests for a pinned optimization directory, without allocating an accelerator."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    idx = sys.argv.index("--stage")
    ROOT = Path(sys.argv[idx+1]).resolve(strict=True) / "app"
    del sys.argv[idx:idx+2]
sys.path.insert(0, str(ROOT))

from core.graph import fingerprint
from models.cosyvoice2 import optimization, tuning
from sdk import cosyvoice2, open_cosyvoice2


INV = SimpleNamespace(model_id="cv2-" + "9"*64, root=ROOT)
NPU = dict(device="npu:0", precision="bf16", baseline="fused", hardware="a"*64, runtime="b"*64)
POLICY = dict(corpus="e"*64, rows=1, workers=1, stream=True, buffer_ms=120, warmup=1, repeat=2,
              allow_approximate=True, limits=tuning.LIMITS, timeout_s=20.)


def put(path, value):
    data = json.dumps(value).encode() if not isinstance(value, bytes) else value
    path.write_bytes(data)
    return sha256(data).hexdigest()


def trial(cfg, signal_ms):
    paths = dict(decode={"1": 2}, flow={"fp32/0/1/1": 2}, hift={"1": 2})
    if cfg["w8a8"]:
        paths["w8a8"] = dict(layers=list(range(24)), projections=96, calibration_sha256=cfg["calibration_sha256"])
    stats = dict(load_ms=5., warmup_ms=15., wall_s=2., audio_s=4., trimmed_s=3.5, active_s=3.,
                 effective_s=2.9, ttfa_p95_ms=250., signal_p95_ms=signal_ms, stall_max_ms=0., stalled=0,
                 voice_min=.99, mel_min=.93, duration_delta=.03, pause_growth_ms=1., rms_delta_db=.1,
                 clip_fraction=0., peak_in_flight=1, routes=paths)
    return dict(options=cfg, failed=None, attempted=2, completed=2, evidence=stats)


class StopBeforeAllocation(Exception):
    pass


class Replay(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = Path(td.name).resolve()
        self.voice = "a"*64
        self.voices = {"one": object()}
        self.pack = self.path / "voices.safetensors"
        self.read = lambda inv, path, sha256: self._pack(inv, path, sha256)
        self.opts = {}
        self.table = {}
        stubs = {
            "models.cosyvoice2.engine": SimpleNamespace(Engine=self._engine, base_format_selected=lambda: True),
            "models.cosyvoice2.frontend": SimpleNamespace(Prompt=SimpleNamespace(from_table=lambda row: row)),
            "models.cosyvoice2.weights": SimpleNamespace(load_speakers=lambda inv: self.table),
            "models.cosyvoice2.voice_pack": SimpleNamespace(read_pack=self.read),
        }
        for ctx in (patch.dict(sys.modules, stubs), patch.object(cosyvoice2, "inspect_model", return_value=INV),
                    patch.object(tuning, "target_for", return_value=NPU)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.scales = self.path / "calibration.safetensors"
        pin = put(self.scales, b"calibration")
        self.control, self.test = tuning.candidates(NPU, 1, True, [dict(w8a8=True)], calibration_sha256=pin)
        self.receipt = self.path / "optimization.json"
        self.tuned = self.path / "tuning.json"
        self.doc = dict(schema=optimization.SCHEMA, status="selected", input_id=INV.model_id,
                        model_id=INV.model_id, bundled_model=False, format="sdk", analysis={}, wall_s=1.,
                        npu_base_format=True, target=NPU, calibration={"sha256": pin},
                        quality_approved=False, production_approved=False, voice_pack_sha256=self.voice)
        self.select()

    def _pack(self, inv, path, pin):
        self.assertIs(inv, INV)
        self.assertEqual(path, self.pack)
        self.assertEqual(pin, self.voice)
        return self.voices

    def _engine(self, inv, **kw):
        self.assertIs(inv, INV)
        self.opts = kw
        raise StopBeforeAllocation

    def select(self, signal=300.):
        rows = [trial(self.control, 400.), trial(self.test, signal)]
        self.plan = tuning.make_plan(INV, NPU, POLICY, rows)
        choice = self.plan["selected"]
        self.doc.update(tuning_sha256=put(self.tuned, self.plan), selected=choice, options=rows[choice]["options"])
        self.pin = put(self.receipt, self.doc)

    def read_bundle(self, **changes):
        return optimization.load_optimization(self.path, INV, device="npu:0",
                                              sha256=put(self.receipt, dict(self.doc, **changes)))

    def sdk(self, **changes):
        kw = dict(optimization=self.path, optimization_sha256=self.pin, device="npu:0")
        return open_cosyvoice2(ROOT, **dict(kw, **changes))

    def test_measured_w8a8_only(self):
        self.assertEqual(self.read_bundle(), (self.test, self.voices, self.scales))
        self.assertRaises(StopBeforeAllocation, self.sdk)
        self.assertEqual(self.opts["calibration"], self.scales)
        self.assertEqual({k: self.opts[k] for k in self.test}, self.test)
        self.select(signal=500.)
        self.assertEqual(self.read_bundle(), (self.control, self.voices, None))
        self.assertRaises(StopBeforeAllocation, self.sdk)
        self.assertIsNone(self.opts["calibration"])
        self.assertFalse(self.opts["w8a8"])
        self.assertEqual(self.read_bundle(voice_pack_sha256=None)[1], {})
        put(self.scales, b"changed")
        self.assertRaises(ValueError, self.read_bundle)

    def test_fields_and_other_model(self):
        for change in (dict(selected=True), dict(selected=0), dict(status="no_candidate"), dict(schema="unknown"),
                       dict(quality_approved=True), dict(production_approved=0), dict(model_id="cv2-"+"3"*64),
                       dict(options=self.control), dict(options=dict(self.test, w8a8=1)), dict(tuning_sha256=None),
                       dict(npu_base_format=False), dict(calibration=None), dict(calibration={"sha256": "0"*64}),
                       dict(voice_pack_sha256=""), dict(target=dict(NPU, device="cpu")), dict(path="unexpected")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read_bundle(**change)

    def test_untrusted_receipt_or_path(self):
        other = self.path / "sibling"
        other.symlink_to(self.path)
        for change in (dict(optimization=None), dict(optimization_sha256=None), dict(optimization_sha256="0"*64),
                       dict(optimization=other), dict(tuning=self.tuned), dict(tuning_sha256="1"*64),
                       dict(calibration=self.scales), dict(calibration_sha256="1"*64), dict(profile="fused"),
                       dict(w8a8=True), dict(skip_layers=[1]), dict(continuous=True), dict(flow_encoder_graph=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.sdk(**change)
        data = self.receipt.read_bytes()
        self.receipt.write_bytes(data + b" ")
        self.assertRaises(ValueError, self.sdk)
        self.pin = put(self.receipt, b'{"status":"selected",' + data[1:])
        self.assertRaises(ValueError, self.sdk)
        for path in (self.receipt, self.tuned, self.scales):
            self.select()
            self.scales.write_bytes(b"calibration")
            saved = self.path / "original"
            path.rename(saved)
            path.symlink_to(saved)
            self.assertRaises(ValueError, self.sdk)
            path.unlink()
            saved.rename(path)

    def test_recompute_winner_before_engine(self):
        bad = deepcopy(self.plan)
        bad["results"][1]["evidence"]["voice_min"] = .1
        bad.pop("digest")
        bad["digest"] = fingerprint(bad)
        self.assertRaises(ValueError, self.read_bundle, tuning_sha256=put(self.tuned, bad))
        self.select()
        put(self.tuned, self.plan | {"selected": 0})
        self.assertRaises(ValueError, self.sdk)
        self.select()
        with patch.object(tuning, "target_for", return_value=dict(NPU, runtime="0"*64)):
            self.assertRaises(ValueError, self.sdk)
        self.table.update(one=object())
        self.assertRaises(ValueError, self.sdk)
        self.assertFalse(self.opts)

    def test_cli_rejects_shadowed_voice_input(self):
        for command, extra in (("serve", []), ("batch", ["--requests", "a", "--output-dir", "b"]),
                               ("speak", ["--voice", "a", "--text", "b", "--output", "c"])):
            for name in ("--voices", "--voice-pack"):
                args = ["cli", command, "--model-dir", "d", "--optimization", str(self.path),
                        "--optimization-sha256", self.pin, name, "v"] + extra
                with patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "voice registry"):
                    cosyvoice2.main()


if __name__ == "__main__":
    unittest.main()
