"""Exercise the projection probe on small CPU-only TDT and RNN-T exports."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, SkipTest, main, mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import parakeet_joint as probe


class Projection(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import numpy  # noqa: F401
        except ImportError:
            raise SkipTest("requires CPU PyTorch and NumPy")
        cls.t = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_zero_scale_and_integer_oracle(self):
        t = self.t
        x = t.tensor([[0, 0, 0], [0, 127, 1], [-1, 1, 0]], dtype=t.float16)
        w = t.tensor([[1, 1, 0], [0, 0, 0], [0, 4, -2], [5, 0, 2]], dtype=x.dtype)
        bias = t.tensor([1, -2, 3, -4], dtype=x.dtype)
        qx, sx = probe.quant(t, x)
        qw, sw = probe.quant(t, w)
        self.assertEqual((sx[0].item(), sw[1].item()), (1., 1.))
        expected = ((qx.int() @ qw.int().T).float() * sw * sx[:, None]).half() + bias
        self.assertTrue(t.equal(expected, probe.cpu_dynamic(t, x, qw, sw, bias)))

    def test_different_heads_and_inputs_without_device_timings(self):
        with mock.patch.object(sys, "path", [str(ROOT / "tests"), *sys.path]):
            from test_parakeet_hf import _example, _save
        t = self.t
        for kind in ("tdt", "rnnt"):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                model = root / "model"
                model.mkdir()
                _save(model, *_example(t, kind, classes=9, layers=2), shards=2)
                x = t.randn(2, 8, 8, generator=t.Generator().manual_seed(177))
                t.save(dict(x=x, lengths=t.tensor([8, 3])), root / "encoded.pt")
                for encoded in (False, True):
                    argv = ["parakeet_joint.py", "--stage", str(ROOT), "--device", "cpu", "--model", str(model),
                            "--unroll", "3", "--rows", "1,3,8"]
                    if encoded:
                        argv.extend(["--encoded", str(root / "encoded.pt")])
                    output = StringIO()
                    with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "path", list(sys.path)), \
                            redirect_stdout(output):
                        self.assertEqual(probe.main(), 0)
                    records = [json.loads(line) for line in output.getvalue().splitlines()]
                    self.assertEqual(records[0]["head"], kind)
                    self.assertEqual(records[0]["input"]["mode"], "active_rows_cpu_fp32" if encoded else "synthetic")
                    self.assertEqual(records[-1], dict(kind="summary", completed=30, failed=0, graph=False))
                    keys = set()
                    for row in records[1:-1]:
                        self.assertEqual(row["kind"], "case")
                        self.assertNotIn("median_us", row)
                        self.assertEqual(row["vs_fp16"]["rows"], row["rows"] * 3)
                        if row["variant"] == "fp16" and row["layout"] == "native":
                            self.assertEqual(row["vs_fp16"]["changed_elements"], 0)
                        keys.add((row["rows"], row["variant"], row["columns"], row["layout"]))
                    self.assertEqual(len(keys), 30)


if __name__ == "__main__":
    main()
