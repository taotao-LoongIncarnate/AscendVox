"""Small CPU checks for the actual two-resolution encoder and its padded replay ABI."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index+1]).resolve(strict=True) / "app"
    del sys.argv[index:index+2]
sys.path.insert(0, str(ROOT))

try:
    import torch
    from torch import nn
except ImportError:
    torch = None


def fixture():
    from models.cosyvoice2.flow import Flow, EncoderBlock, TokenEncoder, positions
    def make(cls):
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        return obj

    def block():
        op = make(EncoderBlock)
        op.norm = nn.LayerNorm(512)
        op.qkv, op.pos, op.out = nn.Linear(512, 1536), nn.Linear(512, 512, False), nn.Linear(512, 512)
        for k in ("u", "v"):
            op.register_buffer(k, torch.randn(8, 64))
        op.ff = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 64), nn.SiLU(), nn.Linear(64, 512))
        return op

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        enc = make(TokenEncoder)
        enc.embed = nn.Embedding(128, 512)
        enc.register_buffer("relative", positions(128, enc.embed.weight))
        enc.look = nn.Conv1d(512, 512, 4)
        enc.causal = nn.Conv1d(512, 512, 3)
        enc.up = nn.Conv1d(512, 512, 5)
        enc.pre = nn.ModuleList(nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512)) for _ in range(2))
        enc.stacks = nn.ModuleList(nn.ModuleList([block(), block()]) for _ in range(2))
        enc.out = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 80))
        flow = make(Flow)
        flow.chunk_size = 5
        flow.encoder = enc
        flow.speaker = nn.Linear(192, 80)
        flow.register_buffer("noise", torch.randn(1, 80, 256))
        return flow.eval()


@unittest.skipUnless(torch, "requires PyTorch")
class PaddedEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from models.cosyvoice2.encoder_graph import graph_encoder
        cls.old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.flow = fixture()
        cls.weights = graph_encoder(cls.flow, 67)
        gen = torch.Generator().manual_seed(302)
        def inputs(p, n, final):
            def tokens(m):
                return torch.randint(0, 128, (1, m), generator=gen, dtype=torch.int32)
            return (tokens(n), tokens(p), torch.randn(1, p*2, 80, generator=gen),
                    torch.randn(1, 192, generator=gen), final)
        # Includes the exact limit, more and fewer than a chunk, one frame
        # pair, no speaker tokens, a partial last chunk and real lookahead.
        cls.rows = [inputs(4, 12, True), inputs(7, 12, False), inputs(0, 1, True),
                    inputs(2, 6, False), inputs(3, 10, False), inputs(11, 22, True)]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old)

    def slot(self, extent=33, width=4):
        from models.cosyvoice2.encoder_graph import EncoderGraph
        slot = EncoderGraph(self.flow, self.weights, extent, width)
        self.addCleanup(slot.close)
        return slot

    def assert_row(self, result, ref):
        for a, b in zip(result, ref, strict=True):
            if b is None:
                self.assertIsNone(a)
            elif b.dtype == torch.bool:
                self.assertTrue(torch.equal(a, b))
            else:
                torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)

    def test_mixed_and_reordered_match_original(self):
        with torch.inference_mode():
            ref = [self.flow.prepare(*row[:-1], final=row[-1]) for row in self.rows]
        slots = [self.slot(), self.slot(67)]
        retained = []
        for ids in ((0, 1, 2, 3), (1,), (3, 2), (4, 0, 3), (3, 4, 1, 0), (5, 1, 2, 4)):
            for slot in slots:
                if 5 in ids and slot.length < 33:
                    continue
                rows = [self.rows[i] for i in ids]
                result = slot.prepare_many(self.flow, rows)
                self.assertEqual(len(result), len(ids))
                retained.extend(zip(result, ids))
        # All slots have been overwritten before any comparison.
        for row, i in retained:
            self.assert_row(row, ref[i])
        self.assert_row(self.slot(32, 1).prepare_many(self.flow, [self.rows[0]])[0], ref[0])

    def test_frontier_uses_three_future_embeddings(self):
        slot = self.slot()
        a = self.rows[1]
        first = slot.prepare_many(self.flow, [a])[0]
        for pos in (-1, -2, -3):
            tokens = a[0].clone()
            tokens[0, pos] = (tokens[0, pos] + 1) % 128
            second = slot.prepare_many(self.flow, [(tokens, *a[1:])])[0]
            self.assertFalse(torch.equal(first[1], second[1]))
            self.assertTrue(torch.equal(first[2], second[2]))

    def test_binding_empty_tail_and_recovery(self):
        from models.cosyvoice2.encoder_graph import EncoderGraph
        slot = self.slot()
        other = fixture()
        self.assertRaises(ValueError, EncoderGraph, other, self.weights, 32, 1)
        self.assertRaises(ValueError, EncoderGraph, self.flow, self.weights, 68, 1)
        self.assertRaises(ValueError, slot.prepare_many, other, self.rows[:1])
        self.assertRaises(ValueError, slot.capture, None)
        row = self.rows[3]
        for rows in ([], self.rows, [self.rows[5]], [(row[0][:, :3], *row[1:])],
                     [self.rows[1], (row[0], row[1], row[2][:, 1:], *row[3:])]):
            self.assertRaises(ValueError, slot.prepare_many, self.flow, rows)
        with torch.inference_mode():
            expected = self.flow.prepare(*row[:-1], final=False)
        self.assert_row(slot.prepare_many(self.flow, [row])[0], expected)
        slot.close()
        self.assertRaises(ValueError, slot.prepare_many, self.flow, [row])

    def test_device_probe_rejects_invalid_solo_and_metric(self):
        from test_cv2_device import compare
        x = torch.ones(2, 8)
        self.assertEqual(compare(x, x, x)[:3], (0., 0., 0.))
        for invalid in (torch.full_like(x, float("nan")), torch.full_like(x, float("inf")),
                        x[:1], torch.full_like(x, 1e30)):
            for i in range(3):
                args = [x, x, x]
                args[i] = invalid
                self.assertRaises(RuntimeError, compare, *args)
        with patch("torch.nn.functional.cosine_similarity", return_value=torch.tensor(float("nan"))):
            self.assertRaises(RuntimeError, compare, x, x, x)


if __name__ == "__main__":
    unittest.main()
