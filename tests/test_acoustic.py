"""CPU checks for Whisper short-window attention weighting. No weights or audio."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT/"app"))
import av_paths
from models.whisper import acoustic, fit


class Layout(unittest.TestCase):
    def test_runtime_source(self):
        self.assertEqual(Path(acoustic.__file__).resolve(), av_paths.PACKAGES/"models/whisper/acoustic.py")


class Acoustic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("requires CPU PyTorch")
        torch.set_num_threads(1)
        cls.t = torch

    def packet(self, heads, samples=1):
        t = self.t
        rng = t.Generator().manual_seed(82)
        # Repeating all six keys equally often gives the same full attention
        # context as this tiny six-token calculation.
        packet = [t.randn(samples, heads, 6, 64, generator=rng).half() for _ in range(3)]
        q, k, v = (x.float() for x in packet)
        packet.append((t.softmax((q @ k.transpose(-1, -2))/8, -1) @ v).half())
        return [x.transpose(1, 2).reshape(samples, 6, -1).repeat(1, 250, 1) for x in packet]

    def test_uniform_attention_is_exact_on_constant_strata(self):
        t = self.t
        pos, mass = acoustic.uniform_positions(t)
        self.assertEqual((len(pos), mass.sum().item()), (288, 1500))
        self.assertEqual((mass[206:-6].min(), mass[206:-6].max()), (16, 17))
        # Pick the left center on even lengths, as in the 910B3 short-window trial.
        expected = [206 + (1288*i//76 + 1288*(i+1)//76 - 1)//2 for i in range(76)]
        self.assertEqual(pos[206:-6].tolist(), expected)
        strata = t.arange(288).repeat_interleave(mass.long())
        self.assertTrue(t.equal(strata[pos], t.arange(288)))
        logits = t.linspace(-2, 2, 288, dtype=t.double)[strata]
        values = logits.sin()
        full = t.softmax(logits, 0) @ values
        weighted = t.softmax(logits[pos] + mass.double().log(), 0) @ values[pos]
        t.testing.assert_close(weighted, full, rtol=0, atol=1e-12)

    def test_host_fit_matches_independent_head_and_mass_calculations(self):
        t = self.t
        xs = self.packet(3)
        p = acoustic.PositionFit(t, 3, 1, samples=1, representatives=12)
        p.record(0, *xs)
        ids = [*range(0, 205, 16), *range(224, 1490, 160), 1499]
        probe = t.tensor([0, 3, 99, 819, 1287])
        ref = t.zeros(5, 5, dtype=t.double)
        basis = t.randn(3, 64, 3, generator=t.Generator().manual_seed(1217)).double()/8
        for h in range(3):
            q, k, v, out = [x[0, :, 64*h:64*(h+1)].double() for x in xs]
            w = t.softmax(q[ids] @ k.T / 8, 1)[:, 206+probe]
            clipped = w.clamp(max=.02)
            ref += .3 * (clipped.T @ clipped)
            delta = (v[206+probe][None] - out[ids, None]) @ basis[h]
            norm = t.linalg.vector_norm(out[ids], dim=1)/8 + .01
            r = (w[:, :, None] * delta / norm[:, None, None]).clamp(-.02, .02)
            ref += t.einsum("sij,skj->ik", r, r)
        t.testing.assert_close(p.gram[probe][:, probe].double(), ref, rtol=2e-5, atol=2e-10)
        pos, mass = p.solve()
        selected = pos[206:-6] - 206
        g = p.gram.double()
        g = g / g.diag().mean() + .5 + .005*t.eye(1288, dtype=t.double)
        # FP32 accumulation can leave the two triangles a few ulps apart.
        # Cholesky uses only one triangle. Check near-symmetry separately,
        # then use QR as an independent reference for the full stored system.
        block = g[selected][:, selected]
        t.testing.assert_close(block, block.T, rtol=1e-6, atol=1e-6)
        q, r = t.linalg.qr(block)
        rhs = g[selected].sum(1, keepdim=True)
        raw = t.linalg.solve_triangular(r, q.T @ rhs, upper=True).flatten()
        self.assertGreater(raw.min().item(), .12)
        t.testing.assert_close(mass[206:-6].double(), raw*(1288/raw.sum()), rtol=1e-6, atol=1e-6)

    def test_fitted_width_is_bound_to_the_profile_and_both_boundaries(self):
        from models.whisper import short_window as sw
        t = self.t
        packet = self.packet(3, samples=4)
        for frames in (288, 256):
            n = sw.representatives(frames)
            fit = acoustic.PositionFit(t, 3, 1, samples=4, representatives=n)
            fit.record(0, *packet)
            positions, mass = fit.solve()
            acoustic.check_plan(t, positions, mass, n)
            profile = sw.fit_record(positions.tolist(), mass.tolist(), "model", "a"*64)
            sw._validate(profile, "model")
            self.assertEqual(profile["schema"], f"whisper-c{frames}-v1")
            self.assertEqual(len(profile["positions"]), frames-212)
            self.assertEqual(sw.specification(profile)["rows"], frames)
            for wrong in ("whisper-c288-v1", "whisper-c256-v1", "whisper-c256-lab-v1"):
                if str(frames) not in wrong:
                    with self.assertRaisesRegex(ValueError, "schema"):
                        sw._validate(dict(profile, schema=wrong), "model")

    def test_legacy_microbatch_and_layer_packet(self):
        t = self.t
        hooks = fit.PositionFit(t)
        hooks.take = 1
        x = self.packet(20)
        for name, value in zip(("q", "k", "v", "out"), x, strict=True):
            hooks.observe(0, name)(value)
        packet = acoustic.PositionFit(t, 20, 1, samples=1)
        packet.record(0, *x)
        self.assertTrue(t.equal(hooks.gram, packet.gram))
        self.assertEqual(len(packet.solve()[0]), 288)
        with self.assertRaises(ValueError):
            hooks.solve()

    def test_require_complete_finite_packets(self):
        p = acoustic.PositionFit(self.t, 6, 2, samples=1)
        x = self.packet(6)
        p.record(0, *x)
        with self.assertRaises(ValueError):
            p.record(0, *x)
        with self.assertRaises(ValueError):
            p.record(1, x[0][:, :288], *x[1:])
        x[0][0, 205, 0] = float("nan")
        with self.assertRaises(ValueError):
            p.record(1, *x)
        with self.assertRaises(ValueError):
            p.solve()


if __name__ == "__main__":
    unittest.main(verbosity=2)
