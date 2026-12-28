"""Cross-row diagnostics. A changed token, a different string and a truncated answer count separately."""
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from probe_whisper_batches import Agreement, schedule, validate, run
import eager_backend
from types import SimpleNamespace as NS


def simulate(adjust=lambda *args: None, trace=True):
    log = Agreement()
    for kind, group in schedule([3, 9], [2, 4]):
        rows = [dict(tokens=[23102+i], text="private hypothesis " + str(i), eos=True) for i in group]
        taps = [dict(mel=i, conv1=i, hidden=i) if trace else {} for i in group]
        adjust(kind, group, rows, taps)
        log.observe(kind, group, rows, taps)
    return log.report()


class Batch(unittest.TestCase):
    def test_coverage_and_no_hypotheses(self):
        out = simulate()
        self.assertTrue(out["output_agreement"])
        c = out["totals"]
        self.assertEqual(c["batches"], 16)
        self.assertEqual(c["rows"], 40)
        self.assertEqual(c["serial_pairs"], 38)
        self.assertEqual(c["repeat_pairs"], 12)
        self.assertEqual(c["within_pairs"], 20)
        raw = json.dumps(out)
        self.assertNotIn("private hypothesis", raw)
        self.assertNotIn("23105", raw)

    def test_different_token_same_text_and_intermediate_agreement(self):
        def change(kind, group, rows, taps):
            if kind == "copies" and group == (3, 3):
                rows[1]["tokens"] = [37]
        out = simulate(change)
        self.assertFalse(out["output_agreement"])
        c = out["totals"]
        for field in ("within", "serial", "repeat"):
            self.assertEqual(c[field + "_tokens"], 1)
            self.assertEqual(c[field + "_text"], 0)
            self.assertEqual(c[field + "_encoder_changed"], 0)
        self.assertEqual(out["groups"][1]["first"]["within"], {"after_encoder":1, "equal":1})

    def test_mixed_batch_change_only_and_layer_order(self):
        def change(kind, group, rows, taps):
            if kind == "mixed" and group == (9, 3):
                rows[0]["text"] += " changes"
                taps[0].update(conv1=21, hidden=22)
        out = simulate(change)
        self.assertFalse(out["output_agreement"])
        self.assertEqual(out["totals"]["within_different"], 0)
        self.assertEqual(out["totals"]["serial_text"], 1)
        self.assertEqual(out["groups"][2]["first"]["serial"], {"conv1":1, "equal":3})
        self.assertEqual(out["groups"][2]["stages"]["serial"], {"conv1":1, "hidden":1})

    def test_encoder_drift_alone_is_not_text_drift(self):
        def change(kind, group, rows, taps):
            if kind == "final":
                taps[0]["hidden"] = -1
        out = simulate(change)
        self.assertTrue(out["output_agreement"])
        self.assertEqual(out["totals"]["serial_encoder_changed"], 2)

    def test_never_ended_and_untraced(self):
        def change(kind, group, rows, taps):
            for row in rows:
                row["eos"] = False
        out = simulate(change, trace=False)
        self.assertFalse(out["output_agreement"])
        self.assertEqual(out["totals"]["missing_eos"], 40)
        self.assertEqual(out["totals"]["serial_eos"], 0)
        self.assertNotIn("serial_encoder_changed", out["totals"])

    def test_missing_rows_stages_and_denominator(self):
        log = Agreement()
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            log.observe("serial", (1,), [], [])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            log.report()
        def change(kind, group, rows, taps):
            if kind == "final":
                taps[0].pop("hidden")
        with self.assertRaisesRegex(ValueError, "trace"):
            simulate(change)

    def test_no_unbounded_width_and_no_graph_hooks(self):
        for rows, sizes in [([1],[2]), ([1,1],[2]), ([0,-1],[2]), ([1,False],[4]),
                            ([1,2],[]), ([1,2],[2,2]), ([1,2],[33]), ([1,2],[1])]:
            with self.assertRaises(ValueError):
                validate(rows, sizes)
        with self.assertRaisesRegex(ValueError, "bypasses"):
            run(NS(rows=[1,2], batch_sizes=[2], trace=True, encoder_attention="packed-graph"))

    def test_open_owner_preserves_dispatch_and_exit(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp, patch.object(eager_backend, "backend", return_value=object()), \
                patch.object(eager_backend, "One", return_value="owner"), \
                patch.object(eager_backend, "offline", return_value=9) as offline, \
                patch.object(eager_backend, "online", return_value=4) as online:
            for task, result in (("offline",9), ("online",4), ("calibrate",0)):
                ctx = NS(run=Path(temp) / task, begin=lambda p: None, plan={})
                self.assertEqual(eager_backend.execute(ctx, task, [2], [5], 72), result)
                if task == "offline":
                    offline.assert_called_once_with(ctx, "owner", [2], 72)
                if task == "online":
                    online.assert_called_once_with(ctx, "owner", [5], 72)
            self.assertEqual((offline.call_count, online.call_count), (1, 1))


if __name__ == "__main__":
    unittest.main()
