"""Tamper with one persisted receipt at a time, keeping the real eager order writer."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True)
    del sys.argv[index:index+2]
APP = ROOT / "app"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP), str(ROOT / "tools")]
from eager_backend import offline
from offline.selection import check_trial
from online_owner_fixture import make_manifest, make_owner
from select_backend import inputs


@contextmanager
def edit(path, mutate):
    original = path.read_bytes()
    value = json.loads(original)
    mutate(value)
    path.write_text(json.dumps(value))
    try:
        yield
    finally:
        path.write_bytes(original)


class TestEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        manifest = make_manifest(root)
        ctx, one, sim = make_owner(root, "offline", 2)
        self.rows = inputs(manifest, ctx.plan["languages"])
        self.run, self.model = ctx.run, ctx.key
        with redirect_stdout(io.StringIO()):
            self.assertEqual(offline(ctx, one, [manifest] * 2, time.monotonic_ns()), 0)
        self.assertEqual([len(batch) for batch in sim.inputs], [2, 1, 2, 1])
        self.summary = self.run / "summary.json"
        self.trace = self.run / "outputs/001.trace.json"
        trial, _ = self.check()
        self.assertTrue(trial["equal"])

    def check(self):
        return check_trial(self.run, self.model, 2, self.rows, 1, None, "cpu")

    def test_wrong_model_or_mistyped_completion(self):
        for label, path, mutate in [
            ("wrong_probe", self.run / "loaded.json", lambda x: x.update(probe_sha256="0" * 64)),
            ("wrong_model", self.summary, lambda x: x["bound_model"].update(model_id="other")),
            ("wrong_cache", self.summary, lambda x: x["bound_model"].update(cache_key="a" * 64)),
            ("unconfirmed_stop", self.summary, lambda x: x.update(stopped_cleanly="false")),
            ("invalid_calls", self.summary, lambda x: x.update(calls=6.0)),
            ("start_after_exit", self.summary, lambda x: x.update(start_ns=x["exit_ns"] + 1)),
        ]:
            with self.subTest(fault=label), edit(path, mutate), self.assertRaises(ValueError):
                self.check()

    def test_orders_with_matching_trace_still_have_to_make_sense(self):
        changes = dict(impossible_finish=lambda row: row.update(finish=row["begin"]+1),
                       invalid_elapsed=lambda row: row.update(elapsed_s=1e-9),
                       invalid_schedule=lambda row: row.update(scheduled=row["finish"]+1),
                       no_completion=lambda row: row.update(all_complete="false"),
                       false_audio=lambda row: row.update(sample_count=row["sample_count"]+1))
        for label, mutation in changes.items():
            with self.subTest(fault=label), edit(self.summary, lambda x: mutation(x["orders"][1])), \
                    edit(self.trace, lambda x: mutation(x["summary"])), self.assertRaises(ValueError):
                self.check()

    def test_trace_requires_successful_unique_rows_and_physical_grouping(self):
        def split_batch(value):
            a, b = value["rows"][:2]
            self.assertEqual(a[2:5], b[2:5])
            self.assertLess(a[3]+1, a[4])
            b[3] += 1

        def replace(value, column, item):
            value["rows"][0][column] = item

        changes = dict(missing=lambda x: x["rows"].pop(),
                       duplicate=lambda x: replace(x, 0, x["rows"][1][0]),
                       after_end=lambda x: replace(x, 5, x["summary"]["finish"] + 1),
                       before_submit=lambda x: replace(x, 2, x["rows"][0][1] - 1),
                       failed=lambda x: replace(x, 6, 500),
                       wrong_group=split_batch,
                       unmatched_summary=lambda x: x["summary"].update(failed=1))
        for label, mutation in changes.items():
            with self.subTest(fault=label), edit(self.trace, mutation), self.assertRaises(ValueError):
                self.check()


if __name__ == "__main__":
    unittest.main()
