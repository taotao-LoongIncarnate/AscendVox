"""Independent mutations of real loopback traces, lifecycle and comparison controls."""
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
import subprocess
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import test_online_replay_general as fixture
from online_owner_fixture import make_manifest, make_owner
from test_online_selection import edit
import compare_online_frontends as compare

pc = fixture.client


class Comparison(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, ASCENDVOX_EAGER_FRONTEND="full")
        env.start()
        self.addCleanup(env.stop)
        self.case = fixture.Replay()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    def test_limits_private_environment_and_counter_reset(self):
        args = dict(batch_size=1, clients=2, audio_seconds=None, deadline_ms=None, window_seconds=None)
        signed = [(0, "a", "en", 16000, "a"*64)]
        for changes in (dict(clients=1), dict(batch_size=2), dict(batch_size=0),
                        dict(audio_seconds=10), dict(deadline_ms=10), dict(window_seconds=20),
                        dict(arrival_pattern="cyclic"), dict(arrival_seed=0)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compare.schedule(SimpleNamespace(**dict(args, **changes)), signed)
        variants = [(i, str(i), "en", n, "-") for i, n in enumerate((9000, 10000, 11000))]
        config = dict(args, clients=4, audio_seconds=2, deadline_ms=200, window_seconds=1,
                      arrival_pattern="shuffled", arrival_seed=17)
        self.assertEqual(compare.schedule(SimpleNamespace(**config), variants),
                         pc.audio_schedule(variants, 4, 2, 1, "shuffled", 17))
        with self.assertRaises(RuntimeError), compare.frontend("compact"):
            self.assertEqual(os.environ[compare.SETTING], "compact")
            raise RuntimeError()
        self.assertEqual(os.environ[compare.SETTING], "full")
        self.assertIsNone(compare.cpu_delta((1, {"usage_usec": 5}), (5, {"usage_usec": 2}))["cgroup"])
        self.assertEqual(compare.cpu_delta((1, {"usage_usec": 5}), (5, {"usage_usec": 7}))["cgroup"],
                         {"usage_usec": 2})

    def test_bounded_process_cleanup(self):
        child = Mock()
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("owner", 1), subprocess.TimeoutExpired("owner", 1), -9]
        self.assertEqual(compare.finish(child, self.case.root), -9)
        self.assertEqual(child.terminate.call_count, 2)
        child.kill.assert_called_once()
        self.assertTrue(all(call.kwargs["timeout"] > 0 for call in child.wait.call_args_list))

    def test_reverse_order_one_bad_trial_stays_failed_and_others_run(self):
        case = self.case
        reg = case.root / case.ctx.key
        reg.mkdir()
        pc.emit(reg / "model.json", case.ctx.card)
        root = case.root / "comparison"

        def reference(command, **kwargs):
            self.assertEqual(os.environ[compare.SETTING], "full")
            ctx, one, _ = make_owner(root, "offline", 1, run="reference")
            self.assertEqual(fixture.offline(ctx, one, [case.manifest], time.monotonic_ns()), 0)

        modes = []
        def trial(args, path, common, expected, frozen, planned):
            mode = expected["eager_frontend"]
            self.assertEqual(mode, os.environ[compare.SETTING])
            self.assertEqual(len(planned), 6)
            modes.append(mode)
            if len(modes) == 2:
                raise ValueError("corrupt child")
            return dict(ok=True)

        with patch.object(subprocess, "run", reference), patch.object(compare, "trial", trial), \
                redirect_stdout(io.StringIO()):
            result = compare.run(SimpleNamespace(registered=reg, expect_id=reg.name, manifest=case.manifest,
                output=root, device="cpu", clients=2, batch_size=1, audio_seconds=None, deadline_ms=None,
                window_seconds=None, passes=2, startup_timeout=30, timeout=30, trial_timeout=30))
        self.assertFalse(result["ok"])
        self.assertEqual(modes, list(compare.FRONTENDS)+list(reversed(compare.FRONTENDS)))
        self.assertEqual(result["trials"][1]["error"], "ValueError")
        self.assertEqual(result, pc.load(root / "comparison.json"))
        self.assertEqual(os.environ[compare.SETTING], "full")

    @contextmanager
    def mutate_event(self, change):
        path = self.path / "replay/events.jsonl"
        data = path.read_bytes()
        rows = [json.loads(row) for row in data.splitlines()]
        change(rows)
        path.write_bytes(b"".join(pc.canonical(row)+b"\n" for row in rows))
        try:
            # Corruptions must fail even if the trace digest was updated.
            with edit(self.path / "replay/summary.json", lambda d: d.update(trace_sha256=pc.digest(path))):
                yield
        finally:
            path.write_bytes(data)

    def test_actual_two_port_replay_and_rehashed_corruptions(self):
        case = self.case
        path = self.path = case.root / "trial"
        reference = case.reference()
        case.ctx, case.one, case.sim = make_owner(path, "online", 1, run="live")
        case.opts.update(owner=case.ctx.run, output=path / "replay", require_width=1)
        signed = pc.inputs(case.manifest, case.ctx.plan["languages"])
        planned = pc.schedule(signed, 2, 1, 0)
        with case.live() as ready:
            result = case.replay(reference=reference)
        self.assertTrue(result["ok"])
        frozen = dict(model_id=case.ctx.key, device="cpu", clients=2, batch_size=1, audio_seconds=None,
                      client_sha256=pc.digest(compare.CLIENT), build_sha256=pc.digest(compare.APP/"SHA256SUMS"),
                      validation_digest=pc.identity(signed), reference_digest=result["reference_digest"])

        def audit(code=0):
            return compare.audit(path, ready, frozen, planned, code)

        self.assertTrue(audit()["ok"])
        with self.assertRaises(ValueError):
            audit(code=2)
        for mutate in (lambda rows: rows.pop(), lambda rows: rows.reverse(),
                       lambda rows: rows[0].update(lane=1), lambda rows: rows[0].update(status=200.),
                       lambda rows: rows[1].update(sent_ms=-1), lambda rows: rows[0].update(changed=True),
                       lambda rows: rows[0]["timing_ms"].update(queue=1e10)):
            with self.mutate_event(mutate), self.assertRaises(ValueError):
                audit()
        for part, mutate in (("replay/summary.json", lambda d: d.update(complete_audio_x=1e99)),
                              ("replay/summary.json", lambda d: d["listeners"][1].update(failed=1)),
                              ("replay/summary.json", lambda d: d["frontend"].update(prepared_rows=3)),
                              ("replay/summary.json", lambda d: d["drain"].update(owner_exit_ms=-1.)),
                              ("live/exit.json", lambda d: d.update(pid=0)),
                              ("live/exit.json", lambda d: d["counts"].update(accepted=7))):
            with self.subTest(part=part), edit(path / part, mutate), self.assertRaises(ValueError):
                audit()
        with patch.dict(frozen, reference_digest="b"*64), self.assertRaises(ValueError):
            audit()

    def test_recompute_every_timed_event_even_with_updated_digest(self):
        case = self.case
        clips = case.root / "clips"
        clips.mkdir()
        case.manifest = case.opts["manifest"] = make_manifest(clips, (16000,16000))
        path = self.path = case.root / "timed"
        reference = case.reference()
        case.ctx, case.one, case.sim = make_owner(path, "online", 1, run="live")
        case.opts.update(owner=case.ctx.run, output=path / "replay", require_width=1)
        signed = pc.inputs(case.manifest, case.ctx.plan["languages"])
        times = dict(audio_seconds=2, window_seconds=1, deadline_ms=1)
        planned = pc.audio_schedule(signed, 2, 2, 1)
        with case.live() as ready:
            result = case.replay(reference=reference, **times)
        baseline, _ = pc.reference(reference, ready, signed)
        frozen = dict(model_id=case.ctx.key, device="cpu", clients=2, batch_size=1, **times,
                      **pc.arrival_binding(planned, "cyclic", None),
                      expected_reply_sha256=pc.identity([baseline[e["index"]] for e in planned]),
                      client_sha256=pc.digest(compare.CLIENT), build_sha256=pc.digest(compare.APP/"SHA256SUMS"),
                      validation_digest=pc.identity(signed), reference_digest=result["reference_digest"])
        code = 0 if result["ok"] else 2
        self.assertEqual(compare.audit(path, ready, frozen, planned, code)["ok"], result["ok"])
        with patch.dict(frozen, arrival_sha256="c"*64), self.assertRaises(ValueError):
            compare.audit(path, ready, frozen, planned, code)
        with edit(path / "replay/summary.json", lambda r: r.update(reply_sha256="a"*64)), self.assertRaises(ValueError):
            compare.audit(path, ready, frozen, planned, code)
        for field in ("on_time", "kept_pace", "tail", "capture_crossed_boundary", "completed_after_window"):
            def invert(rows):
                rows[0][field] = not rows[0][field]
            with self.subTest(field=field), self.mutate_event(invert), self.assertRaises(ValueError):
                compare.audit(path, ready, frozen, planned, code)


if __name__ == "__main__":
    unittest.main()
