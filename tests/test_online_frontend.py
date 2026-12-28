"""Frontend choice, real scheduler calls and independently validated receipts."""
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
import sys
import time
import unittest
from unittest.mock import patch

import test_online_replay_general as fixture
from online_owner_fixture import make_owner, Sim
from test_online_selection import edit

sys.path.insert(0, str(fixture.APP / "kit/app/fullserve157"))
from _full157.whisper_backend import CompactWhisper
import model_cli
from calibration import bind
from eager_backend import check_frontend, frontend_mode, offline, One
from model_runtime import Binding
from select_backend import inputs, score


ENV = "ASCENDVOX_EAGER_FRONTEND"


@contextmanager
def compact_owner(case):
    original = Sim.infer

    def compute(self, queries):
        rows, stats = original(self, queries)
        stats.update(computed_frames=CompactWhisper.frames(max(len(q.pcm)//2 for q in queries)))
        return rows, stats

    with patch.dict(os.environ, {ENV: "compact"}), patch.object(Sim, "infer", compute), \
            patch.object(Sim, "eager_frontend", "compact", create=True), \
            patch.object(Sim, "fe", CompactWhisper, create=True):
        case.ctx, case.one, case.sim = make_owner(case.root / "compact", "online", 4)
        case.opts["owner"] = case.ctx.run
        yield


class Frontend(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {ENV: "full"})
        env.start()
        self.addCleanup(env.stop)
        self.case = fixture.Replay()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    def test_registered_graph_runtime_and_calibration_keys_separate_sdk(self):
        ctx = self.case.ctx
        os.environ.pop(ENV)
        self.assertEqual(frontend_mode(), "full")

        def prepare(value, sdk=False):
            extra = Binding(ctx.card, ctx.snap, ctx.run, "cpu", "eager")
            with patch.dict(os.environ, {ENV: value}), patch("importlib.metadata.version", return_value="fixture"):
                return extra.prepare_inputs(sdk=sdk)

        for bad in ("auto", "COMPACT", "full ", "", "prefetch:2"):
            with self.subTest(mode=bad), self.assertRaisesRegex(ValueError, ENV):
                prepare(bad)
        full, compact = prepare("full"), prepare("compact")
        prefetch, both = prepare("prefetch"), prepare("compact-prefetch")
        sdk = prepare("compact", sdk=True)
        self.assertEqual(sdk.plan["eager_frontend"], "sdk_windows")
        self.assertEqual(prepare("invalid", sdk=True).plan["graph_key"], sdk.plan["graph_key"])
        self.assertEqual(prepare("full").plan["graph_key"], full.plan["graph_key"])
        for name in ("graph_key", "cache_key"):
            self.assertEqual(len({bind(c)[name] for c in (full, compact, prefetch, both, sdk)}), 5)
        with self.assertRaisesRegex(ValueError, "frontend"):
            One(compact, self.case.sim)

    def test_exact_boundaries_and_supported_window(self):
        for n in (1, 159, 160, 281, 9880, 9881, 16000, 260000, 470681, 479999, 480000):
            k = CompactWhisper.frames(n)
            self.assertEqual(k % 64, 3000 % 64)
            self.assertLessEqual(k, 3000)
            if k != 3000:
                self.assertGreaterEqual((k-1)*160-200, n)
        self.assertEqual([CompactWhisper.frames(n) for n in (1, 9880, 9881, 480000)],
                         [120, 120, 184, 3000])

    def test_inspect_check_and_owner_bind_identical_options(self):
        ctx = self.case.ctx
        common = ["--registered", str(ctx.snap.parent), "--device", "cpu", "--engine", "eager"]
        commands = [["inspect", *common], ["online", *common, "--run", str(self.case.root / "check"), "--check"]]
        card = dict(ctx.card, format="fixture")
        with patch.object(model_cli, "verify", return_value=(card, ctx.snap)):
            for mode in ("full", "compact", "prefetch", "compact-prefetch", "unsupported"):
                with patch.dict(os.environ, {ENV: mode, "ASCENDVOX_CPU_THREADS": "1"}):
                    if mode != "unsupported":
                        owner = Binding(card, ctx.snap, ctx.run, "cpu", "eager")
                        with patch("importlib.metadata.version", return_value="fixture"):
                            owner.prepare_inputs()
                    for cmd in commands:
                        with self.subTest(mode=mode, cmd=cmd[0]), redirect_stdout(io.StringIO()) as stream:
                            if mode == "unsupported":
                                with self.assertRaisesRegex(ValueError, ENV):
                                    model_cli.cli(cmd, 0)
                            else:
                                self.assertEqual(model_cli.cli(cmd, 0), 0)
                                self.assertEqual(json.loads(stream.getvalue().splitlines()[-1])["plan"], owner.plan)

    def test_no_silent_fallback_or_false_frame_counts(self):
        case = self.case
        with compact_owner(case):
            normal = Sim.infer
            for override in (None, True, 3000, 121):
                def invalid(sim, queries):
                    rows, stats = normal(sim, queries)
                    if override is None:
                        stats.pop("computed_frames")
                    else:
                        stats["computed_frames"] = override
                    return rows, stats
                with self.subTest(value=override), patch.object(Sim, "infer", invalid), \
                        self.assertRaisesRegex(ValueError, "compact"):
                    case.one.transcribe(b"\x17\0", "fr")
            self.assertEqual(case.one.calls, 0)

    def test_full_reference_compact_service_and_dedicated_calibration(self):
        case = self.case
        reference = case.reference()
        with compact_owner(case), case.live(calibrated=True):
            report = case.replay(reference=reference, calibration_sha256=fixture.PIN)
        self.assertTrue(report["ok"])
        self.assertEqual(report["eager_frontend"], "compact")
        self.assertEqual(report["calibration"]["hits"], 6)
        self.assertEqual(report["frontend"], dict(mode="compact", computed_frames=720, compact_rows=6,
                                                 prepared_rows=0, rows=6))
        final = json.loads((case.ctx.run / "exit.json").read_bytes())
        self.assertEqual(check_frontend(final, online=True), report["frontend"])

    def test_wrong_client_mode_prevents_all_audio(self):
        case = self.case
        with compact_owner(case), case.live(), patch.dict(os.environ, {ENV: "full"}):
            with self.assertRaisesRegex(ValueError, "frontend"):
                case.replay()
        self.assertEqual(case.one.calls, 0)

    def test_owner_frame_receipt_disqualifies_successful_http(self):
        case = self.case
        with compact_owner(case), case.live(), patch.object(case.one, "frontend_evidence",
                return_value=dict(mode="compact", rows=6, compact_rows=6, computed_frames=18000, prepared_rows=0)):
            report = case.replay()
        self.assertEqual(report["total"]["successful"], 6)
        self.assertEqual(report["accounting"], "failed")
        self.assertFalse(report["ok"])
        self.assertIsNone(report["complete_audio_x"])

    def test_offline_selection_rejects_mislabeled_features(self):
        case = self.case
        ctx, one, _ = make_owner(case.root / "selection", "offline", 2)
        self.assertEqual(offline(ctx, one, [case.manifest]*2, time.monotonic_ns()), 0)
        root = ctx.run
        rows = inputs(case.manifest, case.ctx.plan["languages"])
        self.assertTrue(score(root, rows, 2)[0]["equal"])
        for fault in (dict(mode="compact"), dict(rows=True), dict(computed_frames=18000.),
                      dict(compact_rows=1), dict(prepared_rows=2)):
            with self.subTest(override=fault), edit(root / "summary.json", lambda s: s["frontend"].update(fault)), \
                    self.assertRaises(ValueError):
                score(root, rows, 2)


if __name__ == "__main__":
    unittest.main()
