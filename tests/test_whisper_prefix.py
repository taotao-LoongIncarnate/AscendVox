"""Independent schedule, synthetic owner replies and offline archive replay."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

# The fixture consumes --stage and resolves the registered owner's dependencies.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_online_replay_general as fixture
import performance_check as historical
import replay_whisper_prefix as replay
import audit_whisper_prefix as audit
from model_shape import canonical, digest, emit


SAMPLES = [32000, 35200, 35201, 64000]


def answer(e, ns, visible=True):
    e.sent_ns = e.due_ns
    e.wire_ns = e.end_ns = e.due_ns + ns
    e.status, e.error, e.reused, e.nonempty = 200, None, True, visible
    e.queue_ms, e.backend_ms, e.server_ms = 1., 2., 4.
    e.serial_equal = True if e.final else None


class Prefix(unittest.TestCase):
    def test_preview_counts_only_cover_planned_first_previews(self):
        rows = replay.plan(SAMPLES, 4, 2, 30, 1217)
        for e in rows:
            answer(e, 7_000_000)
        cfg = dict(engine=dict(eager_frontend="npu-dft", encoder_trial="short-graph",
                               decoder_trial="vector-graph", batch_size=8, preview_boost_ms=24))
        records = [dict(verified=True, preview=dict(first_previews=sum(e.first and e.owner == k for e in rows),
                                                     first_promotions=1)) for k in range(2)]
        report = audit.preview_report(cfg, records, rows, True)
        self.assertEqual(report["first_promotions"], 2)
        self.assertEqual(report["first_previews"], sum(e.first for e in rows))
        with self.assertRaises(ValueError):
            audit.preview_report({}, records, rows, True)
        records[0]["preview"]["first_previews"] += 1
        with self.assertRaises(ValueError):
            audit.preview_report(cfg, records, rows, True)

    def test_clock_guard_two_sides_and_four_physical_listeners(self):
        self.assertEqual(list(replay.cuts(35200)), [16000, 35200])
        self.assertEqual(list(replay.cuts(35201)), [16000, 32000, 35201])
        for lanes in (144, 240):
            events = replay.plan(SAMPLES, lanes, 2, 30, 1217)
            old = historical.schedule(SAMPLES, lanes, 30, 1217)
            sockets = {(e.owner, e.side, e.lane) for e in events}
            self.assertEqual(len(sockets), lanes)
            for o in (0, 1):
                for side in (0, 1):
                    self.assertEqual(sum((a, b) == (o, side) for a, b, _ in sockets), lanes//4)
            replies = []
            for i, (e, item) in enumerate(zip(events, old, strict=True)):
                due, side, lane, turn, k, n, first, final = item
                self.assertEqual((e.due_ns, e.side, e.lane, e.turn, e.index, e.samples, e.first, e.final),
                                 (round(due*1e9), side, 2*lane + side, turn, k, n, first, final))
                answer(e, (200_000_000 if final else 120_000_000) + int(i % 40 == 0), final or i % 17 != 0)
                value = ("word" if e.nonempty else "", ())
                replies.append((e.end_ns/1e9, e.sent_ns/1e9, None, value, True, False))
            pool = [(str(k), "en", n, None) for k, n in enumerate(SAMPLES)]
            before = historical.metrics(old, replies, pool, 30, None, None)
            after = replay.summarize(events, 30, 2)
            for key in ("paired_pass", "side_pass", "span_seconds", "eligible_audio_seconds_per_s"):
                self.assertEqual(after[key], before[key])
            for key in ("first", "first_nonempty", "final"):
                self.assertEqual({k: after["total"][key][k] for k in before[key]}, before[key])
            self.assertEqual(after["physical_total"], 4)
        for lanes, owners in [(144, 1), (258, 2), (260, 2)]:
            with self.assertRaises(ValueError):
                replay.topology(lanes, owners, 30)
        replay.topology(256, 2, 30)

    def test_interleaved_owners_keep_histogram_order_and_stable_numeric_ties(self):
        rows = []
        for i, status in enumerate((200, 504, 422, 200, 200, 200)):
            owner = i % 2
            e = replay.Event(i*replay.NS, 0, 2*owner, owner, i//2, 0, 16000, True, False, (i+1)*replay.NS)
            answer(e, 50_000_000)
            if status == 200:
                e.queue_ms = -0.0 if i == 3 else 0.0
                e.backend_ms = 1 if i == 3 else 1.0
            else:
                e.status, e.error = status, "expired" if status == 504 else "rejected"
            rows.append(e)
        stats = replay.summarize(rows, 30, 2)
        for view in (stats["total"], stats["sides"][0], stats["windows"][0]):
            self.assertEqual(list(view["http"]), ["200", "504", "422"])
            self.assertEqual(list(view["failures"]), ["expired", "rejected"])
        for view in (stats["total"], stats["sides"][0]):
            self.assertEqual(json.dumps(view["queue"]["p50_ms"]), "-0.0")
            self.assertIs(type(view["backend"]["p50_ms"]), int)

    def test_empty_prefix_stale_and_first_across_boundary(self):
        events = replay.plan([32000], 8, 2, 60, 1217)
        for e in events:
            answer(e, 80_000_000)
        first = next(e for e in events if e.first and e.due_ns < 30e9 <= e.next_ns)
        first.nonempty = False
        first.end_ns = first.next_ns
        original = replay.summarize(events, 60, 2)
        self.assertEqual(original["total"]["expired_previews"], 1)
        self.assertEqual(original["windows"][first.side]["first_nonempty"]["over"], 1)
        self.assertEqual(original["windows"][2 + first.side]["first_nonempty"]["over"], 0)
        lanes = audit.per_lane(events, 8)
        self.assertEqual(lanes["first_nonempty"]["with_late"], 1)
        self.assertEqual(lanes["first_nonempty"]["with_missing"], 0)
        self.assertEqual((lanes["with_expired_preview"], lanes["all_on_time"]), (1, 7))
        first.error, first.reused, first.status = "TimeoutError", False, None
        failed = replay.summarize(events, 60, 2)
        self.assertEqual(failed["paired_pass"], 1)
        self.assertEqual(failed["total"]["no_http_reply"], 1)

    def test_lane_nearest_rank_is_not_an_every_request_or_visible_text_guarantee(self):
        rows = replay.plan([48000], 4, 2, 60, 1217)
        for e in rows:
            answer(e, 120_000_000 if e.first else 200_000_000 if e.final else 90_000_000)
        starts = [[e for e in rows if e.lane == lane and e.first] for lane in range(4)]
        # With 20 observations the second slowest sets P95. Three late
        # initial responses out of 80 are invisible in the pooled P95.
        for e in starts[0][:1] + starts[1][:2]:
            answer(e, 120_000_001)
        for e in starts[2][:2]:
            e.nonempty = False
        answer(next(e for e in rows if e.final and e.lane == 0), 200_000_001)
        self.assertEqual(replay.summarize(rows, 60, 2)["total"]["first"]["p95_ms"], 120)
        stats = audit.per_lane(rows, 4)
        self.assertEqual((stats["timing_pass"], stats["timing_failed"], stats["visible_timing_pass"],
                          stats["all_on_time"]), (3, 1, 2, 1))
        self.assertEqual(stats["with_empty_first"], 1)
        for key, within, worst, late in (("first", 3, 120.000001, 2), ("first_nonempty", 2, 1090, 3),
                                         ("final", 4, 200, 1)):
            stat = stats[key]
            self.assertEqual((stat["min_n"], stat["max_n"], stat["under_20"]), (20, 20, 0))
            self.assertEqual((stat["p95_within_limit"], stat["worst_p95_ms"], stat["with_late"]),
                             (within, worst, late))

    def test_lane_missing_text_failure_and_unsent_tail_stay_in_denominator(self):
        rows = replay.plan([48000], 4, 2, 30, 1217)
        missing = audit.per_lane(rows, 4)
        self.assertEqual((missing["timing_pass"], missing["all_on_time"]), (0, 0))
        self.assertEqual(missing["first"]["no_samples"], 4)
        self.assertIsNone(missing["final"]["worst_p95_ms"])
        cutoff = next(e for e in rows if e.first and e.next_ns >= 30*replay.NS)
        lost, rejected = (cutoff.lane+1)%4, (cutoff.lane+2)%4
        for e in rows:
            if e.lane != lost:
                answer(e, 80_000_000, visible=e is not cutoff)
        failed = next(e for e in rows if e.lane == rejected and not e.first and not e.final)
        failed.error, failed.status, failed.nonempty = "http_422", 422, None
        down = next(e for e in rows if e.lane == lost)
        down.sent_ns = down.due_ns
        down.wire_ns = down.end_ns = down.due_ns+10_000_000
        down.error = "TimeoutError"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(schema=replay.SCHEMA, experimental=True, driver="threads",
                        client_sha256=digest(replay.__file__), protocol_sha256=digest(replay.client.__file__),
                        runtime_sha256=digest(replay.client.APP/"SHA256SUMS"),
                        samples=[48000], lanes=4, owners=2, rate=16000, seconds=30, seed=1217, per_port=1)
            sums = replay.summarize(rows, 30, 2)
            quality = dict(overall=dict(finals=sums["total"]["final"]["n"], different_from_native=0))
            emit(root/"plan.json", plan)
            emit(root/"summary.json", dict(**sums, trace=replay.report_file(root, rows), plan=plan,
                 quality=quality, shutdown=[], dedicated_counts_verified=False, driver_failure=None))
            before = {f.name: digest(f) for f in root.iterdir()}
            output = io.StringIO()
            with patch.object(sys, "argv", ["audit", str(root), "--summary-sha256", before["summary.json"]]), \
                    redirect_stdout(output):
                self.assertEqual(audit.main(), 0)  # Consistent evidence, failed requests.
            self.assertEqual(before, {f.name: digest(f) for f in root.iterdir()})
            result = json.loads(output.getvalue())
        self.assertFalse(result["paired_pass"])
        stats = result["per_lane"]
        self.assertEqual((stats["lanes"], stats["with_failed_requests"], stats["timing_pass"],
                          stats["visible_timing_pass"], stats["all_on_time"]), (4, 2, 2, 1, 1))
        for key, absent in (("first", 1), ("final", 1), ("first_nonempty", 2)):
            stat = stats[key]
            self.assertEqual((stat["no_samples"], stat["under_20"], stat["with_missing"],
                              stat["p95_within_limit"]), (1, 3, absent, 4-absent))

    def test_late_intermediate_is_not_a_clean_lane(self):
        rows = replay.plan([48000], 2, 1, 30, 1217)
        for e in rows:
            answer(e, 80_000_000)
        stale = next(e for e in rows if not e.first and not e.final and e.next_ns < 30*replay.NS)
        final = next(e for e in rows if e.lane == stale.lane and e.turn == stale.turn and e.final)
        stale.sent_ns = final.due_ns
        stale.wire_ns = stale.end_ns = final.due_ns+10_000_000
        final.sent_ns = stale.end_ns
        stats = audit.per_lane(rows, 2)
        self.assertEqual((stats["timing_pass"], stats["with_expired_preview"],
                          stats["sent_after_next_due"], stats["all_on_time"]), (2, 1, 1, 1))

    def test_loopback_keeps_lanes_after_verified_failure(self):
        case = fixture.Replay()
        case.setUp()
        self.addCleanup(case.doCleanups)
        manifest = case.manifest
        manifest.write_bytes(canonical(dict(request_id="u", language="en", path="clip.wav")) + b"\n")
        with wave.open(str(case.root/"clip.wav"), "wb") as dst:
            dst.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            dst.writeframes(b"\x17\x00"*32000)
        ctx, one, _ = fixture.make_owner(case.root/"serial", "offline", 1)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(fixture.offline(ctx, one, [manifest], fixture.web.now()), 0)

        def incomplete(queries, outputs):
            for q, out in zip(queries, outputs, strict=True):
                if len(q.pcm) == 32000:
                    out["eos"] = False

        case.sim.transform = incomplete
        with case.live() as ready:
            signed, payload = replay.inputs(manifest, ready["languages"])
            pins, native, gold, _, _ = replay.references(ctx.run, ready, signed, None)
            # Compress this protocol-only fixture. Separate tests cover full arrival clocks.
            for driver in ("threads", "asyncio"):
                events = [replay.Event(j*10**7, side, side, 0, 0, 0, (j+1)*16000, not j, bool(j), (j+1)*10**7)
                          for j in (0, 1) for side in (0, 1)]
                answers = [None]*len(events)
                replay.replay(events, [ready], 2, payload, 10, driver, answers)
                self.assertEqual([e.status for e in events], [422, 422, 200, 200])
                self.assertTrue(all(e.reused for e in events))
                results = replay.quality_report(signed, native, pins, gold, events, answers)
                self.assertEqual(results["overall"]["different_from_native"], 0)
                self.assertEqual(results["overall"]["finals"], 2)

    def test_normalized_words_distinct_from_raw_text_and_tokens(self):
        events=[replay.Event(0,0,0,0,i,0,32000,False,True,1,error=None) for i in range(3)]
        values=[("Ọ̀rẹ́!",(1,)),("ọ̀rẹ́",(2,)),("ore",(3,))]
        data=replay.quality_report([(0,"id","yo",32000,"x")],{0:values[0]},[],{},events,values)
        for row in (data["overall"],data["by_prompt_language"]["yo"]):
            self.assertEqual((row["different_from_native"],row["different_words"],row["different_text"],
                              row["different_tokens"]),(2,1,2,2))

    def early_fixture(self, mode, *, broken=False, wide=False):
        """Two synthetic owners. Only the first has a delayed row in a mixed batch."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        owners = [root/"a", root/"b"]
        for owner in owners:
            owner.mkdir()
        args = SimpleNamespace(root=replay.ROOT, owner=owners, expect_id="model", lanes=4,
            seconds=30, seed=1217, manifest=None, reference=root/"serial", labels=None, driver="threads",
            output=root/"replay", timeout=10, stop=True, connections_per_port=128 if wide else 64)
        spec = dict(graph_key="a"*64, batch_size=2, eager_frontend="npu-dft", eos_interval=4,
                    encoder_trial=dict(mode="short-graph"), decoder_trial=dict(mode="vector-graph"))
        if mode:
            spec["early_eos"] = mode
        ready = [dict(model="model", pid=i+1, ready_ns=1, languages=["en"], execution_plan=spec)
                 for i in range(2)]
        if wide:
            spec["short_window"] = {}
            for item in ready:
                item["wide_listener_limit"] = 132
        args.reference.mkdir()
        emit(args.reference/"metadata.json", dict(runtime=dict(code_sha256="b"*64)))
        value = ("fixture", (1,))
        reference = ([], {0: value}, {}, None, dict(spec, device="910B3"))

        def drive(events, *args):
            for i, e in enumerate(events):
                answer(e, 90_000_000)
                args[-1][i] = value
            first = next(e for e in events if e.owner == 0)
            first.queue_ms, first.server_ms = 40., 44.

        def stop(folder, item, rows, timeout, *, details):
            n = len(list(rows))
            widths = {"2": n//2, **({"1": 1} if n % 2 else {})}
            counts = {"200": n}
            if folder == owners[0] and mode:
                counts.update(early_batches=1, early_candidates=1, early_checks=1, early_found=1,
                              early_verified=1, early_lead_ns=100)
                if mode == "dispatch" or broken:
                    counts["early_sent"] = 1
            emit(folder/"exit.json", dict(item, counts=counts, physical_widths=widths,
                                         failure=None, stopped_cleanly=True))
            details.update(peak_queue=2, drain=dict(owner_exit_ms=1.))
            return widths, None

        with patch.object(replay, "bind", return_value=ready), patch.object(replay, "attest"), \
                patch.object(replay, "inputs", return_value=([(0, "id", "en", 32000, "p")], {})), \
                patch.object(replay, "references", return_value=reference), patch.object(replay, "replay", drive), \
                patch.object(replay.client, "owner", lambda p, *_: ready[owners.index(p)]), \
                patch.object(replay.client, "drain", stop), redirect_stdout(io.StringIO()):
            self.assertEqual(replay.run(args), 2 if broken else 0)
        return args.output

    def test_explicit_listener_limit_keeps_the_same_clock_and_requires_two_owners(self):
        for lanes in (384, 512):
            replay.topology(lanes, 2, 30, connections_per_port=128)
        for lanes, owners in ((128, 1), (510, 2), (516, 2)):
            with self.assertRaises(ValueError):
                replay.topology(lanes, owners, 30, connections_per_port=128)
        folder = self.early_fixture("dispatch", wide=True)
        data = replay.load(folder/"summary.json")
        self.assertEqual(data["plan"]["wide_listener_limit"], 132)
        self.assertTrue(audit.check(folder)["dedicated_counts_verified"])
        for change in (dict(wide_listener_limit=128), dict(ready_sha256=["1"*64]*2)):
            with self.assertRaisesRegex(ValueError, "listener"):
                audit.trace(folder, data, dict(data["plan"], **change))
        cfg = dict(data["plan"], lanes=384, per_port=96)
        del cfg["wide_listener_limit"]
        with self.assertRaisesRegex(ValueError, "64 per port"):
            audit.trace(folder, data, cfg)

    def test_early_modes_and_sparse_owner_counts(self):
        for mode in (None, "shadow", "dispatch"):
            folder = self.early_fixture(mode)
            report, summary = audit.check(folder), replay.load(folder/"summary.json")
            self.assertTrue(report["dedicated_counts_verified"])
            if mode is None:
                for record in [report, summary["plan"]["engine"], *summary["shutdown"]]:
                    self.assertNotIn("early_eos", record)
                continue
            self.assertEqual(summary["plan"]["engine"]["early_eos"], mode)
            first, second = (z["early_eos"] for z in summary["shutdown"])
            self.assertEqual(first["exit_sha256"], digest(folder.parent/"a/exit.json"))
            self.assertEqual(first["counts"]["early_sent"], int(mode == "dispatch"))
            self.assertEqual(set(second["counts"].values()), {0})
            self.assertEqual(report["early_eos"], dict(mode=mode, verified=True, counts=first["counts"]))
        folder = self.early_fixture("shadow", broken=True)
        self.assertEqual(audit.check(folder)["early_eos"], dict(mode="shadow", verified=False))

    def test_early_callbacks_allow_incomplete_clocks_only_for_decoder_replies(self):
        events = replay.plan([32000], 2, 1, 30, 1217)[:4]
        for e in events:
            answer(e, 80_000_000)
        events[0].queue_ms, events[0].server_ms = 40., 44.
        for row, code in zip(events[1:], (422, 503, None)):
            row.status, row.error, row.queue_ms = code, "failed", None
        counts = dict(early_batches=1, early_candidates=2, early_checks=1, early_found=1,
                      early_verified=1, early_sent=1, early_lead_ns=100)
        replay.check_early_counts("dispatch", 2, counts, {"2": 1}, events, 0)
        # A callback need not occur if all rows finished by step eight.
        quiet = dict.fromkeys(replay.EARLY_COUNTS, 0)
        quiet.update(early_batches=1, early_candidates=2)
        replay.check_early_counts("dispatch", 2, quiet, {"2": 1}, events, 0)
        # 422 accounts for one possible candidate. 503 and a lost socket add none.
        events[0].queue_ms = 39.999999
        with self.assertRaisesRegex(ValueError, "early EOS"):
            replay.check_early_counts("dispatch", 2, counts, {"2": 1}, events, 0)

    def test_early_receipt_rejects_wrong_owner_mode_counts_and_queue(self):
        folder = self.early_fixture("dispatch")
        source = (folder/"summary.json").read_bytes()
        for change in ("swap", "missing", "mode", "sent", "bool", "queue"):
            data = json.loads(source)
            records = data["shutdown"]
            proof = records[0]["early_eos"]
            if change == "swap":
                records.reverse()
            elif change == "missing":
                del records[0]["early_eos"]
            elif change == "mode":
                proof["mode"] = "shadow"
            else:
                key, value = {"sent": ("early_sent", 0), "bool": ("early_verified", True),
                              "queue": ("early_candidates", 2)}[change]
                proof["counts"][key] = value
            (folder/"summary.json").write_bytes(canonical(data))
            (folder/"shutdown.json").write_bytes(canonical(records))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "early EOS"):
                audit.check(folder)

    def test_archive_keeps_exact_denominators_and_rejects_shifted_due_time(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            client = "a"*64
            plan = dict(schema=replay.SCHEMA, experimental=True, driver="threads", client_sha256=client,
                        protocol_sha256=digest(replay.client.__file__),
                        runtime_sha256=digest(replay.client.APP/"SHA256SUMS"),
                        samples=SAMPLES, lanes=8, owners=2, rate=16000, seconds=30, seed=1217, per_port=2)
            rows = replay.plan(SAMPLES, 8, 2, 30, 1217)
            for e in rows:
                answer(e, 90_000_000)
            result = replay.summarize(rows, 30, 2)
            value = dict(finals=result["total"]["final"]["n"], different_from_native=0)
            data = dict(**result, trace=replay.report_file(folder, rows), plan=plan, quality={"overall": value},
                        shutdown=[], dedicated_counts_verified=False, driver_failure=None)
            emit(folder/"plan.json", plan)
            emit(folder/"summary.json", data)
            with self.assertRaises(ValueError):
                audit.check(folder)
            pin = digest(folder/"summary.json")
            old = audit.check(folder, client_sha256=client, summary_sha256=pin)
            self.assertFalse(old["same_client"])
            self.assertNotIn("early_eos", old)
            self.assertEqual((old["paired_pass"], old["per_lane"]["all_on_time"]), (1, 8))
            with self.assertRaisesRegex(ValueError, "summary changed"):
                audit.check(folder, client_sha256=client, summary_sha256="0"*64)
            # Even with refreshed file hashes the schedule must be independently rebuilt.
            (folder/"events.jsonl").unlink()
            rows[0].due_ns += 1
            data["trace"] = replay.report_file(folder, rows)
            (folder/"summary.json").write_bytes(canonical(data))
            with self.assertRaisesRegex(ValueError, "audio arrival"):
                audit.check(folder, client_sha256=client)


if __name__ == "__main__":
    unittest.main()
