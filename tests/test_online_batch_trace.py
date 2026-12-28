"""Measured owner and client batch order, simulated stage timings and independent archive mutations."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_online_replay_general as fixture
from online_owner_fixture import make_manifest, make_owner
from test_online_selection import edit
from test_online_tail import loopback_misses
import test_online_quality as transcripts
from serving import batch_trace as server
import online_batch_trace as diagnostic
import audit_online_tail as tail
import audit_online_stability as stability
import audit_online_capacity as capacity
import audit_online_quality as quality

client = fixture.client


def simulated_stages(model):
    original = model.infer

    def infer(batch):
        start = time.perf_counter_ns()
        rows, stats = original(batch)
        elapsed = (time.perf_counter_ns() - start)/1e6
        n = max(len(row["tokens"])+int(row["eos"]) for row in rows)
        stats.update(features_ms=0., transfer_ms=0., encoder_ms=0., decoder_ms=round(elapsed, 3),
                     output_ms=0., batch_ms=elapsed, eos_work=(4, ((n+3)//4)*4, (n+3)//4))
        return rows, stats

    model.infer = infer


@contextmanager
def change_lines(path, rewrite):
    blob = path.read_bytes()
    rows = [json.loads(line) for line in blob.splitlines()]
    rewrite(rows)
    path.write_bytes(b"".join(client.canonical(row) + b"\n" for row in rows))
    try:
        yield
    finally:
        path.write_bytes(blob)


class TiedClocks(unittest.TestCase):
    def test_equal_backend_durations_unassigned_slots_and_fifo_with_tied_submissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / server.NAME
            epoch = 1_000_000_000
            ms = 1_000_000
            stages = dict(features_ms=.25, transfer_ms=.25, encoder_ms=.25, decoder_ms=.25, output_ms=.25, batch_ms=1.25)
            plan = dict(batch_trace=diagnostic.request("session"), diagnostic_only=True, arrival_pattern="independent")
            events = [dict(status=status) for status in (200, 200, 429, 200, 504)]
            physical = []
            for number, slots in enumerate(([1, 0], [3])):
                assigned = epoch + (10+number*6)*ms
                submitted, end = assigned-ms, assigned+2*ms
                rows = [[i, submitted, 200, 1] for i in slots]
                proof = client.identity([number, assigned, end, list(stages.values()), [r[:2] for r in rows]])
                physical.append(dict(number=number, assigned_ns=assigned, ended_ns=end, stage_ms=stages, rows=rows))
                for j,i in enumerate(slots):
                    events[i].update(batch_position=[number, j, len(slots), proof, 1], timing_ms=dict(queue=1.,backend=2.),
                                     reused=True, sent_ms=2., end_ms=20., error=None, kept_pace=i!=0, changed=i==0)
            path.write_bytes(b"".join(client.canonical(record)+b"\n" for record in physical))
            final = dict(execution_plan=dict(batch_trace=server.VERSION, max_tokens=256),
                         batch_trace=dict(plan["batch_trace"], state="complete", rows=3, batches=2, sha256=client.digest(path)),
                         counts=dict(batches=2), batch_size=4, calls=3, ready_ns=epoch-ms, exit_ns=epoch+30*ms,
                         physical_widths={"1":1, "2":1}, stage_ms={k:v*2 for k,v in stages.items()})
            def verify():
                return diagnostic.verify(root, plan, final, events, epoch, epoch+25*ms)
            report = verify()
            self.assertEqual((report["assigned"],report["unassigned"]), (3,2))
            self.assertEqual(report["physical_order"]["widths"]["2"]["changed_by_row"], [0,1])
            self.assertEqual(report["stage_ms_by_width"]["2"]["outside_batch_ms"]["p99"], .75)
            with change_lines(path, lambda rows: rows[0]["rows"].reverse()):
                with patch.dict(final["batch_trace"], sha256=client.digest(path)), self.assertRaises(ValueError):
                    verify()
            with patch.dict(events[2], batch_position=events[3]["batch_position"]), self.assertRaises(ValueError):
                verify()
            with self.assertRaises(ValueError):
                diagnostic.position(dict(batch_position=[0,0,2,"payload"]), {})


class Physical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = cls.case = fixture.Replay()
        case.setUp()
        cls.addClassCleanup(case.doCleanups)
        audio = case.root / "audio"
        audio.mkdir()
        case.manifest = make_manifest(audio, (5201, 6900, 9300))
        ctx, one, sim = make_owner(case.root / "base", "offline", 1)
        sim.transform = transcripts.transform(False)
        with redirect_stdout(io.StringIO()):
            assert fixture.offline(ctx, one, [case.manifest], time.monotonic_ns()) == 0
        cls.labels = audio / "labels.jsonl"
        with cls.labels.open("w") as stream:
            for i, label in enumerate(transcripts.SERIAL):
                print(json.dumps(dict(request_id=f"fixture{i}", reference=label)), file=stream)
        cls.args = SimpleNamespace(reference=ctx.run, manifest=case.manifest, expect_id=ctx.key,
                                   recorded_stage=fixture.ROOT, deadline_ms=1000, min_seconds=0, require_reply_proof=True)
        cls.build = tail.recorded(fixture.ROOT)
        cls.trial = trial = case.root / "diagnostic"
        case.ctx, case.one, case.sim = make_owner(trial, "online", 4, run="live", wait_ms=3, diagnose=True, interval=4)
        case.sim.transform = transcripts.transform(False)
        simulated_stages(case.sim)
        cls.out = case.output = trial / "replay"
        cmd = [sys.executable, "-IBS", fixture.ROOT / "tools/replay_online.py", "--owner", case.ctx.run,
               "--expect-id", case.ctx.key, "--device", "cpu", "--engine", "eager", "--manifest", case.manifest,
               "--clients", "4", "--audio-seconds", "1", "--window-seconds", "1", "--deadline-ms", "1000",
               "--arrival-pattern", "independent", "--arrival-seed", "17", "--stop", "--reference", ctx.run,
               "--quality-labels", cls.labels, "--output", cls.out, "--diagnose-batches"]
        with case.live():
            proc = subprocess.run(cmd, capture_output=True, timeout=30)
        assert proc.returncode in (0, 2), proc.stderr
        cls.summary = client.load(cls.out / "summary.json")
        cls.raw = cls.trial / "live/batches.jsonl"
        cls.end = cls.trial / "live/exit.json"
        cls.events = case.events()
        cls.physical = case.sim.inputs[:]
        cls.late = bool(loopback_misses(cls.summary, cls.events, 1000))
        assert proc.returncode == (2 if cls.late else 0)

    def audit(self):
        context = dict(retain_events=True)
        report = tail.trial(self.args, self.trial, self.build, ["init"], context=context)
        return report, context

    def test_model_input_order_stages_and_ownership(self):
        self.assertTrue(self.summary["diagnostic_only"])
        self.assertEqual(self.summary["batch_review_sha256"], client.digest(Path(diagnostic.__file__)))
        signed = dict(condition_sha256="synthetic", trial=1, status=stability.PASS, diagnostic_only=True)
        condition, = stability.summarize_conditions([signed], None)
        self.assertIsNone(condition["if_iid_zero_failure_upper95_percent"])
        self.assertIsNone(self.summary["complete_audio_x"])
        self.assertEqual(self.summary["batch_measurement"]["state"], "verified")
        self.assertTrue(self.build["batch_trace"])
        self.assertEqual(self.raw.stat().st_mode & 0o777, 0o600)
        report, context = self.audit()
        measured = report["batch_diagnostics"]
        self.assertTrue(report["diagnostic_only"])
        self.assertTrue(measured["decoder_work_checked"])
        self.assertEqual((measured["assigned"], measured["unassigned"]), (11, 0))
        self.assertEqual(measured["batches"], len(self.physical))
        self.assertEqual(measured["sha256"], client.digest(self.raw))
        captured = [json.loads(line) for line in self.raw.read_bytes().splitlines()]
        self.assertEqual(len(captured), len(self.physical))
        for batch, (record, inputs) in enumerate(zip(captured, self.physical, strict=True)):
            self.assertEqual(record["number"], batch)
            self.assertEqual(set(record["stage_ms"]), set(server.STAGES))
            self.assertEqual(len(inputs), len(record["rows"]))
            for j, (row, submitted) in enumerate(zip(record["rows"], inputs, strict=True)):
                slot, stamp, code, generated = row
                e = self.events[slot]
                k = e["index"]
                self.assertEqual(submitted, ("fr" if k % 2 else "en", k+23))
                self.assertEqual(e["batch_position"][:3], [batch, j, len(inputs)])
                self.assertEqual(e["batch_position"][-1], generated)
                self.assertEqual(e["timing_ms"]["queue"], (record["assigned_ns"]-stamp)/1e6)
                self.assertEqual((code, generated), (200, 1))
        self.assertEqual(stability.diagnostics(context, fixture.ROOT, report)["width_attribution"], "measured")
        with self.assertRaisesRegex(ValueError, "diagnostic replay"):
            capacity.owner_context(context, dict(options={}, source={}))
        for f in [self.raw, self.end, self.out / "summary.json", self.out / "events.jsonl"]:
            for private in transcripts.SERIAL + ["fixture0", '"text"', '"tokens"', '"request_id"', 'replay-']:
                self.assertNotIn(private, f.read_text())

    def test_reviews_use_measured_positions_only(self):
        for name, file in (("quality", "online-quality.json"), ("stability", "stability.json")):
            directory = self.case.root / name
            cmd = [sys.executable, "-IBS", fixture.ROOT / f"tools/audit_online_{name}.py",
                   "--trial", self.trial, "--reference", self.args.reference, "--manifest", self.args.manifest,
                   "--expect-id", self.args.expect_id, "--deadline-ms", "1000", "--labels", self.labels,
                   "--max-error-percent", "0", "--max-delta-pp", "0", "--output", directory]
            if name == "quality":
                cmd += ["--batch-attribution", "--require-client-counts"]
            p = subprocess.run(cmd, capture_output=True, timeout=30)
            self.assertEqual(p.returncode, 2 if self.late else 0, p.stderr)
            trial = client.load(directory / file)["trials"][0]
            self.assertTrue(trial["diagnostic_only"])
            if name == "quality":
                measured = trial["batch_attribution"]
                self.assertEqual(measured["status"], "measured")
                self.assertEqual(measured["batches"], len(self.physical))
                self.assertNotIn("split_pairs", measured)
            else:
                self.assertEqual(trial["diagnostic"]["width_attribution"], "measured")
                self.assertTrue(all("physical_width" in item and "inferred_width" not in item
                                    for item in trial["diagnostic"]["associations"]))

    def test_resealed_server_trace_cannot_hide_wrong_slot_stage_or_clock(self):
        def reorder(rows):
            x, y = rows[0]["rows"][0], rows[-1]["rows"][-1]
            x[0], y[0] = y[0], x[0]
        for i, mutation in enumerate((
                reorder, lambda a: a.pop(), lambda a: a.reverse(), lambda a: a.append(a[-1]),
                lambda a: a[0]["rows"][0].__setitem__(1, a[0]["rows"][0][1]-1),
                lambda a: a[0]["rows"][0].__setitem__(2, 422),
                lambda a: a[0]["rows"][0].__setitem__(3, 2),
                lambda a: a[-1].update(assigned_ns=a[0]["assigned_ns"]),
                lambda a: a[0]["stage_ms"].update(transfer_ms=.0001),
                lambda a: a[0]["stage_ms"].update(transfer_ms=1.e99),
                lambda a: a[0].update(unexpected=True))):
            with self.subTest(i=i), change_lines(self.raw, mutation):
                with edit(self.end, lambda obj: obj["batch_trace"].update(sha256=client.digest(self.raw))):
                    with self.assertRaises(tail.BAD_INPUT):
                        self.audit()
        with edit(self.end, lambda obj: obj["stage_ms"].update(decoder_ms=1.e99)), self.assertRaises(tail.BAD_INPUT):
            self.audit()

    def test_resealed_client_events_wrong_origin_and_wrong_build(self):
        for i, change in enumerate((lambda rows: rows[0].pop("batch_position"),
                                    lambda rows: rows[0]["batch_position"].__setitem__(1, True),
                                    lambda rows: rows[0]["batch_position"].__setitem__(3, "a"*64),
                                    lambda rows: rows[0].update(batch_position=rows[-1]["batch_position"]))):
            events = self.out / "events.jsonl"
            with self.subTest(i=i), change_lines(events, change):
                with edit(self.out / "summary.json", lambda obj: obj.update(trace_sha256=client.digest(events))):
                    with self.assertRaises(tail.BAD_INPUT):
                        self.audit()
        with edit(self.out / "summary.json", lambda r:r["batch_measurement"].update(epoch_ns=1)):
            with self.assertRaises(tail.BAD_INPUT):
                self.audit()
        with self.assertRaises(tail.BAD_INPUT):
            tail.trial(self.args, self.trial, dict(self.build, batch_trace=False), ["init"])

    def short(self, name, *, paired=False, diagnostic=True, overwrite=False, no_stages=False, close=False):
        case = self.case
        path = case.root / name
        case.ctx, case.one, case.sim = make_owner(path, "online", 4, run="live", wait_ms=4, diagnose=diagnostic)
        case.sim.transform = transcripts.transform(False)
        if paired:
            def reject(queries, rows):
                transcripts.transform(False)(queries, rows)
                for row in rows:
                    if row["tokens"][0] == 24:
                        row.update(eos=False)
            case.sim.transform = reject
        if not no_stages:
            simulated_stages(case.sim)
        else:
            case.sim.timings = False
        case.output = path / "replay"
        if overwrite:
            (case.ctx.run / server.NAME).write_bytes(b"existing")
        args = dict(owner=case.ctx.run, manifest=case.manifest, output=case.output, clients=6,
                    audio_seconds=1, window_seconds=1, deadline_ms=1000, reference=self.args.reference)
        with case.live() as ready, fixture.close_successful_replies(ready["ports"][1], enabled=close):
            with self.assertRaisesRegex(ValueError, "both owner and replay"):
                case.replay(**args, diagnose_batches=not diagnostic)
            self.assertFalse(case.output.exists())
            summary = case.replay(**args, diagnose_batches=diagnostic)
        final = client.load(case.ctx.run / "exit.json")
        self.assertTrue(final["stopped_cleanly"])
        self.assertEqual(summary["accounting"], "matched")
        return path, summary, final

    def test_closed_connection_preserves_real_batch_rows_and_steps(self):
        path, summary, final = self.short("closed", close=True)
        self.assertFalse(summary["ok"])
        context = dict(retain_events=True)
        report = tail.trial(self.args, path, self.build, ["init"], context=context)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["serial_steps_checked"])
        rows = [e for e in context["events"] if client.closed_reply(e)]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all("batch_position" in e for e in rows))
        self.assertEqual(final["calls"], summary["total"]["successful"] + len(rows))
        groups = quality.attribution(context, fixture.ROOT, report["reply_check"])
        self.assertEqual(groups["status"], "measured")
        self.assertEqual(sum(sum(g["undelivered_by_row"]) for g in groups["widths"].values()), 3)

    def test_status_422_is_measured_and_default_protocol_stays_uninstrumented(self):
        path, summary, final = self.short("partial", paired=True)
        self.assertFalse(summary["ok"])
        self.assertGreater(final["counts"]["422"], 0)
        context = dict(retain_events=True)
        review = tail.trial(self.args, path, self.build, ["init"], context=context)
        self.assertEqual(review["status"], "failed")
        groups = quality.attribution(context, fixture.ROOT, review["reply_check"])
        self.assertEqual(groups["status"], "measured")
        self.assertEqual(sum(sum(g["undelivered_by_row"]) for g in groups["widths"].values()), final["counts"]["422"])
        proof = stability.diagnostics(context, fixture.ROOT, review)
        self.assertTrue(any("row" in m for item in proof["missed_waves"] for m in item["misses"]))
        with patch.object(server.TracedOwner, "__init__", side_effect=AssertionError):
            path, summary, final = self.short("default", diagnostic=False)
        self.assertFalse((path / "live" / server.NAME).exists())
        self.assertNotIn("batch_trace", final)
        self.assertNotIn("diagnostic_only", summary)
        self.assertTrue(all("batch_position" not in event for event in self.case.events()))

    def test_exhaustion_incomplete_measurement_and_file_conflict_still_drain(self):
        self.assertEqual((server._HEADER.size+server._ROW.size)*server.MAX_ROWS, 11010048)
        for case in ("overflow", "broken", "existing"):
            bound = 1 if case == "overflow" else server.MAX_ROWS
            with self.subTest(case=case), patch.object(server, "MAX_ROWS", bound):
                path, summary, final = self.short(case, overwrite=case == "existing", no_stages=case == "broken")
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["batch_measurement"]["state"], "invalid_evidence")
                self.assertIn("batch_diagnostics_unverified", summary["issues"])
                file = path / "live" / server.NAME
                if case == "existing":
                    self.assertEqual(final["batch_trace"]["state"], "write_failed")
                    self.assertEqual(file.read_bytes(), b"existing")
                else:
                    self.assertIn(final["batch_trace"]["state"], {"row_limit", "unexpected_traffic", "invalid_measurement"})
                    self.assertFalse(file.exists())
                with self.assertRaises(tail.BAD_INPUT):
                    tail.trial(self.args, path, self.build, ["init"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
