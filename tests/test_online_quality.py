"""Real loopback, synthetic transcripts and private aggregate-only diagnostics."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_online_replay_general as fixture
from online_owner_fixture import make_manifest, make_owner
from test_online_selection import edit
from test_online_tail import loopback_misses
import audit_online_quality as quality
import online_quality as capture

pc = fixture.client
SERIAL = ["Orchid sunrise", "Maple valley", "Silver cloud"]
CHANGED = ["Orchid sunrise", "MAPLE valley.", "Silver moon"]


def transform(changed):
    def apply(queries, rows):
        for r in rows:
            k = r["tokens"][0]-23
            r["text"] = (CHANGED if changed else SERIAL)[k]
            if changed:
                r["tokens"][0] += 11
        return rows
    return apply


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = cls.case = fixture.Replay()
        case.setUp()
        cls.addClassCleanup(case.doCleanups)
        audio = case.root / "recordings"
        audio.mkdir()
        case.manifest = make_manifest(audio, (5201, 5200, 5300))
        cls.labels = audio / "labels.jsonl"
        with cls.labels.open("w") as stream:
            for i, text in enumerate(SERIAL):
                print(json.dumps(dict(request_id=f"fixture{i}", reference=text)), file=stream)
        for changed, name, count in ((False, "reference", 1), (True, "alternative", 1),
                                     (False, "serial_repeats", 2), (True, "repeats", 2)):
            ctx, one, sim = make_owner(case.root / name, "offline", 2 if changed else 1)
            sim.transform = transform(changed)
            with redirect_stdout(io.StringIO()):
                assert fixture.offline(ctx, one, [case.manifest]*count, time.monotonic_ns()) == 0
            setattr(cls, name, ctx.run)
        for changed, name in ((False, "exact"), (True, "variant"), (True, "unsigned_slots"),
                              (False, "closed"), (False, "incomplete")):
            path = case.root / name
            setattr(cls, name, path)
            case.ctx, case.one, case.sim = make_owner(path, "online", 4, run="live", capacity=48)
            case.sim.transform = transform(changed)
            if name == "incomplete":
                def partial(queries, rows):
                    transform(False)(queries, rows)
                    for r in rows:
                        if r["tokens"][0] == 24:
                            r.update(eos=False)
                case.sim.transform = partial
            case.output = path / "replay"
            cmd = [sys.executable, "-BS", fixture.ROOT / "tools/replay_online.py",
                   "--owner", case.ctx.run, "--expect-id", case.ctx.key, "--device", "cpu",
                   "--engine", "eager", "--manifest", case.manifest, "--reference", cls.reference,
                   "--clients", "4", "--audio-seconds", "1", "--window-seconds", "1",
                   "--arrival-pattern", "shuffled", "--arrival-seed", "17", "--stop",
                   "--deadline-ms", "1000", "--output", case.output]
            if name != "unsigned_slots":
                cmd += ["--quality-labels", cls.labels]
            with case.live() as ready, fixture.close_successful_replies(ready["ports"][1], enabled=name == "closed"):
                proc = subprocess.run(cmd, capture_output=True, timeout=30)
            assert proc.returncode in (0, 2), proc.stderr
            summary = pc.load(case.output / "summary.json")
            assert summary == json.loads(proc.stdout)
            rows = case.events()
            if name == "closed":
                assert proc.returncode == 2 and not summary["ok"]
                assert summary["total"]["errors"] == {"connection_lost": 2, "not_sent": 6}
            elif name == "incomplete":
                assert proc.returncode == 2 and not summary["ok"] and summary["total"]["errors"]["http_422"] > 0
            elif changed:
                assert proc.returncode == 2 and not summary["ok"] and summary["changed"] == len(rows)
                assert all(r["error"] is None and r["changed"] for r in rows)
            else:
                cls.misses = loopback_misses(summary, rows, 1000)
                assert proc.returncode == (2 if cls.misses else 0)
            if name != "unsigned_slots":
                assert summary["quality_result"]["state"] == "complete"
                assert summary["quality_result"]["scored"] == summary["total"]["successful"]
            for file in case.output.glob("*.json*"):
                data = file.read_text().casefold()
                assert not any(value.casefold() in data for value in SERIAL + CHANGED + ["fixture0", '"tokens"', '"text"'])

    def launch(self, folder, path, code, *opts):
        output = self.case.root / folder
        cmd = [sys.executable, "-IBS", fixture.ROOT / "tools/audit_online_quality.py",
               "--trial", path, "--reference", self.reference, "--manifest", self.case.manifest,
               "--labels", self.labels, "--expect-id", self.case.ctx.key, "--deadline-ms", "1000",
               "--output", output, *opts]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, code, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data, pc.load(output / "online-quality.json"))
        self.assertFalse(data["production_approved"] or data["stable_capacity_verified"])
        for item in SERIAL + CHANGED + ["fixture0", '"tokens"', '"text"', str(self.case.root), '"owner_pid"']:
            self.assertNotIn(item.casefold(), result.stdout.decode().casefold())
        return data["trials"][0]

    def test_exact_output_and_full_independent_counts(self):
        row = self.launch("review-exact", self.exact, 2 if self.misses else 0,
                          "--require-client-counts", "--max-error-percent", "0", "--max-delta-pp", "0")
        self.assertEqual(row["quality_status"], "met_quality_limits")
        self.assertEqual(row["client_counts"], row["independently_recomputed"])
        self.assertEqual(row["verified_matches"], {"serial": 16})
        self.assertEqual(row["independently_recomputed"]["request_exposure"]["wer"]["full_percent"], 0)
        self.assertEqual(row["independently_recomputed"]["recording_average"]["cer"]["full_percent"], 0)
        self.assertEqual(row["strict_recorded_pass"], not self.misses)

    def test_changed_counts_client_only_until_verified_by_matching_input_and_signature(self):
        unknown = self.launch("review-unmatched", self.variant, 2)
        self.assertEqual(unknown["strict_status"], "failed")
        self.assertEqual(unknown["quality_status"], "insufficient_evidence")
        self.assertEqual(unknown["verified_matches"], {"unknown": 16})
        self.assertEqual(unknown["independently_recomputed"]["scored_requests"], 0)
        self.assertEqual(unknown["client_counts"]["scored_requests"], 16)
        matched = self.launch("review-matched", self.variant, 2, "--alternative", self.alternative,
                              "--max-error-percent", "100", "--max-delta-pp", "100")
        self.assertEqual(matched["strict_status"], "failed")
        self.assertEqual(matched["status"], "failed")
        self.assertEqual(matched["quality_status"], "met_quality_limits")
        self.assertEqual(matched["verified_matches"], {"alternative": 16})
        v = matched["independently_recomputed"]
        self.assertEqual(matched["client_counts"], v)
        self.assertEqual(v["request_exposure"]["wer"]["reference_units"], 32)
        self.assertEqual(v["recording_average"]["wer"]["reference_units"], 6)
        self.assertAlmostEqual(v["recording_average"]["wer"]["full_percent"], 100/6)
        for key in ("tokens_only", "normalization_only", "normalized_content", "wer_higher", "wer_equal"):
            self.assertGreater(v["changed_scored_only"][key], 0)
        failed = self.launch("low-limit", self.variant, 2, "--alternative", self.alternative, "--max-delta-pp", "0")
        self.assertEqual(failed["quality_status"], "failed")

    def test_aggregate_mismatch_is_insufficient_even_with_alternative(self):
        result = self.launch("no-slots", self.unsigned_slots, 2, "--alternative", self.alternative)
        self.assertEqual(result["reply_evidence"], "no_per_reply_proof")
        self.assertIsNone(result["client_counts"])
        self.assertEqual(result["quality_status"], "insufficient_evidence")
        self.assertIsNone(result["independently_recomputed"]["request_exposure"]["wer"]["observed_percent"])

    def test_alternative_repeats_verify_one_signature_per_recording(self):
        row = self.launch("same-order", self.variant, 2, "--alternative", self.repeats,
                          "--max-error-percent", "100")
        self.assertEqual((row["strict_status"], row["quality_status"]), ("failed", "met_quality_limits"))
        self.assertEqual(row["verified_matches"], {"alternative": 16})
        self.assertEqual(row["client_counts"], row["independently_recomputed"])
        self.assertEqual(row["alternative_work"], [dict(orders=2, calls=6, physical_widths={"1": 2, "2": 2},
                                                       fixed_steps_by_width=None)])
        files = quality.tail.reference_files(self.repeats)
        files.extend([self.repeats / "outputs/001.jsonl", self.repeats / "outputs/001.trace.json"])
        self.assertEqual(row["alternatives_sha256"], [pc.identity([pc.digest(f) for f in files])])
        for i, opts in enumerate((("--reference", self.serial_repeats),
                                  ("--alternative", self.repeats, "--alternative", self.repeats))):
            bad = self.launch(f"wrong-owner-{i}", self.variant, 2, *opts)
            self.assertEqual((bad["phase"], bad["status"]), ("offline_counts", "invalid_evidence"))

    def test_replica_input_and_private_destination(self):
        base = self.case.root
        items = list(quality.records(self.case.manifest))
        bad = base / "tampered.jsonl"
        for i, (rows, width) in enumerate((
            (items, 1), (items, 33), (items, True), ([], 2),
            ([items[0], items[0]], 2),
            ([dict(items[0], pcm_sha256="0" * 64)], 3),
            ([dict(items[0], path=".")], 2),
        )):
            bad.write_bytes(b"".join(pc.canonical(r) + b"\n" for r in rows))
            target = base / f"invalid-copy-{i}.jsonl"
            with self.assertRaises(quality.tail.BAD_INPUT):
                quality.replica_manifest(bad, target, width)
            self.assertFalse(target.exists())
        symlink = base / "dangling.jsonl"
        symlink.symlink_to(base / "absent")
        with self.assertRaises(quality.tail.BAD_INPUT):
            quality.replica_manifest(self.case.manifest, symlink, 2)
        self.assertFalse((base / "absent").exists())

    def test_replica_width_rows_and_repeat_ownership(self):
        duplicated = self.case.root / "replicas.jsonl"
        cmd = [sys.executable, "-IBS", fixture.ROOT / "tools/audit_online_quality.py", "prepare-replicas",
               "--manifest", self.case.manifest, "--batch-size", "2", "--output", duplicated]
        made = subprocess.run(cmd, capture_output=True, timeout=30, check=True)
        self.assertEqual(json.loads(made.stdout)["rows"],6)
        self.assertEqual(duplicated.stat().st_mode & 0o777,0o600)
        self.assertNotEqual(subprocess.run(cmd,capture_output=True,timeout=30).returncode,0)
        copies = list(quality.records(duplicated))
        for i, d in enumerate(copies):
            self.assertEqual(d["request_id"],f"av-repeat-{i//2}-{i%2}")
        def emit(tag,width,order,repeats):
            ctx,owner,sim = make_owner(self.case.root / tag, "offline", width)
            def by_position(queries, rows):
                for j,r in enumerate(rows):
                    transform(j==1)(queries,[r])
                return rows
            sim.transform = by_position
            with redirect_stdout(io.StringIO()):
                self.assertEqual(fixture.offline(ctx, owner, [order]*repeats, time.monotonic_ns()),0)
            return ctx.run
        owner = emit("pair-check",2,duplicated,2)
        verified = self.launch("pair-verified",self.variant,2,"--replica-alternative",owner)
        self.assertEqual(verified["verified_matches"],{"alternative":16})
        self.assertEqual(verified["alternative_work"][0]["replicas_per_input"],2)
        self.assertEqual(verified["alternative_work"][0]["calls"],12)
        self.assertEqual(verified["strict_status"],"failed")
        wrong = self.case.root / "swapped.jsonl"
        copies[0]["path"],copies[2]["path"] = copies[2]["path"],copies[0]["path"]
        copies[0]["pcm_sha256"],copies[2]["pcm_sha256"] = copies[2]["pcm_sha256"],copies[0]["pcm_sha256"]
        wrong.write_bytes(b"".join(pc.canonical(r)+b"\n" for r in copies))
        for i, opts in enumerate((("--alternative",owner),("--replica-alternative",self.repeats),
                                  ("--replica-alternative",owner,"--replica-alternative",owner),
                                  ("--replica-alternative",emit("bad-order",2,wrong,2)),
                                  ("--replica-alternative",emit("one-order",2,duplicated,1)),
                                  ("--replica-alternative",emit("other-width",3,duplicated,2)))):
            row = self.launch(f"replica-bad-{i}",self.variant,2,*opts)
            self.assertEqual((row["phase"],row["status"]),("offline_counts","invalid_evidence"))

    def test_must_verify_each_alternative_order_and_trace(self):
        def change_rows(root, fn):
            file = root / "outputs/001.jsonl"
            rows = [json.loads(r) for r in file.read_bytes().splitlines()]
            fn(rows)
            file.write_bytes(b"".join(pc.canonical(r)+b"\n" for r in rows))

        def change_json(root, file, fn):
            path = root / file
            value = json.loads(path.read_bytes())
            fn(value)
            path.write_bytes(pc.canonical(value))

        def change_totals(root, **counts):
            change_json(root, "summary.json", lambda s: s["orders"][1].update(counts))
            change_json(root, "outputs/001.trace.json", lambda s: s["summary"].update(counts))

        def symlink(root):
            file = root / "outputs/001.jsonl"
            file.unlink()
            file.symlink_to("000.jsonl")

        cases = (
            lambda p: change_rows(p, lambda a: a[1].update(text="Maple valley")),
            lambda p: change_rows(p, lambda a: a[0].update(tokens=[97])),
            lambda p: change_rows(p, lambda a: a[0].update(pcm_sha256="0"*64)),
            lambda p: change_rows(p, lambda a: a[2].update(ok=False)),
            lambda p: change_rows(p, lambda a: a.pop()),
            lambda p: change_json(p, "outputs/001.trace.json", lambda z: z["rows"].reverse()),
            lambda p: change_json(p, "outputs/001.trace.json", lambda z: z["rows"][1].__setitem__(4, 0)),
            lambda p: change_json(p, "summary.json", lambda s: s.update(physical_widths={"2": 3})),
            lambda p: change_json(p, "summary.json", lambda s: s.update(calls=3)),
            lambda p: (p / "outputs/001.trace.json").unlink(),
            lambda p: (p / "outputs/002.jsonl").touch(),
            lambda p: change_totals(p, tokens=42),
            lambda p: change_totals(p, prepared_ahead=1), symlink)
        for i, mutate in enumerate(cases):
            with self.subTest(case=i):
                root = shutil.copytree(self.repeats, self.case.root / f"bad-{i}")
                mutate(root)
                bad = self.launch(f"invalid-owner-{i}", self.variant, 2, "--alternative", self.alternative,
                                  "--alternative", root)
                self.assertEqual((bad["phase"], bad["status"]), ("offline_counts", "invalid_evidence"))
                self.assertNotIn("independently_recomputed", bad)

    def test_consumed_work_on_a_closed_connection_cannot_earn_credit(self):
        row = self.launch("closed-review", self.closed, 2, "--require-client-counts")
        self.assertEqual(row["strict_status"], "failed")
        self.assertEqual(row["quality_status"], "insufficient_evidence")
        self.assertEqual((row["scheduled"], row["delivered"], row["undelivered"]), (16, 8, 8))
        self.assertEqual((row["outcomes"]["connection_lost"], row["outcomes"]["unsent"]), (2, 6))
        for source in ("independently_recomputed", "client_counts"):
            self.assertEqual(row[source]["missing_requests"], 8)
            self.assertIsNone(row[source]["request_exposure"]["wer"]["full_percent"])
        events = [json.loads(line) for line in (self.closed / "replay/events.jsonl").read_bytes().splitlines()]
        logs = [json.loads(line) for line in (self.closed / "replay" / capture.FILE).read_bytes().splitlines()]
        for event, log in zip(events, logs, strict=True):
            if event["error"] is not None:
                self.assertIsNone(log["signature"])
                self.assertIsNone(log["counts"])
            if event["error"] == "connection_lost":
                self.assertTrue(pc.closed_reply(event))
                self.assertGreater(event["timing_ms"]["backend"], 0)

    def test_no_eos_responses_are_not_errors_on_the_remaining_transcripts(self):
        row = self.launch("no-eos", self.incomplete, 2)
        self.assertEqual(row["outcomes"]["http_422"], row["undelivered"])
        self.assertEqual(row["delivered"] + row["undelivered"], row["scheduled"])
        self.assertEqual(row["signature_changes"], 0)
        self.assertEqual(row["quality_status"], "insufficient_evidence")
        for source in ("independently_recomputed", "client_counts"):
            measured = row[source]
            self.assertEqual(measured["missing_requests"], row["undelivered"])
            self.assertEqual(measured["missing_recordings"], 1)
            self.assertEqual(measured["request_exposure"]["wer"]["observed_percent"], 0)
            self.assertIsNone(measured["request_exposure"]["wer"]["full_percent"])

    @contextmanager
    def alter(self, fn):
        path = self.exact / "replay" / capture.FILE
        data = path.read_bytes()
        rows = [json.loads(x) for x in data.splitlines()]
        fn(rows)
        path.write_bytes(b"".join(pc.canonical(r) + b"\n" for r in rows))
        try:
            with edit(path.parent / "summary.json", lambda s: s["quality_result"].update(file_sha256=pc.digest(path))):
                yield
        finally:
            path.write_bytes(data)

    def test_rehashed_tampering_cannot_change_original_verdict(self):
        for i, fn in enumerate((lambda a: a.reverse(), lambda a: a.pop(), lambda a: a.append(a[0]),
                                lambda a: a[0].update(signature="0"*64),
                                lambda a: a[0]["counts"].update(word_errors=1),
                                lambda a: a[0]["counts"].update(hyp_chars=True),
                                lambda a: a[0].update(counts=None))):
            with self.subTest(i=i), self.alter(fn):
                row = self.launch(f"tampered-{i}", self.exact, 2)
                self.assertEqual(row["phase"], "ordered_replies")
                self.assertEqual(row["status"], "invalid_evidence")
                self.assertEqual(row["strict_status"], "failed" if self.misses else "met_recorded_targets")
        raw = self.labels.read_bytes()
        try:
            self.labels.write_bytes(raw.replace(b"Silver", b"Summer"))
            self.assertEqual(self.launch("wrong-labels", self.exact, 2)["status"], "invalid_evidence")
        finally:
            self.labels.write_bytes(raw)


class Accounting(unittest.TestCase):
    def test_reallocated_steps_fail_even_if_fixed_decoder_totals_still_pass(self):
        from models.whisper.fixed_decoder import bind
        plan = dict(engine="eager", dtype="float16", device="910B3", eager_frontend="full",
                    batch_size=2, eos_interval=4, max_tokens=8, context=dict(prompt=4, target=448, encoder=1500),
                    cache={"self": [4, 2, 2, 6, 12, 64], "cross": [4, 2, 2, 6, 1500, 64]}, kernels={},
                    graphs=dict(decoder_layers=4, encoder_output=[2, 1500, 384]))
        bind(plan, "prefill-graph")
        rows = [dict(samples=n, tokens=[25]*k, error=None) for n, k in ((1, 1), (3, 4), (2, 2))]
        slots = {}
        for width, steps in ((1, 6), (2, 14)):
            live = dict(prefill_calls=2, steps=steps, captures=1, replays=steps,
                        prefix_captures=1, prefix_checks=1, prefix_replays=2)
            slots[str(width)] = dict(kv_bytes=width*plan["decoder_trial"]["kv_bytes_per_row"], capture_ms=1,
                                     live=live, warmup={k: 0 for k in live})
        summary = dict(calls=6, physical_widths={"1": 2, "2": 2},
                       fixed_decoder=dict(mode="prefill-graph", failed=False, slots=slots),
                       frontend=dict(mode="full", rows=6, computed_frames=18000, prepared_rows=0, compact_rows=0),
                       decoder_work=dict(interval=4, limit=8, rows=6, batches=4, decoder_steps=24,
                                         host_eos_checks=6, tail_steps=10, row_steps=40,
                                         valid_row_steps=20, tail_row_steps=16))
        result = quality.offline_work(plan, summary, rows, 2)
        self.assertEqual(result["fixed_steps_by_width"], {"1": 6, "2": 14})
        for k in ("steps", "replays"):
            slots["1"]["live"][k] += 1
            slots["2"]["live"][k] -= 1
        quality.tail.check_decoder(plan, summary)
        with self.assertRaisesRegex(ValueError, "steps by physical width"):
            quality.offline_work(plan, summary, rows, 2)

    def test_exact_backend_grouping_and_ambiguous_timing(self):
        events = [dict(error=None, changed=i == 0, pair=i//2, timing_ms=dict(backend=25, queue=i+1))
                  for i in range(4)]
        final = dict(counts=dict(batches=1), physical_widths={"4": 1})
        observed = quality.batch_rows(events, final)
        self.assertEqual(observed["status"], "inferred")
        self.assertEqual(observed["widths"]["4"]["changed_by_row"], [0, 0, 0, 1])
        self.assertEqual(observed["same_batch_pairs_changed"], {"later": 1, "neither": 1})
        with patch.dict(final["counts"], batches=2):
            self.assertEqual(quality.batch_rows(events, final)["status"], "ambiguous_batch_durations")
        with patch.dict(events[1]["timing_ms"], queue=1):
            self.assertEqual(quality.batch_rows(events, final)["status"], "ambiguous_queue_order")
        with patch.dict(events[0], error="http_429"):
            self.assertEqual(quality.batch_rows(events, final)["status"], "incomplete_delivery")

    def test_retention_bound_metadata_and_failure_slot(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "outputs").mkdir()
            source = dict(tokens=[1], text=SERIAL[0])
            (root / "outputs/000.jsonl").write_bytes(pc.canonical(source)+b"\n")
            labels = root / "labels.jsonl"
            labels.write_bytes(pc.canonical(dict(request_id="input", reference=SERIAL[0]))+b"\n")
            baseline = pc.identity([[1], SERIAL[0]])
            signed = [(0, "input", "en", 8000, "-")]
            cache = capture.Capture(labels, signed, [baseline])
            cache.observe(0, baseline, SERIAL[0])
            self.assertEqual(cache.retained, 0)
            values = ["extra " + str(n) for n in range(8)]
            signatures = [pc.identity([[2], x]) for x in values]
            for sig, text in zip(signatures, values):
                cache.observe(0, sig, text)
            self.assertEqual(len(cache.extra[0]), capture.MAX_VARIANTS)
            events = [dict(index=0, error=None) for _ in values]
            events.append(dict(index=0, error="http_429"))
            signatures.append(None)
            with patch.object(capture, "errors", wraps=capture.errors) as edits:
                result = cache.finish(root, root, events, signatures)
                self.assertEqual(edits.call_count, capture.MAX_VARIANTS)
            self.assertEqual(result["state"], "limited")
            self.assertEqual(result["retention_limited"], 4)
            self.assertEqual(result["scored"], 4)
            slots = list(capture.records(root / capture.FILE))
            self.assertTrue(all(x["signature"] and x["counts"] is None for x in slots[4:8]))
            self.assertIsNone(slots[-1]["signature"])
            self.assertIsNone(slots[-1]["counts"])
            refs = [["orchid", "sunrise"]]
            primary = [capture.counts(refs[0], SERIAL[0], SERIAL[0])]
            known = [{baseline: primary[0]}]
            for event in events[:-1]:
                event["changed"] = True
            context = dict(baseline=[baseline], events=events,
                           result=dict(quality_result=result, reply_sha256=pc.identity(signatures)))
            measured = quality.Scores(refs, primary)
            verified = quality.Scores(refs, primary)
            hits, dropped = quality.check_slots(root / capture.FILE, context, refs, known, primary, measured, verified)
            self.assertEqual(hits, {"unknown": 8})
            self.assertEqual(dropped, 4)
            self.assertEqual(measured.summary({0: 9})["scored_requests"], 4)
            self.assertEqual(verified.summary({0: 9})["scored_requests"], 0)
            context["result"]["reply_sha256"] = "f"*64
            with self.assertRaises(ValueError):
                quality.check_slots(root / capture.FILE, context, refs, known, primary, measured, verified)
            with patch.object(capture, "MAX_BYTES", 1):
                cache = capture.Capture(labels, signed, [baseline])
                cache.observe(0, signatures[0], values[0])
                self.assertEqual(cache.retained, 0)

    def test_missing_slots_never_shrink_the_planned_denominator(self):
        base = [capture.counts(["one"], "one", "one"), capture.counts(["two"], "two", "two")]
        score = quality.Scores([["one"], ["two"]], base)
        score.add(0, base[0], False)
        score.add(0, base[0], False)
        score.add(1, capture.counts(["two"], "other", "two"), True)
        counts = score.summary({0: 2, 1: 2})
        self.assertFalse(counts["complete"])
        self.assertEqual(counts["complete_recordings"], 1)
        self.assertEqual(counts["request_exposure"]["wer"]["planned_units"], 4)
        self.assertEqual(counts["request_exposure"]["wer"]["unscored_units"], 1)
        self.assertAlmostEqual(counts["request_exposure"]["wer"]["observed_percent"], 100/3)
        self.assertEqual(counts["recording_average"]["wer"]["observed_percent"], 50)
        self.assertIsNone(counts["recording_average"]["wer"]["full_percent"])
        self.assertEqual(quality.verdict(SimpleNamespace(), counts), "insufficient_evidence")

    def test_invalid_label_set_fails_before_transmission(self):
        case = fixture.Replay()
        case.setUp()
        self.addCleanup(case.doCleanups)
        audio = case.root / "recordings"
        audio.mkdir()
        case.manifest = make_manifest(audio, (5201, 5200, 5300))
        reference = case.reference()
        bad = case.root / "labels.jsonl"
        bad.write_bytes(pc.canonical(dict(request_id="unknown", reference=SERIAL[0]))+b"\n")
        with case.live(), patch.object(pc, "drive") as drive:
            with self.assertRaises(ValueError):
                case.replay(quality_labels=bad)
            with self.assertRaisesRegex(ValueError, "label coverage"):
                case.replay(manifest=case.manifest, reference=reference, quality_labels=bad,
                            clients=4, audio_seconds=1, window_seconds=1, deadline_ms=1000)
            drive.assert_not_called()
        self.assertFalse(case.output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
