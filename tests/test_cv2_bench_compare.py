"""Synthetic timelines, cache-free local files and no sockets or model calls."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_bench_compare as bench
from tools.cv2_parity import REVISIONS
from evaluation.tts import MS, SECOND, PCMPlayback, Trial, summary

PCM = b"\x00\x08" * 480


def write(path, obj):
    path.write_bytes(bench.files.pack(obj))
    return path


def invoke(*args):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = bench.main(list(map(str, args)))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


def trial(ms, silent=False):
    player = PCMPlayback(24000, 20)
    player.receive(ms * MS, bytes(len(PCM)) if silent else PCM)
    return player.finish(0, 0, (ms + 4) * MS)


class Pair(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.request = dict(text="private target", voice="private-voice", seed=42, stream=True)
        self.plan = dict(schema=bench.SCHEMA, rounds=2, scope="paired", currency="CNY",
                         workload="tests.jsonl", baseline="pilot-a.json", candidate="pilot-b.json", quality=None)
        self.path = self.root / "plan.json"
        self.manifest()
        self.pilots()

    def manifest(self):
        path = write(self.root / self.plan["workload"], self.request)
        self.data = bench.workload(path)[1]

    def pilots(self, build=None):
        self.build = build or self.native
        for i, side in enumerate(bench.SIDES):
            write(self.root / self.plan[side], self.build(i, 200 + i))
        write(self.path, self.plan)

    def native(self, i, ms, silent=False):
        record = trial(ms, silent)
        d = dict(device="cpu", precision="fp32", cuda=None, hardware="x86_64", hift_precision="fp32",
                 flow_precision="fp32", threads=2, sampling_device="cpu", init_s=ms / 100, fixtures_s=.1,
                 torch="synthetic", tokenizer_providers=["CPUExecutionProvider"], fp16_autocast=False,
                 python="synthetic", onnxruntime="synthetic")
        if i:
            d.update(engine="ascendvox", profile="eager", hop_policy="per_request", execution_id="fake",
                     flow_graph_frames=[], dynamic_flow_precision="fp32")
        else:
            d.update(engine="upstream", profile="upstream-pytorch", hop_policy="reset", revisions=REVISIONS,
                     transformers="synthetic", tf32=None)
        c = dict(self.data, fixture_id="2"*64, voices=1, model_id=bench._REFERENCE_ID, capture=False,
                 stream=self.request["stream"], rate=24000, signal_window_ms=20, signal_dbfs=-45,
                 buffer_ms=20, repeat=1, warmup=0, timeout=180, text_frontend=False, flow_steps=10, concurrency=1)
        return dict(schema=bench.native.SCHEMA, conditions=c, deployment=d, complete=True, stage="complete",
                    results=summary([record], 0, hourly_cost=5+i), hourly_cost=5+i, planned=1, attempted=1,
                    unsubmitted=0, failed=0, quality_approved=False,
                    items=[dict(metrics=record.metrics, error=None, seams=[], initial_hop=25 if c["stream"] else None)])

    def http(self, i, ms, *, rps=None):
        record = trial(ms)
        c = dict(self.data, fixture_id="trusted-prompt", capture=False, rate=24000, signal_window_ms=20,
                 signal_dbfs=-45, buffer_ms=20, repeat=1, warmup=0, timeout=180, concurrency=1, rps=rps,
                 max_ttfa_ms=None, max_stall_ms=None, window_s=30, max_audio_s=60)
        end = None if rps is None else int(SECOND / rps)
        return dict(schema=bench.tts.SCHEMA, conditions=c, deployment="private-service-" + str(i),
                    results=summary([record], 0, schedule_end=end, hourly_cost=5+i), hourly_cost=5+i,
                    quality_approved=False)

    def start(self):
        study = bench.Study(self.path)
        pin = study.freeze()["plan_sha256"]
        for n, side, path in study.slots():
            i = bench.SIDES.index(side)
            write(path, self.build(i, 100 + 10*n + max(0, n-2) - 20*i))
        return pin

    def slot(self, n, i):
        return self.root / f"round-{n:02d}-{bench.SIDES[i]}.json"

    def review(self, pin):
        study = bench.Study(self.path)
        ledger = study.audit(pin)["observations_sha256"]
        return study.audit(pin, ledger)

    def test_native_pair_recomputes_cost_and_preserves_order(self):
        result = self.review(self.start())
        self.assertEqual(result["status"], "paired")
        self.assertEqual(result["rounds"][1]["planned_order"], ["candidate", "baseline"])
        summary = result["comparison"]
        self.assertEqual(summary["variation"]["ttfa_ms_p95_delta"]["median"], -20)
        self.assertIsNone(summary["variation"]["ttfa_ms_p95_delta"]["median_ci95"])
        self.assertAlmostEqual(summary["totals"]["baseline"]["audio_s_per_s"], .04 / .238)
        self.assertAlmostEqual(summary["totals"]["candidate"]["cost_per_audio_hour"], 6 * .198 / .04)
        self.assertIsNone(summary["totals"]["candidate"]["cost_per_quality_hour"])
        self.assertEqual(result["counts"]["candidate"]["planned"], 2)
        self.assertFalse(result["quality_approved"] or result["hardware_verified"] or result["actual_order_verified"])
        self.assertNotIn("private", json.dumps(result))

    def test_sign_interval_depends_on_independent_pairs(self):
        self.assertIsNone(bench.interval(range(5))["median_ci95"])
        self.assertEqual(bench.interval(range(6))["median_ci95"], [0, 5])
        self.assertEqual(bench.interval(range(10))["median_ci95"], [1, 8])
        self.plan.update(rounds=6)
        self.pilots()
        stats = self.review(self.start())["comparison"]["variation"]
        self.assertEqual(stats["ttfa_ms_p95_delta"]["median_ci95"], [-20, -20])
        self.assertEqual(stats["ttfa_ms_p95_delta"]["n"], 6)

    def test_missing_slot_and_late_replacement(self):
        pin = self.start()
        self.slot(1, 0).unlink()
        study = bench.Study(self.path)
        seal = study.audit(pin)["observations_sha256"]
        result = study.audit(pin, seal)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["counts"]["baseline"]["missing"], 1)
        self.assertIsNone(result["comparison"])
        write(self.slot(1, 0), self.native(0, 83))
        self.assertRaisesRegex(bench.Invalid, "observations_changed", study.audit, pin, seal)
        self.assertRaisesRegex(bench.Invalid, "already_measured", study.freeze)

    def test_target_drift_and_swapping_sides(self):
        pin = self.start()
        for key, value in (("device", "cuda"), ("hardware", "GPU"), ("threads", 8),
                           ("profile", "graph"), ("execution_id", "other")):
            record = self.native(1, 94)
            record["deployment"][key] = value
            write(self.slot(1, 1), record)
            self.assertRaises(ValueError, self.review, pin)
        write(self.slot(1, 1), self.native(0, 94))
        self.assertRaisesRegex(bench.Invalid, "target_or_settings_changed", self.review, pin)

    def test_reused_observation_ignores_volatile_fields_and_price(self):
        pin = self.start()
        record = self.native(1, 110)
        record["deployment"]["init_s"] += 1
        record["comparison"] = {"some": "untrusted"}
        write(self.slot(1, 1), record)
        self.assertRaisesRegex(bench.Invalid, "duplicate_observation", self.review, pin)
        write(self.slot(1, 1), self.native(1, 201))
        self.assertRaisesRegex(bench.Invalid, "duplicate_observation", self.review, pin)

    def test_failed_attempt_and_quiet_stream_are_not_dropped(self):
        pin = self.start()
        write(self.slot(2, 0), self.native(0, 94, silent=True))
        quiet = self.review(pin)
        self.assertEqual(quiet["status"], "rejected")
        self.assertIsNone(quiet["comparison"])
        bad = self.native(0, 95)
        bad.update(complete=False, stage="measurement", error="stop", failed=1,
                   results=summary([Trial(0, 0, 99 * MS, error="stop")], 0, hourly_cost=5))
        bad["items"][0].update(metrics=None, error="stop")
        write(self.slot(2, 0), bad)
        result = self.review(pin)
        self.assertEqual(result["counts"]["baseline"]["failed"], 1)
        self.assertEqual(result["counts"]["baseline"]["completed"], 1)
        self.assertIsNone(result["comparison"])

    def test_hop_and_edited_metrics_rejected(self):
        pin = self.start()
        for key, value in (("audio_s", 3.), ("ttfa_ms", 2.), ("first_signal_play_ms", 1234.)):
            bad = self.native(1, 94)
            bad["results"][key] = value if key == "audio_s" else {"p95": value}
            write(self.slot(1, 1), bad)
            self.assertRaises(ValueError, self.review, pin)
        bad = self.native(1, 94)
        bad["items"][0]["initial_hop"] = 50
        write(self.slot(1, 1), bad)
        self.assertRaisesRegex(bench.Invalid, "hop_changed", self.review, pin)

    def test_freeze_binds_workload_recipes_and_scope(self):
        pin = self.start()
        self.plan["scope"] = "diagnostic"
        write(self.path, self.plan)
        self.assertRaisesRegex(bench.Invalid, "plan_changed", self.review, pin)
        self.request["text"] = "changed"
        self.manifest()
        self.assertRaisesRegex(bench.Invalid, "workload_mismatch", bench.Study, self.path)

    def test_http_open_loop_separate_from_native_and_closed_loop(self):
        self.pilots(lambda i, ms: self.http(i, ms, rps=2.))
        pin = self.start()
        result = self.review(pin)
        self.assertEqual(result["roles"]["baseline"]["mode"], "open_rps")
        self.assertEqual(result["comparison"]["totals"]["baseline"]["wall_s"], 1)
        write(self.slot(1, 0), self.http(0, 111))
        self.assertRaisesRegex(bench.Invalid, "target_or_settings_changed", self.review, pin)

    def test_exact_corpus_across_protocols_only_diagnostic(self):
        self.pilots(lambda i, ms: self.http(i, ms) if i else self.native(i, ms))
        self.assertRaisesRegex(bench.Invalid, "same_protocol", bench.Study, self.path)
        self.plan.update(scope="diagnostic")
        write(self.path, self.plan)
        result = self.review(self.start())
        self.assertEqual(result["status"], "diagnostic")
        self.assertIsNone(result["comparison"])
        self.assertNotIn("private", json.dumps(result))

    def test_nonstreaming_and_reject_simulated_gpu(self):
        self.request.update(stream=False)
        self.manifest()
        self.pilots()
        pin = self.start()
        self.assertFalse(self.review(pin)["workload"]["stream"])
        simulated = self.native(0, 93)
        simulated.update(schema=bench.triton.SCHEMA, origin="simulation")
        write(self.slot(1, 0), simulated)
        self.assertRaisesRegex(bench.Invalid, "unsupported_origin", self.review, pin)

    def test_rpc_parser_replays_offline_protocol_fixture(self):
        # In-memory schema fixture only. Never collect or emit a benchmark claiming GPU execution.
        tt = bench.triton
        self.request.update(voice="001")
        self.manifest()
        opts = tt.parse_args(["collect", str(self.root / "tests.jsonl"), "--upstream", "unused",
                              "--server", "127.0.0.1:8001", "--gpu", "fixture", "--cards", "1",
                              "--cache-001-sha256", "1"*64, "--build-sha256", "2"*64,
                              "--weights-sha256", "3"*64, "--warmup", "0", "--buffer-ms", "20"])
        with patch.object(tt, "Transport", side_effect=AssertionError):
            _, conditions = tt.prepare(opts)
            record = trial(97)
            item = dict(metrics=record.metrics, error=None, begin_ns=0, end_ns=record.end,
                        seams=[], packet_times_ns=[97*MS], pcm_sha256=None)
            observed = {name: dict(max_batch_size=1, decoupled=name != "token2wav", instances=[1],
                                   queue_delay_us=0) for name in (tt.MODEL, "token2wav", "tensorrt_llm")}
            raw = dict(schema=tt.SCHEMA, origin="loopback_grpc", conditions=conditions, hardware_verified=False,
                       server_artifacts_verified=False, quality_approved=False, eos_observed=False,
                       declared=dict(cards=1, gpu="fixture", build_sha256="2"*64), observed=observed,
                       planned=1, complete=True, items=[item], hourly_cost=None,
                       results=tt.aggregate([record], conditions, None))
            self.assertEqual(bench.timed(raw, self.data, None).row["status"], "ok")
            item["packet_times_ns"] = [1*MS]
            self.assertRaises(ValueError, bench.timed, raw, self.data, None)
            raw["origin"] = "simulation"
            self.assertRaisesRegex(bench.Invalid, "unsupported_origin", bench.timed, raw, self.data, None)

    def test_cli_exclusive_output_and_redaction(self):
        pin = self.start()
        cmd = [self.path, "--expect", pin]
        code, out, err = invoke("seal", *cmd)
        self.assertEqual((code, err), (0, ""))
        dest = self.root / "new.json"
        args = ["review", *cmd, "--observations", json.loads(out)["observations_sha256"], "--output", dest]
        with patch.object(bench.tts, "request", side_effect=AssertionError), \
                patch.object(bench.triton, "Transport", side_effect=AssertionError):
            self.assertEqual(invoke(*args)[0], 0)
            self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
            self.assertEqual(invoke(*args)[0], 2)
        self.assertNotIn("private", dest.read_text())
        self.slot(2, 1).write_text('{"private":1,"private":2}')
        code, out, err = invoke(*args)
        self.assertEqual(code, 2)
        self.assertNotIn("private", out + err)

    def test_cli_rejects_incomplete_slots_and_odd_design(self):
        code, out, error = invoke("freeze", self.path)
        self.assertEqual((code, error), (0, ""))
        pin = json.loads(out)["plan_sha256"]
        code, out, error = invoke("seal", self.path, "--expect", pin)
        self.assertEqual((code, error), (0, ""))
        ledger = json.loads(out)
        self.assertEqual((ledger["present"], ledger["planned"]), (0, 4))
        code, out, error = invoke("review", self.path, "--expect", pin,
                                  "--observations", ledger["observations_sha256"])
        self.assertEqual((code, error), (1, ""))
        self.assertEqual(json.loads(out)["counts"]["candidate"]["completed"], 0)
        self.plan.update(rounds=3)
        write(self.path, self.plan)
        self.assertEqual(invoke("freeze", self.path)[0], 2)

    def test_invalid_plan_path_and_hostile_pilot(self):
        self.plan.update(baseline="../outside")
        write(self.path, self.plan)
        self.assertRaises(ValueError, bench.Study, self.path)
        self.plan.update(baseline="fake.json")
        write(self.path, self.plan)
        (self.root / "fake.json").symlink_to(self.root / "pilot-a.json")
        self.assertRaises(ValueError, bench.Study, self.path)


    def test_failed_warmup_never_counts_as_timed_completion(self):
        pin = self.start()
        bad = self.native(1, 95)
        bad.update(complete=False, stage="fixtures", error="failure", attempted=0, unsubmitted=1, items=[])
        del bad["results"], bad["hourly_cost"]
        write(self.slot(1, 1), bad)
        result = self.review(pin)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["counts"]["candidate"]["unsubmitted"], 1)
        self.assertIsNone(result["comparison"])

    def test_mixed_observation_and_editing_price_are_rejected(self):
        pin = self.start()
        for field, value in (("measurements", []), ("hourly_cost", 0.0), ("origin", "simulation")):
            bad = self.native(1, 95)
            bad[field] = value
            write(self.slot(1, 1), bad)
            self.assertRaises(ValueError, self.review, pin)
        bad = self.native(1, 95)
        bad["conditions"]["model_id"] = "other"
        write(self.slot(1, 1), bad)
        self.assertRaises(ValueError, self.review, pin)

    def test_unbound_offline_orders_never_get_ratios(self):
        self.request.update(stream=False)
        self.manifest()

        def build(i, ms):
            row = dict(ok=True, index=0, file="000000.wav", frames=480, error=None, attempts=1, eos_failures=0)
            return dict(schema=bench.ORDER, rows=[row], scheduled=1, completed=1, failed=0, errors={},
                        eos_retries=0, attempts=1, eos_failures=0, recovered=0, workers=1,
                        sample_rate=24000, preflight_s=.01, wall_s=ms/1000, audio_s=.02,
                        audio_s_per_s=20/ms, requests_per_s=1000/ms, price_per_hour=5+i,
                        cost_per_audio_hour=(5+i)*ms/20, quality_approved=False,
                        **({"speech_tokens": dict(decodes=1, reused=0, reused_tokens=0)} if i else {}))
        self.pilots(build)
        self.assertRaises(ValueError, bench.Study, self.path)
        self.plan.update(scope="diagnostic")
        write(self.path, self.plan)
        pin = self.start()
        result = self.review(pin)
        self.assertIsNone(result["comparison"])
        self.assertEqual(result["rounds"][0]["candidate"]["status"], "unbound")
        bad = build(1, 114)
        bad["rows"][0]["eos_failures"] = 1
        write(self.slot(1, 1), bad)
        self.assertRaises(ValueError, self.review, pin)

    def test_capacity_rechecks_windows_instead_of_saved_assessment(self):
        def build(i, ms):
            cap = bench.capacity
            c = dict(self.data, fixture_sha256="3"*64, levels=[1.], workers=1, repeat=1, rounds=1,
                     timeout=10, warmup=1, window_s=30, buffer_ms=20, max_audio_s=10, signal_dbfs=-45)
            del c["stream"]
            row = cap.summarize(c, [trial(ms)], 0, SECOND)
            data = dict(schema=cap.SCHEMA, policy=cap.DEFAULTS, conditions=c, measurements=[row], hourly_cost=5+i)
            return dict(data, assessment={"pretend": "passing"}, digest=bench.fingerprint(data),
                        quality_approved=False, stable_capacity_claimed=False, comparison=None)
        self.plan.update(scope="diagnostic")
        self.pilots(build)
        pin = self.start()
        result = self.review(pin)
        self.assertIsNone(result["comparison"])
        self.assertEqual(result["rounds"][0]["baseline"]["levels"][0]["status"], "insufficient")
        bad = build(0, 91)
        bad["measurements"][0]["scheduled"] = 20
        write(self.slot(1, 0), bad)
        self.assertRaises(ValueError, self.review, pin)

    def wav(self, filename, value):
        with wave.open(str(self.root / filename), "wb") as f:
            f.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            f.writeframes((value.to_bytes(2, "little") + b"\0\0") * 6000)

    def quality(self):
        self.wav("prompt.wav", 101)
        self.plan["quality"] = dict(manifest="pairs.jsonl", policy="rules.json")
        write(self.path, self.plan)
        gates = dict(pairs=1, min_texts=1, min_raters=2, max_error_rate=.15, max_asr_regression_pp=2.,
                     min_cosine=.5, max_speaker_regression=.1, max_clip_fraction=.01,
                     max_duration_change_pct=10., max_pause_growth_ms=100, min_rating=3.5,
                     max_rating_regression=.2, min_preference=.4, max_issue_rate=.05)
        write(self.root / "rules.json", dict(languages={"en": gates}, orders=False, capacity=None))
        write(self.root / "pairs.jsonl", dict(id="private-id", language="en", reference=self.request["text"],
              prompt_wav="prompt.wav", listen=dict(voice=self.request["voice"], mode="zero_shot"),
              baseline=dict(wav="a.wav"), candidate=dict(wav="b.wav")))

    def test_quality_binds_full_files_not_raw_review_claims(self):
        self.quality()
        pin = self.start()
        self.wav("a.wav", 103)
        self.wav("b.wav", 104)
        result = self.review(pin)
        self.assertEqual(result["status"], "quality_blocked")
        self.assertIsNone(result["comparison"])
        self.assertFalse(result["quality"]["tied_to_timed_pcm"])
        study = bench.Study(self.path).quality.inspect()
        simulated = bench.accept.asr.evaluate(study.path, lambda *_: self.request["text"])
        with patch.object(bench.accept, "_run", return_value=(simulated, {})):
            bound = bench.accept.measure(study, "asr", self.root)
        write(self.root / "quality-asr.json", bound)
        check = self.review(pin)
        self.assertEqual(check["quality"]["evidence"]["asr"], "bound")
        self.assertNotIn("private", json.dumps(check))
        self.wav("b.wav", 105)
        self.assertRaisesRegex(bench.Invalid, "wrong_quality_evidence", self.review, pin)

    def test_all_quality_evidence_is_still_separate_from_production(self):
        self.quality()
        pin = self.start()
        self.wav("a.wav", 103)
        self.wav("b.wav", 104)
        study = bench.Study(self.path).quality.inspect()
        asr = bench.accept.asr.evaluate(study.path, lambda *_: self.request["text"])
        side = dict(audio_s=.5, clips=1, unique_audio=1, min_cosine=.8, mean_cosine=.8)
        rates = dict(baseline=side, candidate=side, mean_paired_delta=0., worst_regression=0., failed_checks=[])
        speaker = dict(quality_approved=False, clips=1, groups={"en": rates}, metric_scope="speaker_similarity_only")
        wave_stats = dict(audio_s=.5, quiet_clips=0, constant_clips=0, max_clip_fraction=0., seams=0,
                          seam_clips=0, max_seam_step=None)
        paired = {k: dict(n=1, min=0., max=0., mean=0.) for k in
                  ("duration_delta_pct", "pause_delta_ms", "pitch_shift_st", "contour_mae_st")}
        group = dict(language="en", clips=1, paired=paired, failed_pairs=0, failed_checks={},
                     candidate=wave_stats, baseline=wave_stats)
        prosody = dict(schema="cv2-prosody-v1", clips=1, groups=[group], thresholds={}, quality_approved=False,
                       settings=dict(sample_rate=24000), failed_pairs=0)
        for kind, result in zip(bench.accept.KINDS, (asr, speaker, prosody)):
            with patch.object(bench.accept, "_run", return_value=(result, {})):
                bound = bench.accept.measure(study, kind, None if kind == "prosody" else self.root)
            write(self.root / f"quality-{kind}.json", bound)
        result = self.review(pin)
        self.assertEqual(result["status"], "paired")
        self.assertEqual(set(result["quality"]["evidence"].values()), {"bound"})
        self.assertEqual(result["quality"]["groups"]["en"]["insufficient"], ["listening"])
        self.assertFalse(result["quality_approved"])
        self.assertFalse(result["quality"]["tied_to_timed_pcm"])
        speaker["groups"]["en"]["candidate"] = dict(side, min_cosine=.2, mean_cosine=.2)
        speaker["groups"]["en"].update(worst_regression=.6, mean_paired_delta=-.6)
        with patch.object(bench.accept, "_run", return_value=(speaker, {})):
            bound = bench.accept.measure(study, "speaker", self.root)
        write(self.root / "quality-speaker.json", bound)
        self.assertEqual(self.review(pin)["status"], "quality_blocked")

    def test_quality_rejects_other_text_and_voice(self):
        self.quality()
        path = self.root / "pairs.jsonl"
        original = json.loads(path.read_bytes())
        for change in (dict(reference="other"), dict(listen=dict(voice="other", mode="zero_shot"))):
            write(path, dict(original, **change))
            self.assertRaisesRegex(bench.Invalid, "unmatched_quality_corpus", bench.Study, self.path)


if __name__ == "__main__":
    unittest.main()
