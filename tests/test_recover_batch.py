"""Customer-side failed-order checks using the real offline writer and synthetic rows."""
from contextlib import contextmanager, nullcontext, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "app"), str(ROOT)]
import offline752
import recover_batch as tool
import test_registered as fixture
from models.whisper.batches import bind_width
from models.whisper.shape import execution_plan

try:
    import numpy as np
except ImportError:
    np = None

LOOP = [11, 12, 13, 14, 15] + ([3, 4, 5, 6] * 63)[:-1]
SAMPLES = 269656  # 16.8535 seconds, with no real audio or transcript.


def emit(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def emit_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def decoded(tokens, *, skip_special_tokens):
    assert skip_special_tokens
    return "".join(" " + str(t) for t in tokens)


class Order(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.model = self.root / ("wsp-" + "b"*64)
        self.run = self.root / "private-run"
        self.batch = self.run / "batch"
        self.out = self.root / "proposals"
        self.outputs = self.batch / "outputs"
        self.outputs.mkdir(parents=True)
        self.model.mkdir()
        card = fixture.new_card(self.model)
        card["model_id"] = self.model.name
        card["spec"]["prompts"]["en"] = [50258, 50259, 50360, 50364]
        emit(self.model / "model.json", card)
        self.plan = execution_plan(card, "910B3", "eager")
        self.plan["eager_frontend"] = "full"
        bind_width(self.plan, "auto", 2)
        self.pinned = self.run / "pinned.jsonl"
        self.manifest = []
        for i, size in enumerate((16000, SAMPLES, 32000), 1):
            wav = fixture.wav(self.root, i, size)
            digest = hashlib.sha256(offline752.header(wav, True)[1]).hexdigest()
            self.manifest.append(dict(request_id=f"private-request-{i}", pcm_sha256=digest,
                                      path=str(wav), language="en" if i == 2 else "fr"))
        emit_rows(self.pinned, self.manifest)
        self.loaded = dict(model_id=card["model_id"], cache_key="e"*64, dtype="float16", device="npu",
                           projection=card["spec"]["vocab"], probe_sha256="f"*64)
        self.meta = dict(model=card["model_id"], execution_plan=self.plan, cache_key=self.loaded["cache_key"],
                         runtime=dict(code_sha256="d"*64))
        emit(self.batch / "metadata.json", self.meta)
        emit(self.batch / "loaded.json", self.loaded)
        self.rowpath = self.outputs / "000.jsonl"
        self.tracepath = self.outputs / "000.trace.json"

    def write_orders(self, failures=(LOOP,), *, empty=False):
        summary = dict(engine="eager", execution_plan=self.plan, bound_model=self.loaded,
                       model=self.model.name, plain_eager=True, stopped_cleanly=True, orders=[],
                       calls=len(failures)*len(self.manifest))
        for i, failure in enumerate(failures):
            def infer(rows):
                results = []
                for pcm, lang in rows:
                    failing = failure is not None and lang == "en"
                    digits = [1, 2, 3, 4]*15
                    tokens = failure if failing else [] if empty and pcm[0] == 1 else digits
                    results.append(dict(text=decoded(tokens, skip_special_tokens=True).strip(),
                                        tokens=tokens, eos=not failing))
                return results

            owner = NS(transcribe_batch=infer)
            broker = NS(owners=[owner], prep=NS(count=0))
            with redirect_stdout(io.StringIO()):
                order = offline752.process(broker, dict(languages=self.plan["languages"]), self.pinned,
                                           "duration", self.outputs, i, threading.Event(),
                                           time.monotonic_ns(), batch_size=2)
            summary["orders"].append(order)
        emit(self.batch / "summary.json", summary)

    @contextmanager
    def owner(self, registered, run, plan, runtime):
        self.assertEqual((registered, plan, runtime), (self.model, self.plan, "d"*64))
        self.assertEqual(run, self.out / "binding")
        yield NS(hf_tokenizer=NS(decode=decoded))

    def retry(self, decode):
        def decoder(model, language, limit):
            self.assertEqual((language, limit), ("en", 256))
            return decode
        return tool.recover(self.run, self.model, self.out, owner=self.owner, make_decoder=decoder,
                            cut=lambda pcm: len(pcm)//4)

    def cli(self, *tail):
        proc = subprocess.run([sys.executable, "-IBS", tool.__file__, "--batch", self.run, *tail],
                              capture_output=True, text=True, timeout=10)
        self.assertFalse(proc.stderr)
        self.assertNotIn(str(self.root), proc.stdout)
        self.assertNotIn("private-request", proc.stdout)
        self.assertNotIn("11 12 13", proc.stdout)
        return proc.returncode, json.loads(proc.stdout)

    def test_offline_diagnosis_matches_repeated_failure_without_reading_audio(self):
        self.write_orders((LOOP,)*4)
        Path(self.manifest[1]["path"]).unlink()
        code, report = self.cli()
        self.assertEqual(code, 1)
        self.assertEqual(report, tool.diagnose(self.batch))
        self.assertEqual([report[k] for k in ("row_count", "order_count", "no_eos", "periodic_no_eos",
                                               "retry_candidates")], [3, 4, 4, 4, 1])
        self.assertTrue(report["repeats_identical"])
        self.assertEqual((report["unique_no_eos"],report["unique_by_language"]),(1,{"en":1}))
        self.assertEqual(report["details"],
                         [dict(order=i, index=1, samples=SAMPLES, tokens=256, distinct_tokens=9,
                               period=4, tail_tokens=251, cycles=62) for i in range(4)])

    def test_normal_digits_and_repetition_never_trigger_retry(self):
        self.write_orders((None,))
        code, report = self.cli()
        self.assertEqual((code, report["status"], report["details"]), (0, "complete", []))
        self.assertTrue(report["original_delivery_complete"])
        self.assertFalse(report["quality_assessed"])
        with self.assertRaisesRegex(tool.Invalid, "no_periodic"):
            self.retry(Mock(side_effect=AssertionError))
        self.assertFalse(self.out.exists())

    def test_completed_but_different_repeats_still_require_review(self):
        self.write_orders((None, None))
        path = self.outputs / "001.jsonl"
        rows = tool.read(path, lines=True)
        self.assertTrue(tool.diagnose(self.run)["repeats_identical"])
        emit_rows(path, rows)  # Only JSON whitespace changed. Direct compares file bytes.
        self.assertFalse(tool.diagnose(self.run)["repeats_identical"])
        rows[1]["tokens"][0] = 7
        rows[1]["text"] = decoded(rows[1]["tokens"], skip_special_tokens=True).strip()
        emit_rows(path, rows)
        code, report = self.cli()
        self.assertEqual((code, report["status"], report["no_eos"]), (1, "review", 0))
        self.assertFalse(report["repeats_identical"] or report["original_delivery_complete"])

    def test_long_nonperiodic_speech_and_repeat_only_failure_stay_unresolved(self):
        self.write_orders((list(range(256)), LOOP))
        report = tool.diagnose(self.run)
        self.assertEqual((report["no_eos"], report["periodic_no_eos"], report["retry_candidates"]), (2, 1, 0))
        self.assertEqual((report["unique_no_eos"],report["unique_by_language"]),(1,{"en":1}))
        self.assertFalse(report["repeats_identical"])
        with self.assertRaisesRegex(tool.Invalid, "no_periodic"):
            self.retry(Mock(side_effect=AssertionError))

    def test_one_piece_recovery_never_upgrades_original(self):
        self.write_orders()
        digest = tool.inspect(self.run)[1]["evidence"]
        decode = Mock(return_value=(" 12 12 12", [12]*3))
        report = self.retry(decode)
        self.assertEqual(report, tool.read(self.out / "report.json"))
        self.assertEqual((report["status"], report["recovered"], report["first_order_unresolved"]),
                         ("proposals_ready", 1, 0))
        self.assertFalse(report["original_delivery_complete"] or report["production_approved"])
        self.assertEqual((report["no_eos"], report["skipped_full_retries"]), (1, 0))
        self.assertEqual(report["original_sha256"], digest)
        self.assertEqual(tool.inspect(self.run)[1]["evidence"], digest)
        decode.assert_called_once_with(offline752.header(Path(self.manifest[1]["path"]), True)[1])
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        proposal, = tool.read(self.out / "candidates.jsonl", lines=True)
        self.assertEqual((proposal["index"], proposal["original_error"]), (1, "no_eos"))
        self.assertFalse(proposal["candidate"]["segmented"])
        self.assertTrue(proposal["candidate"]["review_required"])
        self.assertEqual(proposal["candidate"]["text"], "12 12 12")
        with self.assertRaisesRegex(tool.Invalid, "new_separate"):
            self.retry(Mock(side_effect=AssertionError))

    def test_identical_failed_orders_go_straight_to_two_pieces(self):
        self.write_orders((LOOP,)*4)
        decode = Mock(side_effect=[(" 12", [12]), (" 12", [12])])
        report = self.retry(decode)
        self.assertEqual((report["no_eos"], report["skipped_full_retries"], report["recovered"]), (4, 1, 1))
        proposal, = tool.read(self.out / "candidates.jsonl", lines=True)
        self.assertTrue(proposal["skipped_full_retry"])
        self.assertEqual([a["result"] for a in proposal["attempts"]], ["eos", "eos"])
        self.assertEqual(proposal["candidate"]["tokens"], [12, 12])
        self.assertEqual([len(c.args[0]) for c in decode.call_args_list], [SAMPLES, SAMPLES])

    def test_nonidentical_failed_orders_keep_whole_retry(self):
        self.write_orders((LOOP, [1]*256))
        decode = Mock(return_value=(" 12", [12]))
        report = self.retry(decode)
        self.assertEqual((report["skipped_full_retries"], report["status"]), (0, "review"))
        self.assertEqual(len(decode.call_args.args[0]), 2*SAMPLES)

    def test_short_reproduced_failure_still_gets_whole_retry(self):
        wav = fixture.wav(self.root, 2, 32000)
        self.manifest[1]["pcm_sha256"] = hashlib.sha256(offline752.header(wav, True)[1]).hexdigest()
        emit_rows(self.pinned, self.manifest)
        self.write_orders((LOOP,)*2)
        decode = Mock(return_value=None)
        report = self.retry(decode)
        self.assertEqual((report["skipped_full_retries"], report["recovered"]), (0, 0))
        self.assertEqual(len(decode.call_args.args[0]), 64000)

    def test_segmented_results_retain_boundary_repeats_and_empty_peer(self):
        self.write_orders(empty=True)
        decode = Mock(side_effect=[None, (" 43 53", [43, 53]), (" 53 63", [53, 63])])
        report = self.retry(decode)
        self.assertEqual((report["status"], report["recovered"], report["first_order_unresolved"]),
                         ("review", 1, 1))
        raw, left, right = [entry.args[0] for entry in decode.call_args_list]
        self.assertEqual(left + right, raw)
        proposal, = tool.read(self.out / "candidates.jsonl", lines=True)
        self.assertEqual([a["result"] for a in proposal["attempts"]], ["no_eos", "eos", "eos"])
        result = proposal["candidate"]
        self.assertTrue(result["segmented"] and result["all_pieces_eos"])
        self.assertNotIn("eos", result)
        self.assertEqual(result["text"], "43 53 53 63")
        self.assertEqual([(r["start_sample"], r["end_sample"]) for r in result["pieces"]],
                         [(0, SAMPLES//2), (SAMPLES//2, SAMPLES)])

    def test_partial_success_cannot_be_delivered(self):
        self.write_orders()
        report = self.retry(Mock(side_effect=[None, (" 12", [12]), None, None]))
        self.assertEqual((report["status"], report["recovered"]), ("review", 0))
        proposal, = tool.read(self.out / "candidates.jsonl", lines=True)
        self.assertIsNone(proposal["candidate"])
        self.assertEqual(len(proposal["attempts"]), 4)

    def labels(self):
        rows = tool.read(self.rowpath, lines=True)
        refs = [dict(request_id=r["request_id"], pcm_sha256=r["pcm_sha256"], language=r["language"],
                     group="private-group", reference=r["text"]) for r in rows]
        refs[0]["reference"] = (refs[0]["reference"] + " private-label").strip()
        refs[1].update(reference="12 99", critical_phrases=[["12 99","12 13"]])
        self.references = self.root / "labels.jsonl"
        emit_rows(self.references, reversed(refs))
        return refs

    def test_score_counts_only_first_order_and_never_uses_truncated_text(self):
        self.write_orders((LOOP,)*4)
        self.retry(Mock(side_effect=[(" 12", [12]), (" 13", [13])]))
        self.labels()
        for item in self.manifest:
            Path(item["path"]).unlink()
        original = {f:f.read_bytes() for f in self.root.rglob("*.json*")}
        code, report = self.cli("--score", self.out, "--references", self.references, "--manifest", self.pinned)
        self.assertEqual((code,report["status"],report["row_count"],report["order_count"]),(0,"scored",3,4))
        self.assertTrue(report["candidates_digest_verified"] and report["quality_assessed"])
        self.assertFalse(report["original_delivery_complete"] or report["production_approved"])
        self.assertEqual(original,{f:f.read_bytes() for f in self.root.rglob("*.json*")})
        self.assertNotIn("private-",json.dumps(report))
        self.assertNotIn(self.model.name,json.dumps(report))
        stats = report["totals"]
        done, candidate, fallback = (stats[k] for k in ("original_completed","candidates","fallback"))
        self.assertEqual((done["rows"],done["words"],done["word_errors"]),(2,122,2))
        self.assertEqual((candidate["rows"],candidate["words"],candidate["word_errors"]),(1,2,1))
        self.assertEqual((stats["segmented"],stats["unresolved"],stats["retry_failed"]),(1,0,0))
        self.assertEqual(stats["no_eos"],1)
        self.assertEqual(report["candidate_rows"],[dict(index=1,language="en",pieces=2,words=2,
                                                        word_errors=1,wer_percent=50.)])
        self.assertEqual((fallback["rows"],fallback["words"],fallback["word_errors"]),(3,124,3))
        self.assertEqual((stats["original_as_empty_word_errors"],stats["delta_word_errors_vs_empty"]),(4,-1))
        self.assertAlmostEqual(stats["best_possible_wer_percent"],200/124)
        self.assertAlmostEqual(stats["delta_wer_pp_vs_empty"],-100/124)
        self.assertIsNone(stats["delta_wer_pp_vs_completed_original"])
        en, fr = (report["languages"][k] for k in ("en","fr"))
        self.assertEqual((en["fallback"]["wer_percent"],en["delta_wer_pp_vs_empty"]),(50.,-50.))
        self.assertIsNone(en["original_completed"]["wer_percent"])
        self.assertEqual(fr["delta_wer_pp_vs_completed_original"],0.)
        self.assertIsNone(fr["candidates"]["wer_percent"])

    def test_tuning_directory_finds_legacy_proposals_and_bad_recovery_is_visible(self):
        self.write_orders()
        self.retry(Mock(return_value=(" 13 14 15 16", [13,14,15,16])))
        self.labels()
        receipt = tool.read(self.out/"report.json")
        del receipt["candidates_sha256"]
        emit(self.out/"report.json",receipt)
        home = self.root / "home"
        run = home/"runs/20261227-180000-batch-abcdefgh"
        run.parent.mkdir(parents=True)
        self.run.rename(run)
        tuning = self.root / "tuning"
        directory = tuning / "batch"
        directory.mkdir(parents=True)
        self.out.rename(directory / "retry")
        self.references.rename(directory / "labels.jsonl")
        emit_rows(directory / "order.jsonl",self.manifest)
        summary = dict(schema="ascendvox-auto-batch-v1",references=True,model_id=self.model.name,
                       count=3,repeat_orders=1)
        emit(directory / "report.json",summary)
        (directory / "ordinary.log").write_text(f"物理卡 0，运行记录保存在 {run}\n")
        with patch.dict(os.environ,ASCENDVOX_HOME=str(home)):
            proc = subprocess.run([sys.executable, "-IBS",tool.__file__,"--tuning",tuning],
                                  capture_output=True,text=True,timeout=10)
            emit(directory / "report.json",dict(summary,model_id="wsp-"+"c"*64))
            with self.assertRaisesRegex(tool.Invalid,"wrong_tuning_report"):
                tool.evaluate_tuning(tuning)
        self.assertEqual((proc.returncode,proc.stderr),(1,""))
        self.assertNotIn("private-",proc.stdout)
        self.assertNotIn(str(self.root),proc.stdout)
        report = json.loads(proc.stdout)
        self.assertFalse(report["candidates_digest_verified"])
        en = report["languages"]["en"]
        self.assertEqual((en["candidates"]["wer_percent"],en["fallback"]["critical_missed"]),(200.,1))
        self.assertEqual((en["delta_word_errors_vs_empty"],en["delta_wer_pp_vs_empty"]),(2,100.))

    def test_failed_retry_and_empty_peer_still_count_as_deletions(self):
        self.write_orders(empty=True)
        self.retry(Mock(return_value=None))
        self.labels()
        code, report = self.cli("--score", self.out, "--references", self.references)
        stats = report["totals"]
        self.assertEqual((code,stats["original_unfinished"],stats["retry_failed"],stats["unresolved"]),(1,2,1,2))
        self.assertEqual((stats["unresolved_words"],stats["fallback"]["word_errors"]),(4,4))
        self.assertEqual(stats["no_eos"],1)
        self.assertIsNone(report["candidate_rows"][0]["wer_percent"])
        self.assertEqual(stats["delta_word_errors_vs_empty"],0)
        self.assertIsNone(stats["candidates"]["wer_percent"])

    def test_scoring_refuses_unbound_references_and_damaged_proposals(self):
        self.write_orders()
        self.retry(Mock(return_value=(" 12", [12])))
        refs = self.labels()
        args = ("--score",self.out,"--references",self.references)
        for rows in (refs[:-1],refs[:2]+refs[:1],refs[:2]+[dict(refs[2],pcm_sha256="0"*64)],
                     refs[:2]+[dict(refs[2],language="en")]):
            emit_rows(self.references,rows)
            self.assertEqual(self.cli(*args)[0],2)
        emit_rows(self.references,refs)
        order = self.root / "order.jsonl"
        emit_rows(order,reversed(self.manifest))
        self.assertEqual(self.cli(*args,"--manifest",order)[0],2)
        path = self.out / "candidates.jsonl"
        proposal, = tool.read(path,lines=True)
        proposal["candidate"]["pieces"][0]["end_sample"] -= 1
        emit_rows(path,[proposal])
        self.assertEqual(self.cli(*args)[1]["reason"],"changed_candidates")
        receipt = tool.read(self.out/"report.json")
        del receipt["candidates_sha256"]
        emit(self.out/"report.json",receipt)
        self.assertEqual(self.cli(*args)[1]["reason"],"invalid_candidate_coverage")
        proposal["index"] = 0
        emit_rows(path,[proposal])
        self.assertEqual(self.cli(*args)[1]["reason"],"candidate_identity_mismatch")
        emit(self.out/"report.json",dict(receipt,original_sha256="a"*64))
        self.assertEqual(self.cli(*args)[1]["reason"],"wrong_recovery_report")

    def test_scoring_cannot_launch_another_retry(self):
        proc = subprocess.run([sys.executable,"-IBS",tool.__file__,"--batch",self.run,
                               "--score",self.out,"--references",self.root/"labels.jsonl",
                               "--retry","--registered",self.model,"--out",self.out],
                              capture_output=True,text=True,timeout=10)
        self.assertEqual(proc.returncode,2)
        self.assertIn("without --retry",proc.stderr)
        self.assertFalse(self.out.exists())

    def test_identity_trace_order_and_decode_budget_fail_closed(self):
        self.write_orders()
        rows = tool.read(self.rowpath, lines=True)
        trace = tool.read(self.tracepath)
        for change in (dict(tokens=[1]*255), dict(tokens=[True]*256), dict(tokens=[100000]*256),
                       dict(eos=True), dict(error="backend_error"), dict(index=2), dict(language="fr"),
                       dict(pcm_sha256="a"*64), dict(request_id="private-request-other")):
            with self.subTest(fields=list(change)):
                emit_rows(self.rowpath, [rows[0], dict(rows[1], **change), rows[2]])
                with self.assertRaises(tool.Invalid):
                    tool.diagnose(self.run)
        emit_rows(self.rowpath, rows)
        trace["rows"][0][-1] = 200
        emit(self.tracepath, trace)
        self.assertEqual(self.cli(), (2, dict(status="incomplete", reason="order_summary_mismatch")))

    def test_reject_forged_plan_duplicate_key_and_symlink(self):
        self.write_orders()
        meta = self.batch / "metadata.json"
        self.plan["max_tokens"] -= 1
        emit(meta, self.meta)
        with self.assertRaisesRegex(tool.Invalid, "model_or_plan"):
            tool.diagnose(self.run)
        meta.write_text('{"x":0,"x":0}')
        with self.assertRaisesRegex(tool.Invalid, "duplicate_json_key"):
            tool.diagnose(self.run)
        meta.unlink()
        meta.symlink_to(self.batch / "summary.json")
        with self.assertRaisesRegex(tool.Invalid, "missing_changed"):
            tool.diagnose(self.run)

    def test_wrong_registration_output_or_modified_pcm_cannot_decode(self):
        self.write_orders()
        for model, out in ((self.root, self.out), (self.model, self.run / "retry"),
                           (self.model, self.model / "retry")):
            with self.assertRaises(tool.Invalid):
                tool.recover(self.run, model, out, owner=Mock(side_effect=AssertionError))
        fixture.wav(self.root, 2, SAMPLES-1)
        with self.assertRaisesRegex(tool.Invalid, "retry_pcm_mismatch"):
            self.retry(Mock(side_effect=AssertionError))
        self.assertFalse((self.out / "candidates.jsonl").exists())

    def test_changed_source_while_decoding_is_not_published(self):
        self.write_orders()

        def decode(raw):
            rows = tool.read(self.rowpath, lines=True)
            rows[0]["text"] += " changed"
            emit_rows(self.rowpath, rows)
            return " 77", [77]

        with self.assertRaisesRegex(tool.Invalid, "changed_original"):
            self.retry(decode)
        self.assertFalse((self.out / "candidates.jsonl").exists())

    def test_sdk_binding_requires_original_registration_prompt_and_runtime(self):
        self.write_orders()
        run = self.out / "binding"
        run.mkdir(parents=True)
        emit(run / "loaded.json", self.loaded)
        fake = NS(model_id=self.model.name, device="npu")
        @contextmanager
        def provider(name, **kwargs):
            self.assertEqual(name, str(self.model))
            self.assertEqual(kwargs, dict(expected_id=self.model.name, local_files_only=True, device="npu",
                                          compute_type="float16", run_dir=run))
            yield fake
        with patch("sdk.open_whisper", provider):
            emit(run / "metadata.json", self.meta)
            with tool.sdk_model(self.model, run, self.plan, "d"*64) as model:
                self.assertIs(model, fake)
            for key in ("weights_sha256", "prompt_digest", "masks", "languages", "max_tokens"):
                emit(run / "metadata.json", dict(self.meta, execution_plan=dict(self.plan, **{key: None})))
                with self.assertRaisesRegex(tool.Invalid, "retry_owner"):
                    with tool.sdk_model(self.model, run, self.plan, "d"*64):
                        self.fail()

    @unittest.skipIf(np is None, "SDK audio processing requires NumPy")
    def test_sdk_uses_registered_prompt_mask_and_exact_pcm_budget(self):
        import model_registry
        import model_runtime
        from sdk import open_whisper
        from models.whisper.search import Hypothesis, TokenLimitError

        card = tool.read(self.model / "model.json")
        spec = card["spec"]
        spec["lexical_extensions"] = []
        owner = NS(device="cpu", tok=NS(decode=decoded), vocab=range(spec["vocab"]),
                   eos=spec["eos"], first=spec["first"], suppress=spec["suppress"],
                   torch=NS(inference_mode=nullcontext))
        pcm = offline752.header(Path(self.manifest[1]["path"]), True)[1]
        beam = Mock(side_effect=[[Hypothesis([22, 22], -.1, .01, 0.)],
                                 TokenLimitError("not finished"), RuntimeError("device")])
        def prepare(ctx, **kw):
            ctx.cache_key = "cpu-fixture"

        with patch.object(model_registry, "registration_path", return_value=self.model), \
                patch.object(model_registry, "verify", return_value=(card, self.model)), \
                patch.object(model_runtime.Binding, "prepare_inputs", prepare), patch.object(model_runtime.Binding, "begin"), \
                patch.object(model_runtime, "sdk_owner", return_value=owner), \
                patch("models.whisper.transcription._encode_many", side_effect=lambda model, raw: list(raw)), \
                patch("models.whisper.transcription._beam", beam), open_whisper(self.model, device="cpu") as model:
            decode = tool.decoder(model, "en", 256)
            self.assertEqual(decode(pcm), (" 22 22", [22, 22]))
            _, states, prompt, opts, mask, first, temperature, *_ = beam.call_args.args
            self.assertEqual((states, prompt), ([pcm], [spec["prompts"]["en"]]))
            self.assertEqual((mask, first, temperature), (spec["suppress"], spec["first"], 0.))
            self.assertEqual((opts.beam_size, opts.max_new_tokens), (1, 255))
            self.assertFalse(opts.no_repeat_ngram_size or opts.retry_no_repeat_ngram_size)
            self.assertIsNone(decode(pcm))
            with self.assertRaisesRegex(RuntimeError, "device"):
                decode(pcm)


class Decisions(unittest.TestCase):
    def test_exact_period_minimum_and_longest_tail(self):
        self.assertEqual(tool.suffix([1]*31)["period"], 0)
        self.assertEqual(tool.suffix([1]*32)["period"], 1)
        self.assertEqual(tool.suffix([1, 2]*19), dict(period=2, tail_tokens=38, cycles=19))
        self.assertEqual(tool.suffix(list(range(11))*3)["period"], 0)
        self.assertEqual(tool.suffix(list(range(16))*4)["period"], 16)
        self.assertEqual(tool.suffix(list(range(17))*4)["period"], 0)
        self.assertEqual(tool.suffix(LOOP + [33])["period"], 0)

    def test_bounded_recursive_retry_without_truncation_or_ngrams(self):
        pcm = bytes(2*SAMPLES)
        decode = Mock(side_effect=[None, None, (" 1", [1]), (" 2", [2]), None, (" 2", [2]), (" 3", [3])])
        attempts, proposal = tool.propose(pcm, decode, cut=lambda x: len(x)//4)
        self.assertEqual(len(attempts), 7)
        self.assertEqual(proposal["tokens"], [1, 2, 2, 3])
        self.assertEqual(b"".join(c.args[0] for c in decode.call_args_list if len(c.args[0]) == len(pcm)//4), pcm)
        for response in (None, ("", []), (" 1"*32, [1]*32)):
            attempts, proposal = tool.propose(bytes(2*5*tool.RATE), Mock(return_value=response))
            self.assertEqual(len(attempts), 1)
            self.assertIsNone(proposal)
        with self.assertRaisesRegex(tool.Invalid, "unsafe_split"):
            tool.propose(pcm, lambda _: None, cut=lambda x: 1)
        with self.assertRaisesRegex(RuntimeError, "kernel"):
            tool.propose(pcm, Mock(side_effect=RuntimeError("kernel")))

    @unittest.skipIf(np is None, "SDK audio processing requires NumPy")
    def test_sdk_pause_split_uses_only_interior_or_halfway(self):
        data = np.tile(np.array([-8000, 8000], dtype="<i2"), 6*tool.RATE)
        self.assertEqual(tool.split(data.tobytes()), len(data)//2)
        data[5*tool.RATE:5*tool.RATE+3200] = 0
        self.assertEqual(tool.split(data.tobytes()), 5*tool.RATE+1600)



if __name__ == "__main__":
    unittest.main()
