"""Synthetic bookkeeping tests for the isolated benchmark. No model or hardware required."""
from itertools import product
import json
from os.path import commonprefix
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT), str(ROOT / "app")]
import ami_meeting
from benchmarks.replay import RATE
from core.graph import runtime_key
from models.whisper.shape import canonical, digest, emit, identity, load
from whisper_eval import language_prefix as prefix, long_form, tuning, verify_text
from whisper_eval import (
    display, eager, language, placement, plan, precision, probe, registered, resample, review, run, score, short_sweep, splits, sweep, worker,
)


def write_rows(path, rows):
    path.write_bytes(b"".join(canonical(row) + b"\n" for row in rows))


class Trial(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.base = Path(root.name).resolve()
        self.manifest = self.base / "order.jsonl"
        self.labels = self.base / "labels.jsonl"
        self.inputs, labels = [], []
        for i, (lang, ref) in enumerate((("en", "one two three"), ("zh", "你好"))):
            rid, name = f"u{i}", f"clip{i}.wav"
            with wave.open(str(self.base / name), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "NONE"))
                wav.writeframes(bytes([i, 0]) + bytes(2 * (2 * RATE + 123 * i - 1)))
            self.inputs.append(dict(request_id=rid, language=lang, path=name))
            labels.append(dict(request_id=rid, reference=ref))
        write_rows(self.manifest, self.inputs)
        write_rows(self.labels, labels)
        self.card = dict(model_id="lv3-" + "1" * 64, files={"model.safetensors": "a" * 64},
                         spec=dict(geometry=dict(num_mel_bins=128), prompts={"en": [1], "zh": [2]},
                                   suppress=[12], first=[220, 50257], eos=50257, vocab=51866))
        self.args = NS(manifest=self.manifest, references=self.labels, converted=None,
                       registered=self.base / "model", expect_id=self.card["model_id"],
                       output=self.base / "plan", corpus="synthetic", beam_size=1,
                       max_delta_pp=.5, max_error_percent=None, max_clip_percent=10, metric="wer",
                       seconds=None, seed=None, orders=2, lanes=None, driver=None, ascend_padding="waveform")

    def freeze(self, **kwargs):
        vars(self.args).update(kwargs)
        with patch("models.whisper.registry.verify", return_value=(self.card, None)):
            plan.freeze(self.args)
        self.plan = plan.read_plan(self.args.output)
        self.refs = plan.labels(self.labels, self.plan["clips"])[1]

    def test_steps_match_decisions_not_argument_values(self):
        for width in (2, 4):
            origin = dict(prompts={"en": list(range(width))})
            for steps in (4, 32, 129, 223, 224):
                profile = plan.generation_budget(origin, steps)
                fixture = dict(decoding=dict(max_new_tokens=steps), generation_budget=profile)
                direct, a = plan.sdk_budget(fixture, "ascendvox", {})
                fw, b = plan.sdk_budget(fixture, "faster-whisper", profile["upstream"])
                self.assertEqual((a, b, direct + 1, (fw + width)//2), (steps,)*4)
                self.assertLessEqual(fw + width, 448)
                with self.assertRaisesRegex(ValueError, "CTranslate2"):
                    plan.sdk_budget(fixture, "faster-whisper", {"ctranslate2": "4.7.0"})
        for invalid in (3, 225, True, 24.0, "64"):
            with self.assertRaisesRegex(ValueError, "steps"):
                plan.generation_budget(origin, invalid)
        with self.assertRaisesRegex(ValueError, "uniform"):
            plan.generation_budget(dict(prompts={"en":[1, 2], "zh":[1, 3, 4, 5]}), 12)

    def test_steps_api_and_cutoff_on_fixed_greedy(self):
        self.card["spec"]["prompts"] = {"en":[1, 2, 3, 4], "zh":[1, 5, 3, 4]}
        self.freeze(decode_steps=12)
        observed = []

        class Samples(list):
            def astype(self, dtype):
                return self
            def __truediv__(self, value):
                return self

        def transcribe(samples, *, language, max_new_tokens, **kwargs):
            observed.append(max_new_tokens)
            return [NS(text="words", tokens=[7]*count)], NS(language=language, duration=len(samples)/RATE)

        runtime = self.plan["generation_budget"]["upstream"]
        with patch.dict(sys.modules, numpy=NS(float32=float, frombuffer=lambda *a, **kw: Samples([0]))):
            for provider, target in (("ascendvox", 11), ("faster-whisper", 20)):
                infer = worker.Inference(NS(transcribe=transcribe), self.plan, provider, runtime)
                for count, expected in ((11, None), (12, "possible_truncation")):
                    self.assertEqual(infer(b"00", "en")["error"], expected)
                    self.assertEqual(observed[-1], target)
        profile = self.plan["generation_budget"]
        profile["max_new_tokens"]["faster-whisper"] -= 1
        with self.assertRaisesRegex(ValueError, "generation budget"):
            plan.check_decoding(self.plan)

    def test_budget_replay_rejects_unreported_or_mismatched_arguments(self):
        self.card["spec"]["prompts"] = {"en":[1, 2, 3, 4], "zh":[1, 5, 3, 4]}
        self.freeze(decode_steps=224)
        path = self.sdk(self.base/"matched", [["a", "b"]]*2)
        result = load(path/"completed.json")
        receipt = load(path/"receipt.json")
        with self.assertRaisesRegex(ValueError, "generation budget"):
            review.sdk_record(self.plan, path)
        for value in (224, 223):
            result["evidence"]["generation_budget"] = dict(max_new_tokens=value, steps=224)
            (path/"completed.json").write_bytes(canonical(result))
            (path/"receipt.json").write_bytes(canonical(dict(receipt, completion_sha256=identity(result))))
            if value == 224:
                with self.assertRaisesRegex(ValueError, "generation budget"):
                    review.sdk_record(self.plan, path)
            else:
                self.assertEqual(review.sdk_record(self.plan, path)["failed"], 0)

    def test_historical_ct2_token_ceiling_on_unadjusted_plans(self):
        self.card["spec"]["prompts"] = {"en":[1, 2, 3, 4], "zh":[1, 5, 3, 4]}
        self.freeze()
        old = dict(self.plan)
        runtime = {"ctranslate2": "4.6.2", "faster-whisper": "1.2.1"}
        self.assertEqual(plan.sdk_budget(old, "ascendvox", {}), (256, 256))
        self.assertEqual(plan.sdk_budget(old, "faster-whisper", runtime), (256, 130))
        old["origin"]["prompts"] = {"en":[1, 2]}
        self.assertEqual(plan.sdk_budget(old, "faster-whisper", runtime), (256, 129))

    def test_frozen_repetition_policy_is_symmetric_and_replayed(self):
        self.freeze(no_repeat_ngram_size=3)
        opt = self.plan["decoding"]
        self.assertEqual(opt["no_repeat_ngram_size"], 3)
        self.assertEqual(plan.options(self.plan["origin"],1), {k:v for k,v in opt.items()
                                                             if k != "no_repeat_ngram_size"})
        for bad in [True,-1,257,"3",3.0]:
            with self.assertRaisesRegex(ValueError, "repetition"):
                plan.options(self.plan["origin"],1,bad)
        for diff in [dict(long_form={}),dict(workload=dict(kind="online"))]:
            with self.assertRaisesRegex(ValueError, "repetition"):
                plan.check_decoding(dict(self.plan,**diff))
        finals = score.Finals(self.plan,self.refs)
        finals.add(0,dict(text="ok",tokens=[3,4,3,4]),True)
        with self.assertRaisesRegex(ValueError,"repetition policy"):
            finals.add(1,dict(text="repeat",tokens=[3,4,3,4,3]),True)
        emit(self.base / "audit.json", {})
        with self.assertRaisesRegex(ValueError,"isolated SDK"):
            review.read_arm(self.plan,self.base,self.refs)

    def test_sdk_layout_binds_process_request_setting_and_graph_without_acceleration(self):
        from whisper_eval import sdk_greedy as greedy
        self.freeze()
        request = dict(provider="ascendvox", compute_type="float16", workers=1, device="npu")
        greedy.bind(NS(npu_layout="nd"), request)
        greedy.validate(request, self.plan)
        self.assertEqual(request["npu_layout"], "nd")
        for change in (dict(device="cpu"), dict(compute_type="float32"), dict(provider="faster-whisper"),
                       dict(npu_layout="auto"), dict(npu_layout=None), dict(workers=2)):
            with self.assertRaisesRegex(ValueError, "layout"):
                greedy.validate(dict(request, **change), self.plan)
        binding = dict(dtype="float16", device="910B3",
                       sdk_npu_layout=dict(layout="nd", format_request="allow_internal_format=False"))
        binding["graph_key"] = identity(binding)
        proof = dict(npu_layout="nd")
        greedy.check_placement(request, proof, binding, self.plan)
        for req, ev, plan in (({},proof,binding), (request,{},binding), (request,proof,{}),
                              (request,proof,dict(binding, graph_key="a"*64)),
                              (request,proof,dict(binding, sdk_npu_layout={})),
                              (request,dict(npu_layout="native"), binding)):
            with self.assertRaisesRegex(ValueError, "layout"):
                greedy.check_placement(req, ev, plan, self.plan)

    def test_sdk_greedy_only_uses_eligible_worker_and_decode_policy(self):
        from whisper_eval import sdk_greedy as greedy
        self.freeze()
        arm = dict(provider="ascendvox", compute_type="float16", workers=1, device="cpu")
        with self.assertRaisesRegex(ValueError, "with --accelerate"):
            greedy.bind(NS(greedy_check_every=1), arm)
        greedy.bind(NS(accelerate_greedy="auto"), arm)
        self.assertEqual(arm["greedy"], dict(mode="static", check_every=4, strict=True, max_slots=1))
        greedy.validate(arm, self.plan)
        graph = dict(arm, device="npu")
        greedy.bind(NS(accelerate_greedy="auto", greedy_check_every=16), graph)
        self.assertEqual(graph["greedy"]["mode"], "graph")
        greedy.validate(graph, self.plan)
        for bad in (dict(device="cpu"), dict(workers=2), dict(provider="faster-whisper"),
                    dict(compute_type="float32")):
            with self.assertRaisesRegex(ValueError, "SDK acceleration"):
                greedy.validate(dict(graph, **bad), self.plan)
        for bad in (dict(mode="other"), dict(strict=False), dict(check_every=3), dict(max_slots=True)):
            with self.assertRaisesRegex(ValueError, "profile"):
                greedy.validate(dict(graph, greedy=dict(graph["greedy"], **bad)), self.plan)
        for bad in (dict(beam_size=2), dict(no_repeat_ngram_size=6), dict(temperature=.2)):
            with self.assertRaisesRegex(ValueError, "SDK acceleration"):
                greedy.validate(arm, dict(self.plan, decoding=dict(self.plan["decoding"], **bad)))
        for bad in (dict(long_form={}), dict(language_detection={}), dict(workload=dict(kind="online"))):
            with self.assertRaisesRegex(ValueError, "SDK acceleration"):
                greedy.validate(arm, dict(self.plan, **bad))

    def test_sdk_acceleration_checks_all_detectable_language_prompts(self):
        from whisper_eval import sdk_greedy as greedy
        self.card["spec"]["prompts"] = {"en":[1,2,5,6], "zh":[1,3,5,6]}
        self.freeze(language_mode="auto", max_language_error_percent=5.)
        for width, kind in ((1, "greedy"), (5, "beam")):
            plan = dict(self.plan, decoding=dict(self.plan["decoding"], beam_size=width))
            arm = dict(provider="ascendvox", compute_type="float16", workers=1, device="npu")
            greedy.bind(NS(**{"accelerate_" + kind:"graph"}), arm)
            greedy.validate(arm, plan)
            for wrong in ([1,2,5,6], [1,3,6,5], [1,3,5], [1,5,5,6], [1,999999,5,6]):
                origin = dict(plan["origin"], prompts=dict(plan["origin"]["prompts"], zh=wrong))
                with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "multilingual prompts"):
                    greedy.validate(arm, dict(plan, origin=origin))
            with self.assertRaisesRegex(ValueError, "one window"):
                greedy.validate(arm, dict(plan,language_detection=dict(plan["language_detection"],segments=2)))

    def test_sdk_greedy_counts_are_reconstructed_after_resealing(self):
        from whisper_eval import sdk_greedy as greedy
        self.card["spec"]["prompts"] = {"en":[1, 2], "zh":[1, 3]}
        self.freeze()
        root = self.sdk(self.base / "sdk", [["a", "b"], ["c", "d"]])
        req, meta, completed, receipt, loaded = [load(root / name) for name in (
            "request.json", "binding/metadata.json", "completed.json", "receipt.json", "binding/loaded.json")]
        greedy.bind(NS(accelerate_greedy="static"), req)
        binder = meta["execution_plan"]
        binder.update(context=dict(prompt=2, target=448, encoder=1500),
                      graphs=dict(encoder_output=[1, 1500, 384], decoder_layers=4))
        loaded["cache_key"] = meta["cache_key"] = runtime_key("whisper", binder, {})
        evidence = completed["evidence"]
        evidence["loaded"] = loaded
        row = dict(batch=1, frames=1500, prompt=2, capacity=448, prefill_calls=4, steps=12,
                   captures=0, replays=0, capture_ms=0., kv_bytes=4*384*4*(1500+448))
        evidence["greedy"] = proof = dict(mode="static", model_id=self.card["model_id"], calls=4,
                                         rows=4, missing_eos=0, fallbacks={}, widths={"1":row})

        def check():
            completed["request_sha256"] = receipt["request_sha256"] = identity(req)
            receipt["completion_sha256"] = identity(completed)
            for name, obj in (("request.json", req), ("binding/metadata.json", meta), ("completed.json", completed),
                              ("binding/loaded.json", loaded), ("receipt.json", receipt)):
                (root / name).write_bytes(canonical(obj))
            return review.read_arm(self.plan, root, self.refs)[0]
        self.assertEqual(check()["binding"]["greedy"], proof)
        for key, value in (("kv_bytes", 0), ("captures", 1), ("replays", 12), ("batch", True),
                           ("prefill_calls", 1), ("capture_ms", .125), ("steps", 8), ("steps", 13)):
            with self.subTest(key=key), patch.dict(row, {key:value}), self.assertRaises(ValueError):
                check()
        for bad in (dict(fallbacks={"sampling_or_beam":1}), dict(mode="graph"), dict(missing_eos=1),
                    dict(rows=3, calls=3), dict(model_id="unrelated")):
            with patch.dict(proof, bad), self.assertRaises(ValueError):
                check()
        with patch.dict(req["greedy"], dict(check_every=1)), self.assertRaisesRegex(ValueError, "steps"):
            check()
        req.pop("greedy")
        with self.assertRaisesRegex(ValueError, "acceleration"):
            check()

    def test_sdk_beam_eligibility_and_control_integrity(self):
        from whisper_eval import sdk_greedy as settings
        self.freeze(beam_size=5)
        req = dict(provider="ascendvox", compute_type="float16", workers=1, device="npu")
        for invalid in (dict(accelerate_greedy="static"), dict(greedy_check_every=1)):
            with self.assertRaisesRegex(ValueError, "combine"):
                settings.bind(NS(accelerate_beam="auto", **invalid), req)
        settings.bind(NS(accelerate_beam="auto"), req)
        self.assertEqual(req["beam"], dict(mode="graph", max_slots=1, strict=True))
        settings.validate(req, self.plan)
        with self.assertRaises(ValueError):
            settings.validate(dict(req,greedy={}),self.plan)
        for bad in (dict(device="cpu"), dict(provider="faster-whisper"), dict(workers=2)):
            with self.assertRaises(ValueError):
                settings.validate(dict(req, **bad), self.plan)
        for delta in (dict(beam_size=1), dict(beam_size=17), dict(no_repeat_ngram_size=3)):
            with self.assertRaises(ValueError):
                settings.validate(req,dict(self.plan,decoding=dict(self.plan["decoding"],**delta)))
        with self.assertRaises(ValueError):
            settings.validate(dict(req,beam=dict(req["beam"],check_every=2)), self.plan)
        for error, calls, steps, missing in (("no_eos",1,256,1),("changed_input",0,0,0),
                                             ("empty",1,0,0),("possible_truncation",1,256,0)):
            work = dict(calls=calls, steps=steps, missing_eos=missing, padded_rows=0,
                        reordered_rows=8 if steps else 0)
            record = dict(beam_work=work, error=error)
            self.assertEqual(settings.beam_row(self.plan, record), work)
            with self.assertRaises(ValueError):
                settings.beam_row(self.plan, dict(record,beam_work=dict(work,steps=257)))

    def test_sdk_beam_checks_rows_and_work_after_resealing(self):
        from whisper_eval import sdk_greedy as settings
        self.card["spec"]["prompts"] = {"en":[1, 2], "zh":[1, 3]}
        self.freeze(beam_size=5)
        root = self.sdk(self.base / "sdk", [["a", "b"], ["c", "d"]])
        req, meta, completed, receipt, loaded = [load(root / name) for name in (
            "request.json", "binding/metadata.json", "completed.json", "receipt.json", "binding/loaded.json")]
        settings.bind(NS(accelerate_beam="static"), req)
        binder = meta["execution_plan"]
        binder.update(context=dict(prompt=2, target=448, encoder=1500),
                      graphs=dict(encoder_output=[1, 1500, 384], decoder_layers=4))
        loaded["cache_key"] = meta["cache_key"] = runtime_key("whisper", binder, {})
        evidence = completed["evidence"]
        evidence["loaded"] = loaded
        row = dict(batch=5, frames=1500, prompt=2, capacity=448, prefill_calls=4, steps=12,
                   candidate_reads=16, padded_rows=0, reordered_rows=16, captures=0, replays=0,
                   capture_ms=0., kv_bytes=5*4*384*4*(1500+448))
        evidence["beam"] = proof = dict(mode="static", model_id=self.card["model_id"], calls=4,
                                       rows=4, missing_eos=0, fallbacks={}, widths={"5":row})
        jobs = []
        for j in range(2):
            entries = list(plan.records(root / f"order-{j:03}.jsonl"))
            for entry in entries:
                entry["beam_work"] = dict(calls=1, missing_eos=0, steps=3, padded_rows=0, reordered_rows=4)
            jobs.append(entries)

        def check():
            for j, entries in enumerate(jobs):
                target = root / f"order-{j:03}.jsonl"
                write_rows(target, entries)
                completed["orders"][j]["sha256"] = digest(target)
            completed["request_sha256"] = receipt["request_sha256"] = identity(req)
            receipt["completion_sha256"] = identity(completed)
            for name, obj in (("request.json", req), ("binding/metadata.json", meta), ("completed.json", completed),
                              ("binding/loaded.json", loaded), ("receipt.json", receipt)):
                (root / name).write_bytes(canonical(obj))
            return review.read_arm(self.plan, root, self.refs)[0]
        self.assertEqual(check()["binding"]["beam"], proof)
        for key, value in (("kv_bytes",0),("captures",1),("batch",1),("steps",13),("replays",12),
                           ("candidate_reads",15),("reordered_rows",17),("padded_rows",False)):
            with self.subTest(key=key), patch.dict(row,{key:value}), self.assertRaises(ValueError):
                check()
        for bad in (dict(steps=0), dict(steps=2), dict(missing_eos=1), dict(padded_rows=True), dict(calls=0),
                    dict(reordered_rows=2),dict(padded_rows=16)):
            with patch.dict(jobs[1][0]["beam_work"],bad), self.assertRaises(ValueError):
                check()
        with patch.dict(jobs[1][0]["beam_work"],dict(steps=0,reordered_rows=0)), \
                patch.dict(jobs[1][1]["beam_work"],dict(steps=6,reordered_rows=8)), self.assertRaises(ValueError):
            check()
        for bad in (dict(fallbacks={"multiple_sources":1}),dict(widths={"2":row}),dict(rows=3)):
            with patch.dict(proof,bad), self.assertRaises(ValueError):
                check()
        req.pop("beam")
        del evidence["beam"]
        with self.assertRaisesRegex(ValueError,"unrequested beam"):
            check()

    def test_sdk_greedy_tail_work_is_bounded_by_position_budget(self):
        from whisper_eval import sdk_greedy as greedy
        for interval in greedy.INTERVALS:
            for length in range(257):
                work = greedy.steps(length, 256, interval)
                oracle = next((n-1 for n in range(length+1,258) if n % interval==0), 256)
                self.assertEqual(work, oracle)
        self.freeze()
        p = dict(widths={"1":dict(steps=259)}, calls=2, missing_eos=1)
        data = dict(evidence=dict(greedy=p))
        greedy.check_work(data, 3, {"no_eos":1,"changed_input":2}, self.plan)
        p["widths"]["1"]["steps"] -= 1
        with self.assertRaisesRegex(ValueError, "steps"):
            greedy.check_work(data, 3, {"no_eos":1,"changed_input":2}, self.plan)

    def test_rebuild_hot_timings_across_python_versions(self):
        def evidence(*hot):
            return dict(cache_key="runtime", outputs=["same"] * 3, work={},
                        model_id="model", elapsed=[3., *hot])
        observed = tuning.pair(evidence(.1, .1), evidence(.1, .3), "same")
        self.assertEqual(observed["total_s"], .6)
        self.assertEqual(observed["hot_s"], [.1, .1, .1, .3])

    def test_bounded_decoder_failure_names(self):
        class TokenLimitError(RuntimeError):
            pass

        self.assertEqual(worker.error_name(TokenLimitError("decoder row 4 reached the token limit before EOS")),
                         "no_eos")
        self.assertEqual(worker.error_name(TokenLimitError("private details")), "TokenLimitError")
        for suffix in ("", " at every temperature"):
            self.assertEqual(worker.error_name(RuntimeError("decoder row 18 reached the token limit before EOS"+suffix)),
                             "no_eos")
        self.assertEqual(worker.error_name(RuntimeError("nonempty segment produced no text")),"empty")
        self.assertEqual(worker.error_name(RuntimeError("private details")),"RuntimeError")
        self.assertEqual(worker.error_name(ValueError("nonempty segment produced no text")),"ValueError")

    def sdk(self, path, replies, device="cpu", *, predictions=None):
        """Build CPU receipts, keeping the synthetic provider distinct from a measured run."""
        path.mkdir()
        req = dict(plan_id=self.plan["plan_id"], device=device, provider="ascendvox", run_id=path.name,
                   compute_type="float16", workers=1, cpu_threads=4, deployment="unknown", tool_sha256="f" * 64)
        emit(path / "request.json", req)
        (path / "binding").mkdir()
        origin = self.plan["origin"]
        binding = dict(graph_key="g", engine="eager", weights_sha256="a" * 64, device=device, dtype="float16",
                       prompt_digest=identity(origin["prompts"]), masks=identity([origin["suppress"], origin["first"]]))
        cache = runtime_key("whisper", binding, {})
        loaded = dict(model_id=origin["model_id"], device=device, dtype="float16",
                      projection=51866, probe_sha256="c" * 64, cache_key=cache)
        emit(path / "binding/metadata.json", dict(execution_plan=binding, cache_key=cache, runtime={}))
        emit(path / "binding/loaded.json", loaded)
        evidence = dict(provider="ascendvox", model_id=origin["model_id"], weights_sha256="a" * 64,
                        compute_type="float16", module_sha256="b" * 64, route="WhisperModel.eager",
                        runtime={}, loaded=loaded, device=device, host=dict(device=device), graph_key="g", feature_padding="waveform")
        if predictions is not None:
            evidence["language_support"] = dict(advertised=["en", "zh"], mode="auto", multilingual=True)
        orders = []
        for i, pair in enumerate(replies):
            records = []
            for k, text in enumerate(pair):
                row = dict(index=k, input_sha256=identity(self.plan["clips"][k]), elapsed_ns=20)
                if text is None:
                    row.update(error="empty")
                else:
                    row.update(error=None, text=text, tokens=[200 + k])
                if predictions is not None and predictions[i][k] is not None:
                    code = predictions[i][k]
                    alt = "zh" if code == "en" else "en"
                    row.update(prediction=dict(code=code, probability=.9, rank=[[code, .9], [alt, .1]]))
                records.append(row)
            file = path / f"order-{i:03}.jsonl"
            write_rows(file, records)
            orders.append(dict(begin_ns=(2+i) * 10**9, finish_ns=(3+i) * 10**9, failed=pair.count(None),
                               sha256=digest(file)))
        result = dict(request_sha256=identity(req), started_ns=10, ready_ns=10**9, stopped_ns=6 * 10**9,
                      orders=orders, evidence=evidence)
        emit(path / "completed.json", result)
        emit(path / "receipt.json", dict(success=True, start_ns=0, exit_ns=8 * 10**9, returncode=0,
                                          completion_sha256=identity(result), request_sha256=identity(req),
                                          planned=self.plan["workload"]["planned"],
                                          failed=sum(row["failed"] for row in orders)))
        return path

    def comparisons(self, baseline, candidate, **kwargs):
        fields = dict(baseline=baseline, candidate=candidate, plan=self.args.output, references=self.args.references,
                      output=self.base / "review", hourly_rates=None, currency=None)
        fields.update(kwargs)
        status = review.compare(NS(**fields))
        return status, load(fields["output"] / "comparison.json")

    def multi(self, n=31 * RATE + 7, **kw):
        with wave.open(str(self.base / "clip0.wav"), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "NONE"))
            wav.writeframes(bytes(2*n))
        fields = dict(ascend_padding="faster_whisper", long_form=True, orders=1)
        fields.update(kw)
        self.freeze(**fields)

    @staticmethod
    def wide_values():
        return [NS(id=1, seek=0, start=0., end=30., text=" one ", tokens=[100]*190),
                NS(id=2, seek=3000, start=30., end=31.+7/RATE, text="two three", tokens=[101]*160)]

    def wide_receipt(self, name, *, failed=False):
        path = self.sdk(self.base / name, [[None if failed else "x", "你好"]])
        done, mark = (load(path / f) for f in ("completed.json", "receipt.json"))
        done["evidence"]["feature_padding"] = "faster_whisper"
        f = path / "order-000.jsonl"
        rows = list(plan.records(f))
        for i, values in enumerate((self.wide_values(),
                                    [NS(id=1, seek=0, start=0., end=2.+123/RATE, text="你好", tokens=[101])])):
            if failed and not i:
                rows[i].update(error="incomplete_windows", observed_windows=1)
                continue
            rows[i].update(long_form.collect(values, self.plan["clips"][i]["samples"], "ascendvox",
                                             256, 51866, {50257, 12}))
        if "segment_times" in self.plan:
            for r in rows:
                times = [5, 9] if not r["error"] and r["index"] == 0 else [5]
                r.update(api_ns=12, api_offset_ns=4, segment_ns=times)
        write_rows(f, rows)
        done["orders"][0]["sha256"] = digest(f)
        mark["completion_sha256"] = identity(done)
        (path / "completed.json").write_bytes(canonical(done))
        (path / "receipt.json").write_bytes(canonical(mark))
        return path

    def test_long_form_is_fixed_language_explicit_and_offline(self):
        for kw in (dict(long_form=False), dict(language_mode="auto"), dict(lanes=2),
                   dict(ascend_padding="waveform"), dict(n=30*RATE+159)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.args.language_mode = "fixed"
                self.args.lanes = None
                self.multi(**kw)
        self.multi()
        self.assertEqual(self.plan["long_form"]["planned_windows"], 3)
        args = NS(plan=self.args.output)
        for audit in (registered.audit, eager.audit, lambda x: probe.cpu_pair(x, "faster_whisper")):
            with self.assertRaisesRegex(ValueError, "single-window"):
                audit(args)
        self.plan["long_form"]["planned_windows"] = 2
        del self.plan["plan_id"]
        self.plan["plan_id"] = identity(self.plan)
        (self.args.output / "plan.json").write_bytes(canonical(self.plan))
        with self.assertRaisesRegex(ValueError, "window evidence"):
            plan.read_plan(self.args.output)

    def test_long_form_keeps_clocks_whitespace_and_per_window_budget(self):
        self.multi()
        path = self.wide_receipt("a")
        row = next(plan.records(path / "order-000.jsonl"))
        self.assertEqual((row["text"], len(row["tokens"])), (" one two three", 350))
        output, result = self.comparisons(path, self.wide_receipt("b"))
        self.assertTrue(output["quality_pass"])
        self.assertEqual(result["long_form"]["paired_windows"], 3)
        self.assertEqual(result["long_form"]["trailing_samples_below_hop"], 130)
        self.assertEqual(result["candidate"]["quality"]["en"]["wer"]["percent"], 0)
        self.assertEqual(result["duration_groups"][0]["max_inclusive_s"], 60)
        csv = (self.base / "review/windows.csv").read_text()
        self.assertEqual(len(csv.splitlines()), 4)
        self.assertNotIn("one", csv)
        self.assertNotIn("你好", csv)
        # The upstream endpoint rounds down to a complete hop, never up.
        values = self.wide_values()
        values[-1].end = 31.
        tup = (values, 31*RATE+7)
        self.assertIsNone(long_form.collect(*tup, "faster-whisper", 256, 51866, set())["error"])
        self.assertEqual(long_form.collect(*tup, "ascendvox", 256, 51866, set())["error"], "window_clock")

    def test_long_form_incomplete_calls_cannot_earn_partial_audio_credit(self):
        self.multi()
        a, b = self.wide_receipt("a"), self.wide_receipt("b", failed=True)
        status, report = self.comparisons(a, b)
        self.assertTrue(status["failed"])
        self.assertIsNone(status["quality_pass"])
        self.assertFalse(report["paired_counts"])
        self.assertEqual(report["long_form"]["unpaired_windows"], 2)
        self.assertEqual(report["candidate"]["orders"][0]["valid_audio_s"], 2.+123/RATE)
        self.assertIsNone(report["candidate"]["orders"][0]["complete_x"])

    def test_long_form_half_open_hops_and_segment_checks(self):
        self.assertEqual([long_form.count(30*RATE+i) for i in (-1, 0, 1, 159, 160, 161)],
                         [1, 1, 1, 1, 2, 2])
        def collect(values):
            return long_form.collect(values, 31*RATE+7, "ascendvox", 256, 51866, {12, 50257})
        for attr, value, why in (("seek", 0, "window_clock"), ("id", 1, "window_clock"),
                                 ("end", 31., "window_clock"), ("start", 30.1, "window_clock"),
                                 ("text", " ", "empty_window"), ("tokens", [4]*256, "possible_truncation"),
                                 ("tokens", [12], "invalid_tokens"), ("tokens", [True], "invalid_tokens")):
            rows = self.wide_values()
            setattr(rows[1], attr, value)
            self.assertEqual(collect(rows), dict(error=why, failed_window=1))
        self.assertEqual(collect(self.wide_values()[:1]),
                         dict(error="incomplete_windows", observed_windows=1, missing_windows=[1]))
        self.assertEqual(collect(self.wide_values()[1:])["missing_windows"], [0])
        for attr, value in (("tokens", 159), ("tokens", 256), ("start_sample", True), ("id", 1),
                            ("sha256", "0"*64), ("characters", 1)):
            record = collect(self.wide_values())
            record["windows"][1][attr] = value
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                list(long_form.parts(record, 31*RATE+7, "ascendvox", 256))
        record = collect(self.wide_values())
        record["text"] += " residue"
        with self.assertRaisesRegex(ValueError, "unaccounted"):
            list(long_form.parts(record, 31*RATE+7, "ascendvox", 256))

    def test_long_form_truncated_pcm_and_modified_source_fail_closed(self):
        self.multi()
        path = self.base / "clip0.wav"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            long_form.read_wave(path)
        out = self.base / "measured"
        out.mkdir()
        worker.offline(self.plan, self.manifest, out, 1, lambda *_: dict(error="other"))
        self.assertEqual([line["error"] for line in plan.records(out / "order-000.jsonl")],
                         ["ValueError", "other"])

    def test_long_form_bit_vector_matches_standard_word_and_character_distance(self):
        samples = [s for n in range(6) for s in product(("a", "中"), repeat=n)]
        for left, right in product(samples, repeat=2):
            self.assertEqual(long_form.distance(left, right), score.distance(left, right))
        a, b = "ab中cΑ"*76, "ac中eβd"*63
        self.assertEqual(long_form.distance(a, b), score.distance(a, b))
        self.assertEqual(long_form.distance(a, ""), len(a))
        self.assertEqual(long_form.distance(["a"]*4096, ["a"]*2048+["b"]*2048), 2048)

    def test_ami_reference_guards_unscorable_boundaries_and_preserves_speaker_overlap(self):
        rows = [(0, "B", 2, 5, "w", "b", True), (0, "A", 4, 3, "w", "a", False),
                (3, "A", 6, 4, "w", "c", False), (8, "C", 3, 9, "vocalsound", None, False)]
        text, report = ami_meeting.reference(rows, 0, 12)
        self.assertEqual(text, "a b c")
        self.assertEqual(report, dict(lexical_elements=3, truncated_elements=1, speakers=2, gap_markers=0,
                                      nonlexical_sounds=1, samples_without_lexical_alignment=7,
                                      simultaneous_lexical_samples=4))
        with self.assertRaisesRegex(ValueError, "gap"):
            ami_meeting.reference(rows + [(6, "C", 4, 6, "gap", None, False)], 0, 12)
        with self.assertRaisesRegex(ValueError, "intersects"):
            ami_meeting.reference(rows, 2, 12)
        with self.assertRaisesRegex(ValueError, "wrong source"):
            ami_meeting.prepare(self.base, self.base / "new")

    def test_segment_clock_requires_a_frozen_long_form_profile(self):
        with self.assertRaisesRegex(ValueError, "--long-form"):
            self.freeze(segment_times=True)
        self.multi(segment_times=True)
        self.assertEqual(self.plan["segment_times"], long_form.SEGMENT_TIMES)
        self.plan["segment_times"]["start"] = "after_read"
        del self.plan["plan_id"]
        self.plan["plan_id"] = identity(self.plan)
        (self.args.output / "plan.json").write_bytes(canonical(self.plan))
        with self.assertRaisesRegex(ValueError, "segment clock"):
            plan.read_plan(self.args.output)

    def test_segment_clock_spans_audio_read_and_failed_lazy_iterators(self):
        self.multi(segment_times=True)

        class Samples:
            def __init__(self, pcm, dtype):
                self.n = len(pcm) // 2
            def __len__(self):
                return self.n
            def astype(self, dtype):
                return self
            def __truediv__(self, scale):
                return self

        def transcribe(samples, *, language, feature_padding, **kwargs):
            self.assertEqual(feature_padding, "faster_whisper")
            def segments():
                pieces = self.wide_values()
                yield pieces[0]
                if language == "zh":
                    raise OSError("iterator failure")
                yield pieces[1]
            return segments(), NS(language=language, duration=len(samples)/RATE)

        infer = worker.Inference(NS(transcribe=transcribe), self.plan, "ascendvox")
        with patch.dict(sys.modules, numpy=NS(float32=float, frombuffer=Samples)), \
                patch.object(worker, "monotonic_ns", side_effect=range(100, 10000, 100)):
            result = worker.offline(self.plan, self.manifest, self.base, 1, infer)
        self.assertEqual(result[0]["failed"], 1)
        rows = list(plan.records(self.base / "order-000.jsonl"))
        self.assertEqual([r["api_offset_ns"] for r in rows], [100, 100])
        self.assertEqual([r["segment_ns"] for r in rows], [[200, 300], [200]])
        self.assertEqual([r["error"] for r in rows], [None, "OSError"])
        self.assertEqual([long_form.arrivals(r, c["samples"]) for r, c in zip(rows, self.plan["clips"])],
                         [[200, 300], None])

    def test_segment_clock_keeps_file_denominators_and_window_arrivals(self):
        self.multi(segment_times=True)
        status, report = self.comparisons(self.wide_receipt("a"), self.wide_receipt("b", failed=True))
        self.assertTrue(status["failed"])
        timing = report["long_form"]["segment_times"]
        left, right = timing["baseline"], timing["candidate"]
        self.assertEqual(left["complete_files"], 2)
        self.assertEqual(left["last"], dict(n=2, p95_ms=9e-6, max_ms=9e-6))
        self.assertEqual(left["gaps"], dict(n=1, p95_ms=4e-6, max_ms=4e-6))
        self.assertEqual(right["failed_files"], 1)
        self.assertEqual(right["gaps"], dict(n=0, p95_ms=None, max_ms=None))
        data = (self.base / "review/windows.csv").read_text().splitlines()
        self.assertEqual([row.split(",")[-2:] for row in data[1:]], [["5",""], ["9",""], ["5","5"]])
        self.assertEqual(long_form.timing([[i*10**6] for i in range(1, 21)])["first"]["p95_ms"], 19)

    def test_segment_clock_rejects_extra_missing_and_impossible_times(self):
        sample = dict(api_offset_ns=10, api_ns=60, elapsed_ns=80, segment_ns=[20, 50], error=None)
        n = 31 * RATE
        for changes in (dict(segment_ns=[]), dict(segment_ns=[20, 50, 61]), dict(segment_ns=[20, 19]),
                        dict(segment_ns=[0, 40]), dict(segment_ns=[20, 71]), dict(segment_ns=[True, 22]),
                        dict(api_offset_ns=21), dict(api_ns=71), dict(api_ns=60.), dict(api_offset_ns=None)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                long_form.arrivals(dict(sample, **changes), n)
        failed = dict(sample, api_offset_ns=None, api_ns=None, segment_ns=[], error="changed_input")
        self.assertIsNone(long_form.arrivals(failed, n))
        with self.assertRaisesRegex(ValueError, "before API entry"):
            long_form.arrivals(dict(failed, segment_ns=[2]), n)

    def test_text_verification_freeze_and_downgrade_guards(self):
        with self.assertRaisesRegex(ValueError, "offline SDK"):
            self.freeze(require_text_verification=True, lanes=2, orders=None)
        self.freeze(require_text_verification=True, lanes=None, orders=1)
        self.assertEqual(self.plan["text_verification"]["version"], "0.22.2")
        with self.assertRaisesRegex(ValueError, "requires --verify-text"):
            self.comparisons(self.base / "x", self.base / "y")
        for audit in (eager.audit, registered.audit):
            with self.assertRaisesRegex(ValueError, "raw SDK"):
                audit(NS(plan=self.args.output))
        self.plan["text_verification"]["version"] = "0.0"
        del self.plan["plan_id"]
        self.plan["plan_id"] = identity(self.plan)
        (self.args.output / "plan.json").write_bytes(canonical(self.plan))
        with self.assertRaisesRegex(ValueError, "verification policy"):
            plan.read_plan(self.args.output)

    def test_text_verification_preserves_whitespace_controls_and_error_denominators(self):
        self.freeze(orders=1)
        arm = self.sdk(self.base / "x", [[" leading ", None]])
        path = arm / "order-000.jsonl"
        rows = list(plan.records(path))
        decoder = NS(get_added_tokens_decoder=lambda: {222: NS(special=True)},
                     decode=lambda tokens, skip_special_tokens: " leading " if not skip_special_tokens else "bad")

        def audit(provider="ascendvox"):
            write_rows(path, rows)
            order = dict(sha256=digest(path), failed=1)
            return verify_text.inspect_rows(self.plan, decoder, provider, arm, [order])

        initial = audit()
        self.assertEqual((initial["planned"], initial["matched"], initial["delivery_failures"]), (2, 1, 1))
        for token, why in ((220, "blocked_initial_token"), (50257, "invalid_lexical_tokens"),
                           (222, "invalid_lexical_tokens"), (50258, "upstream_would_drop_token")):
            rows[0]["tokens"] = [token]
            self.assertEqual(audit("faster-whisper")["examples"][0]["reason"], why)
        rows[0]["tokens"] = [200]
        rows[0]["text"] = "leading"
        changed = audit()
        order = dict(sha256=digest(path), failed=1)
        cli = verify_text.inspect_rows(self.plan, decoder, "ascendvox", arm, [order], strip=True)
        self.assertEqual((cli["matched"], cli["mismatched"], cli["delivery_failures"]), (1, 0, 1))
        rows[0]["text"] = " leading "
        write_rows(path, rows)
        cli = verify_text.inspect_rows(self.plan, decoder, "ascendvox", arm,
                                       [dict(sha256=digest(path), failed=1)], strip=True)
        self.assertEqual(cli["examples"][0]["reason"], "different_text")
        self.assertEqual((changed["matched"], changed["mismatched"], changed["windows"]), (0, 1, 1))
        self.assertNotIn("leading", str(changed))
        self.assertEqual(changed["examples"], [dict(order=0, index=0, window=0, reason="different_text")])
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            verify_text.inspect_rows(self.plan, decoder, "ascendvox", arm, [dict(sha256="b"*64)])

    def test_registered_readback_checks_source_version_and_cannot_replace_raw_sdk(self):
        self.freeze(orders=1)
        inventory = self.base / "SHA256SUMS"
        inventory.write_bytes(b"abc")
        evidence = dict(provider="ascendvox", route="registered_eager", runtime=dict(code_sha256=digest(inventory)))
        pins = {name: "a"*64 for name in ("metadata.json", "loaded.json", "summary.json", "000.jsonl",
                                         "000.trace.json")}

        def check(plan=None):
            return verify_text.check_route(plan or self.plan, "registered_records", evidence,
                                           dict(source_hashes=pins), identity(pins), self.base)

        self.assertEqual(check()["join"], "strip")
        for change in (dict(text_verification=verify_text.PROFILE), dict(long_form={}),
                       dict(decoding=dict(beam_size=2))):
            with self.assertRaisesRegex(ValueError, "SDK-only"):
                check(dict(self.plan, **change))
        evidence["route"] = "DHI"
        with self.assertRaisesRegex(ValueError, "SDK-only"):
            check()
        evidence["route"] = "registered_eager"
        pins.pop("000.trace.json")
        with self.assertRaisesRegex(ValueError, "source identities"):
            check()
        inventory.write_bytes(b"xyz")
        with self.assertRaisesRegex(ValueError, "different application"):
            check()

    def test_text_verification_reconstructs_each_long_window_before_join(self):
        self.multi()
        arm = self.wide_receipt("x")
        path = arm / "order-000.jsonl"
        rows = list(plan.records(path))
        decoder = NS(get_added_tokens_decoder=lambda: {},
                     decode=lambda tokens, **kwargs: {190: " one ", 160: "two three", 1: "你好"}[len(tokens)])
        def check():
            result = verify_text.inspect_rows(self.plan, decoder, "ascendvox", arm,
                                              [dict(sha256=digest(path), failed=0)])
            return result["mismatched"], result["mismatched_windows"]
        self.assertEqual(check(), (0, 0))
        # Re-sign an altered window boundary without changing the joined text or token IDs.
        row = rows[0]
        left, right = row["windows"]
        left.update(characters=4, sha256=identity([row["text"][:4], row["tokens"][:190]]))
        right.update(characters=len(row["text"])-4, sha256=identity([row["text"][4:], row["tokens"][190:]]))
        write_rows(path, rows)
        self.assertEqual(check(), (1, 2))

    def test_text_mismatch_cannot_publish_a_score_or_ratio(self):
        self.freeze(orders=1)
        base = self.sdk(self.base / "b", [["one two three", "你好"]])
        test = self.sdk(self.base / "c", [["one two three", "你好"]])
        with patch.object(verify_text, "review", return_value=dict(status="mismatch")):
            with self.assertRaisesRegex(ValueError, "raw transcript"):
                self.comparisons(base, test, verify_text=self.base / "model")
        self.assertFalse((self.base / "review/comparison.json").exists())
        self.assertFalse((self.base / "review/paired.csv").exists())
        self.assertEqual(load(self.base / "review/text-verification.json")["status"], "mismatch")

    def test_ct2_readback_requires_an_upstream_arm_before_launch(self):
        self.freeze(orders=1)
        arm = dict(source="isolated_sdk", invocation={"tool_sha256":run.tool_fingerprint()},
                   run_id="a"*64, binding=dict(provider="ascendvox",
                   runtime=dict(tokenizers=verify_text.PROFILE["version"])))
        with patch.object(verify_text, "check_route"), patch.object(verify_text.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "only with a faster-whisper receipt"):
                verify_text.review(NS(verify_ct2=self.base,app=self.base), self.plan, arm, arm, None, None)
            launch.assert_not_called()

    def test_text_verification_will_only_hash_archived_sources(self):
        self.freeze(orders=1)
        folder = self.base / "archive"
        folder.mkdir()
        marker = folder / "worker.py"
        marker.write_text("raise AssertionError('archived package must not run')")
        pin = run.tool_fingerprint(folder)
        marker.write_text("raise AssertionError('different package')")
        self.assertNotEqual(pin, run.tool_fingerprint(folder))
        arm = dict(source="isolated_sdk", invocation={"tool_sha256": pin})
        with patch.object(verify_text.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "matching measured tools"):
                verify_text.review(NS(recorded_tools=folder), self.plan, arm, arm, None, None)
            launch.assert_not_called()
        with self.assertRaisesRegex(ValueError, "require --verify-text"):
            verify_text.requested(NS(recorded_tools=folder), self.plan)
        (folder / "alias.py").symlink_to(marker)
        with self.assertRaisesRegex(ValueError, "unmodified"):
            run.tool_fingerprint(folder)

    def test_blind_manifest_and_labels(self):
        self.freeze()
        raw = (self.args.output / "plan.json").read_text()
        self.assertNotIn("one two", raw)
        self.assertNotIn("clip0.wav", raw)
        self.assertNotIn(str(self.base), raw)
        self.assertEqual(self.plan["workload"]["planned"], 4)
        write_rows(self.labels, [dict(request_id="u0", reference="one")])
        with self.assertRaisesRegex(ValueError, "labels"):
            plan.labels(self.labels, self.plan["clips"])
        self.plan["decoding"]["temperature"] = 1
        (self.args.output / "plan.json").write_bytes(canonical(self.plan))
        with self.assertRaisesRegex(ValueError, "changed"):
            plan.read_plan(self.args.output)

    def prior_plan(self):
        labels = self.base / "prior-labels.jsonl"
        prior = self.base / "prior"
        write_rows(labels, [dict(row, cluster="private-prior") for row in plan.records(self.labels)])
        self.freeze(output=prior, references=labels, cluster_unit="prompt", cluster_namespace="parallel.v2")
        self.args.references = self.labels
        self.args.output = self.base / "held-out"
        self.args.corpus = "held-out"
        self.args.exclude_clusters = [(prior, labels)]
        return prior, labels

    def separate_inputs(self, group="private-test"):
        for i, item in enumerate(self.inputs):
            item["request_id"] = f"eval-{i}"
            with wave.open(str(self.base / item["path"]), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "NONE"))
                wav.writeframes(bytes([100+i, 0]) + bytes(2 * (4*RATE + i - 1)))
        write_rows(self.manifest, self.inputs)
        write_rows(self.labels, [dict(request_id=item["request_id"], cluster=group, reference=ref)
                                 for item, ref in zip(self.inputs, ("one two three", "你好"))])

    def test_prompt_holdout_and_durations_are_private_and_descriptive(self):
        prior, labels = self.prior_plan()
        self.separate_inputs()
        self.freeze(metric="mixed", cer_languages=["zh"])
        self.assertEqual(self.plan["cluster"], dict(unit="prompt", namespace="parallel.v2", count=1))
        self.assertEqual(self.plan["exclusions"], [dict(plan_id=plan.read_plan(prior)["plan_id"], inputs=2,
                          clusters=1, labels_sha256=digest(labels), cluster_checked=True)])
        a = self.sdk(self.base / "a", [["one two three", "你好"]] * 2)
        b = self.sdk(self.base / "b", [["one two three", "你好"], ["one two three", "你们"]])
        _, report = self.comparisons(a, b, quality_draws=10)
        self.assertFalse(report["sampling"]["independence_verified"])
        self.assertEqual(report["sampling"]["cluster_unit"], "prompt")
        self.assertEqual(report["paired_audit"]["cluster_unit"], "prompt")
        self.assertEqual(report["paired_audit"]["cluster_namespace"], "parallel.v2")
        self.assertIsNone(report["paired_audit"]["overall"]["paired95_pp"])
        en, zh = report["duration_groups"]
        self.assertEqual((en["unit"], en["min_exclusive_s"], en["max_inclusive_s"]), ("wer", 0, 4))
        self.assertEqual((zh["unit"], zh["min_exclusive_s"], zh["max_inclusive_s"]), ("cer", 4, 10))
        self.assertEqual(zh["candidate"]["mixed"]["reference_units"], 2)
        self.assertEqual(zh["delta_pp"], 25.)
        self.assertEqual((en["clusters"], zh["clusters"]), (1, 1))
        for file in (self.args.output / "plan.json", self.base/"review/comparison.json", self.base/"review/paired.csv"):
            raw = file.read_text()
            self.assertNotIn("private-", raw)
            self.assertNotIn(str(self.base), raw)

    def test_holdout_refuses_id_pcm_and_cluster_overlap_separately(self):
        self.prior_plan()
        write_rows(self.labels, [dict(row, cluster="private-test") for row in plan.records(self.labels)])
        with self.assertRaisesRegex(ValueError, "overlaps on request_id"):
            self.freeze()
        for i, item in enumerate(self.inputs):
            item["request_id"] = f"new-{i}"
        write_rows(self.manifest, self.inputs)
        write_rows(self.labels, [dict(row, request_id=f"new-{i}") for i, row in enumerate(plan.records(self.labels))])
        with self.assertRaisesRegex(ValueError, "overlaps on pcm_sha256"):
            self.freeze()
        self.separate_inputs("private-prior")
        with self.assertRaisesRegex(ValueError, "overlaps on cluster"):
            self.freeze()
        self.assertFalse(self.args.output.exists())

    def test_holdout_requires_compatible_declared_namespace_and_bound_prior_file(self):
        prior, labels = self.prior_plan()
        self.separate_inputs()
        for unit, namespace in (("speaker", "parallel.v2"), ("prompt", "other")):
            with self.assertRaisesRegex(ValueError, "same cluster"):
                self.freeze(cluster_unit=unit, cluster_namespace=namespace)
        write_rows(labels, [dict(row, cluster="reassigned") for row in plan.records(labels)])
        with self.assertRaisesRegex(ValueError, "prior cluster labels"):
            self.freeze(cluster_unit="prompt", cluster_namespace="parallel.v2")
        with self.assertRaisesRegex(ValueError, "duplicate exclusion"):
            self.freeze(exclude_plan=[prior, prior], exclude_clusters=None)
        self.freeze(exclude_plan=[prior], exclude_clusters=None)
        self.assertIs(self.plan["exclusions"][0]["cluster_checked"], False)

    def test_reference_language_and_incomplete_cluster_declarations(self):
        with self.assertRaisesRegex(ValueError, "cluster for every"):
            self.freeze(cluster_unit="speaker", cluster_namespace="collection")
        rows = [dict(row, cluster="sample") for row in plan.records(self.labels)]
        write_rows(self.labels, rows)
        for unit, namespace in ((None, "data"), ("speaker", None), ("person", "data"), ("prompt", "../local")):
            with self.assertRaisesRegex(ValueError, "cluster unit"):
                self.freeze(cluster_unit=unit, cluster_namespace=namespace)
        for name in (" sample", "sample\u0301"):
            write_rows(self.labels, [dict(row, cluster=name) for row in rows])
            with self.assertRaisesRegex(ValueError, "NFC cluster"):
                self.freeze(cluster_unit="speaker", cluster_namespace="collection")
        rows[1]["language"] = "en"
        write_rows(self.labels, rows)
        with self.assertRaisesRegex(ValueError, "reference language"):
            self.freeze(cluster_unit="speaker", cluster_namespace="collection")

    def test_duration_groups_preserve_failures_and_all_boundaries(self):
        self.freeze()
        sizes = [1, 4*RATE, 4*RATE+1, 10*RATE, 10*RATE+1, 20*RATE, 20*RATE+1, 30*RATE]
        clips = [dict(self.plan["clips"][0], samples=n) for n in sizes]
        local = dict(self.plan, clips=clips)
        a, b = (score.Finals(local, [["x"]]*8) for _ in range(2))
        for i in range(8):
            row = dict(text="x", tokens=[200])
            a.add(i, row, True)
            b.add(i, row if i != 7 else None, i != 7)
        groups = splits.durations(local, a, b, None)
        self.assertEqual([g["max_inclusive_s"] for g in groups], [4, 10, 20, 30])
        self.assertEqual([g["reference_units"] for g in groups], [2]*4)
        self.assertEqual([g["delta_pp"] for g in groups], [0., 0., 0., None])
        self.assertEqual(groups[-1]["candidate"], dict(planned_finals=2, valid_finals=1,
                                                        clips_without_success=1, unique_inputs=2))

    def test_auto_language_needs_a_multilingual_offline_sdk(self):
        with self.assertRaisesRegex(ValueError, "requires --language-mode auto"):
            self.freeze(max_language_error_percent=20.)
        with self.assertRaisesRegex(ValueError, "between 0 and"):
            self.freeze(language_mode="auto", max_language_error_percent=100.01)
        with self.assertRaisesRegex(ValueError, "offline multilingual"):
            self.freeze(max_language_error_percent=20., lanes=2, seconds=30, orders=None)
        self.freeze(lanes=None, seconds=None, orders=2)
        self.assertEqual(self.plan["language_detection"], dict(threshold=.5, segments=1, max_error_percent=20.))
        for fn in (eager.audit, registered.audit):
            with self.assertRaisesRegex(ValueError, "fixed-language"):
                fn(NS(plan=self.args.output))
        bad = dict(self.plan, origin=dict(self.plan["origin"], prompts=dict(en=[1])))
        with self.assertRaisesRegex(ValueError, "offline multilingual"):
            language.validate(bad)
        arm = dict(source="isolated_sdk", binding=dict(device="cpu"))
        self.assertIn("missing_language_limit", review.throughput_ratios(
            dict(self.plan, language_detection=dict(max_error_percent=None)), [arm, arm],
            dict(passes_frozen_limits=True), [], "cpu_reference")[1])

    def test_auto_language_wrong_code_keeps_real_transcript_and_cost_intersection(self):
        self.freeze(language_mode="auto", max_language_error_percent=25., metric="mixed", cer_languages=["zh"])
        items = [["one two three", "你好"]]*2
        a = self.sdk(self.base/"a", items, predictions=[["en", "zh"]]*2)
        b = self.sdk(self.base/"b", items, predictions=[["en", "en"], ["en", "zh"]])
        status, report = self.comparisons(a, b, hourly_rates=[1., 1.], currency="USD", quality_draws=10)
        self.assertEqual(status["issues"], ["candidate_language"])
        self.assertFalse(status["language_pass"])
        self.assertTrue(status["quality_pass"])
        side = report["candidate"]
        self.assertEqual(side["quality"]["zh"]["mixed"]["percent"], 0.)
        self.assertEqual(side["language_detection"]["violations"], ["zh"])
        self.assertEqual(side["language_detection"]["groups"]["overall"]["error_percent"], 25.)
        self.assertEqual(side["language_detection"]["confusion"]["zh"], {"zh": 1, "en": 1})
        self.assertEqual(report["language_detection"]["disagree"], 1)
        self.assertEqual(report["language_detection"]["both_predicted"], 4)
        self.assertLess(side["quality_eligible_x"], side["valid_eligible_x"])
        self.assertGreater(side["cost"]["per_1000_quality_hours"], side["cost"]["per_1000_valid_hours"])
        raw = (self.base/"review/language.csv").read_text()
        self.assertEqual(len(raw.splitlines()), 5)
        self.assertNotIn("one two", raw)
        self.assertNotIn("u0", raw)

    def test_auto_language_separates_unavailable_and_late_transcript_failure(self):
        self.freeze(language_mode="auto", max_language_error_percent=30.)
        a = self.sdk(self.base/"a", [["one two three", "你好"]]*2, predictions=[["en", "zh"]]*2)
        b = self.sdk(self.base/"b", [[None, None], ["one two three", "你好"]],
                     predictions=[["en", None], ["en", "zh"]])
        status, report = self.comparisons(a, b, quality_draws=0)
        self.assertIn("candidate_delivery", status["issues"])
        self.assertIn("candidate_language", status["issues"])
        groups = report["candidate"]["language_detection"]["groups"]
        self.assertEqual(groups["en"]["error_percent"], 0.)
        self.assertEqual(groups["zh"]["error_percent"], 50.)
        self.assertEqual(groups["overall"], dict(planned=4, correct=3, unavailable=1, incorrect=0,
                         transcription_failures=2, correct_and_delivered=2, error_percent=25., joint_error_percent=50.))
        self.assertEqual(report["language_detection"]["missing_either"], 1)
        self.assertEqual(report["paired_audit"]["status"], "incomplete_pairing")
        self.assertEqual(status["quality_confidence"], "failed")
        self.assertEqual(report["paired_audit"]["confidence"]["failures"], ["delivery_failed"])
        self.assertIn("incomplete_pairing", report["paired_audit"]["confidence"]["evidence_gaps"])
        self.assertIsNone(report["candidate"]["complete_x"])

    def test_auto_language_checks_capabilities_rank_and_input_identity(self):
        self.freeze(language_mode="auto")
        details = dict(mode="auto", multilingual=True, advertised=["en", "zh"])
        for fields in (dict(multilingual=False), dict(advertised=["en"]), dict(mode="fixed"),
                       dict(advertised=["zh", "en"]), dict(advertised=["en", "en", "zh"])):
            with self.assertRaisesRegex(ValueError, "capabilities"):
                language.capabilities(self.plan, dict(language_support=dict(details, **fields)))
        language.capabilities(self.plan, dict(language_support=dict(details, advertised=["en", "yue", "zh"])))
        result = language.Results(self.plan)
        row = dict(input_sha256=identity(self.plan["clips"][0]), error=None)
        with self.assertRaisesRegex(ValueError, "without language"):
            result.add(0, row)
        pred = dict(code="en", probability=.75, rank=[["en", .75], ["zh", .25]])
        for changes in (dict(code="zh"), dict(probability=True), dict(rank=[["en", .75]]),
                        dict(rank=[["en", .75], ["en", .25]]), dict(rank=[["en", .75], ["zh", float("nan")]]),
                        dict(rank=[["en", .25], ["zh", .75]]), dict(rank=[["en", .75], ["zh", .5]])):
            with self.assertRaises(ValueError):
                result.add(0, dict(row, prediction=dict(pred, **changes)))
        with self.assertRaisesRegex(ValueError, "another input"):
            result.add(1, dict(row, prediction=pred))
        with self.assertRaisesRegex(ValueError, "incomplete language"):
            result.summary()
        no_evidence = self.sdk(self.base/"wrong", [["one two three", "你好"]]*2,
                               predictions=[["en", None], ["en", "zh"]])
        with self.assertRaisesRegex(ValueError, "without language"):
            review.read_arm(self.plan, no_evidence, self.refs)

    def test_auto_language_sdk_omits_hints_and_keeps_lazy_failure(self):
        self.freeze(language_mode="auto", orders=1)
        class Samples(list):
            def astype(self, dtype):
                return self

            def __truediv__(self, scale):
                return self
        fake_numpy = NS(float32=float, frombuffer=lambda pcm, dtype: Samples([0, 0]))
        info = NS(language="zh", language_probability=.8, all_language_probs=[("zh", .8), ("en", .2)],
                  duration=2/RATE)
        def iterator():
            yield NS(text="one", tokens=[222])
            raise RuntimeError("late exception")
        def transcribe(samples, **kwargs):
            self.assertIsNone(kwargs["language"])
            self.assertEqual(kwargs["language_detection_segments"], 1)
            self.assertEqual(kwargs["language_detection_threshold"], .5)
            return iterator(), info
        with patch.dict(sys.modules, numpy=fake_numpy):
            out = worker.Inference(NS(transcribe=transcribe), self.plan, "faster-whisper")(b"", "en")
        self.assertEqual(out["error"], "RuntimeError")
        self.assertEqual(out["prediction"]["code"], "zh")
        seen = []
        def infer(pcm, lang):
            seen.append(lang)
            return dict(error="synthetic")
        results = worker.offline(self.plan, self.manifest, self.base, 1, infer)
        self.assertEqual(seen, [None, None])
        self.assertEqual(results[0]["failed"], 2)

    def test_prefix_clock_zero_noise_and_sample_boundaries(self):
        silence = bytes(2 * prefix.FRAME)
        quiet = b"\x01\x00" + silence[2:]
        loud = b"\x00\xff" * prefix.FRAME
        self.assertEqual(prefix.onset(silence), dict(first_nonzero_sample=None, first_active_frame_ms=None))
        self.assertEqual(prefix.onset(quiet), dict(first_nonzero_sample=0, first_active_frame_ms=None))
        self.assertEqual(prefix.onset(silence+quiet+loud), dict(first_nonzero_sample=160, first_active_frame_ms=20))
        for duration, expected in ((1, []), (RATE, []), (RATE+1, ["1"]), (2*RATE, ["1"]),
                                   (4*RATE, ["1", "2"]), (4*RATE+1, ["1", "2", "4"])):
            pcm = bytes(duration*2)
            spans = list(prefix.segments(7, pcm))
            self.assertEqual([r[1] for r in spans], expected + ["whole"])
            self.assertEqual(spans[-1], (7, "whole", pcm))
            for index, key, data in spans[:-1]:
                self.assertEqual(index, 7)
                self.assertEqual(len(data), 2*int(key)*RATE)
                self.assertLess(len(data), len(pcm))

    def prefix_rows(self):
        self.freeze(language_mode="auto", orders=1)
        traces = {k: [] for k in prefix.SIDES}
        def detect(code):
            other = "zh" if code == "en" else "en"
            return dict(code=code, probability=.95, rank=[[code, .95], [other, .05]])
        for i, key, pcm in prefix.cases(self.plan, self.manifest):
            for side, rows in traces.items():
                row = prefix.entry(i, key, pcm)
                code = "zh" if i == 1 else "en"
                if side == "candidate" and (i, key) == (1, "1"):
                    row.update(error="ValueError")
                else:
                    if side == "candidate" and (i, key) in ((0, "1"), (1, "whole")):
                        code = "zh" if i == 0 else "en"
                    row.update(error=None, prediction=detect(code))
                rows.append(row)
        old = [dict(index=i, prediction=detect(row["language"])) for i, row in enumerate(self.inputs)]
        return traces, old

    def prefix_summary(self, traces, old, dest="review-prefix.jsonl"):
        return prefix.summarize(self.plan, self.manifest, {k: iter(v) for k, v in traces.items()},
                                {k: iter(old) for k in prefix.SIDES}, self.base/dest)

    def test_prefix_errors_and_silence_do_not_inflate_actual_exposure(self):
        traces, old = self.prefix_rows()
        result = self.prefix_summary(traces, old)
        self.assertEqual(result["failures"], 1)
        self.assertEqual(len(result["silence_controls"]), 3)
        groups = result["groups"]["overall"]
        a, b, c = (groups[str(x)] for x in (1, 2, 4))
        self.assertEqual((a["inputs"], a["attempted"], a["digital_silence"], a["no_active_frame"]), (2, 2, 1, 2))
        self.assertEqual((a["both_predicted"], a["disagree"]), (1, 1))
        self.assertEqual(a["candidate"]["correct_percent"], 0.)
        self.assertIsNone(a["candidate"]["active_correct_percent"])
        self.assertEqual(a["candidate"]["wrong_at_90pct"], 1)
        self.assertEqual(a["candidate"]["corrected_on_whole"], 1)
        self.assertEqual(a["candidate"]["unavailable"], 1)
        self.assertEqual((b["not_longer"], b["attempted"], b["candidate"]["lost_on_whole"]), (1, 1, 1))
        self.assertEqual((c["not_longer"], c["attempted"]), (2, 0))
        self.assertIsNone(c["candidate"]["correct_percent"])
        self.assertEqual(groups["whole"]["candidate"]["transcription_changed"], 1)
        positions = list(plan.records(self.base/"review-prefix.jsonl"))
        self.assertEqual(len(positions), 2)
        self.assertNotIn("request_id", positions[0])
        self.assertNotIn("2", positions[0]["windows"])

    def test_prefix_active_counts_use_original_origin_not_shifted_speech(self):
        offset = dict(first_nonzero_sample=0, first_active_frame_ms=1000)
        clip = dict(language="zh", samples=3*RATE)
        values = {key: dict(baseline=dict(code="en", probability=.99), candidate=dict(error="missing"))
                  for key in ("1", "2", "whole")}
        for key, active in (("1", 0), ("2", 1)):
            window = prefix.Window()
            window.add(clip, key, values, offset, {})
            record = window.summary()
            self.assertEqual(record["with_active_frame"], active)
            self.assertEqual(record["digital_silence"], 0)
            self.assertEqual(record["baseline"]["active_wrong"], active)
            self.assertEqual(record["candidate"]["active_unavailable"], active)
            self.assertEqual(record["candidate"]["active_correct_percent"], 0. if active else None)

    def test_prefix_rejects_missing_reordered_or_extra_predictions(self):
        traces, old = self.prefix_rows()
        base = traces["baseline"]
        variants = [base[:-1], base[1:], base+[base[0]], [dict(base[0], index=False), *base[1:]],
                    [dict(base[0], error="duplicate"), *base[1:]], [dict(base[0], pcm_sha256="a"*64), *base[1:]]]
        for i, changed in enumerate(variants):
            with self.assertRaises(ValueError):
                self.prefix_summary(dict(traces, baseline=changed), old, f"failed-{i}.jsonl")
        self.inputs[0]["path"] = self.inputs[1]["path"]
        write_rows(self.manifest, self.inputs)
        with self.assertRaisesRegex(ValueError, "manifest"):
            list(prefix.dataset(self.plan, self.manifest))

    def test_prefix_sdk_receives_only_raw_samples_and_original_front_end(self):
        self.freeze(language_mode="auto", ascend_padding="faster_whisper")
        class Raw:
            def astype(self, kind):
                return self

            def __truediv__(self, scale):
                return self
        def array(data, dtype):
            self.assertEqual(data, b"\x01\x00")
            self.assertEqual(dtype, "<i2")
            return Raw()
        calls = []
        def detector(**kwargs):
            calls.append(kwargs)
            return "en", .6, [("en", .6), ("zh", .4)]
        with patch.dict(sys.modules, numpy=NS(frombuffer=array, float32=float)):
            for candidate in (False, True):
                result = prefix.detect(NS(detect_language=detector), self.plan, b"\x01\x00", candidate)
                self.assertEqual(result["code"], "en")
                call = calls[-1]
                self.assertIsInstance(call.pop("audio"), Raw)
                if candidate:
                    self.assertEqual(call.pop("feature_padding"), "faster_whisper")
                self.assertEqual(call, dict(vad_filter=False, language_detection_segments=1,
                                            language_detection_threshold=.5))

    def test_prefix_requires_complete_original_and_immutable_trace(self):
        self.freeze()
        with self.assertRaisesRegex(ValueError, "automatic language"):
            prefix.source(self.plan, "baseline", self.base)
        trace = self.base/"predictions.jsonl"
        write_rows(trace, [dict(index=0)])
        owner = dict(run_id="owner", binding={})
        receipt = dict(plan_id=self.plan["plan_id"], tool_sha256=prefix.fingerprint(), trace_sha256=digest(trace), **owner)
        emit(self.base/"receipt.json", receipt)
        stream = prefix.read_trace(self.plan, owner, self.base)
        self.assertEqual(next(stream), {"index": 0})
        (self.base/"receipt.json").write_bytes(canonical(dict(receipt, run_id="different")))
        with self.assertRaisesRegex(ValueError, "changed"):
            next(stream)
        with self.assertRaisesRegex(ValueError, "owner"):
            list(prefix.read_trace(self.plan, owner, self.base))

    def test_model_language_rejection_identifies_row_without_revealing_input_names(self):
        self.freeze()
        a, b = self.plan["clips"]
        for changed, message in ((dict(language="yue"), "unsupported language yue"),
                                 (dict(request_id=a["request_id"]), "duplicate request ID"),
                                 (dict(pcm_sha256=a["pcm_sha256"]), "duplicate PCM")):
            with self.assertRaisesRegex(ValueError, message + " at row 1") as exc:
                plan.check_clips([a, dict(b, **changed)], self.plan["origin"]["prompts"], False)
            self.assertNotIn(b["request_id"], str(exc.exception))

    def test_duplicate_pcm_and_ids(self):
        self.inputs[1]["path"] = self.inputs[0]["path"]
        write_rows(self.manifest, self.inputs)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.freeze()
        self.manifest.write_text('{"request_id":"first","request_id":"last"}\n')
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            list(plan.inputs(self.manifest))

    def test_missing_labels_without_quality_gate(self):
        with self.assertRaisesRegex(ValueError, "need references"):
            self.freeze(references=None)
        self.freeze(max_delta_pp=None, max_clip_percent=None)
        base = self.sdk(self.base / "a", [["one", "你好"]] * 2)
        test = self.sdk(self.base / "b", [["other", "你好"]] * 2)
        status, report = self.comparisons(base, test)
        self.assertIsNone(status["quality_pass"])
        self.assertEqual(report["drift"]["different_text"], 2)
        self.assertFalse(report["paired_counts"])
        self.assertNotIn("wer", report["baseline"]["quality"]["overall"])

    def test_changed_waveform_and_exception_are_retained(self):
        self.freeze()
        self.inputs[1]["path"] = self.inputs[0]["path"]
        write_rows(self.manifest, self.inputs)
        def infer(pcm, lang):
            raise ArithmeticError
        orders = worker.offline(self.plan, self.manifest, self.base, 2, infer)
        self.assertEqual([o["failed"] for o in orders], [2, 2])
        rows = list(plan.records(self.base / "order-000.jsonl"))
        self.assertEqual([r["error"] for r in rows], ["ArithmeticError", "changed_input"])

    def test_reject_changed_order_or_device(self):
        self.freeze()
        folder = self.sdk(self.base / "a", [["one", "你好"]] * 2)
        path = folder / "order-000.jsonl"
        path.write_bytes(b"bad\n")
        with self.assertRaisesRegex(ValueError, "order file"):
            review.read_arm(self.plan, folder, self.refs)
        req = load(folder / "request.json")
        for args in (dict(provider="faster-whisper"), dict(device="cuda"), dict(workers=2)):
            with self.assertRaises(ValueError):
                run.check_request(dict(req, **args), self.plan)

    def test_quality_ceiling_applies_to_each_language(self):
        self.freeze()
        base = self.sdk(self.base / "a", [["other", "你好"]] * 2)
        test = self.sdk(self.base / "b", [["one two three", "你们"]] * 2)
        status, report = self.comparisons(base, test, hourly_rates=[1, 2], currency="USD")
        self.assertTrue(status["failed"])
        self.assertLess(report["quality"]["delta_pp"]["overall"], 0)
        self.assertEqual(report["quality"]["violations"][0]["group"], "zh")
        self.assertEqual(report["candidate"]["quality"]["zh"]["cer"]["percent"], 50.)
        self.assertEqual(report["candidate"]["quality"]["overall"]["wer"]["reference_units"], 4)
        self.assertEqual(report["candidate"]["cost"]["per_1000_quality_hours"], 4000.)
        self.assertEqual(report["scope"], "cpu_reference")
        self.assertEqual(report["observed_ratios"], {})
        self.assertTrue(report["paired_counts"])
        changes = (self.base / "review/differences.csv").read_text().splitlines()
        self.assertEqual(len(changes), 5)
        with self.assertRaisesRegex(ValueError, "itself"):
            self.comparisons(base, base)

    def test_mixed_language_uses_each_unit_for_gates_cost_and_pairs(self):
        import csv

        self.freeze(metric="mixed", cer_languages=["zh"], max_error_percent=90, max_clip_percent=55)
        base = self.sdk(self.base / "a", [["bad two", "你好"]] * 2)
        test = self.sdk(self.base / "b", [["one two three", "你们"]] * 2)
        status, report = self.comparisons(base, test, hourly_rates=[1, 2], currency="USD")
        self.assertTrue(status["failed"])
        self.assertFalse(status["quality_pass"])
        quality = report["candidate"]["quality"]
        self.assertEqual(quality["en"]["mixed"]["unit"], "wer")
        self.assertEqual(quality["zh"]["mixed"]["unit"], "cer")
        self.assertEqual(quality["overall"]["mixed"],
                         dict(unit="mixed", percent=20., reference_units=5, exposure_percent=20., equal_clip_errors=1.))
        self.assertEqual(quality["overall"]["wer"]["reference_units"], 4)
        self.assertEqual(quality["zh"]["wer"]["percent"], 100.)
        self.assertEqual(quality["zh"]["mixed"]["percent"], 50.)
        self.assertEqual(report["quality"]["delta_pp"]["overall"], -20.)
        self.assertEqual(report["quality"]["delta_pp"]["zh"], 50.)
        self.assertEqual(report["quality"]["violations"], [dict(group="zh", rule="max_delta_pp",
                                                                measured=50., limit=.5)])
        cost = report["candidate"]["cost"]
        self.assertEqual(cost["per_1000_quality_hours"], cost["per_1000_valid_hours"])
        with (self.base / "review/paired.csv").open() as file:
            rows = list(csv.reader(file))
        self.assertEqual(rows[1][2:], ["en", "3", "2", "4", "0"])
        self.assertEqual(rows[2][2:], ["zh", "2", "2", "0", "2"])

    def test_mixed_sweep_blocks_local_degradation_below_absolute_gate(self):
        self.freeze(lanes=2, seconds=30, orders=None, metric="mixed", cer_languages=["zh"], max_error_percent=60)
        replay = self.live(directory=self.base)
        def read():
            return score.online(self.plan, self.base, dict(replay_sha256=identity(replay), run_id="r"),
                                score.Finals(self.plan, self.refs))
        base = read()
        file = self.base / "finals.jsonl"
        outputs = list(plan.records(file))
        for row in outputs:
            if row["tokens"] == [201]:
                row["text"] = "你们"
        write_rows(file, outputs)
        replay["finals_sha256"] = digest(file)
        (self.base / "replay.json").write_bytes(canonical(replay))
        candidate = read()
        delta = review.differences(self.plan, base, candidate)
        grade = sweep.grade(dict(policy=self.plan["policy"], quality=delta, candidate=candidate), "candidate")
        self.assertEqual(grade["error_percent"], dict(overall=20., zh=50., en=0.))
        self.assertTrue(grade["absolute_pass"])
        self.assertFalse(grade["relative_pass"])
        self.assertFalse(grade["passes_joint_limits"])

    def test_mixed_policy_requires_distinct_known_languages_and_transcripts(self):
        for metric, names, labels in (("mixed", [], True), ("mixed", None, True), ("mixed", ["zh", "zh"], True),
                                      ("mixed", ["zh", "en"], True), ("mixed", ["fr"], True),
                                      ("mixed", ["zh"], False), ("wer", ["zh"], True), ("cer", ["en"], True)):
            with self.subTest(metric=metric, names=names, labels=labels), self.assertRaisesRegex(ValueError, "mixed"):
                self.freeze(metric=metric, cer_languages=names, references=self.labels if labels else None)
        self.freeze(metric="mixed", cer_languages=["zh"], references=self.labels)
        with self.assertRaisesRegex(ValueError, "character evidence"):
            score.Finals(self.plan, self.refs, words_only=True)
        self.plan["policy"]["cer_languages"] = ["zh", "zh"]
        self.plan.pop("plan_id")
        self.plan["plan_id"] = identity(self.plan)
        (self.args.output / "plan.json").write_bytes(canonical(self.plan))
        with self.assertRaisesRegex(ValueError, "mixed"):
            plan.read_plan(self.args.output)

    def test_mixed_reference_units_are_independent_of_replay_frequency(self):
        self.freeze(metric="mixed", cer_languages=["zh"], max_clip_percent=33)
        finals = score.Finals(self.plan, self.refs)
        for text in ("你好", "你们", "您好", "你我"):
            finals.add(1, dict(text=text, tokens=[203]), True)
        finals.add(0, dict(text="one two three", tokens=[204]), True)
        summary = finals.summary(1.)
        overall = summary["quality"]["overall"]["mixed"]
        self.assertEqual(overall["reference_units"], 5)
        self.assertEqual(overall["equal_clip_errors"], .75)
        self.assertEqual(overall["percent"], 15.)
        self.assertAlmostEqual(overall["exposure_percent"], 100 * 3 / 11)
        self.assertAlmostEqual(summary["quality_eligible_x"], sum(c["samples"] for c in self.plan["clips"]) / RATE)

    def test_audit_ignores_uneven_chinese_spacing_and_preserves_spanish_accents(self):
        self.inputs[0]["language"] = "es"
        self.card["spec"]["prompts"]["es"] = [1]
        write_rows(self.manifest, self.inputs)
        write_rows(self.labels, [dict(request_id="u0", reference="Árbol suen\u0303a."),
                                 dict(request_id="u1", reference="你 好！")])
        self.freeze(metric="mixed", cer_languages=["zh"])
        a = self.sdk(self.base / "a", [["A\u0301RBOL sueña", "你好"]] * 2)
        b = self.sdk(self.base / "b", [["Arbol sueña", "你 好"]] * 2)
        status, report = self.comparisons(a, b, quality_draws=50, quality_seed=3)
        self.assertTrue(status["failed"])
        result = report["paired_audit"]
        self.assertEqual(status["quality_confidence"], "failed")
        self.assertEqual(result["stratified"]["strata_sizes"], [1, 1])
        self.assertIsNone(result["stratified"]["paired95_pp"])
        self.assertIn("singleton_stratum", result["confidence"]["evidence_gaps"])
        self.assertIn("observed_limit_exceeded", result["confidence"]["failures"])
        self.assertEqual(result["sampling_unit"], "recording")
        self.assertEqual(result["status"], "checked")
        self.assertEqual(result["draws"], 50)
        self.assertEqual(result["seed"], 3)
        self.assertEqual(result["overall"]["clusters"], 2)
        self.assertEqual(result["overall"]["units"], 2)
        self.assertEqual(result["overall"]["replays"], 4)
        self.assertEqual(result["overall"]["paired95_pp"], [0., 50.])
        self.assertEqual(result["overall"]["delta_pp"], 25.)
        self.assertEqual(result["groups"]["es"]["delta_pp"], 50.)
        self.assertEqual(result["groups"]["zh"]["delta_pp"], 0.)
        self.assertIsNone(result["groups"]["es"]["paired95_pp"])
        self.assertFalse(result["approval_effect"])
        self.assertFalse(result["independence_verified"])
        self.assertEqual(result["observation"]["planned_orders"], 2)
        self.assertAlmostEqual(result["observation"]["unique_audio_seconds"], 4 + 123/RATE)
        self.assertIsNone(result["observation"]["scheduled_seconds"])
        self.assertEqual(result["observation"]["arms"]["baseline"]["seconds"], 8.)
        self.assertEqual(result["csv_sha256"], digest(self.base / "review/paired.csv"))
        self.assertEqual(result["script_sha256"], resample.SCRIPT_SHA256)

    def speaker_trial(self, *, absolute=40., delta=40., draws=400, same=False):
        self.inputs[1]["language"] = "en"
        write_rows(self.manifest, self.inputs)
        write_rows(self.labels, [dict(request_id="u"+str(i), reference="one two three", cluster="reader-"+str(i))
                                 for i in range(2)])
        self.freeze(cluster_unit="speaker", cluster_namespace="fixtures.v1",
                    max_error_percent=absolute, max_delta_pp=delta)
        responses = ["one two three", "one two"]
        a = self.sdk(self.base/"a", [responses]*2)
        b = self.sdk(self.base/"b", [responses if same else responses[::-1]]*2)
        return self.comparisons(a, b, quality_draws=draws)

    def test_paired_absolute_and_delta_bounds_are_descriptive(self):
        status, report = self.speaker_trial()
        review_data = report["paired_audit"]
        self.assertTrue(status["quality_pass"])
        self.assertEqual(status["quality_confidence"], "intervals_within_limits")
        self.assertEqual(review_data["cluster_unit"], "speaker")
        self.assertEqual(review_data["stratified"]["strata_sizes"], [2])
        self.assertEqual(review_data["groups"]["en"], review_data["overall"])
        self.assertEqual(review_data["stratified"]["base95_pct"], [0., 100/3])
        self.assertEqual(review_data["stratified"]["test95_pct"], [0., 100/3])
        self.assertEqual(review_data["stratified"]["paired95_pp"], [-100/3, 100/3])
        self.assertEqual(len(review_data["confidence"]["checks"]), 6)
        self.assertFalse(review_data["confidence"]["approval_effect"])
        self.assertFalse(review_data["confidence"]["simultaneous"])
        self.assertFalse(report["production_approved"])
        self.assertNotIn("reader-0", (self.base/"review/comparison.json").read_text())

    def test_paired_bounds_crossing_the_limit_is_not_an_observed_failure(self):
        status, report = self.speaker_trial(delta=.5)
        self.assertTrue(status["quality_pass"])
        self.assertFalse(status["failed"])
        self.assertEqual(status["quality_confidence"], "insufficient_evidence")
        info = report["paired_audit"]["confidence"]
        self.assertEqual(info["failures"], [])
        self.assertEqual(info["evidence_gaps"], ["upper_bound_exceeds_limit"])

    def test_paired_exact_observations_cannot_prove_unseen_equivalence(self):
        status, report = self.speaker_trial(same=True)
        self.assertTrue(status["quality_pass"])
        self.assertEqual(status["quality_confidence"], "insufficient_evidence")
        self.assertEqual(report["paired_audit"]["confidence"]["evidence_gaps"], ["degenerate_interval"])

    def test_paired_absolute_limit_and_count_only_precedence(self):
        status, report = self.speaker_trial(absolute=5., draws=0)
        self.assertFalse(status["quality_pass"])
        self.assertEqual(status["quality_confidence"], "failed")
        info = report["paired_audit"]["confidence"]
        self.assertIn("observed_limit_exceeded", info["failures"])
        self.assertIn("counts_only", info["evidence_gaps"])

    def test_paired_confidence_requires_limits_and_adequate_draws(self):
        status, report = self.speaker_trial(absolute=None, delta=None, draws=10)
        self.assertIsNone(status["quality_pass"])
        self.assertEqual(status["quality_confidence"], "insufficient_evidence")
        self.assertEqual(report["paired_audit"]["confidence"]["evidence_gaps"],
                         ["no_frozen_quality_limit", "too_few_draws"])

    def test_paired_audit_detects_cluster_reassignment_even_when_all_counts_match(self):
        _, report = self.speaker_trial()
        root = self.base/"review"
        path = root/"paired.csv"
        rows = path.read_text().splitlines()
        for i in range(2):
            rows[i+1] = rows[i+1].replace(f"{i},{i},en", f"{i},{1-i},en")
        path.write_text("\n".join(rows)+"\n")
        report["paired_csv_sha256"] = digest(path)
        with self.assertRaisesRegex(ValueError, "assignment changed"):
            resample.audit(root, self.plan, report, [0, 1], dict(draws=0, seed=1217))

    def test_separate_quality_check_requires_a_trusted_installed_reviewer(self):
        self.freeze()
        for req in (NS(quality_draws=-1), NS(quality_seed=5), NS(quality_draws=True)):
            with self.assertRaises(ValueError):
                resample.options(req, self.plan)
        with self.assertRaisesRegex(ValueError, "frozen labels"):
            resample.options(NS(quality_draws=0), dict(self.plan, labels_sha256=None))
        with patch("whisper_eval.resample.subprocess.run") as launch:
            changed = self.base / "reviewer.py"
            changed.write_text("raise SystemExit(0)")
            link = self.base / "linked.py"
            link.symlink_to(resample.SCRIPT)
            for path in [changed, link, self.base / "absent"]:
                with patch.object(resample, "SCRIPT", path), self.assertRaisesRegex(ValueError, "installed"):
                    resample.independent(self.labels, 2, 10, 0)
            launch.assert_not_called()

    def test_separate_counts_check_detects_mismatched_local_quality(self):
        self.freeze()
        a = self.sdk(self.base / "a", [["one two three", "你好"]] * 2)
        b = self.sdk(self.base / "b", [["one two three", "你们"]] * 2)
        _, report = self.comparisons(a, b, quality_draws=0)
        result = report["paired_audit"]
        self.assertIsNone(result["overall"]["paired95_pp"])
        self.assertEqual(result["seed"], 1217)
        report["candidate"]["quality"]["zh"]["wer"]["percent"] = 0.
        with self.assertRaisesRegex(ValueError, "independent error totals"):
            resample.audit(self.base / "review", self.plan, report, None, dict(draws=0, seed=1217))

    def test_clusters_are_anonymous_and_baseline_budget_is_visible(self):
        rows = list(plan.records(self.labels))
        rows[0]["cluster"] = "private-cluster"
        write_rows(self.labels, rows)
        with self.assertRaisesRegex(ValueError, "every label"):
            self.freeze(max_error_percent=1)
        rows[1]["cluster"] = rows[0]["cluster"]
        write_rows(self.labels, rows)
        self.freeze()
        a = self.sdk(self.base / "a", [["other", "你好"]] * 2)
        b = self.sdk(self.base / "b", [["one two three", "你好"]] * 2)
        status, report = self.comparisons(a, b, quality_draws=25)
        self.assertEqual(report["paired_audit"]["sampling_unit"], "labeled_cluster")
        self.assertIsNone(report["paired_audit"]["overall"]["paired95_pp"])
        self.assertNotIn("private-cluster", (self.base / "review/comparison.json").read_text())
        self.assertIn("baseline_quality", status["issues"])
        self.assertFalse(status["quality_pass"])
        self.assertEqual(report["clusters"], 1)
        raw = (self.base / "review/paired.csv").read_text()
        self.assertNotIn("private-cluster", raw)
        self.assertEqual([r.split(",")[1] for r in raw.splitlines()[1:]], ["0", "0"])

    def test_host_cost_charges_drain_rounds_once_and_keeps_failures(self):
        self.freeze()
        a = self.sdk(self.base / "a", [["one two three", "你好"]] * 2)
        b = self.sdk(self.base / "b", [["one two three", "你好"], [None, "你好"]])
        status, result = self.comparisons(a, b, hourly_rates=[1., 2.], currency="USD", billing_quantum_s=[5, 60])
        self.assertTrue(status["failed"])
        base = result["baseline"]["cost"]
        test = result["candidate"]["cost"]
        self.assertEqual(base["measured_seconds"], 8)
        self.assertEqual(base["billable_seconds"], 10)
        self.assertEqual(test["billable_seconds"], 60)
        self.assertEqual(test["interval_charge"], 120/3600)
        self.assertEqual(test["billed_per_1000_valid_hours"], test["per_1000_valid_hours"] * 7.5)
        self.assertGreater(test["per_1000_quality_hours"], 2 * base["per_1000_quality_hours"])
        self.assertEqual(result["observed_ratios"], {})
        arm = dict(time_scope="scheduled_window_plus_drain", span_seconds=60.000000001,
                   valid_eligible_x=1., quality_eligible_x=0.)
        example = review.cost(arm, 2, "USD", 60)
        self.assertEqual(example["billable_seconds"], 120)
        self.assertIsNone(example["billed_per_1000_quality_hours"])
        self.assertEqual(review.cost(dict(arm, span_seconds=60.), 2, "USD", 60)["billable_seconds"], 60)
        for unit in (0, -1, True):
            with self.assertRaisesRegex(ValueError, "billing unit"):
                review.cost(arm, 2, "USD", unit)
        with self.assertRaisesRegex(ValueError, "require hourly rates"):
            self.comparisons(a, b, billing_quantum_s=[60, 60])

    def test_driver_inventory_contract_without_loading_a_real_driver(self):
        def put(pointer, value):
            pointer._obj.value = value
            return 0
        driver = NS(cuInit=lambda flags: 0, cuDeviceGetCount=lambda p: put(p, 1),
                    cuDeviceGet=lambda p, i: put(p, i), cuDriverGetVersion=lambda p: put(p, 12000),
                    cuDeviceGetName=lambda buf, n, dev: setattr(buf, "value", b"test fixture") or 0,
                    cuDeviceTotalMem_v2=lambda p, dev: put(p, 48 << 30),
                    cuDeviceGetAttribute=lambda p, key, dev: put(p, {75: 8, 76: 9}[key]))
        backend = NS(get_cuda_device_count=lambda: 1,
                     get_supported_compute_types=lambda device, index: {"float16", "int8_float16"})
        with patch("ctypes.CDLL", return_value=driver) as load_driver:
            backend.get_cuda_device_count = lambda: 2
            with self.assertRaisesRegex(ValueError, "one CUDA"):
                placement.cuda_inventory(backend)
            load_driver.assert_not_called()
            backend.get_cuda_device_count = lambda: 1
            report = placement.cuda_inventory(backend)
            self.assertEqual(report["total_bytes"], 48 << 30)
            self.assertEqual(report["compute_capability"], [8, 9])
            evidence = dict(cuda=report, device="cuda", compute_type="float16", arithmetic="float16")
            placement.validate(evidence)
            for changed in (dict(device="cpu"), dict(arithmetic="float32"), dict(cuda=dict(report, visible=2)),
                            dict(cuda=dict(report, driver_api=0)), dict(cuda=None)):
                with self.assertRaises(ValueError):
                    placement.validate(dict(evidence, **changed))
            driver.cuInit = lambda flags: 100
            with self.assertRaisesRegex(ValueError, "cuInit"):
                placement.cuda_inventory(backend)

    def test_common_quality_credit_matches_replay_occurrences_and_whole_host_minima(self):
        from whisper_eval import competition
        self.freeze(orders=3, max_error_percent=10)
        first, second = (score.Finals(self.plan, self.refs) for _ in range(2))
        good, bad = dict(text="one two three", tokens=[1]), dict(text="wrong", tokens=[1])
        for x, y in ((good, good), (bad, good), (good, bad)):
            first.add(0, x, True)
            second.add(0, y, True)
        request = dict(deployment="container", compute_type="float16", cpu_threads=4, workers=1)
        a = dict(source="isolated_sdk", invocation=request,
                 binding=dict(device="cuda", provider="faster-whisper", route="WhisperModel.ctranslate2",
                              compute_type="float16", arithmetic="float16", feature_padding="faster_whisper"),
                 time_scope="process_start_to_exit",
                 span_seconds=12., valid_eligible_x=.5, quality_eligible_x=4/12)
        b = dict(a, binding=dict(device="npu", provider="ascendvox", route="WhisperModel.eager",
                                 compute_type="float16", arithmetic="fp16", feature_padding="faster_whisper"),
                 span_seconds=15.,
                 valid_eligible_x=6/15, quality_eligible_x=4/15)
        a["cost"] = review.cost(a, 3, "USD", 10, 31)
        b["cost"] = review.cost(b, 4, "USD", 1, 0)
        self.assertEqual(a["cost"]["billable_seconds"], 40)
        for minimum in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "minimum billing"):
                review.cost(a, 1, "USD", 1, minimum)
        fixture = dict(self.plan, corpus="held-out")
        verified = dict(status="verified", ct2_checked=True)
        def screen(left=a, right=b, frozen=fixture, text=verified, issues=(), **opts):
            return competition.paired_screen(frozen, left, right, first, second, issues, text, **opts)
        result = screen()
        self.assertTrue(result["passed"])
        self.assertFalse(result["stable_capacity_verified"])
        self.assertEqual(result["quality"], dict(planned_s=6, both_s=2, baseline_only_s=2,
                                                 candidate_only_s=2, neither_s=0))
        self.assertEqual(result["valid"]["both_s"], 6)
        prices = result["price"]
        self.assertTrue(prices["scenario_only"])
        self.assertFalse(prices["price_source_verified"])
        self.assertEqual(prices["candidate_to_baseline_charge"], .5)
        self.assertEqual(prices["break_even_candidate_hourly_rate"], 8)
        self.assertEqual(prices["baseline"]["per_1000_shared_quality_hours"], 60000)
        self.assertEqual(prices["candidate"]["per_1000_shared_valid_hours"], 10000)
        for reason, options in (
                ("requires_upstream_cuda_sdk", dict(left=b)),
                ("requires_ascend_npu_sdk", dict(right=a)),
                ("requires_ascend_npu_sdk", dict(right=dict(b, source="registered_records"))),
                ("different_time_scopes", dict(right=dict(b, time_scope="runtime_start_to_end"))),
                ("unmatched_feature_padding", dict(right=dict(b, binding=dict(b["binding"], feature_padding="waveform")))),
                ("undeclared_deployment", dict(left=dict(a, invocation=dict(deployment="unknown")))),
                ("requires_held_out_plan", dict(frozen=self.plan)),
                ("requires_verified_offline_text", dict(text=None)),
                ("requires_verified_ct2_export", dict(text=dict(status="verified", ct2_checked=False))),
                ("missing_service_evidence", dict(frozen=dict(fixture, workload=dict(kind="online", seconds=1800)))),
                ("missing_quality_limits", dict(frozen=dict(fixture, policy=dict(fixture["policy"], max_error_percent=None))))):
            with self.subTest(reason=reason):
                blocked = screen(**options)
                self.assertIn(reason, blocked["exclusions"])
                self.assertFalse(blocked["passed"])
                self.assertIsNone(blocked["price"])
        self.assertIsNone(screen(issues=["baseline_quality"])["price"])
        service = dict(timing_pass=True, visible_pass=True, completion_evidence=True)
        online = dict(fixture, workload=dict(kind="online", seconds=1800))
        left, right = dict(a, **service), dict(b, **service)
        for mode in (competition.STRICT, competition.HOST):
            single = screen(left, right, online, None, mode=mode)
            self.assertIn("online_requires_sweep", single["exclusions"])
            self.assertFalse(single["passed"])
            self.assertIsNone(single["price"])
            short = screen(left, right, dict(online, workload=dict(kind="online", seconds=30)), None,
                           mode=mode, sweep_cell=True)
            self.assertIn("short_replay", short["exclusions"])
            self.assertFalse(short["passed"])
            self.assertIsNone(short["price"])
            cell = screen(left, right, online, None, mode=mode, sweep_cell=True)
            self.assertTrue(cell["passed"])
            self.assertIsNone(cell["price"])
            self.assertEqual(cell["price_scope"], "all_seeds_at_load")
        for field in service:
            right[field] = False
            self.assertFalse(screen(left, right, online, None, sweep_cell=True)["passed"])
            self.assertIsNone(screen(left, right, online, None, sweep_cell=True)["price"])
            right[field] = True
        for key, alternative in (("workers", 4), ("cpu_threads", 64), ("compute_type", "int8_float16")):
            different = dict(a, invocation=dict(request, **{key: alternative}))
            if key == "compute_type":
                different["binding"] = dict(a["binding"], compute_type=alternative, arithmetic=alternative)
            strict = screen(left=different)
            self.assertEqual(strict["exclusions"], ["different_" + key])
            self.assertFalse(strict["passed"])
            self.assertIsNone(strict["price"])
            self.assertFalse(strict["exploratory"])
            experiment = screen(left=different, mode=competition.HOST)
            self.assertTrue(experiment["passed"])
            self.assertTrue(experiment["exploratory"])
            self.assertFalse(experiment["matched_settings_required"])
            self.assertEqual(experiment["settings"]["differing_settings"], [key])
            self.assertEqual(experiment["settings"]["baseline"][key], alternative)
            self.assertEqual(experiment["price"], prices)
            self.assertIsNone(screen(left=different, issues=["quality"], mode=competition.HOST)["price"])
        missing = dict(a)
        del missing["cost"]
        self.assertIn("requires_whole_host_prices", screen(left=missing, mode=competition.HOST)["exclusions"])
        for mode in (competition.STRICT, competition.HOST):
            for arm, reason in ((dict(a, binding=dict(a["binding"], arithmetic="float32")), "unconfirmed_arithmetic"),
                                (dict(a, invocation=dict(deployment="container")), "missing_execution_settings")):
                ineligible = screen(left=arm, mode=mode)
                self.assertIn(reason, ineligible["exclusions"])
                self.assertIsNone(ineligible["price"])
        # Even with equal requests, a cost-only report does not measure kernel equivalence.
        self.assertFalse(screen(mode=competition.HOST)["settings"]["kernel_precision_verified"])
        second.add(0, good, False)
        first.add(0, good, True, correct_language=False)
        self.assertEqual(screen()["quality"]["neither_s"], 2)
        self.assertEqual(screen()["valid"]["baseline_only_s"], 2)
        second.final_indices[-1] = 1
        with self.assertRaisesRegex(ValueError, "final order"):
            screen()

    def test_nvidia_cli_does_not_claim_a_cpu_comparison_or_use_missing_price_inputs(self):
        self.freeze(max_error_percent=10)
        a = self.sdk(self.base / "a", [["one two three", "你好"]] * 2)
        b = self.sdk(self.base / "b", [["one two three", "你好"]] * 2)
        folder = self.base / "priced"
        cmd = [sys.executable, "-IBS", str(ROOT / "tools/whisper_bench.py"), "compare", "--plan",
               str(self.args.output), "--references", str(self.labels), "--baseline", str(a), "--candidate", str(b),
               "--nvidia-comparison", "--minimum-billing-s", "61", "0", "--output", str(folder)]
        trial = subprocess.run(cmd, capture_output=True)
        self.assertEqual(trial.returncode, 1)
        self.assertFalse(folder.exists())
        trial = subprocess.run(cmd + ["--billing-quantum-s", "60", "1", "--hourly-rates", "1", "2",
                                      "--currency", "USD"], capture_output=True)
        self.assertEqual(trial.returncode, 2)
        result = json.loads(trial.stdout)
        report = load(folder / "comparison.json")
        self.assertEqual(result["nvidia_comparison"], report["nvidia_comparison"])
        self.assertEqual(report["baseline"]["cost"]["billable_seconds"], 120)
        self.assertEqual(report["candidate"]["cost"]["billable_seconds"], 8)
        self.assertEqual(report["observed_ratios"], {})
        self.assertTrue(result["failed"])
        self.assertEqual(result["issues"], ["nvidia_comparison_ineligible"])
        self.assertIn("requires_upstream_cuda_sdk", result["nvidia_comparison"]["exclusions"])
        self.assertIsNone(result["nvidia_comparison"]["price"])
        alternate = self.base / "host-exploration"
        host = ["--nvidia-host-economics" if v == "--nvidia-comparison" else str(alternate)
                if v == str(folder) else v for v in cmd]
        missing = subprocess.run(host, capture_output=True)
        self.assertEqual(missing.returncode, 1)
        self.assertIn(b"whole-host hourly rates", missing.stderr)
        self.assertFalse(alternate.exists())
        host += ["--hourly-rates", "1", "2", "--currency", "USD"]
        conflict = subprocess.run(host + ["--nvidia-comparison"], capture_output=True)
        self.assertNotEqual(conflict.returncode, 0)
        self.assertFalse(alternate.exists())
        trial = subprocess.run(host, capture_output=True)
        self.assertEqual(trial.returncode, 2)
        short = json.loads(trial.stdout)
        detailed = load(alternate / "comparison.json")
        self.assertNotIn("nvidia_comparison", detailed)
        self.assertNotIn("nvidia_comparison", short)
        self.assertEqual(short["nvidia_host_economics"], detailed["nvidia_host_economics"])
        self.assertEqual(short["issues"], ["nvidia_host_economics_ineligible"])
        self.assertTrue(short["nvidia_host_economics"]["exploratory"])
        self.assertIsNone(short["nvidia_host_economics"]["price"])
        self.assertIn("exploratory_host_economics", detailed["ratio_exclusions"])

    def test_paired_capacity_requires_duration_seeds_and_a_consistent_adjacent_miss(self):
        from whisper_eval import competition
        grid = dict(lanes=[2, 4, 6], seeds=[7, 9], seconds=1800)
        cells = []
        for seed in grid["seeds"]:
            for lanes in grid["lanes"]:
                passed = lanes == 2
                arm = dict(time_scope="scheduled_window_plus_drain", span_seconds=1810,
                           valid_eligible_x=1., quality_eligible_x=1.)
                charge = review.cost(arm, 1, "USD", 60)
                outcome = dict(passed=passed, price=None, mode=competition.STRICT, settings={},
                               valid=dict(both_s=120 if seed == 7 else 80), quality=None,
                               exclusions=[] if passed else ["no_shared_valid_audio"])
                side = dict(cost=charge, passes_joint_limits=passed, absolute_pass=True)
                cells.append(dict(seed=seed, lanes=lanes, baseline=side,
                                  candidate=dict(side, relative_pass=True), nvidia_comparison=outcome))
        result = competition.series_screen(grid, cells)
        self.assertFalse(result["stable_capacity_verified"])
        self.assertTrue(result["tested"]["both"]["repeatable_adjacent_miss"])
        self.assertEqual(result["tested"]["candidate"]["highest_consistent_tested_load"], 2)
        self.assertEqual(len(result["shared_prices_by_load"]), 1)
        pooled = result["shared_prices_by_load"][0]
        self.assertEqual(pooled["shared_valid_s"], 200)
        self.assertEqual(pooled["candidate"]["billable_seconds"], 3720)
        self.assertAlmostEqual(pooled["baseline"]["per_1000_shared_valid_hours"], 18600)
        self.assertIsNone(pooled["candidate"]["per_1000_shared_quality_hours"])
        economic = [dict(row, nvidia_host_economics=dict(row["nvidia_comparison"], mode=competition.HOST))
                    for row in cells]
        outcome = competition.series_screen(grid, economic, mode=competition.HOST)
        self.assertTrue(outcome["exploratory"])
        self.assertEqual(outcome["shared_prices_by_load"], [pooled])
        economic[0]["nvidia_host_economics"]["passed"] = False
        self.assertEqual(competition.series_screen(grid, economic, mode=competition.HOST)["shared_prices_by_load"], [])
        economic[0]["nvidia_host_economics"]["mode"] = competition.STRICT
        with self.assertRaisesRegex(ValueError, "mixed NVIDIA"):
            competition.series_screen(grid, economic, mode=competition.HOST)
        for short in (dict(grid, seconds=1799), dict(grid, seeds=[7])):
            blocked = competition.series_screen(short, cells)
            self.assertEqual(blocked["tested"], {})
            self.assertEqual(blocked["shared_prices_by_load"], [])
        for invalid in (cells[:-1], cells + cells[:1], cells[:-1] + cells[:1]):
            blocked = competition.series_screen(grid, invalid)
            self.assertIn("incomplete_seed_matrix", blocked["exclusions"])
            self.assertEqual(blocked["tested"], {})
        cells[1]["candidate"]["passes_joint_limits"] = None
        incomplete = competition.series_screen(grid, cells)["tested"]["both"]
        self.assertFalse(incomplete["repeatable_adjacent_miss"])
        self.assertEqual(incomplete["adjacent_outcome"], "incomplete")
        cells[1]["candidate"].update(passes_joint_limits=False, relative_pass=None)
        self.assertEqual(competition.series_screen(grid, cells)["tested"]["both"], incomplete)
        cells[1]["candidate"]["relative_pass"] = True
        cells[1]["candidate"]["passes_joint_limits"] = True
        mixed = competition.series_screen(grid, cells)["tested"]["candidate"]
        self.assertFalse(mixed["repeatable_adjacent_miss"])
        self.assertEqual(mixed["adjacent_outcome"], "mixed")
        cells[1]["candidate"]["passes_joint_limits"] = False
        for index in (2, 5):
            cells[index]["candidate"]["passes_joint_limits"] = True
        nonmonotone = competition.series_screen(grid, cells)["tested"]["candidate"]
        self.assertFalse(nonmonotone["repeatable_adjacent_miss"])
        self.assertEqual(nonmonotone["passes_after_lower_miss"], [6])
        gap = competition.frontier(cells, [2, 6], "baseline")
        self.assertFalse(gap["repeatable_adjacent_miss"])
        self.assertIsNone(gap["adjacent_higher_load"])
        sparse = [dict(row, lanes={2: 2, 4: 20, 6: 22}[row["lanes"]],
                       baseline=dict(row["baseline"], passes_joint_limits=row["lanes"] != 6)) for row in cells]
        observed = competition.frontier(sparse, [2, 20, 22], "baseline")
        self.assertEqual(observed["untested_before_highest_pass"], list(range(4, 20, 2)))
        self.assertFalse(observed["repeatable_adjacent_miss"])

    def test_npu_sweep_keeps_card_and_total_memory_outside_volatile_free_bytes(self):
        host = dict(card="910B3", device="npu", name="Ascend910B3", torch_npu="fixture",
                    free_bytes=1024, total_bytes=2048)
        evidence = dict(host=host, device="npu")
        placement.validate(evidence)
        first = placement.stable_binding(evidence)
        self.assertEqual(first, placement.stable_binding(dict(evidence, host=dict(host, free_bytes=512))))
        self.assertNotEqual(first, placement.stable_binding(dict(evidence, host=dict(host, total_bytes=4096))))
        self.assertEqual(evidence["host"]["free_bytes"], 1024)
        with self.assertRaisesRegex(ValueError, "Ascend runtime"):
            placement.validate(dict(evidence, host=dict(host, card="CPU")))

    def test_ratio_policy_without_a_device_measurement(self):
        self.freeze(max_error_percent=10, corpus="development")
        quality = dict(passes_frozen_limits=True)
        sdk = dict(source="isolated_sdk", time_scope="process_start_to_exit", warm_x=2, complete_x=1,
                   binding=dict(device="cuda"),
                   invocation=dict(deployment="native", compute_type="float16", workers=1, cpu_threads=2))
        candidate = dict(sdk, binding=dict(device="npu"), complete_x=2)
        def ratios(arm, issues=()):
            return review.throughput_ratios(self.plan, (sdk, arm), quality, issues, "accelerator_sdk")
        self.assertEqual(ratios(candidate), (dict(warm_x_ratio=1, complete_x_ratio=2), []))
        for key, value in (("workers", 2), ("cpu_threads", 32), ("compute_type", "float32")):
            differing = dict(candidate, invocation=dict(candidate["invocation"], **{key: value}))
            self.assertEqual(ratios(differing), ({}, ["different_" + key]))
        self.assertEqual(review.throughput_ratios(self.plan, (sdk, candidate), quality, [], "accelerator_sdk",
                                                   mode="nvidia_host_economics"), ({}, ["exploratory_host_economics"]))
        self.assertEqual(ratios(candidate, ["baseline_quality"])[0], {})
        self.assertEqual(ratios(dict(candidate, invocation=dict(deployment="unknown")))[0], {})
        registered = dict(candidate, source="registered_records", time_scope="runtime_start_to_end")
        self.assertEqual(ratios(registered), (dict(warm_x_ratio=1), ["different_complete_time_scopes"]))
        self.plan["policy"]["max_error_percent"] = None
        self.assertEqual(ratios(candidate)[0], {})

    def test_no_partial_win(self):
        self.freeze(metric="cer")
        base = self.sdk(self.base / "a", [["one", "你好"]] * 2)
        test = self.sdk(self.base / "b", [["one", "你好"], ["one", None]])
        status, report = self.comparisons(base, test, quality_draws=100)
        self.assertTrue(status["failed"])
        self.assertEqual(report["paired_audit"]["status"], "incomplete_pairing")
        self.assertNotIn("overall", report["paired_audit"])
        self.assertIn("incomplete_quality", status["issues"])
        self.assertEqual(report["candidate"]["failures"], {"empty": 1})
        self.assertIsNone(report["candidate"]["complete_x"])
        self.assertIsNone(report["candidate"]["warm_x"])
        self.assertFalse(report["paired_counts"])

    def test_worker_zero_exit_is_independent_from_delivery_and_command_status(self):
        self.freeze(orders=1)
        args = NS(plan=self.args.output, provider="ascendvox", device="cpu", compute_type=None, workers=1,
                  cpu_threads=1, deployment="native", timeout_s=60, app=ROOT / "app", manifest=self.manifest,
                  model=self.base / self.card["model_id"])
        args.model.mkdir()
        for code, failures in ((0, 0), (0, 1), (0, 2), (1, None)):
            args.output = self.base / f"worker-{failures}"

            def finish(timeout):
                request = load(args.output / "request.json")
                if code == 0:
                    emit(args.output / "completed.json",
                         dict(request_sha256=identity(request), orders=[dict(failed=failures)]))
                return code

            with self.subTest(code=code, failures=failures), patch.object(run.subprocess, "Popen") as cmd:
                worker_process = cmd.return_value.__enter__.return_value
                worker_process.wait.side_effect = finish
                if code == 0:
                    status = run.run(args)
                    self.assertEqual(status["worker_returncode"], 0)
                    self.assertIs(status["failed"], failures > 0)
                    self.assertIs(status["success"], failures == 0)
                    self.assertIs(status["all_delivered"], failures == 0)
                    self.assertEqual(status["failures"], failures)
                else:
                    with self.assertRaisesRegex(ValueError, "worker failed"):
                        run.run(args)
                mark = load(args.output / "receipt.json")
                self.assertEqual(mark["receipt_schema"], run.RECEIPT_SCHEMA)
                self.assertIs(mark["worker_completed"], code == 0)
                self.assertIs(mark["all_delivered"], None if code else failures == 0)
                self.assertIs(mark["success"], failures == 0)
                self.assertEqual(mark["failed"], failures)
                self.assertEqual(mark["returncode"], code)

    def test_failed_sdk_rows_survive_comparison_in_both_receipt_formats(self):
        self.freeze(orders=1)
        baseline = self.sdk(self.base / "ok", [["one two three", "你好"]])
        arm = self.sdk(self.base / "miss", [[None, None]])
        for version in ("legacy", run.RECEIPT_SCHEMA):
            if version != "legacy":
                req = dict(load(arm / "request.json"), receipt_schema=version)
                done = dict(load(arm / "completed.json"), request_sha256=identity(req))
                mark = dict(load(arm / "receipt.json"), request_sha256=identity(req), completion_sha256=identity(done),
                            receipt_schema=version, worker_completed=True, all_delivered=False, success=False)
                for filename, obj in (("request", req), ("completed", done), ("receipt", mark)):
                    (arm / (filename + ".json")).write_bytes(canonical(obj))
            out = self.base / version
            trial = subprocess.run([sys.executable, "-IBS", str(ROOT / "tools/whisper_bench.py"), "compare",
                                    "--plan", str(self.args.output), "--references", str(self.labels),
                                    "--baseline", str(baseline), "--candidate", str(arm), "--output", str(out)],
                                   capture_output=True, check=False)
            self.assertEqual(trial.returncode, 2)
            result = json.loads(trial.stdout)
            self.assertTrue(result["failed"])
            self.assertIn("candidate_delivery", result["issues"])
            self.assertIsNone(result["quality_pass"])
            self.assertEqual(result["observed_ratios"], {})
            report = load(out / "comparison.json")
            self.assertIs(report["baseline"]["delivery"]["success"], True)
            self.assertEqual(report["candidate"]["failures"], {"empty": 2})
            self.assertEqual(report["candidate"]["delivery"], dict(receipt_schema=version, worker_returncode=0,
                                                                   worker_completed=True, all_delivered=False,
                                                                   success=False))
        for key, value in (("success", True), ("all_delivered", True), ("worker_completed", 1),
                           ("failed", 0), ("returncode", False), ("receipt_schema", "future"),
                           ("timing_pass", False)):
            (arm / "receipt.json").write_bytes(canonical(dict(mark, **{key: value})))
            with self.subTest(key=key), self.assertRaises(ValueError):
                review.sdk_record(self.plan, arm)
        for key in ("receipt_schema", "worker_completed", "all_delivered"):
            (arm / "receipt.json").write_bytes(canonical({k: v for k, v in mark.items() if k != key}))
            with self.subTest(missing=key), self.assertRaises(ValueError):
                review.sdk_record(self.plan, arm)

    def test_timing_miss_with_full_delivery_and_invalid_counts(self):
        replay = self.live(late=True)
        done = dict(active=0, completed=replay["planned"])
        status = run.delivery_status(self.plan, done, replay)
        self.assertEqual(status, dict(worker_completed=True, all_delivered=True, success=False,
                                      failed=0, timing_pass=False))
        for change in (dict(timing_pass=1), dict(failures={"empty": -1}), dict(failures={"empty": False}),
                       dict(timing_pass=True, failures={"empty": 1}), dict(requests=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                run.delivery_status(self.plan, done, dict(replay, **change))
        with self.assertRaises(ValueError):
            run.delivery_status(self.plan, dict(done, completed=1), dict(replay, timing_pass=True))

    def test_normalization_and_early_eos_differences(self):
        self.freeze()
        a = self.sdk(self.base / "a", [["one", "你好"]] * 2)
        b = self.sdk(self.base / "b", [["One!", "你们"]] * 2)
        _, result = self.comparisons(a, b)
        self.assertEqual(result["drift"], dict(paired_finals=4, different_text=4, different_tokens=0,
                                               different_normalized_words=2))
        self.assertEqual([s.split(",")[-1] for s in (self.base / "review/differences.csv").read_text()
                          .splitlines()[1:]], ["0", "1", "0", "1"])
        self.assertEqual(precision.fork([4], [4, 5]), 1)
        self.assertEqual(precision.fork([4, 5], [4]), 1)
        self.assertIsNone(precision.fork([4], [4]))
        path = a / "order-000.jsonl"
        rows = list(plan.records(path))
        rows[1]["tokens"].append(222)
        write_rows(path, rows)
        args = NS(baseline=a, candidate=b, manifest=self.manifest, order=0, indices=None)
        selected = list(precision.disagree(args, self.plan))
        self.assertEqual([(row[0], row[1]) for row in selected], [(1, 1)])
        self.inputs[1]["path"] = self.inputs[0]["path"]
        write_rows(self.manifest, self.inputs)
        with self.assertRaisesRegex(ValueError, "changed input"):
            list(precision.disagree(args, self.plan))

    def cpu_profile(self):
        self.freeze(ascend_padding="faster_whisper")
        proof = dict(sha256="7" * 64, elements=17, tensors=5, tied=True)
        frozen = dict(threads=1, arithmetic=precision.CPU_MODE,
                      probes=5, probe_sha256="a" * 64, expanded=proof)
        self.plan.update(conversion=dict(storage="float16", tensors_checked=5), cpu_fp32=frozen)
        precision.validate_cpu(self.plan)
        return frozen

    def test_cpu_float32_rejects_online_mixed_arms_and_legacy_plan(self):
        profile = self.cpu_profile()
        request = dict(deployment="native", tool_sha256="b" * 64, run_id="cpu",
                       provider="ascendvox", plan_id=self.plan["plan_id"], device="cpu",
                       workers=1, cpu_threads=1, compute_type="float32")
        for provider in ("faster-whisper", "ascendvox"):
            req = dict(request, provider=provider)
            run.check_request(req, self.plan)
            for changed in (dict(device="npu"), dict(device="cuda"), dict(compute_type="float16"),
                            dict(workers=2), dict(cpu_threads=2), dict(compute_type="int8_float32")):
                with self.assertRaisesRegex(ValueError, "frozen FP32"):
                    run.check_request(dict(req, **changed), self.plan)
        for changed in (dict(workload=dict(kind="online")), dict(ascend_padding="waveform"),
                        dict(cpu_fp32=dict(profile, threads=True)), dict(conversion=None),
                        dict(cpu_fp32=dict(profile, arithmetic="fp16_storage_float32_linear")),
                        dict(cpu_fp32=dict(profile, probes=6))):
            with self.assertRaisesRegex(ValueError, "FP32"):
                precision.validate_cpu(dict(self.plan, **changed))
        emit(self.base / "audit.json", {})
        with self.assertRaisesRegex(ValueError, "isolated SDK"):
            review.read_arm(self.plan, self.base, None)
        self.plan.pop("cpu_fp32")
        with self.assertRaisesRegex(ValueError, "AscendVox arm"):
            run.check_request(request, self.plan)
        run.check_request(dict(request, compute_type="float16"), self.plan)
        run.check_request(dict(request, device="npu"), self.plan)
        for changed in (dict(device="cuda"), dict(device="npu", workers=2),
                        dict(device="npu", compute_type="bfloat16")):
            with self.assertRaisesRegex(ValueError, "AscendVox arm"):
                run.check_request(dict(request, **changed), self.plan)

    def test_cpu_float32_requires_independent_integer_counts_and_graph(self):
        profile = self.cpu_profile()
        proof = profile["expanded"]
        evidence = dict(arithmetic=precision.CPU_MODE, expanded=proof)
        binding = dict(cpu_reference=precision.CPU_MODE, dtype="float32", device="cpu",
                       threads=1, cpu_cache_limit_bytes=0)
        binding["graph_key"] = identity(binding)
        loaded = dict(dtype="float32", device="cpu", parameters_checked=6, probes=5, probe_sha256="a"*64)
        precision.check_receipt(profile, evidence, binding, loaded)
        for changed in (dict(probe_sha256="b"*64), dict(parameters_checked=5), dict(parameters_checked=6.0),
                        dict(device="npu"), dict(dtype="float16")):
            with self.assertRaisesRegex(ValueError, "different FP32"):
                precision.check_receipt(profile, evidence, binding, dict(loaded, **changed))
        for changed in (dict(graph_key="a"*64), dict(threads=2), dict(extra="different graph")):
            with self.assertRaisesRegex(ValueError, "different FP32"):
                precision.check_receipt(profile, evidence, dict(binding, **changed), loaded)
        with self.assertRaisesRegex(ValueError, "different FP32"):
            precision.check_receipt(profile, dict(evidence, expanded=dict(proof, elements=18)), binding, loaded)

    def test_cpu_float32_keeps_low_bits_and_projection_identity(self):
        import hashlib
        import struct

        class Value(bytes):
            def astype(self, dtype, copy):
                return self

        def tensor(x):
            nums = Value(struct.pack("<f", x))
            param = NS(device=NS(type="cpu"), dtype="float32", shape=[1], numel=lambda: 1,
                       is_contiguous=lambda: True, data_ptr=lambda: id(nums), numpy=lambda: nums)
            param.detach = lambda: param
            return param

        name = "model.decoder.embed_tokens.weight"
        initial = tensor(1.)
        state = {name: initial, "proj_out.weight": initial}
        param_hash = hashlib.sha256(struct.pack("<f", 1.)).hexdigest()
        proof = dict(tied=True, tensors=1, elements=1, sha256=identity({name: ([1], param_hash)}))
        profile = dict(threads=1, expanded=proof)
        owner = NS(torch=NS(float32="float32", get_num_threads=lambda: 1), dtype="float32",
                   device="cpu", cpu_cache_bytes=0, model=NS(state_dict=lambda: state))
        model = NS(_owner=owner, compute_type="float32")
        self.assertEqual(precision.check_loaded(profile, model), proof)
        owner.cpu_cache_bytes = 4
        with self.assertRaisesRegex(ValueError, "unexpected arithmetic"):
            precision.check_loaded(profile, model)
        owner.cpu_cache_bytes = 0
        state["proj_out.weight"] = tensor(1.)
        with self.assertRaisesRegex(ValueError, "loaded FP32"):
            precision.check_loaded(profile, model)
        # One FP32 ULP above 1 rounds back to the same half value.
        state["proj_out.weight"] = state[name] = tensor(1. + 2**-23)
        with self.assertRaisesRegex(ValueError, "loaded FP32"):
            precision.check_loaded(profile, model)

    def test_arithmetic_probe_blocks_other_plans_and_reports_failed_replays(self):
        self.freeze()
        with self.assertRaisesRegex(ValueError, "greedy faster_whisper"):
            precision.diagnose(NS(plan=self.args.output, order=0, timeout_s=10))
        half = dict(error=None, candidate_tokens_equal=True, candidate_text_equal=True,
                    features_equal=True, logit_gap=0)
        wide = dict(error=None, choice="baseline", features_equal=True, baseline_tokens_equal=True,
                    baseline_words_equal=True)
        rows = [dict(float16=half, float32=wide),
                dict(float16=dict(half, logit_gap=-1), float32=dict(error="empty"))]
        summary = precision.summarize(rows)
        self.assertEqual(summary["reproduced"], 2)
        self.assertEqual(summary["identical_features"], 1)
        self.assertEqual(summary["rounded_ties"], 1)
        self.assertEqual(summary["float32_failed"], 1)
        self.assertEqual(summary["float32_matches_baseline_tokens"], 1)

    def eager_record(self, failure=False):
        self.freeze(orders=1)
        clips = self.plan["clips"]
        rows = [dict(c, index=i, ok=True, eos=True, error=None, tokens=[100+i], text="ok")
                for i, c in enumerate(clips)]
        if failure:
            rows[0].update(ok=False, eos=False, error="no_eos")
        total = sum(c["samples"] for c in clips)
        samples = total - int(failure) * clips[0]["samples"]
        audio, duration, cold = samples/16000, (50-10)/1e9, (50-1)/1e9
        order = dict(number=0, policy="duration", count=2, failed=int(failure), depth=2,
                     sample_count=total, success_samples=samples, tokens=2-int(failure), empty=0,
                     no_eos=int(failure), begin=10, scheduled=20, last_received=40, finish=50,
                     elapsed_s=duration, prepared_ahead=0, all_complete=not failure,
                     valid_audio_s=audio, effective_x=audio/duration, complete_x=None if failure else audio/duration,
                     cold_s=cold, cold_x=None if failure else audio/cold)
        trace = dict(fields=["index", "submit", "accepted", "start", "end", "collect", "code"],
                     rows=[[1,21,24,25,30,31,200], [0,22,24,25,30,32,422 if failure else 200]], summary=order)
        return order, trace, rows

    def test_eager_order_checks_physical_trace_and_exact_denominators(self):
        order, trace, rows = self.eager_record()
        def verify():
            return eager.verify_order(0, order, trace, self.plan["clips"], rows, 2, 1, 5)
        self.assertEqual(verify(), 50)
        for column, value in ((0, 1), (1, 19), (2, 23), (3, 26), (4, 31), (5, 41), (6, 422)):
            saved = trace["rows"][1][column]
            trace["rows"][1][column] = value
            with self.assertRaisesRegex(ValueError, "physical trace"):
                verify()
            trace["rows"][1][column] = saved
        order["depth"] = 1
        with self.assertRaisesRegex(ValueError, "totals"):
            verify()
        order["depth"] = 2
        rows[0]["pcm_sha256"] = rows[1]["pcm_sha256"]
        with self.assertRaisesRegex(ValueError, "PCM"):
            verify()

    def eager_source(self, failure=False):
        order, trace, rows = self.eager_record(failure=failure)
        raw = self.base / "raw"
        out = raw / "outputs"
        out.mkdir(parents=True)
        write_rows(out / "000.jsonl", rows)
        emit(out / "000.trace.json", trace)
        emit(raw / "summary.json", dict(calls=2, physical_widths={"2":1}, start_ns=1, ready_ns=5,
                                         exit_ns=51, orders=[order]))
        for name in ("metadata.json", "loaded.json"):
            emit(raw / name, {})
        args = NS(plan=self.args.output, manifest=self.manifest, registered=self.args.registered,
                  run=raw, app=ROOT / "app", output=self.base / "audit", references=self.labels, batch_size="2")
        proof = dict(device="cpu", batch_size=2, route="registered_eager",
                     model_id=self.args.expect_id, weights_sha256="a"*64)
        return args, proof, rows

    def test_eager_order_keeps_failed_tail_and_rejects_extra_orders(self):
        args, proof, rows = self.eager_source(failure=True)
        with patch.object(eager, "check_owner", return_value=proof):
            status = eager.audit(args)
        self.assertTrue(status["failed"])
        self.assertEqual(status["delivery"], dict(planned=2, delivered=1, failed=1, complete=False))
        self.assertEqual(status["absolute_quality"]["status"], "not_configured")
        self.assertEqual(status["scope"], "cpu_reference")
        record, _ = review.read_arm(self.plan, args.output, self.refs)
        self.assertEqual(record["failures"], {"no_eos":1})
        self.assertIsNone(record["complete_x"])
        self.assertNotIn("wer", record["quality"]["overall"])
        write_rows(args.run / "outputs/001.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "extra output"):
            eager.audit(args)

    def test_eager_separates_complete_delivery_from_absolute_and_delta_quality(self):
        self.args.max_error_percent = 30
        args, proof, rows = self.eager_source()
        args.registered.mkdir()
        path = args.run / "outputs/000.jsonl"
        rows[0]["text"] = "one two three"
        write_rows(path, rows)
        with patch.object(eager, "check_owner", return_value=proof):
            default = eager.audit(args)
            self.assertFalse(default["failed"])
            self.assertEqual(default["delivery"], dict(planned=2, delivered=2, failed=0, complete=True))
            self.assertEqual(default["text_verification"], "not_requested")
            absolute = default["absolute_quality"]
            self.assertEqual(absolute["percent"]["overall"], 25)
            self.assertEqual(absolute["violations"], ["zh"])
            self.assertEqual(absolute["status"], "failed")
            self.assertFalse(absolute["delta_assessed"] or absolute["text_verified"])
            self.assertEqual(load(args.output / "review.json")["absolute_quality"], absolute)
            args.require_absolute_quality = True
            args.output = self.base / "strict"
            with patch.object(verify_text, "review_arm", return_value={"status": "verified"}) as check:
                strict = eager.audit(args)
            self.assertEqual(check.call_args.args[0].verify_text, args.registered)
            self.assertTrue(strict["failed"] and strict["delivery"]["complete"])
            self.assertTrue(strict["absolute_quality"]["text_verified"])
            self.assertTrue((args.output / "audit.json").is_file())
            rows[1]["text"] = "你好"
            write_rows(path, rows)
            args.output = self.base / "strict-ok"
            with patch.object(verify_text, "review_arm", return_value={"status": "verified"}):
                passed = eager.audit(args)
            self.assertFalse(passed["failed"])
            self.assertEqual(passed["absolute_quality"]["status"], "met")
            args.output = self.base / "forged"
            args.verify_text, args.require_absolute_quality = args.registered, False
            with patch.object(verify_text, "review_arm", return_value={"status": "mismatch"}):
                mismatch = eager.audit(args)
            self.assertTrue(mismatch["failed"])
            self.assertEqual(mismatch["absolute_quality"]["percent"], {})
            self.assertEqual(mismatch["absolute_quality"]["status"], "withheld")
            self.assertEqual([p.name for p in args.output.iterdir()], ["text-verification.json"])
            args.output = self.base / "wrong-token"
            rows[0]["tokens"] = [220]
            write_rows(path, rows)
            with self.assertRaisesRegex(ValueError, "initial token"):
                eager.audit(args)

    def test_eager_strict_ceiling_requires_labels_a_limit_and_complete_groups(self):
        args, proof, _ = self.eager_source()
        args.require_absolute_quality = True
        with patch.object(eager, "check_owner", return_value=proof), \
                patch.object(verify_text, "review_arm", return_value={"status": "verified"}):
            row = eager.audit(args)
        self.assertTrue(row["failed"] and row["delivery"]["complete"])
        self.assertEqual(row["absolute_quality"]["status"], "not_configured")
        p = dict(policy=dict(max_error_percent=12, metric="mixed"), labels_sha256="1"*64)
        report = dict(quality=dict(overall={}, en=dict(mixed=dict(percent=12)), zh={}))
        self.assertEqual(eager.absolute_quality(p, report, "incomplete")["status"], "incomplete")
        report["quality"].update(overall=dict(mixed=dict(percent=11)), zh=dict(mixed=dict(percent=10)))
        self.assertEqual(eager.absolute_quality(p, report, "verified")["status"], "met")
        p["labels_sha256"] = None
        self.assertEqual(eager.absolute_quality(p, report, "verified")["status"], "not_configured")

    def test_eager_plain_owner_rejects_hidden_binding_and_calibration(self):
        args, _, _ = self.eager_source()
        expected = dict(projection=10, cache_key="1"*64, probes=5)
        meta = dict(bound_model=None)
        eager.plain_receipt(meta, dict(bound_model=expected), expected, expected)
        for altered in (dict(expected, calibration={}), dict(expected, projection=10.0),
                        dict(expected, probes=4), dict(expected, cache_key="0"*64)):
            with self.assertRaisesRegex(ValueError, "weight receipt"):
                eager.plain_receipt(meta, dict(bound_model=altered), altered, expected)
        with self.assertRaisesRegex(ValueError, "binding"):
            eager.plain_receipt(dict(bound_model=expected), dict(bound_model=expected), expected, expected)
        for filename in ("applied.json", "calibration-final.json"):
            path = args.run / filename
            path.symlink_to("absent")
            with self.assertRaisesRegex(ValueError, "calibration"):
                eager.source_pins(args.run, 1)
            path.unlink()
            emit(path, {})
            with self.assertRaisesRegex(ValueError, "calibration"):
                eager.source_pins(args.run, 1)
            path.unlink()

    def test_eager_reconstructs_tail_width_group_padding_and_useful_steps(self):
        clips = [dict(samples=n) for n in (6000, 480000, 7000)]
        rows = [dict(tokens=[1] * n, error=None) for n in (4, 7, 8)]
        actual = eager.order_work(clips, rows, 2, "compact-prefetch", 4, 256)
        self.assertEqual(actual, dict(
            frontend=dict(mode="compact-prefetch", computed_frames=6120, rows=3, compact_rows=1, prepared_rows=0),
            decoder_work=dict(interval=4, limit=256, rows=3, batches=2, decoder_steps=20, tail_steps=6,
                              host_eos_checks=5, row_steps=32, valid_row_steps=22, tail_row_steps=9)))
        single = eager.order_work(clips, rows, 1, "prefetch", 1, 256)
        self.assertEqual(single["frontend"]["computed_frames"], 9000)
        self.assertEqual(single["decoder_work"]["row_steps"], 22)
        self.assertEqual(single["decoder_work"]["host_eos_checks"], 22)
        for samples, frames in ((9880,120), (9881,184), (480000,3000)):
            counters = eager.order_work([dict(samples=samples)], rows[:1], 1, "compact", None, 256)
            self.assertNotIn("decoder_work", counters)
            self.assertEqual(counters["frontend"]["computed_frames"], frames)

    def test_eager_work_empty_and_exhausted_rows_are_counted(self):
        clips = [dict(samples=16000)] * 2
        rows = [dict(tokens=[2]*13, error="no_eos"), dict(tokens=[], error="empty")]
        result = eager.order_work(clips, rows, 2, "full", 4, 13)["decoder_work"]
        self.assertEqual(result, dict(interval=4, limit=13, rows=2, batches=1, decoder_steps=13, tail_steps=0,
                                      host_eos_checks=3, row_steps=26, valid_row_steps=14, tail_row_steps=0))
        for interval in (True, 0, -1, 3, 16):
            with self.assertRaisesRegex(ValueError, "interval"):
                eager.order_work(clips, rows, 2, "full", interval, 13)
        for row in (dict(tokens=[1]*13, error=None), dict(tokens=[], error="no_eos"),
                    dict(tokens=[1], error="possible_truncation")):
            with self.assertRaisesRegex(ValueError, "greedy token"):
                eager.order_work(clips, [row, rows[1]], 2, "full", 4, 13)

    def test_eager_work_is_revalidated_across_orders_even_on_resealed_bundles(self):
        self.freeze()
        clips = self.plan["clips"]
        rows = [dict(index=i, input_sha256=identity(clip), error=None, tokens=[3]*(2+i), text="ok")
                for i, clip in enumerate(clips)]
        orders = []
        for i in range(2):
            path = self.base / f"order-{i:03}.jsonl"
            write_rows(path, rows)
            orders.append(dict(begin_ns=10+2*i, finish_ns=11+2*i, failed=0, sha256=digest(path)))
        owner = dict(device="cpu", batch_size=2, route="registered_eager", model_id=self.args.expect_id,
                     weights_sha256="a"*64, eos_interval=4, eager_frontend="full",
                     frontend=dict(mode="full", rows=4, compact_rows=0, prepared_rows=0, computed_frames=12000),
                     decoder_work=dict(interval=4, limit=256, rows=4, batches=2, decoder_steps=8, tail_steps=0,
                                       host_eos_checks=2, row_steps=16, valid_row_steps=14, tail_row_steps=0))
        data = dict(run_id="a", source="registered_records", invocation={}, orders=orders, evidence=owner,
                    failed=0, start_ns=1, ready_ns=2, stop_ns=14, exit_ns=14, plan_id=self.plan["plan_id"])
        def read():
            (self.base / "audit.json").write_bytes(canonical(dict(record=data, digest=identity(data))))
            return review.read_arm(self.plan, self.base, self.refs)[0]
        report = read()
        self.assertEqual([o["decoder_work"]["valid_row_steps"] for o in report["orders"]], [7, 7])
        for name, key, bad in (("frontend", "prepared_rows", False), ("frontend", "computed_frames", 11936),
                               ("decoder_work", "host_eos_checks", 1), ("decoder_work", "tail_row_steps", 2),
                               ("decoder_work", "valid_row_steps", 12)):
            actual = owner[name][key]
            owner[name][key] = bad
            with self.assertRaisesRegex(ValueError, name):
                read()
            owner[name][key] = actual
        del owner["decoder_work"]
        with self.assertRaisesRegex(ValueError, "work evidence"):
            read()

    def test_eager_selection_accepts_only_the_exact_joint_cell(self):
        self.freeze()
        signed = [(j, c["request_id"], c["language"], c["samples"], c["pcm_sha256"])
                  for j, c in enumerate(self.plan["clips"])]
        app = ROOT / "app"
        proof = dict(schema=3, scope="offline_eager_batch", device="cpu", app=digest(app/"SHA256SUMS"),
                     model_id=self.args.expect_id, requests=2, samples=sum(s[3] for s in signed),
                     validation_digest=identity(signed), selected="2x4", widths=[1, 2], eos_intervals=[1, 4],
                     trials={f"{w}x{k}":dict(cache_key=f"q{w}{k}", decoder_work=dict(interval=k, limit=256))
                             for w, k in product((1, 2), (1, 4))})
        path = self.base / "selection.json"
        args = NS(selection=path, tuning_manifest=self.manifest, device="cpu", app=app, batch_size=None)
        held_out = dict(self.plan, clips=[dict(c, pcm_sha256=str(i)*64) for i, c in enumerate(self.plan["clips"])])
        def read():
            path.write_bytes(canonical(proof))
            args.selection_sha256 = digest(path)
            with patch.dict(sys.modules, {"offline.selection": NS(choose_batch=lambda r: "2x4")}):
                return eager.check_selection(args, held_out)
        cell = read()
        self.assertEqual((cell["batch_size"], cell["eos_interval"], cell["cache_key"]), ("2", 4, "q24"))
        args.eos_interval = 1
        with self.assertRaisesRegex(ValueError, "conflicting"):
            read()
        args.eos_interval = 4
        args.batch_size = "1"
        with self.assertRaisesRegex(ValueError, "conflicting"):
            read()
        args.batch_size = "2"
        proof["trials"]["2x4"]["decoder_work"]["limit"] = 255
        with self.assertRaisesRegex(ValueError, "workload"):
            read()
        del proof["trials"]["1x1"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            read()

    def test_eager_tuning_guard_requires_both_passes_checks_and_width_control(self):
        grid = [(f"{w}x{k}", w, k) for w in (1, 2) for k in (1, 4)]
        def result(a, b, checks=32):
            return dict(eligible=True, hot_s=[a, b], decoder_work=dict(host_eos_checks=checks))
        trials = {"1x1":result(100, 100), "2x1":result(90, 90), "1x4":result(99, 70, 8),
                  "2x4":result(70, 70)}
        self.assertEqual(tuning.decision(trials, grid), "2x1")  # fewer checks required
        trials["2x4"] = result(70, 88.2, 8)
        self.assertEqual(tuning.decision(trials, grid), "2x1")  # strict 2% per direction
        trials["2x4"] = result(70, 88, 8)
        self.assertEqual(tuning.decision(trials, grid), "2x4")
        trials["2x1"] = dict(eligible=False)
        self.assertEqual(tuning.decision(trials, grid), "1x1")  # no attribution without the same width
        trials["1x1"] = dict(eligible=False)
        with self.assertRaisesRegex(ValueError, "reference"):
            tuning.decision(trials, grid)
        regular = [("1", 1, None), ("2", 2, None)]
        plain = {"1":dict(eligible=True, hot_s=[10]*4), "2":dict(eligible=True, hot_s=[2, 11, 2, 11])}
        self.assertEqual(tuning.decision(plain, regular), "1")  # pooled time alone is not enough
        plain["2"]["hot_s"][1] = 9
        self.assertEqual(tuning.decision(plain, regular), "2")

    def test_eager_tuning_trial_validates_raw_rows_times_and_work(self):
        order, trace, rows = self.eager_record()
        raw = self.base / "trial"
        data = raw / "outputs"
        data.mkdir(parents=True)
        for j in range(2):
            write_rows(data / f"{j:03}.jsonl", rows)
            current = dict(order, number=j)
            for k in ("begin", "scheduled", "last_received", "finish"):
                current[k] += 100*j
            physical = [[r[0], *(v+100*j for v in r[1:-1]), r[-1]] for r in trace["rows"]]
            emit(data / f"{j:03}.trace.json", dict(trace, rows=physical, summary=current))
        for name in ("metadata.json", "loaded.json"):
            emit(raw / name, {})
        receipt = dict(calls=4, orders=[order, current], physical_widths={"2":2}, execution_plan=dict(threads=1),
                       start_ns=1, ready_ns=5, exit_ns=151)
        emit(raw / "summary.json", receipt)
        owner = dict(model_id=self.args.expect_id, batch_size=2, loaded=dict(cache_key="k"), runtime={},
                     eager_frontend="full", eos_interval=4, frontend=dict(mode="full", rows=4, compact_rows=0,
                     prepared_rows=0, computed_frames=12000), decoder_work=dict(interval=4, limit=256, rows=4,
                     batches=2, decoder_steps=8, host_eos_checks=2, row_steps=16, tail_steps=4,
                     valid_row_steps=8, tail_row_steps=8))
        def read():
            with patch.object(eager, "check_owner", return_value=owner):
                return tuning.trial(NS(run=raw), self.plan, None, self.plan["clips"], 2, 4, 2)
        trial = read()
        self.assertEqual(trial["elapsed"], [40 / 1e9, 40 / 1e9])
        self.assertEqual(trial["outputs"][0], trial["outputs"][1])
        owner["decoder_work"]["tail_steps"] -= 1
        with self.assertRaisesRegex(ValueError, "decoder_work"):
            read()
        owner["decoder_work"]["tail_steps"] += 1
        rows[0]["text"] = "changed"
        write_rows(data / "001.jsonl", rows)
        self.assertEqual(tuning.pair(read(), trial, trial["outputs"][0]),
                         dict(eligible=False, reason="text_or_token_mismatch"))
        for token in (self.plan["origin"]["eos"], 220):
            rows[0]["tokens"] = [token]
            write_rows(data / "001.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "tuning output"):
                read()

    def test_eager_raw_tuning_readback_checks_every_pinned_order_in_both_directions(self):
        _, _, rows = self.eager_record()
        signed = [[i, r["request_id"], r["language"], r["samples"], r["pcm_sha256"]] for i, r in enumerate(rows)]
        decoder = NS(get_added_tokens_decoder=lambda: {}, decode=lambda ids, skip_special_tokens: " ok ")
        root, hashes = self.base / "tuning", {}
        for name in ("forward-1", "reverse-1"):
            raw = root / name
            outputs = raw / "outputs"
            outputs.mkdir(parents=True)
            for filename in ("metadata.json", "loaded.json", "summary.json"):
                emit(raw / filename, {})
            for i in range(2):
                emit(outputs / f"{i:03}.trace.json", {})
                write_rows(outputs / f"{i:03}.jsonl", rows)
            hashes[name] = identity(eager.source_pins(raw, 2))
        choice = dict(tuning_sha256=identity(signed), tuning_clips=2,
                      raw_tuning=dict(owners=2, calls=8, orders=4, source_hashes=hashes))

        def read():
            return verify_text.inspect_tuning(self.plan, decoder, root, choice)

        self.assertEqual(read()["matched"], 8)
        rows[1]["text"] = "altered private answer"
        write_rows(outputs / "001.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "receipt changed"):
            read()
        hashes["reverse-1"] = identity(eager.source_pins(raw, 2))
        result = read()
        self.assertEqual((result["matched"], result["mismatched"]), (7, 1))
        self.assertEqual(result["examples"], [dict(trial=1, order=1, index=1, reason="different_text")])
        self.assertNotIn("private", str(result))
        rows[0]["request_id"] = "other"
        write_rows(outputs / "000.jsonl", rows)
        hashes["reverse-1"] = identity(eager.source_pins(raw, 2))
        with self.assertRaisesRegex(ValueError, "different order"):
            read()

    def test_eager_tuning_plan_and_owner_sequence_are_mandatory(self):
        self.freeze()
        root = self.base / "tuning"
        root.mkdir()
        setup = dict(widths=[1, 2], repeats=1, schema=2)
        emit(root / "plan.json", setup)
        source = root / "selection.json"
        def result(i):
            return dict(start=100*i+1, stop=100*i+99, model_id="m", cache_key="1" if i in (0, 3) else "2",
                        outputs=["x", "x"], elapsed=[100, 100 if i in (0, 3) else 70],
                        binding="fixed", work={}, sources=str(i))
        rows = [result(i) for i in range(4)]
        trials = {"1":tuning.pair(rows[0], rows[3], "x"), "2":tuning.pair(rows[1], rows[2], "x")}
        report = dict(setup, selected="2", trials=trials)
        emit(source, report)
        args = NS(tuning_run=root, selection_sha256=digest(source))
        for name in ("forward-1", "forward-2", "reverse-2", "reverse-1"):
            (root / name).mkdir()
        def read():
            with patch.object(eager, "registered_probe", return_value=()), patch.object(tuning, "trial", side_effect=rows):
                return tuning.confirm(args, self.plan, report, self.plan["clips"])
        self.assertEqual(read()["calls"], 16)
        rows[1]["binding"] = "other"
        with self.assertRaisesRegex(ValueError, "host"):
            read()
        rows[1].update(binding="fixed", start=90)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            read()
        rows[1].update(start=101, elapsed=[100, 200])
        with self.assertRaisesRegex(ValueError, "paired orders"):
            read()
        rows[1] = result(1)
        report["selected"] = "1"
        with self.assertRaisesRegex(ValueError, "decision"):
            read()
        (root / "forward-8").mkdir()
        with self.assertRaisesRegex(ValueError, "trial set"):
            read()

    def test_eager_selection_binds_disjoint_pcm_runtime_and_width(self):
        self.freeze()
        signed = [(j, c["request_id"], c["language"], c["samples"], c["pcm_sha256"])
                  for j, c in enumerate(self.plan["clips"])]
        path = self.base / "selection.json"
        app = ROOT / "app"
        proof = dict(schema=2, scope="offline_eager_batch", device="cpu", app=digest(app/"SHA256SUMS"),
                     model_id=self.args.expect_id, requests=len(signed), samples=sum(s[3] for s in signed),
                     validation_digest=identity(signed), selected="2", trials={"2": dict(cache_key="x")})
        emit(path, proof)
        args = NS(selection=path, selection_sha256=digest(path), tuning_manifest=self.manifest,
                  device="cpu", app=app, batch_size=None)
        with self.assertRaisesRegex(ValueError, "PCM overlap"):
            eager.check_selection(args, self.plan)
        held_out = dict(self.plan, clips=[dict(c, pcm_sha256=str(i)*64) for i, c in enumerate(self.plan["clips"])])
        with patch.dict(sys.modules, {"offline.selection": NS(choose_batch=lambda r: "2")}):
            choice = eager.check_selection(args, held_out)
            self.assertEqual(choice["cache_key"], "x")
            self.assertFalse(choice["pcm_overlap"])
            args.batch_size = "1"
            with self.assertRaisesRegex(ValueError, "conflicting"):
                eager.check_selection(args, held_out)
            args.selection_sha256 = "0"*64
            with self.assertRaisesRegex(ValueError, "trusted"):
                eager.check_selection(args, held_out)

    def test_worker_removes_compatibility_path_before_the_upstream_import(self):
        import subprocess
        cmd = """
import runpy
import sys
from pathlib import Path
source = Path(sys.argv[1])
sys.argv = [str(source), "unused", "unused", "unused", sys.argv[2], ""]
try:
    runpy.run_path(str(source), run_name="__main__")
except ValueError as exc:
    assert "request.json" in str(exc)
    assert "whisper_eval.plan" in sys.modules
    assert "faster_whisper" not in sys.modules
    assert str(source.parents[2] / "app") not in sys.path
else:
    raise ValueError("expected the empty receipt directory to stop the worker")
"""
        subprocess.run([sys.executable, "-IBS", "-c", cmd, ROOT/"tools/whisper_eval/worker.py", self.base],
                       check=True, timeout=30)

    def test_original_worker_honors_a_separate_app_for_bookkeeping_only(self):
        import subprocess
        import shutil

        # No adjacent app exists. Staging tools separately must not force an
        # upstream user to put the compatibility package on PYTHONPATH.
        folder = self.base / "separate/tools"
        shutil.copytree(ROOT / "tools/whisper_eval", folder / "whisper_eval")
        cmd = """
import runpy, sys
from pathlib import Path
source, app = Path(sys.argv[1]), Path(sys.argv[2])
sys.argv = [str(source), "unused", "unused", "unused", sys.argv[3], "", str(app)]
try:
    runpy.run_path(str(source), run_name="__main__")
except ValueError as exc:
    assert "request.json" in str(exc)
    assert "whisper_eval.plan" in sys.modules and "faster_whisper" not in sys.modules
    assert str(app if (app/"core").is_dir() else app.parent) not in sys.path
else:
    raise ValueError("worker ignored missing request")
"""
        subprocess.run([sys.executable, "-IBS", "-c", cmd, folder/"whisper_eval/worker.py", ROOT/"app", self.base],
                       check=True, timeout=30)

    def test_ct_conversion_change(self):
        self.freeze()
        ct = self.base / "ct"
        (ct / "model").mkdir(parents=True)
        for name in plan.CT_FILES:
            (ct / "model" / name).write_bytes(b"test-only")
        pins = plan.ct_pins(ct / "model")
        source = self.plan["origin"]
        source["files"].update({k: pins[k] for k in ("tokenizer.json", "preprocessor_config.json")})
        emit(ct / "lineage.json", dict(schema=plan.SCHEMA, model_id=source["model_id"],
                                        source=source["files"], converted=pins, storage="float16"))
        plan.check_ct(ct, source)
        (ct / "model" / "model.bin").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "changed"):
            plan.check_ct(ct, source)

    def test_original_text_vocabulary_does_not_change_converter_contract(self):
        self.freeze()
        model = self.base / "official"
        model.mkdir()
        for name in ("vocabulary.txt", "config.json", "model.bin", "tokenizer.json"):
            (model / name).write_text("artifact")
        with self.assertRaisesRegex(ValueError, "five"):
            plan.ct_pins(model)
        with self.assertRaisesRegex(ValueError, "80 mel"):
            plan.ct_pins(model, published=True, mels=128)
        self.assertEqual(len(plan.ct_pins(model, published=True, mels=80)), 4)
        (model / "vocabulary.json").write_text("second vocabulary")
        with self.assertRaisesRegex(ValueError, "one vocabulary"):
            plan.ct_pins(model, published=True, mels=80)

    def test_tensor_parity_alone_cannot_replace_tokenizer_or_config(self):
        export = NS(format="ctranslate2-v6", spec=self.card["spec"], dtypes={"F16": 1})
        for name in ("tokenizer.json", "generation_config.json", "preprocessor_config.json"):
            export.metadata = {name: dict(content="other")}
            self.card["files"][name] = "a" * 64
            with patch("models.whisper.registry.plan_import", create=True, return_value=export):
                with self.assertRaisesRegex(ValueError, "metadata differs"):
                    plan.check_tensors(self.card, self.base, self.base)
        export.dtypes = {"F16": 1, "I8": 1}
        with patch("models.whisper.registry.plan_import", create=True, return_value=export):
            with self.assertRaisesRegex(ValueError, "FP16"):
                plan.check_tensors(self.card, self.base, self.base)

    def test_english_bos_recovery_is_specific_to_local_conversion(self):
        spec = dict(multilingual=False, eos=50256, prompts={"en": [50257, 50362]})
        original = dict(bos_token_id=50257, decoder_start_token_id=50257, eos_token_id=50256)
        meta = {"config.json": original, "generation_config.json": original}
        files = {}
        for name, value in meta.items():
            emit(self.base / name, value)
            files[name] = digest(self.base / name)
        card = dict(spec=spec, files=files)
        self.assertIsNone(plan.check_metadata(card, meta))
        implied = {k: dict(v, bos_token_id=50256) for k, v in meta.items()}
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            plan.check_metadata(card, implied)
        note = plan.check_metadata(card, implied, converted=True)
        self.assertEqual(note["prompt_start"], 50257)
        self.assertEqual(implied["config.json"]["bos_token_id"], 50256)
        implied["generation_config.json"]["suppress_tokens"] = [123]
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            plan.check_metadata(card, implied, converted=True)

    def test_padding_is_explicit_and_no_probe_of_absent_lexical_change(self):
        self.freeze(ascend_padding="faster_whisper")
        newer = NS(transcribe=lambda x, feature_padding="waveform": ())
        older = NS(transcribe=lambda x: ())
        self.assertEqual(worker.Inference(newer, self.plan, "ascendvox").padding, "faster_whisper")
        self.assertIsNone(worker.Inference(newer, self.plan, "faster-whisper").padding)
        with self.assertRaisesRegex(ValueError, "feature policy"):
            worker.Inference(older, self.plan, "ascendvox")
        args = NS(plan=self.args.output, index=0, order=0, baseline=self.base, candidate=self.base)
        with self.assertRaisesRegex(ValueError, "greedy waveform"):
            probe.diagnose(args)
        self.plan["ascend_padding"] = "waveform"
        self.assertEqual(worker.Inference(newer, self.plan, "ascendvox").padding, "waveform")
        self.assertIsNone(worker.Inference(older, self.plan, "ascendvox").padding)
        def arm(name):
            return (dict(source="isolated_sdk", failures={}, invocation=dict(tool_sha256="1" * 64),
                         binding=dict(provider=name, device="cpu")), None)
        write_rows(self.base / "order-000.jsonl", [dict(index=0, tokens=[123])])
        with patch.object(plan, "read_plan", return_value=self.plan), patch.object(
                review, "read_arm", side_effect=[arm("faster-whisper"), arm("ascendvox")]):
            with self.assertRaisesRegex(ValueError, "lexical disagreement"):
                probe.diagnose(args)

    def test_api_clock_must_fit_within_task(self):
        self.freeze()
        orders = worker.offline(self.plan, self.manifest, self.base, 1,
                                lambda pcm, lang: dict(error=None, tokens=[432], text="ok"))
        info = dict(evidence=dict(route="WhisperModel.eager"), start_ns=orders[0]["begin_ns"],
                    ready_ns=orders[0]["begin_ns"], stop_ns=orders[-1]["finish_ns"],
                    exit_ns=orders[-1]["finish_ns"], orders=orders)
        result = score.offline(self.plan, self.base, info, score.Finals(self.plan, self.refs))
        self.assertGreater(result["successful_api_p95_ms"], 0)
        path = self.base / "order-000.jsonl"
        rows = list(plan.records(path))
        rows[0]["api_ns"] = rows[0]["elapsed_ns"] + 1
        write_rows(path, rows)
        orders[0]["sha256"] = digest(path)
        with self.assertRaisesRegex(ValueError, "API clock"):
            score.offline(self.plan, self.base, info, score.Finals(self.plan, self.refs))

    def live(self, *, late=False, registered=False, directory=None, run_id="r"):
        if directory is None:
            directory = self.base
            self.freeze(lanes=2, seconds=30, orders=None)
        events = plan.resolve_events(self.plan)
        frames = sum(e[5] for e in events if e[-1])
        traces, finals = [], []
        for i, (due, side, _, _, k, _, first, final) in enumerate(events):
            end = due + (.200 if final else .121 if late and side else .120)
            row = dict(i=i, sent_s=due, end_s=end, nonempty=True, error=None, packed=False, reused=True)
            if final:
                if registered:
                    row.update(errors=0, ref_words=len(self.refs[k]))
                finals.append(dict(i=i, text=" ".join(self.refs[k]), tokens=[200 + k]))
            traces.append(row)
        write_rows(directory / "events.jsonl", traces)
        write_rows(directory / "finals.jsonl", finals)
        def describe(side, first):
            n = sum((side is None or side == e[1]) and e[-2 if first else -1] for e in events)
            over = sum(e[-2] and e[1] == 1 for e in events) if first and late and side != 0 else 0
            return dict(n=n, p95_ms=(121 if over else 120) if first else 200, over=over)
        windows = [dict(start_s=0, side=s, passed=(not late or not s), failed=0,
                        first=describe(s, True), final=describe(s, False)) for s in range(2)]
        span = max(30., max(r["end_s"] for r in traces))
        replay = dict(self.plan["workload"], model_id=self.card["model_id"], simulation=False,
                      inputs_sha256=identity([(r["language"], r["samples"], r["pcm_sha256"]) for r in self.plan["clips"]]),
                      requests=len(events), plan_id=self.plan["plan_id"], run_id=run_id, windows=windows, owner_check="ok",
                      first=describe(None, True), final=describe(None, False), first_nonempty=describe(None, True),
                      first_without_observed_text=0, failures={}, reused=len(events), packed_previews=0,
                      on_time_finals=len(finals), send_lag_p95_ms=0, paired_pass=int(not late), paired_total=1,
                      side_pass=2-int(late), span_seconds=span, timing_pass=not late, eligible_audio_seconds_per_s=frames/RATE/span,
                      trace_sha256=digest(directory / "events.jsonl"), finals_sha256=digest(directory / "finals.jsonl"))
        emit(directory / "replay.json", replay)
        return replay

    def test_exact_series_and_held_out_miss(self):
        self.freeze(lanes=2, seconds=30, orders=None, seed=1217, max_error_percent=10.)
        root = self.base / "sweep"
        args = NS(plan=self.args.output, output=root, lanes=[2, 4], seeds=[1217, 1218])
        self.assertEqual(sweep.build(args)["cells"], 4)
        order = sweep.matrix(root)["cells"]
        self.assertEqual([c["lanes"] for c in order], [2, 4, 4, 2])
        series = []
        for side in ("a", "b"):
            folder = self.base / side
            series.append(folder)
            def fake(args):
                self.plan = plan.read_plan(args.plan)
                run_id = side + "-" + args.output.name
                late = side == "b" and args.output.name == order[2]["key"]
                out = self.sdk(args.output, [])
                replay = self.live(late=late, directory=out, run_id=run_id)
                req = dict(load(out / "request.json"), client_sha256="a" * 64, run_id=run_id)
                result = dict(load(out / "completed.json"), active=0, completed=replay["requests"],
                              request_sha256=identity(req))
                receipt = dict(load(out / "receipt.json"), request_sha256=identity(req),
                               completion_sha256=identity(result), replay_sha256=identity(replay), timing_pass=not late)
                for filename, body in (("request.json", req), ("receipt.json", receipt), ("completed.json", result)):
                    (out / filename).write_bytes(canonical(body))
                return dict(plan_id=self.plan["plan_id"], failed=late)
            with patch("whisper_eval.sweep.run", side_effect=fake):
                result = sweep.execute(NS(sweep=root, app=ROOT / "app", model=self.args.registered, output=folder))
            self.assertEqual(result["completed"], 4)
            self.assertEqual(result["missed"], [order[2]["key"]] if side == "b" else [])
        check = NS(sweep=root, baseline=series[0], candidate=series[1], references=self.labels,
                   output=self.base / "final", hourly_rates=None, currency=None, quality_draws=12)
        result = sweep.evaluate(check)
        self.assertTrue(result["failed"])
        self.assertEqual(result["tested"]["baseline"]["highest_passing_tested_load"], 4)
        self.assertEqual(result["tested"]["candidate"]["highest_passing_tested_load"], 2)
        self.assertEqual(result["tested"]["candidate"]["next_higher_tested_load"], 4)
        report = load(check.output / "sweep-review.json")
        self.assertEqual([r["paired_audit"]["status"] for r in report["cells"]], ["checked"] * 4)
        self.assertEqual(result["quality_confidence_cells"], {"insufficient_evidence": 4})
        self.assertEqual(report["quality_confidence_cells"], result["quality_confidence_cells"])
        per_cell = load(check.output / order[2]["key"] / "comparison.json")["paired_audit"]
        self.assertEqual(per_cell["observation"]["scheduled_seconds"], 30)
        self.assertIsNone(per_cell["observation"]["planned_orders"])
        self.assertFalse(report["stable_capacity_verified"])
        self.assertEqual(report["scope"], "cpu_reference")
        strict_args = NS(**dict(vars(check), output=self.base / "strict", nvidia_comparison=True,
                                hourly_rates=[1., 2.], currency="USD", minimum_billing_s=[60, 80]))
        strict = sweep.evaluate(strict_args)
        self.assertTrue(strict["failed"])
        self.assertIn("short_replay", strict["nvidia_comparison"]["exclusions"])
        self.assertIn("requires_upstream_cuda_sdk", strict["nvidia_comparison"]["exclusions"])
        self.assertEqual(strict["nvidia_comparison"]["tested"], {})
        self.assertEqual(load(strict_args.output / "sweep-review.json")["cells"][0]["candidate"]["cost"][
            "billable_seconds"], 80)
        host_args = NS(**dict(vars(strict_args), output=self.base / "economics",
                              nvidia_comparison=False, nvidia_host_economics=True))
        economic = sweep.evaluate(host_args)
        self.assertTrue(economic["failed"])
        self.assertNotIn("nvidia_comparison", economic)
        self.assertIn("short_replay", economic["nvidia_host_economics"]["exclusions"])
        self.assertEqual(economic["nvidia_host_economics"]["shared_prices_by_load"], [])
        for cell in load(host_args.output / "sweep-review.json")["cells"]:
            self.assertNotIn("nvidia_comparison", cell)
            self.assertTrue(cell["nvidia_host_economics"]["exploratory"])
            self.assertIsNone(cell["nvidia_host_economics"]["price"])
            self.assertNotIn("online_requires_sweep", cell["nvidia_host_economics"]["exclusions"])
        ledger = series[1] / "series.json"
        data = load(ledger)
        data["runs"].pop(2)
        data.pop("digest")
        ledger.write_bytes(canonical(dict(data, digest=identity(data))))
        check.output = self.base / "omitted"
        with self.assertRaises(ValueError):
            sweep.evaluate(check)
        self.assertFalse((check.output / "sweep-review.json").exists())

    def test_reject_mixed_or_interrupted_series(self):
        for lanes, seeds in (([4, 2], [1, 2]), ([2, 3], [1, 2]), ([2, 4], [1, 1]), ([2, 4], [-1, 1])):
            with self.assertRaises(ValueError):
                list(sweep.slots(lanes, seeds))
        self.freeze(lanes=2, seconds=30, orders=None, seed=1, driver="asyncio")
        root = self.base / "sweep"
        sweep.build(NS(plan=self.args.output, output=root, lanes=[2, 4], seeds=[1, 2]))
        out = self.base / "interruption"
        with patch("whisper_eval.sweep.run", side_effect=ValueError("forced interruption")), self.assertRaises(ValueError):
            sweep.execute(NS(sweep=root, app=ROOT / "app", model=self.args.registered, output=out))
        self.assertFalse((out / "series.json").exists())
        self.assertEqual(load(out / "interrupted.json")["key"], "n002-s1")
        meta = root / "sweep.json"
        data = load(meta)
        data.pop("sweep_id")
        data["driver"] = "threads"
        meta.write_bytes(canonical(dict(data, sweep_id=identity(data))))
        with self.assertRaisesRegex(ValueError, "mixed"):
            sweep.matrix(root)

    def test_registered_preflight_and_owner_arguments(self):
        self.freeze(lanes=2, seconds=30, seed=21, orders=None, driver="asyncio")
        grid = self.base / "matrix"
        sweep.build(NS(plan=self.args.output, output=grid, lanes=[2, 4], seeds=[21, 22]))
        out = self.base / "trial"
        out.mkdir()
        args = NS(sweep=grid, registered=self.args.registered, app=ROOT / "app", ports=[20501, 20502],
                  timeout_s=60, manifest=self.manifest, references=self.labels, native_run=self.base / "native",
                  calibration=self.base / "calibration", fallback=False)
        runner = short_sweep.Short(args, sweep.matrix(grid), out)
        owner = runner.command()
        replay = runner.command(runner.sweep["cells"][0], check=True)
        self.assertIn("online", owner)
        self.assertIn("short144", owner)
        self.assertFalse(set(owner) & {"--references", "--manifest", "--native-run"})
        self.assertIn("--plan-only", replay)
        self.assertIn("asyncio", replay)
        self.assertIn("--references", replay)
        native = args.native_run / "outputs/000.jsonl"
        native.parent.mkdir(parents=True)
        native.write_bytes(b"synthetic\n")
        shared = dict(model_id=self.card["model_id"], weights_sha256="a" * 64, graph_key="g", route="W_stage,D")
        live = dict(shared, check="files_only", device_verified=False, calibration="fit")
        first = dict(shared, **self.plan["workload"], check="plan_only", calibration_inputs="fit",
                     inputs_sha256=identity([(c["language"], c["samples"], c["pcm_sha256"]) for c in self.plan["clips"]]),
                     labels_sha256=digest(self.labels), native_sha256=digest(native))
        with patch.object(runner, "invoke", side_effect=(live, dict(first, driver="threads"))):
            with self.assertRaisesRegex(ValueError, "preflight"):
                runner.verify()
        with patch.object(runner, "invoke", side_effect=(live, first)):
            result = runner.verify()
            self.assertEqual(result["checked_cells"], 4)
            self.assertFalse(result["timed"])
            self.assertFalse(result["device_verified"])
        self.assertFalse((out / "series.json").exists())

    def test_unsupported_padding_does_not_get_scored(self):
        self.freeze(ascend_padding="faster_whisper")
        path = self.sdk(self.base / "a", [["one", "你好"]] * 2)
        with self.assertRaisesRegex(ValueError, "front end"):
            review.read_arm(self.plan, path, self.refs)

    def test_accounting_drift_invalidates_an_otherwise_good_window(self):
        replay = self.live(registered=True)
        counts = {k: 0 for k in score.SERVER_COUNTS}
        counts["admitted"] = counts["http_200"] = replay["planned"] + 1
        replay.update(accounting_check="ok", server_counts=counts)
        path = self.base / "replay.json"
        path.write_bytes(canonical(replay))
        with self.assertRaisesRegex(ValueError, "accounting"):
            score.online(self.plan, self.base, dict(replay_sha256=identity(replay)),
                         score.Finals(self.plan, self.refs, words_only=True))
        replay.update(accounting_check="mismatch", timing_pass=False)
        path.write_bytes(canonical(replay))
        result = score.online(self.plan, self.base, dict(replay_sha256=identity(replay)),
                              score.Finals(self.plan, self.refs, words_only=True))
        self.assertFalse(result["timing_pass"])
        self.assertEqual(result["missed_windows"], [])
        self.assertEqual(result["accounting_check"], "mismatch")

    def test_independent_fixed_windows_and_actual_intersection(self):
        replay = self.live(late=True)
        values = score.online(self.plan, self.base, dict(replay_sha256=identity(replay), run_id="r"),
                              score.Finals(self.plan, self.refs))
        self.assertFalse(values["timing_pass"])
        self.assertEqual(values["missed_windows"][0]["side"], 1)
        self.assertEqual(values["final"]["over"], 0)
        self.assertLess(values["valid_eligible_x"], values["eligible_audio_seconds_per_s"])
        self.assertEqual(values["quality_eligible_x"], values["valid_eligible_x"])
        self.assertEqual(score.p95(range(1, 21)), 19)

    def test_http_first_can_pass_before_visible_text_and_drain_is_verified(self):
        replay = self.live(registered=True)
        rows = list(plan.records(self.base / "events.jsonl"))
        starts, delays = {}, []
        for row, (due, side, lane, turn, _, _, first, _) in zip(rows, plan.resolve_events(self.plan)):
            key = side, lane, turn
            if first:
                starts[key] = due
                row["nonempty"] = False
            if row["nonempty"] and key in starts:
                delays.append(score.elapsed_ms(row["end_s"], starts.pop(key)))
        write_rows(self.base / "events.jsonl", rows)
        replay.update(trace_sha256=digest(self.base / "events.jsonl"), first_without_observed_text=len(starts),
                      first_nonempty=score.measured(delays, 120))
        def assess():
            (self.base / "replay.json").write_bytes(canonical(replay))
            return score.online(self.plan, self.base, dict(replay_sha256=identity(replay)),
                                score.Finals(self.plan, self.refs, words_only=True))
        old = assess()
        self.assertTrue(old["timing_pass"])
        self.assertFalse(old["visible_pass"])
        self.assertFalse(old["completion_evidence"])
        self.assertEqual(old["visible_first"]["missing"], len(starts))
        self.assertEqual(len(old["visible_missed_windows"]), 2)
        self.assertIsNone(old["stability"])
        counts = {k: 0 for k in score.SERVER_COUNTS}
        counts["admitted"] = counts["http_200"] = replay["planned"]
        replay.update(accounting_check="ok", server_counts=counts, backend_drain_checked=True)
        checked = assess()
        self.assertTrue(checked["completion_evidence"])
        self.assertTrue(checked["timing_pass"])
        self.assertFalse(checked["visible_pass"])
        policy = dict(self.plan["policy"], max_error_percent=1)
        self.assertFalse(sweep.grade(dict(baseline=checked, policy=policy), "baseline")["passes_joint_limits"])
        self.assertTrue(display.visibility(20, [120]*19, 120)["passed"])
        self.assertIsNone(display.visibility(20, [120]*18, 120)["p95_ms"])

    def test_revised_and_reverted_previews_use_the_last_stable_prefix(self):
        self.freeze(lanes=2, seconds=30, orders=None)
        screen = display.Display(self.plan)
        def emit_prefix(i, wd, ch, lang, count):
            due = 28.9 + i
            event = due, 0, 0, lang, lang, 0, i == 0, i == count-1
            row = dict(end_s=due+.1, error=None, nonempty=bool(wd[0]), words_prefix=wd, chars_prefix=ch)
            screen.add(event, row)
            return row
        # Temporary deletion followed by the original leading unit.
        emit_prefix(0, [1,0,1], [3,0,3], 0, 3)
        emit_prefix(1, [0,0,0], [0,0,0], 0, 3)
        final = emit_prefix(2, [2,0,1], [6,0,3], 0, 3)
        screen.check_final(final, "one two")
        # Whitespace segmentation treats the entire Han sequence as one word.
        emit_prefix(0, [1,0,1], [2,0,2], 1, 2)
        final = emit_prefix(1, [1,0,0], [2,1,1], 1, 2)
        screen.check_final(final, "你好")
        with self.assertRaisesRegex(ValueError, "final text"):
            screen.check_final(final, "你")
        report = screen.summary([(0,0)])
        self.assertTrue(report["visible_pass"])
        items = report["stability"]["groups"]
        self.assertEqual(items["en"]["words"]["first_stable_p95_ms"], 2100.)
        self.assertEqual(items["en"]["words"]["any_revision_percent"], 100.)
        self.assertEqual(items["en"]["words"]["first_preview_changed_percent"], 0.)
        self.assertEqual(items["zh"]["words"]["first_stable_p95_ms"], 1100.)
        self.assertEqual(items["zh"]["chars"]["first_stable_p95_ms"], 100.)
        self.assertEqual(items["zh"]["chars"]["first_preview_retracted_percent"], 50.)
        self.assertEqual(items["overall"]["chars"]["first_preview_retracted_percent"], 20.)

    def test_prefix_rejects_invalid_lcp_or_partial_evidence(self):
        self.freeze(lanes=2, seconds=30, orders=None)
        screen = display.Display(self.plan)
        event = 0., 0, 0, 0, 0, 0, True, False
        row = dict(end_s=.1, error=None, nonempty=True, words_prefix=[1,0,1])
        with self.assertRaisesRegex(ValueError, "partial"):
            screen.add(event, row)
        screen = display.Display(self.plan)
        screen.add(event, dict(row, chars_prefix=[2,0,2]))
        event = 1., 0, 0, 0, 0, 0, False, True
        with self.assertRaisesRegex(ValueError, "impossible"):
            screen.add(event, dict(row, chars_prefix=[2,0,2], end_s=1.1))
        with self.assertRaisesRegex(ValueError, "mixed"):
            screen.add(event, dict(end_s=1.1, error=None, nonempty=False))

    def test_stable_delay_matches_exhaustive_four_step_readback(self):
        for sequence in product(("", "甲", "乙", "甲乙", "甲丙"), repeat=4):
            state = display.Prefix()
            previous = lead = ""
            for i, text in enumerate(sequence):
                lead = lead or text
                state.observe([len(text), len(commonprefix([text, previous])), len(commonprefix([text, lead]))],
                              10 + i, i == 3)
                previous = text
            # Independent definition from the full sequence of displayed strings.
            expected = next((10 + i for i in range(4) if commonprefix(sequence[i:])), None)
            self.assertEqual(expected, state.stable_ms, sequence)
            self.assertEqual(sum(len(a) - len(commonprefix([a, b]))
                                 for a, b in zip(sequence, sequence[1:])), state.removed)

    def character_trace(self):
        import performance_check as pc
        self.freeze(lanes=2, seconds=30, orders=None, metric="mixed", cer_languages=["zh"])
        clips = self.plan["clips"]
        events = plan.resolve_events(self.plan)
        pool = [(c["request_id"], c["language"], c["samples"], None) for c in clips]
        gold = {c["request_id"]: ref for c, ref in zip(clips, self.refs)}
        pairs = [("one two three", (200,)), ("你们", (201,))]
        responses = [(e[0]+.03, e[0], None, pairs[e[4]], True, False) for e in events]
        trace = self.base / "events.jsonl"
        pin = pc.write_events(trace, events, responses, pool, gold)
        stats = pc.metrics(events, responses, pool, 30, None, gold)
        counts = dict.fromkeys(score.SERVER_COUNTS, 0)
        counts.update(admitted=len(events), http_200=len(events))
        replay = dict(self.plan["workload"], **stats, owner_check="ok", trace_sha256=pin,
                      model_id=self.card["model_id"], backend_drain_checked=True, labels=True,
                      accounting_check="ok", server_counts=counts,
                      inputs_sha256=identity([(c["language"], c["samples"], c["pcm_sha256"]) for c in clips]))
        return events, replay, list(plan.records(trace))

    def read_character_trace(self, replay, trace):
        file = self.base / "events.jsonl"
        write_rows(file, trace)
        replay = dict(replay, trace_sha256=digest(file))
        (self.base / "replay.json").write_bytes(canonical(replay))
        data = dict(run_id="test", source="registered_records", evidence={"route":"W_stage,D"},
                    invocation={}, failed=0,
                    replay_sha256=identity(replay))
        return review.summarize(self.plan, self.base, data, self.refs)

    def test_registered_final_characters_keep_anonymous_mixed_evidence(self):
        events, replay, trace = self.character_trace()
        self.assertTrue(replay["character_counts"])
        self.assertEqual(replay["by_language"]["zh"]["reference_chars"], 2)
        self.assertEqual(replay["by_language"]["zh"]["cer_percent"], 50.)
        for event, row in zip(events, trace, strict=True):
            self.assertNotIn("text", row)
            self.assertNotIn("tokens", row)
            if event[-1]:
                self.assertEqual((row["char_errors"], row["ref_chars"]), [(0, 11), (1, 2)][event[4]])
            else:
                self.assertNotIn("char_errors", row)
                self.assertNotIn("ref_chars", row)
        data, finals = self.read_character_trace(replay, trace)
        self.assertTrue(data["completion_evidence"])
        self.assertEqual(data["quality"]["overall"]["mixed"]["percent"], 20.)
        self.assertEqual(data["quality"]["overall"]["cer"]["reference_units"], 13)
        self.assertEqual(data["quality"]["zh"]["wer"]["percent"], 100.)
        self.assertTrue(all(h is None for h in finals.hashes))

    def test_malformed_or_incomplete_character_evidence_fails_closed(self):
        events, replay, rows = self.character_trace()
        final = next(i for i,e in enumerate(events) if e[-1] and not e[4])
        interim = next(i for i,e in enumerate(events) if not e[-1])
        for wrong in (dict(char_errors=-1), dict(char_errors=12), dict(char_errors=False), dict(char_errors=1),
                      dict(ref_chars=12), dict(ref_chars=True), dict(errors=80), dict(ref_words=9)):
            trace = [dict(row) for row in rows]
            trace[final].update(wrong)
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                self.read_character_trace(replay, trace)
        trace = [dict(row) for row in rows]
        trace[final].pop("char_errors")
        with self.assertRaisesRegex(ValueError, "partial or misplaced"):
            self.read_character_trace(replay, trace)
        trace = [dict(row) for row in rows]
        trace[interim].update(ref_chars=11, char_errors=0)
        with self.assertRaisesRegex(ValueError, "partial or misplaced"):
            self.read_character_trace(replay, trace)
        for value in (False, 1, None):
            with self.assertRaisesRegex(ValueError, "character"):
                self.read_character_trace(dict(replay, character_counts=value), rows)
        replay["by_language"]["zh"]["cer_percent"] = 0.
        with self.assertRaisesRegex(ValueError, "character totals"):
            self.read_character_trace(replay, rows)

    def test_word_error_can_be_positive_with_an_exact_character_match(self):
        import performance_check as pc
        events = [(0., 0, 1, j, 0, RATE, True, True) for j in range(4)]
        rows = [(.1, 0., None, (t, ()), True, False) for t in ("你 好", "你 好", "你们")]
        rows.append((.1, 0., "failed", None, True, False))
        pool = [("private", "zh", RATE, None)]
        path = self.base / "characters.jsonl"
        pc.write_events(path, events, rows, pool, {"private": ["你好"]})
        trace = list(plan.records(path))
        self.assertEqual([r["char_errors"] for r in trace[:3]], [0, 0, 1])
        self.assertGreater(trace[0]["errors"], 0)
        self.assertNotIn("char_errors", trace[-1])
        self.assertNotIn("ref_chars", trace[-1])
        self.assertNotIn("private", path.read_text())
        self.assertNotIn("你", path.read_text())
        counts = pc.metrics(events, rows, pool, 30, None, {"private": ["你好"]})
        self.assertAlmostEqual(counts["by_language"]["zh"]["cer_percent"], 100 / 6)
        self.assertFalse(pc.metrics(events, rows, pool, 30, None, {})["character_counts"])

    def test_actual_replay_writer_against_raw_previews(self):
        import performance_check as pc
        if not hasattr(pc, "_prefix_evidence"):
            self.skipTest("older app has no preview diagnostics")
        self.freeze(lanes=2, seconds=30, orders=None)
        choices = ("", "中", "中文", "中华", "Hi!", "hi now", None)
        sequences = [s for s in product(choices, repeat=4) if s[-1] != ""]
        events, replies = [], []
        for turn, texts in enumerate(sequences):
            for i, text in enumerate(texts):
                due = 4 * turn + i
                events.append((due, 0, 0, turn, 0, RATE*(i+1), i == 0, i == 3))
                failure = text is None
                replies.append((due+.1, due, "failed" if failure else None,
                                None if failure else (text, ()), not failure, False))
        view = display.Display(self.plan)
        path = self.base / "prefixes.jsonl"
        self.assertEqual(pc.write_events(path, events, replies, [], {}), digest(path))
        for event, row, raw in zip(events, plan.records(path), replies, strict=True):
            view.add(event, row)
            self.assertNotIn("text", row)
            if event[-1] and not row["error"]:
                view.check_final(row, raw[3][0])
        item = view.summary([(t, 0) for t in range(0, len(events), 30)])["stability"]
        self.assertEqual(item["failed_turns"], sum(None in s for s in sequences))
        for kind in ("chars", "words"):
            result = item["groups"]["overall"][kind]
            delays = []
            erased = retracted = revised = changed = previews = 0
            for texts in sequences:
                if None in texts:
                    continue
                units = [score.words(s) for s in texts]
                if kind == "chars":
                    units = ["".join(u) for u in units]
                delays.append(next(100+i*1000 for i in range(4) if commonprefix(units[i:])))
                if any(units[:-1]):
                    previews += 1
                    lead = next(s for s in units if s)
                    loss = sum(len(a)-len(commonprefix([a, b])) for a, b in zip(units, units[1:]))
                    final = len(lead)-len(commonprefix([lead, units[-1]]))
                    revised += loss > 0
                    changed += final > 0
                    erased += loss
                    retracted += final
            self.assertEqual(result["first_stable_p95_ms"], score.p95(delays))
            self.assertEqual(result["stable_turns"], len(delays))
            self.assertEqual(result["preview_turns"], previews)
            self.assertEqual(result["any_revision_turns"], revised)
            self.assertEqual(result["first_preview_changed_turns"], changed)
            self.assertEqual(result["erased_units"], erased)
            self.assertEqual(result["first_preview_retracted"], retracted)

    def test_conflicting_preaggregated_counts_rejected(self):
        replay = self.live(registered=True)
        replay["windows"][0]["first"]["over"] = 1
        (self.base / "replay.json").write_bytes(canonical(replay))
        with self.assertRaisesRegex(ValueError, "window"):
            score.online(self.plan, self.base, dict(replay_sha256=identity(replay)),
                         score.Finals(self.plan, self.refs, words_only=True))

    def test_trace_omission_and_precision_at_boundary(self):
        replay = self.live()
        self.assertEqual(score.elapsed_ms(30.2, 30), 200)
        rows = list(plan.records(self.base / "events.jsonl"))
        write_rows(self.base / "events.jsonl", rows[:-1])
        replay["trace_sha256"] = digest(self.base / "events.jsonl")
        (self.base / "replay.json").write_bytes(canonical(replay))
        with self.assertRaises(ValueError):
            score.online(self.plan, self.base, dict(replay_sha256=identity(replay), run_id="r"),
                         score.Finals(self.plan, self.refs))

    def owner(self, live):
        """Checked-in data is never treated as proof of a real device."""
        folder = self.base / "service" if live else self.base / "batch"
        folder.mkdir()
        runtime = {"libraries": {"fixture": "synthetic"}}
        b = NS(key=self.card["model_id"], sha="a"*64, ctx=NS(card=self.card), langs=["zh", "en"], denied={12},
               profile="short144" if live else "fast", route="W_stage,D" if live else "DHI",
               data=NS(digest="c"*64, parity=[], warm=[], fc1=[]), plan=dict(graph_key="fake", precision="test"))
        probe = "d" * 64
        cache = runtime_key("whisper", b.plan, runtime)
        stats = dict(parameters={"fc1": {"sha256": "e"*64}})
        cal = identity([cache, stats])
        fit = dict(model_id=b.key, weights_sha256=b.sha, graph_key="fake", profile=b.profile,
                   calibration_key=cal)
        selected = {"profile": b.profile}
        ready = dict(fit, route=b.route, selected=selected, native_ready=True,
                     cache_key=identity([cal, selected]), calibration_inputs=b.data.digest)
        emit(folder / "performance-ready.json", ready)
        emit(folder / "performance-calibration.json", dict(fit, inputs=b.data.digest, runtime_key=cache, **stats))
        emit(folder / "loaded.json", dict(model_id=b.key, device="npu", dtype="float16",
                                          cache_key=cache, probe_sha256=probe))
        emit(folder / "metadata.json", dict(model=b.key, cache_key=cache, runtime=runtime,
                                            execution_plan=dict(b.plan, dtype="float16", device="910B3", engine=b.profile)))
        native = self.base / "native"
        (native / "outputs").mkdir(parents=True)
        emit(native / "summary.json", dict(model=b.key, stopped_cleanly=True, plain_eager=True,
                                           engine="eager", orders=[{}], execution_plan=dict(weights_sha256=b.sha),
                                           bound_model=dict(model_id=b.key, device="cpu", probe_sha256=probe)))
        outputs = [dict(row, index=k, ok=True, eos=True, text=" ".join(self.refs[k]), tokens=[200+k])
                   for k, row in enumerate(self.plan["clips"])]
        write_rows(native / "outputs/000.jsonl", outputs)
        if live:
            emit(folder / "start.json", dict(model=b.sha, model_id=b.key, route=b.route, calibration=b.data.digest))
            emit(folder / "ready.json", dict(run_id="test", registration=ready, state="ready", card="910B3"))
            emit(folder / "exit.json", dict(route=b.route, drained=True, ready=True))
            (folder / "state/session").mkdir(parents=True)
            emit(folder / "state/session/summary.json", dict(run_id="test", state="service_stopped",
                 final_health=dict(run_id="test", state="stopping", queue=0, outstanding=0, registration=ready)))
        else:
            (folder / "outputs").mkdir()
            write_rows(folder / "outputs/000.jsonl", outputs)
            audio = sum(x["samples"] for x in self.plan["clips"]) / RATE
            order = dict(count=2, failed=0, empty=0, begin=2*10**9, finish=3*10**9, valid_audio_s=audio,
                         elapsed_s=1, complete_x=audio, engine807=dict(choice="DHI", order_calls=10,
                         encoder_fc1=dict(calibration=stats["parameters"]["fc1"]["sha256"])))
            emit(folder / "summary.json", dict(model=b.key, weights_sha256=b.sha, stopped_cleanly=True,
                 new_calibration=True, source_calibration=b.data.digest, calibration_key=cal, orders=[order],
                 start_ns=0, ready_ns=10**9, end_ns=4*10**9))
        args = NS(manifest=self.manifest, references=self.labels, registered=self.args.registered,
                  calibration=self.base / "startup", service_run=folder if live else None, native_run=native,
                  run=self.base if live else folder, output=self.base / "dhi-audit", plan=self.args.output)
        if live:
            external = tempfile.TemporaryDirectory()
            self.addCleanup(external.cleanup)
            args.output = Path(external.name) / "short-audit"
        return args, b, ready

    def test_checked_dhi_records_and_negative_readback(self):
        self.freeze(orders=1)
        args, b, _ = self.owner(False)
        with patch("performance_check.registration", return_value=b):
            result = registered.audit(args)
            self.assertEqual(result["recorded_route"], "DHI")
            self.assertFalse(result["device_verified"])
            data, _ = review.read_arm(self.plan, args.output, self.refs)
            self.assertEqual(data["quality"]["overall"]["cer"]["percent"], 0)
            self.assertEqual(data["orders"][0]["cold_x"], data["orders"][0]["valid_audio_s"] / 3)
            args.output = self.base / "dhi-audit-failed"
            path = args.run / "loaded.json"
            path.write_bytes(canonical(dict(load(path), probe_sha256="f"*64)))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                registered.audit(args)
            self.assertFalse((args.output / "audit.json").exists())

    def test_short_audit_matches_owner_and_rejects_simulation(self):
        replay = self.live(registered=True)
        args, b, ready = self.owner(True)
        replay.update(weights_sha256=b.sha, graph_key="fake", route=b.route, calibration_inputs=b.data.digest,
                      unique_inputs=2, native=True, native_sha256=digest(args.native_run/"outputs/000.jsonl"),
                      labels=True, labels_sha256=digest(self.labels), reported_card="910B3",
                      owner=["test", ready["cache_key"], ready["calibration_key"]],
                      by_language={lang: {"wer_percent": 0} for lang in b.langs})
        emit(self.base / "plan.json", dict(model_id=b.key, graph_key="fake"))
        path = self.base / "replay.json"
        path.write_bytes(canonical(replay))
        with patch("performance_check.registration", return_value=b):
            self.assertFalse(registered.audit(args)["failed"])
            data, _ = review.read_arm(self.plan, args.output, self.refs)
            self.assertNotIn("cer", data["quality"]["overall"])
            args.output = args.output.parent / "rejected"
            path.write_bytes(canonical(dict(replay, simulation=True)))
            with self.assertRaisesRegex(ValueError, "owner"):
                registered.audit(args)
            self.assertFalse((args.output / "audit.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
