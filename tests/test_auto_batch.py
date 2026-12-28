"""Synthetic Direct receipts. No installation, NPU, external weights or speech required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
import hashlib
import json
import os
import shlex
import runpy
import subprocess
import unittest
import wave

TOOL = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/auto_batch.py"))
MODEL = "lv3-" + "1" * 64


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def read(path):
    return json.loads(path.read_bytes())


class Stub:
    """Capture argv and emit only the portions of each engine receipt used by the selector."""
    def __init__(self, args, case):
        self.a, self.case = args, case
        self.clock = 10 ** 12
        self.routes = []

    def __call__(self, argv, *, stdout, stderr, stdin, start_new_session=False):
        assert not start_new_session  # Only a foreground service starts a separate process group.
        argv = list(map(str, argv))
        assert argv[:3] == ["bash", str(self.a.launcher), "direct"]
        get = lambda flag: argv[argv.index(flag) + 1]
        assert get("--expect-id") == MODEL and get("--registered") == str(self.a.registered)
        if argv[3] == "prepare-short":
            frames = 256 if "--short-frames" in argv else 288
            profile = self.a.out / f"file {frames}"
            profile.write_text(str(frames))
            assert get("--calibration-selection") == "representative"
            stdout.write(json.dumps(dict(ok=True, model_id=MODEL, teacher_rows=4, short_frames=frames,
                             short_profile=str(profile), short_profile_sha256=TOOL["sha"](profile),
                             calibration_selection=dict(method="representative"))).encode())
            return NS(returncode=0)
        route = {"batch": "ordinary", "python": "dhi", "app": "full-graph"}[argv[3]]
        short = "--short-window" in argv
        if short:
            route = ("short-graded" if "--short-profile" not in argv else
                     "short-fitted-256" if "--short-repeat-guard" in argv else "short-fitted")
        if route == "full-graph" and "--decoder-mode" not in argv:
            route = "full-dft"
            assert get("--batch-size") == "auto" and get("--eos-interval") == "4"
        self.routes.append(route)
        if self.case == "failed" and route != "ordinary":
            return NS(returncode=2)
        native = route == "dhi"
        if native:
            assert argv[4:6] == ["--", str(self.a.native_dir / "native_dhi.py")]
            assert Path(get("--calibration-manifest")).is_file()
        if route == "full-graph":
            assert get("--frontend") == "npu-dft" and get("--decoder-mode") == "vector-graph"
            assert get("--encoder-attention") == "fused-graph" and get("--eos-interval") == "4"
        repeats = argv.count("--manifest") if route.startswith("full-") else int(get("--repeat-orders"))
        rows = [json.loads(line) for line in Path(get("--manifest")).read_bytes().splitlines()]
        assert all(Path(row["path"]).is_absolute() for row in rows)
        folder = self.a.out / ("results-" + route) if short else (
            self.a.out / "batch" if route == "ordinary" else Path(get("--run")))
        if native:
            folder = folder / "dhi"
            (folder.parent / "calibration").mkdir(parents=True)
        outputs = folder / "outputs"
        outputs.mkdir(parents=True)
        width = int(get("--short-batch-size")) if short else int(get("--batch-size")) if route == "full-graph" else 4
        n = len(rows)
        widths = {str(width): n // width * repeats}
        if n % width:
            widths[str(n % width)] = repeats
        start = self.clock + 10 ** 8
        ready = start + 10 ** 9
        cursor = ready
        receipt = dict(ok=True, run=str(folder), output=str(outputs / "000.jsonl"), count=n, model_id=MODEL)
        plan = dict(batch_size=width, batch_request="auto", model_id=MODEL, weights_sha256="2"*64,
                    dtype="float16", device="910B3", context=dict(encoder=1500), graphs=dict(decoder_layers=32),
                    eager_frontend="full" if route == "ordinary" else "npu-dft", eos_interval=4,
                    encoder_trial=dict(mode="fused-graph"), decoder_trial=dict(mode="vector-graph"))
        summary = dict(orders=[], model=MODEL, start_ns=start, ready_ns=ready, stopped_cleanly=True,
                       engine="eager", execution_plan=plan, calls=repeats*n, physical_widths=widths,
                       decoder_work=dict(interval=4),
                       encoder_work=dict(graph=dict(replays=widths)), fixed_decoder=dict(failed=False))
        if short:
            pin = get("--short-profile-sha256") if "--short-profile" in argv else None
            frames = 256 if route.endswith("256") else 288
            if pin:
                assert pin == TOOL["sha"](Path(get("--short-profile")))
            plan.update(context=dict(encoder=frames), encoder_trial=dict(mode="short-graph"),
                        short_window=dict(rows=frames, profile_sha256=pin,
                           method="position_fit4_v1" if pin else "graded_5_2_v1"))
            if frames == 256:
                plan["short_repeat_guard"] = "periodic_suffix_20_v1"
                if self.case == "wrong_fit":
                    plan["short_window"]["profile_sha256"] = "e"*64
            receipt.update(short_window=True, short_profile_sha256=pin, batch_size=width, physical_widths=widths)
        if native:
            summary.update(backend="DHI registered 910B3", new_calibration=True, calibration_key="3"*64,
                           weights_sha256="2"*64)
            receipt.update(rows=n, stage="completed", route="DHI", repeat_orders=repeats,
                           calibration_overlap_rows=0, orders=[], weights_sha256="2"*64,
                           calibration_sha256="4"*64, calibration_key="3"*64)
        for j in range(repeats):
            output = outputs / f"{j:03d}.jsonl"
            samples = sum(row["samples"] for row in rows)
            duration = {"ordinary": 4, "full-graph": 2, "full-dft": 3, "dhi": 1,
                        "short-graded": 1.5, "short-fitted": 1, "short-fitted-256": .5}[route]
            # Give the warm challenger an uneven tail to exclude median-based ranking.
            if route == "full-graph" and j == 3:
                duration = 5
            finish = cursor + int(duration * 10 ** 9)
            order = dict(number=j, count=n, begin=cursor, finish=finish, valid_audio_s=samples/16000,
                         elapsed_s=duration, failed=0, empty=0, no_eos=0, all_complete=True,
                         sample_count=samples, success_samples=samples)
            with output.open("w") as stream:
                for i, row in enumerate(rows):
                    r = dict(row, index=i, ok=True, eos=True, error=None, text="pay five", tokens=[4, 5])
                    if i == 0 and route == "full-graph":
                        if self.case == "words":
                            r["text"] = "pay nine"
                        if self.case == "token" or self.case == "drift" and j == 1:
                            r["tokens"] = [4, 9]
                        if self.case == "pcm":
                            r["pcm_sha256"] = "0" * 64
                        if self.case == "empty":
                            r["text"] = " "
                    print(json.dumps(r), file=stream)
            if native:
                order["engine807"] = dict(choice="DHI", order_calls=1)
                receipt["orders"].append(dict(output_sha256=TOOL["sha"](output)))
            if self.case == "clock" and route == "full-graph":
                order["elapsed_s"] = .001
            summary["orders"].append(order)
            cursor = finish
        summary["end_ns" if native else "exit_ns"] = cursor + 10 ** 8
        save(folder / "summary.json", summary)
        if native:
            receipt["summary_sha256"] = TOOL["sha"](folder / "summary.json")
            save(folder.parent / "result.json", receipt)
        if route == "ordinary" or short:
            stdout.write(json.dumps(receipt).encode())
        self.clock = cursor + (10 ** 10 if native else 10 ** 9)
        return NS(returncode=0)


class AutoBatch(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="orders ' and $ ")
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.a = NS(launcher=self.home/"start.sh", registered=self.home/MODEL, expect_id=MODEL,
                    manifest=self.home/"order.jsonl", references=self.home/"labels.jsonl",
                    calibration_manifest=None, native_dir=self.home, native=True,
                    out=self.home/"trial", max_wer=None, max_wer_rise_pp=.5, objective="cold", plan=False)
        self.a.launcher.write_text('printf "%s\\n" "$@"\n')
        (self.home/"native_dhi.py").touch()
        self.order(self.a.manifest, [4800]*10)
        self.refs = [dict(request_id=str(i), reference="pay five", group="A" if not i else "B")
                     for i in range(10)]
        TOOL["write_rows"](self.a.references, self.refs)

    def order(self, path, lengths):
        rows = []
        for i, count in enumerate(lengths):
            audio = self.home / f"{path.stem} {i}.wav"
            raw = bytes([i+1, 0]) + bytes((count-1)*2)
            with wave.open(str(audio), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(raw)
            rows.append(dict(request_id=str(i), path=audio.name, language="en",
                             pcm_sha256=hashlib.sha256(raw).hexdigest()))
        TOOL["write_rows"](path, rows)

    def calibration(self):
        self.a.calibration_manifest = self.home/"fit.jsonl"
        self.order(self.a.calibration_manifest, [32000]*16 + [64001]*20 + [1700]*8)

    def run_case(self, case="ok"):
        self.a.out = self.home / ("trial-" + case)
        stub = Stub(self.a, case)
        with patch("subprocess.run", stub), patch("time.monotonic_ns", lambda: stub.clock):
            result = TOOL["execute"](self.a)
        self.assertNotIn("pay five", json.dumps(result))
        if result["status"] == "selected":
            self.assertEqual(read(self.a.out/"report.json"), result)
            self.assertEqual([x["route"] for x in result["trials"]], stub.routes)
        return result

    def test_short_batch_width_and_profile_bound_to_winner(self):
        width = TOOL["short_width"]
        self.assertEqual([width(171,4,k) for k in ("cold","warm")], [19,32])
        self.assertEqual(width(155,4,"warm"), 31)
        self.a.native, self.a.quick = False, False
        self.a.short_cfg, self.a.geometry = dict(fit=256), dict(decoder_layers=4)
        self.a.short_fit_manifest = self.home/"short-cal.jsonl"
        self.a.manifest = self.home/"short.jsonl"
        self.order(self.a.manifest,[32000]*10)
        self.order(self.a.short_fit_manifest,[33800]*4)
        for objective, case, frames in (("cold","cold",256),("warm","wrong_fit",288)):
            self.a.objective = objective
            result = self.run_case(case)
            selected = result["selection"]
            self.assertEqual(selected["frames"], frames)
            self.assertEqual(selected["profile_sha256"], TOOL["sha"](self.a.out / f"file {frames}"))
            call = subprocess.check_output(["bash",result["launch_file"],self.a.manifest],text=True)
            self.assertIn(selected["profile_sha256"],call)
            self.assertIn("--short-window" if frames==256 else "short-graph",call)
            self.assertEqual("--short-repeat-guard" in call, frames==256)
            if case == "wrong_fit":
                self.assertFalse(result["trials"][-1]["eligible"])

    def test_plan_without_registration_is_read_only(self):
        self.a.plan = True
        self.a.registered = self.a.expect_id = None
        self.calibration()
        with patch("subprocess.run", side_effect=AssertionError):
            report = TOOL["execute"](self.a)
        self.assertEqual((report["status"], report["audio_seconds"]), ("planned", 3.))
        self.assertIn("dhi", report["routes"])
        self.assertFalse(self.a.out.exists())
        self.a.calibration_manifest = self.a.manifest
        self.assertIn("separate", TOOL["execute"](self.a)["skipped"]["dhi"])

    def test_failed_ordinary_diagnoses_only_the_matching_pinned_order(self):
        self.a.out.mkdir()
        clips, _ = TOOL["inspect_order"](self.a.manifest)
        run = self.home/"runs/20261227-180000-batch-abcdefgh"
        run.mkdir(parents=True)
        (self.a.out/"ordinary.log").write_text(f"物理卡 0，运行记录保存在 {run}\n")
        pinned = [{k:v for k,v in row.items() if k!="samples"} for row in clips.values()]
        TOOL["write_rows"](run/"pinned.jsonl",pinned)
        real = runpy.run_path
        def stub(script):
            if Path(script).name=="recover_batch.py":
                return dict(diagnose=lambda path:dict(no_eos=1,retry_candidates=1,details=["private text"]))
            return real(script)
        with patch.dict(os.environ,ASCENDVOX_HOME=str(self.home)), patch("runpy.run_path",stub):
            d = TOOL["failed_ordinary"](self.a,clips)
            self.assertEqual(shlex.split(d["diagnose"]),["bash",str(self.a.launcher),"recover-batch","--batch",str(run)])
            self.assertIn("--retry",shlex.split(d["retry"]))
            self.assertNotIn("private text",json.dumps(d))
            self.assertNotIn("score",d)
            (self.a.out/"labels.jsonl").write_text("{}\n")
            scored = TOOL["failed_ordinary"](self.a,clips)
            self.assertEqual(shlex.split(scored["score"]),shlex.split(d["diagnose"])+[
                "--score",str(self.a.out/"retry"),"--manifest",str(self.a.out/"order.jsonl"),
                "--references",str(self.a.out/"labels.jsonl")])
            self.assertIsNone(TOOL["failed_ordinary"](self.a,dict(reversed(list(clips.items())))))

    def test_cold_and_warm_choose_different_routes_and_launch(self):
        self.calibration()
        cold = self.run_case("cold")
        self.assertEqual(cold["selection"]["route"], "full-graph")
        self.assertAlmostEqual(cold["selection"]["speedup"], 3/4.1)
        self.assertEqual(cold["selection"]["physical_widths"], {"4": 2, "2": 1})
        self.a.objective = "warm"
        warm = self.run_case("warm")
        self.assertEqual(warm["selection"]["route"], "dhi")
        self.assertEqual(warm["selection"]["speedup"], 3.)
        self.assertEqual(warm["trials"][1]["speedup"], 1.)
        self.assertEqual(warm["selection"]["wer_percent"], 0.)
        for report in (cold, warm):
            orders = [str(self.a.manifest)] * (1 if report is cold else 2)
            args = subprocess.check_output(["bash", report["launch_file"], *orders], text=True,
                                           stderr=subprocess.PIPE).splitlines()
            self.assertEqual(args[:2], ["direct", "app"])
            self.assertEqual([args[i+1] for i, key in enumerate(args) if key=="--manifest"], orders)
            self.assertIn("vector-graph" if report is cold else "fast", args)
            self.assertEqual(args[args.index("--expect-id")+1], MODEL)

    def test_explicit_native_never_substitutes_ordinary(self):
        self.calibration()
        self.a.route = "native"
        cold = self.run_case("native")
        self.assertEqual(cold["selection"]["route"], "dhi")
        self.assertEqual(cold["routes"], ["ordinary", "dhi"])
        self.assertEqual(self.run_case("failed")["status"], "review")

    def test_group_limits_and_critical_phrases(self):
        self.a.max_wer_rise_pp = 10  # overall rises 5 pp, small group rises 50 pp
        r = self.run_case("words")
        self.assertEqual((r["selection"]["route"], r["trials"][1]["wer_percent"]), ("ordinary", 5.))
        self.assertIn("groups", r["trials"][1]["reason"])
        original = json.dumps(r)
        self.assertEqual(TOOL["rescore"](r,49.99)["route"],"ordinary")
        self.assertEqual(TOOL["rescore"](r,50)["route"],"full-graph")
        self.assertEqual(TOOL["rescore"](dict(r,max_wer=30),100)["route"],"ordinary")
        self.assertEqual(json.dumps(r), original)
        self.a.max_wer_rise_pp = 100
        self.refs[0]["critical_phrases"] = ["five"]
        self.a.references = self.home / "critical.jsonl"
        TOOL["write_rows"](self.a.references, self.refs)
        self.home.joinpath("trial-words").rename(self.home / "previous")
        r = self.run_case("words")
        self.assertEqual(r["selection"]["route"], "ordinary")
        self.assertEqual(r["trials"][1]["critical_missed"], 1)
        self.assertEqual(TOOL["rescore"](r,100)["route"],"ordinary")
        self.refs[1].update(reference="send nine", critical_phrases=["nine"])
        self.a.references = self.home / "missing.jsonl"
        TOOL["write_rows"](self.a.references, self.refs)
        r = self.run_case("critical")
        self.assertEqual((r["status"], r["selection"], r["launch_file"]), ("review", None, None))

    def test_unlabelled_output_equivalence_and_repeat_failures(self):
        self.a.references = None
        self.a.objective = "warm"
        r = self.run_case()
        self.assertEqual(r["selection"]["route"], "full-graph")
        self.assertIsNone(r["selection"]["wer_percent"])
        with self.assertRaisesRegex(ValueError,"labelled"):
            TOOL["rescore"](r,1)
        for case in ("token", "drift", "pcm", "clock", "failed", "empty"):
            with self.subTest(case=case):
                r = self.run_case(case)
                self.assertEqual(r["selection"]["route"], "ordinary")
                self.assertFalse(r["trials"][1]["eligible"])
        self.a.max_wer = 10
        self.assertEqual(self.run_case("unlabelled")["status"], "ineligible")

    def test_nonstandard_encoder_can_try_device_frontend(self):
        self.a.native, self.a.full_graph = False, False
        r = self.run_case()
        self.assertEqual(r["routes"], ["ordinary", "full-dft"])
        self.assertIn("full-graph", r["skipped"])
        self.assertEqual(r["selection"]["route"], "full-dft")
        args = subprocess.check_output(["bash", r["launch_file"], self.a.manifest], text=True,
                                       stderr=subprocess.PIPE).splitlines()
        self.assertNotIn("--decoder-mode", args)
        self.assertIn("npu-dft", args)

    def test_reject_changed_input_and_duplicate_id(self):
        rows = list(map(json.loads, self.a.manifest.read_bytes().splitlines()))
        for name, change in (("pin", {"pcm_sha256": "0"*64}), ("id", {"request_id": "2"})):
            self.a.manifest = self.home / (name + ".jsonl")
            TOOL["write_rows"](self.a.manifest, [dict(rows[0], **change), *rows[1:]])
            with self.assertRaises(ValueError), patch("subprocess.run", side_effect=AssertionError):
                TOOL["execute"](self.a)
        self.assertFalse(self.a.out.exists())


if __name__ == "__main__":
    unittest.main()
