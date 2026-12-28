"""Exercise an extracted customer kit without a registry, package installer or accelerator."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.cosyvoice2 import client, kit, package, run, snapshot, wheelhouse
from deployment.cosyvoice2.verify import digest, listing
from serving.tts import TTSHTTPServer


class Kit(unittest.TestCase):
    def test_offline_model_preserves_the_pinned_bytes_only(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            model = base / "input"
            model.mkdir()
            data = model / "test.bin"
            data.write_bytes(b"weights")
            card = model / "README.md"
            card.write_bytes(b"origin")
            (model / "other.txt").write_bytes(b"private")
            pins = {data.name: (7, digest(data))}
            archive = base / "bundle.tar"
            with patch.object(snapshot, "FILES", pins), patch.object(snapshot, "README", (6, digest(card))):
                self.assertEqual(snapshot.build(model, archive), digest(archive))
                with tarfile.open(archive) as reader:
                    reader.extractall(base, filter="data")
                root = base / snapshot.BASE
                self.assertEqual([p.name for p in (root / "model").iterdir()], [data.name])
                for name, pin in listing(root / "SHA256SUMS").items():
                    self.assertEqual(digest(root / name), pin)
                self.assertEqual((root / "MODEL-CARD.txt").read_bytes(), card.read_bytes())
                data.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    snapshot.build(model, base / "changed.tar")
                self.assertFalse((base / "changed.tar").exists())

    def test_imported_export_can_feed_tuning_and_reuses_the_checked_inventory(self):
        from tools.cv2_fetch import MODEL_ID
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "export" / "speech.gguf"
            source.parent.mkdir()
            source.touch()
            state = root / "state"
            state.mkdir()
            options = ["run", "--backend", "cpu", "--import-weights", str(source), "--gguf-base-bias",
                       "--tune-for", "west-africa", "--reference", "a.wav"]
            with patch.object(sys, "argv", options):
                args = run.options()
            calls = []
            def prepare(cmd, **kwargs):
                self.assertEqual(kwargs["env"]["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")
                calls.append(cmd)
                row = dict(input_id="1"*64, base=MODEL_ID, format="gguf", components=["llm"], status="identified")
                if "--output" in cmd:
                    self.assertEqual(cmd[cmd.index("--input-id")+1], row["input_id"])
                    self.assertIn("--gguf-base-bias", cmd)
                    cmd[cmd.index("--output")+1].mkdir()
                    row.update(validation="components_reloaded", status="published", model_id="cv2-"+"2"*64)
                elif "--model-dir" not in cmd:
                    self.assertEqual(cmd[cmd.index("--input-id")+1], "cv2-"+"2"*64)
                    row = dict(status="inspected")
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(row).encode())
            with patch.object(run.subprocess, "run", prepare), redirect_stdout(StringIO()):
                model = run.import_weights(args, state, root / "base", None)
                self.assertEqual(model, run.import_weights(args, state, root / "base", None))
            self.assertTrue(model.is_dir())
            self.assertEqual(sum("--output" in cmd for cmd in calls), 1)
            self.assertEqual(calls[-1][calls[-1].index("--source")+1], model)
            self.assertEqual(args.tune_for, "west-africa")

    def test_online_kit_fetches_only_the_pinned_wheel_then_restarts_offline(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            wheel = base / "test_pkg-1.0-py3-none-any.whl"
            wheel.write_bytes(b"pinned payload")
            target = base / "runtime"
            with patch.object(package, "dependencies", return_value={wheel.name: digest(wheel)}):
                pin = package.build(target)
            tar = base / "online.tar.xz"
            self.assertEqual(kit.build(target, tar, expected=pin, online=True), digest(tar))
            with tarfile.open(tar, mode="r:xz") as archive:
                archive.extractall(base, filter="data")
            home = base / kit.BASE
            self.assertFalse((home / "runtime/wheels").exists())
            self.assertTrue((home / "wheelhouse.py").is_file())
            self.assertIn('data-edition="online"', (home / "START.html").read_text("utf-8"))
            with patch.object(run, "ONLINE", True), patch.object(sys, "argv", ["run", "--source", "modelscope"]):
                args = run.options()
                self.assertEqual((args.backend, args.download, args.wheel_source), ("native", True, "china"))
            with patch.object(run, "ONLINE", True), patch.object(sys, "argv", ["run", "--model", str(base)]):
                self.assertFalse(run.options().download)
            lock = home / "runtime/wheels.sha256"
            url = "/simple/test-pkg/"
            seen = []

            def stream(link, timeout):
                seen.append(link)
                if link.endswith(url):
                    data = BytesIO((f'<a href="http://elsewhere.invalid/{wheel.name}">other</a>'
                                    f'<a href="/dist/{wheel.name}#sha256=unused">here</a>').encode())
                    data.geturl = lambda: link
                    return data
                self.assertTrue(link.endswith("/dist/" + wheel.name))
                return BytesIO(b"corrupt" if "huaweicloud" in link else wheel.read_bytes())

            with patch.object(wheelhouse, "fetch", side_effect=stream), redirect_stdout(StringIO()):
                root = wheelhouse.prepare(lock, base, "china")
                self.assertEqual(len(seen), 4)
                self.assertEqual(wheelhouse.prepare(lock, base, "auto"), root)
                self.assertEqual(len(seen), 4)
                self.assertEqual(wheelhouse.prepare(lock, base, "pypi", base), base)
                (base / "extra.whl").touch()
                with self.assertRaisesRegex(ValueError, "exactly"):
                    wheelhouse.prepare(lock, base, "auto", base)
                self.assertEqual(len(seen), 4)

            # Transfer the wheel cache to an independent location. The verifier
            # must read it locally and report the missing model before a launch.
            assets = base / "offline materials"
            (assets / "model").mkdir(parents=True)
            root.rename(assets / root.name)
            verify = ["bash", str(home / "start.sh"), "--verify-assets", str(assets)]
            result = subprocess.run(verify, cwd=base, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("incomplete model layout", result.stderr)
            (assets / root.name / wheel.name).write_bytes(b"damaged during transfer")
            result = subprocess.run(verify, cwd=base, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("mismatched ARM64 wheel", result.stderr)

    def test_installable_layout_and_offline_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            wheel = base / "example-1.0-py3-none-any.whl"
            wheel.write_bytes(b"for export test only")
            target = base / "runtime"
            with patch.object(package, "dependencies", return_value={wheel.name: digest(wheel)}):
                pin = package.build(target, [base])
            tar = base / "customer.tar"
            identity = kit.build(target, tar, expected=pin)
            self.assertEqual(digest(tar), identity)
            with tarfile.open(tar) as archive:
                archive.extractall(base, filter="data")
            home = base / kit.BASE
            for name, expected in listing(home / "SHA256SUMS").items():
                self.assertEqual(digest(home / name), expected)
            for country, value in (("ng", "₦20.05"), ("gh", "GH₵35.50")):
                with patch.object(sys, "argv", ["run.py", "--first-request", str(home / f"examples/{country}.json")]):
                    request = run.first_request(run.options())
                    self.assertIn(value, request["text"])
                    self.assertTrue(request["stream"])
            self.assertTrue((home / "client" / client.FILENAME).is_file())
            spec = json.loads((home / "client/openapi.json").read_bytes())
            self.assertEqual(spec["info"]["version"], client.VERSION)
            preview = spec["paths"]["/v1/tts/preview"]["post"]
            self.assertEqual(preview["operationId"], "previewText")
            self.assertEqual(spec["components"]["schemas"]["Preview"]["required"], ["text"])
            self.assertEqual(set(spec["paths"]["/v1/tts/stream"]), {"post", "get", "delete"})
            form = spec["paths"]["/inference_zero_shot"]["post"]["requestBody"]
            self.assertEqual(form["content"]["multipart/form-data"]["schema"]["required"],
                             ["tts_text", "prompt_wav", "prompt_text"])
            vc = spec["paths"]["/inference_vc"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
            self.assertEqual(set(vc["required"]), {"prompt_wav", "source_wav"})
            self.assertNotIn("tts_text", vc["properties"])
            self.assertIn("bash start.sh --backend", (home / "START.html").read_text())
            self.assertEqual(json.loads((home / "wheels.cdx.json").read_bytes())["components"][0]["name"], "example")
            self.assertEqual((home / "runtime.sha256").read_text().strip(), pin)
            self.assertFalse((home / "image").exists())
            for cmd in (["run.py", "--backend", "cpu", "--state", "../state", "--cli", "batch", "--help"],
                        ["run.py", "--backend", "cpu", "--state", "../state", "--cli", "speak",
                         "--model-dir", "/example", "--mode", "cross_lingual", "--help"],
                        ["client/say.py", "--help"], ["evaluate.py", "capacity", "run", "--help"],
                        ["evaluate.py", "report", "--help"], ["evaluate.py", "prompts", "--help"], ["evaluate.py", "accept", "--help"],
                        ["evaluate.py", "levels", "--help"], ["evaluate.py", "market_values", "--help"]):
                completed = subprocess.run([sys.executable, "-IBS", *cmd], cwd=home,
                                           capture_output=True, check=True, timeout=20)
                self.assertIn(b"usage:", completed.stdout)
            self.assertFalse((base / "state" / "token").exists())
            for cmd in (["--client", "--help"], ["--evaluate", "report", "--help"], ["--verify-model", "--help"]):
                done = subprocess.run(["bash", str(home / "start.sh"), *cmd], cwd=base,
                                      capture_output=True, check=True, timeout=20)
                self.assertIn(b"usage:", done.stdout)
            self.assertTrue((home / "assessment/cv2_report.html").is_file())
            self.assertTrue((home / "assessment/cv2_prompts.html").is_file())
            self.assertEqual(len((home / "examples/ivr.jsonl").read_bytes().splitlines()), 3)
            orders = (home / "examples/batch.jsonl").read_bytes().splitlines()
            self.assertEqual(len(orders), 8)
            regional = [json.loads(row) for row in (home / "examples/markets.jsonl").read_bytes().splitlines()]
            self.assertEqual([row["text_language"] for row in regional], ["en-GH", "en-NG"] * 4)
            self.assertTrue(all(json.loads(line)["stream"] is False for line in orders))
            report = subprocess.run(["bash", str(home / "start.sh"), "--diagnose", "--backend", "cpu",
                                     "--state", base / "unused", "--reference", base / "private-prompt.wav"],
                                    cwd=base, capture_output=True, timeout=30)
            self.assertEqual(report.returncode, 2)
            self.assertIn(b"[FIX] Reference", report.stdout)
            self.assertNotIn(b"private-prompt.wav", report.stdout + report.stderr)
            self.assertFalse((base / "unused").exists())
            self.check_standalone_client(home / "client", base)
            lock = json.loads((home / "assessment/naijavox.lock.json").read_bytes())
            self.assertEqual(set(lock), {"naijavox"})
            subprocess.run([sys.executable, "-IBS", "evaluate.py", "transactions", "traffic",
                            "--voice", "demo", "--output", base / "markets"], cwd=home,
                           capture_output=True, check=True, timeout=20)
            cases = (base / "markets/stream.jsonl").read_bytes().splitlines()
            self.assertEqual(len(cases), 32)
            self.assertTrue(all(json.loads(line)["stream"] for line in cases))

    def check_standalone_client(self, folder, base):
        cmd = [sys.executable, "-IBS", "say.py"]
        preview = subprocess.run([*cmd, "--preview", "--text-language", "en-NG"], cwd=folder,
                                 input=b"NGN 2.5k", capture_output=True, check=True, timeout=8)
        self.assertEqual(preview.stdout.strip(), b"two thousand, five hundred naira")
        result = subprocess.run([*cmd, "--preview-order", "../examples/markets.jsonl"], cwd=folder,
                                capture_output=True, check=True, timeout=8)
        readings = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([r["line"] for r in readings], list(range(1, 9)))
        self.assertIn("the second of March", readings[0]["reading"])
        self.assertIn("two thousand, five hundred naira", readings[1]["reading"])
        class Audio:
            sample_rate = 24000

            def list_available_spks(self):
                return ["demo"]

            def synthesize(self, text, **request):
                if text != "Ama, your refund is GH₵35.50." or request["mode"] != "cross_lingual":
                    raise ValueError
                yield b"\xff\x10" * 2400

        token = base / "test.token"
        token.write_bytes(b"synthetic")
        with TTSHTTPServer(Audio(), port=0, token_file=token) as server:
            thread = Thread(target=server.serve_forever, args=(.02,))
            thread.start()
            try:
                request = base / "first.json"
                request.write_text(json.dumps(dict(voice="demo", mode="cross_lingual", stream=True, text_language="en",
                                                   text="Ama, your refund is GH₵35.50.")))
                with patch.object(sys, "argv", ["run.py", "--first-request", str(request),
                                               "--port", str(server.server_port)]):
                    args = run.options()
                output = StringIO()
                with redirect_stdout(output):
                    run.first_reply(args, token, base, run.first_request(args))
                self.assertNotIn("Ama", output.getvalue())
                self.assertEqual(len(tuple(base.glob("first-*.wav"))), 1)
                order = base / "ready.jsonl"
                line = json.dumps(dict(text="Ama, your refund is GH₵35.50.", voice="demo", mode="cross_lingual",
                                       text_language="en-GH", stream=False))
                order.write_text(line + "\n" + line)
                second = base / "mixed.jsonl"
                second.write_text("{}\n" + line)
                result = subprocess.run([*cmd, "--port", str(server.server_port), "--token-file", token,
                                         "--batch", order, "--batch", second, "--workers", "2",
                                         "--output-dir", base / "job"], cwd=folder, capture_output=True, timeout=15)
                self.assertEqual(result.returncode, 1)
                self.assertIn(b"Saved 3/4", result.stdout)
                job = base / "job"
                report = json.loads((job / "report.json").read_bytes())
                self.assertEqual(report["schema"], "tts-http-batch-v1")
                self.assertEqual([r["frames"] for r in report["rows"]], [2400, 2400, 0, 2400])
                self.assertEqual([b["completed"] for b in json.loads((job / "summary.json").read_bytes())["batches"]],
                                 [2, 1])
                self.assertFalse((job / "audio/000002.wav").exists())
                self.assertNotIn("Ama", (job / "index.html").read_text())
                self.assertTrue((job / "audio/000003.wav").is_file())
                for codec in ("wav", "mulaw"):
                    path = base / ("refund." + codec)
                    subprocess.run([sys.executable, "-IBS", "say.py", "--port", str(server.server_port),
                                    "--output", path, "--token-file", token, "--codec", codec],
                                   input="Ama, your refund is GH₵35.50.\n".encode(), cwd=folder,
                                   capture_output=True, timeout=15, check=True)
            finally:
                server.shutdown()
                thread.join()
        with wave.open(str(base / "refund.wav")) as f:
            self.assertEqual((f.getnframes(), f.getframerate()), (2400, 24000))
        self.assertEqual((base / "refund.mulaw").stat().st_size, 800)

    def test_restart_after_first_reply(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((run.HOST, 0))
            listener.listen(1)
            port = listener.getsockname()[1]
            with self.assertRaisesRegex(ValueError, "free --port"):
                run.check_port(port)
            with socket.create_connection((run.HOST, port), timeout=3) as client:
                peer, _ = listener.accept()
                peer.close()
                self.assertEqual(client.recv(1), b"")
        run.check_port(port)

    def test_start_with_uploaded_references(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            with patch.object(sys, "argv", ["run.py", "--backend", "cpu", "--cosyvoice-api"]):
                args = run.options()
            self.assertTrue(run.start_with_uploads(args))
            cmd, _ = run.command(args, "", base, run.prepare_voice(args, base), base / "token", None)
            self.assertIn("--cosyvoice-api", cmd)
            self.assertIn("--studio", cmd)
            self.assertFalse({"--voice-pack", "--voices"}.intersection(cmd))
            args.once = True
            self.assertRaisesRegex(ValueError, "first reply", run.start_with_uploads, args)

    def test_launch_with_embedded_model_speaker(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            request = base / "welcome.json"
            request.write_text(json.dumps(dict(voice="local", mode="sft", text_language="zh", text="欢迎来电。")))
            with patch.object(sys, "argv", ["run.py", "--backend", "native", "--model-speaker", "local",
                                           "--model", str(base), "--first-request", str(request)]):
                args = run.options()
            cmd, _ = run.command(args, "", base, run.prepare_voice(args, base), base / "token", base / "site")
            self.assertNotIn("--voices", cmd)
            self.assertNotIn("--voice-pack", cmd)
            self.assertEqual(run.first_request(args)["mode"], "sft")
            args.backend = "docker"
            directory = base / "private"
            directory.mkdir()
            args.lexicon = base / "lexicon.json"
            args.lexicon.write_text('{"VoxBay":"Vox Bay"}')
            args.lexicon_sha256 = digest(args.lexicon)
            cmd, _ = run.command(args, "", base, run.prepare_voice(args, directory), base / "token", None)
            self.assertEqual(cmd[2:6], ["up", base, directory, base / "token"])
            self.assertEqual(digest(directory / "lexicon.json"), args.lexicon_sha256)
            self.assertFalse({"--cosyvoice-api", "--voice-pack", "--voices"}.intersection(cmd))
            args.model_speaker = "another"
            self.assertRaisesRegex(ValueError, "speaker", run.first_request, args)

    def test_measure_then_start_same_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder).resolve()
            voices = state / "registry"
            voices.mkdir()
            (voices / "source.wav").write_bytes(b"recording")
            (voices / "unrelated").write_bytes(b"unrelated")
            (voices / "voices.json").write_text(json.dumps({"Ama": {"prompt_wav": "source.wav", "prompt_text": ""}}))
            lexicon = state / "reviewed.json"
            lexicon.write_text('{"VoxBay":"Vox Bay"}')
            model = state / "model"
            for backend in ("installed", "docker"):
                inputs = state / backend
                inputs.mkdir()
                with patch.object(sys, "argv", ["run.py", "--backend", backend, "--voices", str(voices),
                                               "--voice", "Ama", "--card", "2", "--tune-for", "west-africa",
                                               "--tune-int8", "--lexicon", str(lexicon), "--lexicon-sha256",
                                               digest(lexicon)]):
                    args = run.options()
                requests = inputs / "requests.jsonl"
                scope = run.tuning_workload(args, requests)
                self.assertEqual(scope, (8, 4))
                rows = [json.loads(line) for line in requests.read_text().splitlines()]
                self.assertTrue(all(r["voice"] == "Ama" and r["stream"] for r in rows))
                self.assertIn("Accra", rows[0]["text"])
                self.assertIn("Lagos", rows[1]["text"])

                def measure(cmd, **kwargs):
                    self.assertEqual(cmd[cmd.index("--workers") + 1], "4")
                    self.assertIn("--graph-reference", cmd)
                    self.assertIn("--fit-w8a8", cmd)
                    if backend == "docker":
                        self.assertEqual(cmd[2:5], ["optimize", model, inputs])
                        self.assertFalse((inputs / "unrelated").exists())
                        self.assertEqual((inputs / "prompt-0.wav").read_bytes(), b"recording")
                        self.assertEqual(digest(inputs / "lexicon.json"), digest(lexicon))
                        result = cmd[5] / "optimized"
                    else:
                        self.assertIn("npu:2", cmd)
                        self.assertIn(voices / "voices.json", cmd)
                        result = cmd[cmd.index("--output") + 1]
                    result.mkdir()
                    plan = result / "tuning.json"
                    plan.write_text(json.dumps({"policy": {"workers": 4, "stream": True}}))
                    report = result / "optimization.json"
                    report.write_text(json.dumps({"status": "selected", "target": {"precision": "bf16"},
                                                  "npu_base_format": True, "tuning_sha256": digest(plan)}))
                    reply = json.dumps(dict(status="selected", sha256=digest(report)))
                    return subprocess.CompletedProcess(cmd, 0, stdout=b"Loading model...\n" + reply.encode() + b"\n")

                with patch.object(run.subprocess, "run", measure), redirect_stdout(StringIO()):
                    source = run.prepare_voice(args, inputs)
                    optimized = run.tune(args, "", model, source, None, state, inputs, scope)
                cmd, _ = run.command(args, "", model, optimized, state / "token", None)
                self.assertIn(args.optimization_sha256, cmd)
                self.assertIn(args.optimization, cmd)
                self.assertEqual(cmd[cmd.index("--concurrency") + 1], "4")
                self.assertNotIn("--voices", cmd)
                self.assertNotIn("--quick", cmd)

    def test_direct_batch_uses_wavs_without_http_then_restores_offline_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            jobs = base / "jobs.jsonl"
            jobs.write_text(json.dumps(dict(text="Hello.", voice="demo", mode="cross_lingual",
                                            seed=42, stream=False)))
            ref = base / "ref.wav"
            ref.write_bytes(b"recording")
            dest = base / "results"
            argv = ["run.py", "--backend", "installed", "--batch", str(jobs), "--output-dir", str(dest)]
            with patch.object(sys, "argv", argv + ["--reference", str(ref), "--preset", "throughput",
                                                  "--price-per-hour", "4", "--reuse-speech-tokens"]):
                args = run.options()
            voices = run.prepare_voice(args, base)
            cmd, env = run.command(args, "", base / "model", voices, None, None)
            self.assertIn("batch", cmd)
            for key, value in (("--workers", "12"), ("--max-batch", "8"), ("--requests", jobs),
                               ("--output-dir", dest / "audio"), ("--flow-steps", "4")):
                self.assertEqual(cmd[cmd.index(key) + 1], value)
            self.assertIn("--reuse-speech-tokens", cmd)
            self.assertIn("--offline-pipeline", cmd)
            for key in ("--host", "--studio", "--token-file", "--concurrency", "--hift-graph-frames"):
                self.assertNotIn(key, cmd)
            data = dict(schema="tts-offline-v1", completed=2, scheduled=3, failed=1, wall_s=2., audio_s=4., price_per_hour=4.)
            result = subprocess.CompletedProcess(cmd, 1, b"Log\n" + json.dumps(data).encode())
            with patch.object(subprocess, "run", return_value=result), patch.object(run.time, "monotonic", return_value=6.), redirect_stdout(StringIO()):
                self.assertRaisesRegex(RuntimeError, "failed rows", run.generate, cmd, env, args, 1.)
            self.assertEqual(json.loads((dest / "report.json").read_bytes()), data)
            summary = json.loads((dest / "summary.json").read_bytes())
            self.assertEqual((summary["order_s"], summary["elapsed_s"], summary["cost_per_audio_hour"]), (2., 5., 5.))
            self.assertNotIn("/*__ORDER__*/null", (dest / "index.html").read_text())

            with patch.object(sys, "argv", argv + ["--reference", str(ref), "--tune-for", "west-africa"]):
                args = run.options()
            corpus = base / "requests.jsonl"
            self.assertEqual(run.tuning_workload(args, corpus), (8, 4))
            self.assertTrue(all(not json.loads(row)["stream"] for row in corpus.read_bytes().splitlines()))
            plan = base / "tuning.json"
            plan.write_text(json.dumps({"policy": {"workers": 3, "stream": False}}))
            receipt = base / "optimization.json"
            receipt.write_text(json.dumps({"status": "selected", "target": {"precision": "bf16"},
                                           "npu_base_format": True, "tuning_sha256": digest(plan)}))
            with patch.object(sys, "argv", argv + ["--optimization", str(base),
                                                   "--optimization-sha256", digest(receipt)]):
                args = run.options()
            cmd, _ = run.command(args, "", base / "model", run.prepare_voice(args, base), None, None)
            self.assertEqual(cmd.count("--workers"), 1)
            self.assertEqual(cmd[cmd.index("--workers") + 1], "3")
            self.assertNotIn("--concurrency", cmd)
            args.batch = None
            self.assertRaisesRegex(ValueError, "offline plans", run.measured_options, args, base)

    def test_multiple_orders_have_local_line_numbers_and_one_wav_namespace(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            one, two = base / "private-1", base / "private-2"
            one.write_bytes(b'{}\r\n{"partial":true}')
            two.write_bytes(b'{}\n')
            with patch.object(sys, "argv", ["run.py", "--batch", str(one), "--batch", str(two),
                                           "--output-dir", str(base / "result")]):
                args = run.options()
            run.combine_batches(args, base)
            self.assertEqual(args.batch.read_bytes(), b'{}\r\n{"partial":true}\n{}\n')
            report = dict(audio_s=1.5, wall_s=0.7, scheduled=3, sample_rate=24000,
                          rows=[dict(ok=True, frames=24000), dict(ok=False, frames=0),
                                dict(ok=True, frames=12000)])
            run.batch_summary(base, report, 3.5, args.batch_ranges)
            summary = (base / "summary.json").read_text()
            self.assertNotIn("private", summary)
            self.assertEqual(json.loads(summary)["batches"], [
                dict(batch=1, first_index=0, rows=2, completed=1, failed=1, audio_s=1.0),
                dict(batch=2, first_index=2, rows=1, completed=1, failed=0, audio_s=.5)])
            self.assertEqual(one.read_bytes(), b'{}\r\n{"partial":true}')

    def test_measure_a_sample_from_the_real_order(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            path = base / "orders.jsonl"
            data = [dict(voice="demo", text="Order " + str(i), mode="cross_lingual") for i in range(40)]
            path.write_text("".join(json.dumps(x)+"\n" for x in data))
            with patch.object(sys, "argv", ["run.py", "--backend", "native", "--batch", str(path),
                                           "--output-dir", str(base/"out"), "--tune-for", "order",
                                           "--reference", "sample.wav", "--tune-workers", "8"]):
                args = run.options()
            workload = base / "selection.jsonl"
            self.assertEqual(run.tuning_workload(args, workload), (16, 8))
            sample = [json.loads(x) for x in workload.read_bytes().splitlines()]
            self.assertEqual(len(set(r["text"] for r in sample)), 16)
            self.assertTrue(all(not r["stream"] and r["seed"] >= 0 for r in sample))

    def test_tune_for_custom_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder).resolve()
            source = state / "workload"
            with patch.object(sys, "argv", ["run.py", "--backend", "cpu", "--model-speaker", "Kofi",
                                           "--tune-for", str(source)]):
                args = run.options()
            row = dict(text="Hello.", voice="Kofi", seed=42, mode="sft", stream=True)
            source.write_text(json.dumps(row))
            self.assertEqual(run.tuning_workload(args, state / "requests.jsonl"), (1, 1))
            source.write_text(json.dumps(dict(row, stream=False)))
            self.assertRaisesRegex(ValueError, "stream=true", run.tuning_workload, args, state / "offline.jsonl")

    def test_replay_measured_service(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            plan = base / "tuning.json"
            plan.write_text(json.dumps({"policy": {"workers": 2, "stream": True}}))
            report = base / "optimization.json"
            report.write_text(json.dumps({"status": "selected", "target": {"precision": "bf16"},
                                          "npu_base_format": True, "tuning_sha256": digest(plan)}))
            lexicon = base / "lexicon.json"
            lexicon.write_text('{"VoxBay":"Vox Bay"}')
            with patch.object(sys, "argv", ["run.py", "--backend", "installed",
                                           "--optimization", str(base), "--optimization-sha256", digest(report),
                                           "--lexicon", str(lexicon), "--lexicon-sha256", digest(lexicon)]):
                args = run.options()
            inputs = run.prepare_voice(args, base)
            cmd, _ = run.command(args, "", base / "model", inputs, base / "token", None)
            self.assertEqual(cmd[cmd.index("--concurrency") + 1], "2")
            self.assertEqual(cmd[cmd.index("--optimization") + 1], base)
            self.assertEqual(cmd[cmd.index("--lexicon") + 1], lexicon)
            self.assertIn("--npu-base-format", cmd)
            self.assertNotIn("--voice-pack", cmd)
            self.assertNotIn("--profile", cmd)
            args.backend = "docker"
            cmd, _ = run.command(args, "", base / "model", inputs, base / "token", None)
            self.assertEqual(cmd[4], base)
            self.assertNotIn("--optimization", cmd)
            self.assertIn("--optimization-sha256", cmd)
            self.assertIn("--lexicon-sha256", cmd)
            self.assertNotIn("--lexicon", cmd)
            plan.write_text("{}")
            with self.assertRaisesRegex(ValueError, "tuning.json digest"):
                run.command(args, "", base / "model", inputs, base / "token", None)

    def test_one_recording_and_shared_launch_presets(self):
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder).resolve()
            ref = state / "authorised.wav"
            ref.write_bytes(b"placeholder")
            transcript = state / "speech.txt"
            transcript.write_text("Thank you.\n")
            with patch.object(sys, "argv", ["run.py", "--backend", "installed", "--preset", "balanced",
                                           "--reference", str(ref), "--transcript-file", str(transcript)]):
                args = run.options()
            voice = run.prepare_voice(args, state)
            config = json.loads((voice[0] / voice[1]).read_bytes())
            self.assertEqual(config["demo"]["prompt_text"], "Thank you.")
            self.assertEqual((voice[0] / config["demo"]["prompt_wav"]).read_bytes(), ref.read_bytes())
            credential = state / "token"
            with patch("os.environ", {}):
                cmd, env = run.command(args, "", state, voice, credential, None)
            self.assertEqual(cmd[cmd.index("--flow-steps") + 1], "6")
            self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
            self.assertEqual(env["OMP_NUM_THREADS"], "4")
            self.assertIn("--studio", cmd)
            self.assertNotIn("Thank you.", cmd)
            args.preset = "fast"
            fast, _ = run.command(args, "", state, voice, credential, None)
            self.assertEqual(fast[fast.index("--flow-steps") + 1], "4")
            self.assertEqual(fast[fast.index("--flow-schedule") + 1], "multistep")
            self.assertNotIn("--fast-decode", fast)
            self.assertNotIn("--trim-leading-ms", fast)
            args.trim_leading_ms = 750
            args.preset = "throughput"
            args.cosyvoice_api = args.npu_prompts = True
            cmd, _ = run.command(args, "", state, voice, credential, None)
            for flag, value in (("--flow-steps", "4"), ("--max-batch", "8"), ("--concurrency", "8"),
                                ("--precision", "bf16"), ("--flow-batch-size", "4"), ("--trim-leading-ms", "750")):
                self.assertEqual(cmd.count(flag), 1)
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            for flag in ("--fast-decode", "--npu-prompts", "--cosyvoice-api", "--continuous"):
                self.assertIn(flag, cmd)
            self.assertNotIn("--duplex-hops", cmd)
            self.assertEqual(cmd[cmd.index("--first-hop") + 1], "22")
            args.preset = "playback"
            playback, _ = run.command(args, "", state, voice, credential, None)
            expected = cmd.copy()
            expected[expected.index("--first-hop") + 1] = "28"
            expected[expected.index("--hift-graph-frames") + 1] = "56"
            self.assertEqual(playback, expected)
            for active, hops, shapes in ((2, [12, 12, 18, 28], [24, 32, 44, 64]),
                                         (4, [16, 12, 18, 28], [24, 32, 44, 64]),
                                         (6, [22, 18, 28], [44, 64, 108, 208])):
                args.preset = f"duplex-{active}"
                live, _ = run.command(args, "", state, voice, credential, None)
                self.assertEqual(live[live.index("--concurrency") + 1], str(active + 1))
                self.assertEqual(live[live.index("--duplex-first-hop") + 1], str(hops[0]))
                pos = live.index("--duplex-hops")
                self.assertEqual(live[pos+1:pos+len(hops)], list(map(str, hops[1:])))
                pos = live.index("--hift-graph-frames")
                self.assertEqual(live[pos+1:pos+5], list(map(str, shapes)))
            args.preset = "duplex"
            live, _ = run.command(args, "", state, voice, credential, None)
            self.assertEqual(live[live.index("--max-batch") + 1], "8")
            self.assertEqual(live[live.index("--concurrency") + 1], "9")
            self.assertEqual(live[live.index("--first-hop") + 1], "22")
            self.assertEqual(live[live.index("--duplex-first-hop") + 1], "32")
            index = live.index("--duplex-hops")
            self.assertEqual(live[index+1:index+3], ["18", "28"])
            index = live.index("--hift-graph-frames")
            self.assertEqual(live[index+1:index+5], ["44", "64", "108", "208"])
            args.preset = "duplex-10"
            ten, _ = run.command(args, "", state, voice, credential, None)
            for flag, value in (("--max-batch", "8"), ("--concurrency", "11"), ("--first-hop", "22"),
                                ("--duplex-first-hop", "40"), ("--flow-steps", "4")):
                self.assertEqual(ten[ten.index(flag) + 1], value)
            index = ten.index("--duplex-hops")
            self.assertEqual(ten[index+1:index+5], ["28", "36", "36", "--flow-steps"])
            index = ten.index("--hift-graph-frames")
            self.assertEqual(ten[index+1:index+5], ["64", "80", "108", "208"])
            args.preset = "duplex-12"
            twelve, _ = run.command(args, "", state, voice, credential, None)
            self.assertEqual(twelve[twelve.index("--concurrency") + 1], "13")
            start = twelve.index("--hift-graph-frames") + 1
            self.assertEqual(twelve[start:start+4], ["44", "64", "80", "108"])
            start = twelve.index("--duplex-hops") + 1
            self.assertEqual(twelve[start:start+3], ["28", "36", "36"])
            args.cosyvoice_api = args.npu_prompts = False
            args.backend, args.preset = "arm-cpu", "standard"
            cmd, env = run.command(args, "", state, voice, credential, state / "site")
            self.assertEqual(cmd[cmd.index("--device") + 1], "cpu")
            self.assertEqual(env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")
            self.assertNotIn("--npu-base-format", cmd)
            self.assertEqual(run.with_cann(cmd, args), cmd)


if __name__ == "__main__":
    unittest.main()
