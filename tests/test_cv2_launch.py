"""Exercise the actual Bash launchers with synthetic manifests and no Docker or device access."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.cosyvoice2 import package, verify
from sdk import cosyvoice2 as sdk
from tools import cv2_optimize

IMAGE = "sha256:" + "a" * 64

# PATH contains only these test programs and explicitly selected local utilities.
# No Docker command can resolve to a real CLI. Keep arguments NUL separated.
DOCKER = r'''#!/bin/bash
set -eu
printf '%s\n' "$1" >> "$CALLS"
case "$1" in
  image)
    [[ "$2" == inspect && "${!#}" == "$IMAGE" ]]
    if [[ "$3" == -f ]]; then printf '%s linux/arm64\n' "$IMAGE"; fi ;;
  build)
    [[ "$2" == --network=none && "$3" == --platform && "$4" == linux/arm64 &&
       "$7" == --iidfile && "$8" == "$TMPDIR"/*/image.id ]]
    printf '%s\n' "$IMAGE" > "$8" ;;
  run) printf '%s\0' "$@" > "$ARGS" ;;
  *) exit 70 ;;
esac
'''

# Use the original entrypoint, including runtime.sha256 verification and both
# exec sites. Map its image-only working directories and CANN setup to fixtures.
ENTRY = r'''
cd() {
    case "$1" in
      /opt/ascendvox) builtin cd "$RUNTIME" ;;
      /tmp/ascendvox-home) builtin cd "$TMPDIR" ;;
      *) exit 71 ;;
    esac
}
mkdir() { [[ "$1" == -p && "$2" == /tmp/ascendvox-home ]]; }
source() {
    [[ "$1" == /usr/local/Ascend/*/set_env.sh ]]
    # Model CANN's optional driver_install_path_param probe with no matching line.
    local optional_driver_path
    optional_driver_path="$(false | true)"
}
. "$0"
'''

# Only the three host filesystem probes change. Mounted paths, checks on
# operator inputs, permissions, allowlists and the whole docker argv stay real.
PROBES = (
    ('[[ -d /usr/local/Ascend/driver ]]', '[[ -d "$HOST/usr/local/Ascend/driver" ]]'),
    ('[[ -c "$node" ]]', '[[ -f "$HOST$node" ]]'),
    ('[[ -f /etc/ascend_install.info ]]', '[[ -f "$HOST/etc/ascend_install.info" ]]'),
)


def manifest(root, *names):
    return package.rows({n: verify.digest(root / n) for n in names})


def arguments(path):
    parts = path.read_bytes().split(b"\0")
    if not parts or parts.pop() != b"":
        raise AssertionError("truncated argument list")
    return [item.decode() for item in parts]


class Launcher(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="launch test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.bin, self.host = self.root / "bin", self.root / "host"
        self.base, self.runtime = self.root / "release", self.root / "runtime"
        self.input, self.model = self.root / "input data", self.root / "model data"
        self.output, self.token = self.root / "results", self.root / "dummy"
        self.calls, self.args, self.app = (self.root / f for f in ("calls", "args", "app"))
        for path in (self.bin, self.host, self.base, self.runtime, self.input, self.model, self.output):
            path.mkdir(mode=0o700)
        self.token.write_bytes(b"synthetic-placeholder")
        self.token.chmod(0o600)
        (self.input / "requests.jsonl").write_text("{}\n")
        for rel in ("usr/local/Ascend/driver", "dev", "etc"):
            (self.host / rel).mkdir(parents=True)
        for node in ("davinci0", "davinci3", "davinci_manager", "devmm_svm", "hisi_hdc"):
            (self.host / "dev" / node).touch()

        self.env = dict(PATH=str(self.bin), HOST=str(self.host), RUNTIME=str(self.runtime),
                        TMPDIR=str(self.root), IMAGE=IMAGE, CALLS=str(self.calls),
                        ARGS=str(self.args), APP=str(self.app))
        for command in ("dirname", "realpath", "stat", "find", "sha256sum", "cat", "mktemp", "rm", "rmdir"):
            (self.bin / command).symlink_to("/usr/bin/" + command)
        scripts = {
            "docker": DOCKER,
            "uname": '#!/bin/bash\nif [[ "$1" == -m ]]; then echo aarch64; else echo Linux; fi\n',
            "id": '#!/bin/bash\ncase "$1" in -u) echo 1001;; -g) echo 1002;; -G) echo 1002 1010;; esac\n',
            "python3.11": '#!/bin/bash\nprintf \'%s\\0\' "$@" > "$APP"\n',
        }
        for command, body in scripts.items():
            script = self.bin / command
            script.write_text(body)
            script.chmod(0o700)
        (self.bin / "python3").symlink_to(sys.executable)
        self.launcher = self.base / "deploy.sh"
        self.entrypoint = self.runtime / "entrypoint.sh"
        for dest in (self.launcher, self.entrypoint, self.base / "verify.py"):
            dest.write_bytes((package.HERE / dest.name).read_bytes())
        (self.runtime / "runtime.sha256").write_bytes(manifest(self.runtime, self.entrypoint.name))
        names = ("deploy.sh", "verify.py", "README.md", "image.json", verify.ARCHIVE,
                 *("licenses/" + name for name in package.LICENSES))
        (self.base / "licenses").mkdir()
        for name in names[2:]:
            (self.base / name).write_bytes(b"fixture")
        info = dict(platform="linux/arm64", config=IMAGE, archive_sha256=verify.digest(self.base / verify.ARCHIVE))
        (self.base / "image.json").write_text(json.dumps(info))
        (self.base / "SHA256SUMS").write_bytes(manifest(self.base, *names))
        self.assertEqual(verify.verify(self.base, image_id=True), IMAGE)

    def invoke(self, script, name, *args):
        return subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", script, name, *args],
                              env=self.env, cwd=self.root, capture_output=True, timeout=10)

    def host_script(self, probes=PROBES):
        # Probe substitutions are counted, reversible and checked against the
        # repository. A script change must not silently test a stale copy.
        script = self.launcher.read_text()
        for old, new in probes:
            self.assertEqual(script.count(old), 1)
            script = script.replace(old, new)
        original = script
        for old, new in reversed(probes):
            self.assertEqual(original.count(new), 1)
            original = original.replace(new, old)
        self.assertEqual(original.encode(), (package.HERE / "deploy.sh").read_bytes())
        return script

    def deploy(self, *args, reject=False):
        self.calls.unlink(missing_ok=True)
        self.args.unlink(missing_ok=True)
        result = self.invoke(self.host_script(), self.launcher, *args)
        self.assertNotIn(b"synthetic-placeholder", result.stdout + result.stderr)
        if reject:
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertTrue(result.stderr)
            self.assertFalse(self.calls.exists(), "invalid options reached Docker")
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = ["image", "image", "run"] if (self.base / "image.json").exists() else ["build", "run"]
        self.assertEqual(self.calls.read_text().splitlines(), expected)
        command = arguments(self.args)
        self.assertEqual(command[0], "run")
        self.assertEqual(command.count(IMAGE), 1)
        boundary = command.index(IMAGE)
        return command[1:boundary], command[boundary+1:]

    def entry(self, args):
        self.app.unlink(missing_ok=True)
        self.assertEqual(self.entrypoint.read_bytes(), (package.HERE / "entrypoint.sh").read_bytes())
        proc = self.invoke(ENTRY, self.entrypoint, *args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        vector = arguments(self.app)
        module = "tools.cv2_optimize" if args[0] == "optimize" else "sdk.cosyvoice2"
        self.assertEqual(vector, ["-B", "-m", module, *(args[1:] if args[0] == "optimize" else args)])
        parser = cv2_optimize.parser() if args[0] == "optimize" else sdk._parser()
        return parser.parse_args(vector[3:])

    def optimize(self, *options, reject=False):
        return self.deploy("optimize", self.model, self.input, self.output, "3", "--", *options, reject=reject)

    def up(self, *options, reject=False):
        return self.deploy("up", self.model, self.input, self.token, "3", "8181", "--", *options, reject=reject)

    def check_flags(self, flags, *, service=False, card="3", port="8181", info=False):
        name = "ascendvox-cv2-" + card + "-" + (port if service else "optimize")
        driver = "/usr/local/Ascend/driver"
        expected = [
            "--rm", "--pull=never", "--platform", "linux/arm64", "--name", name,
            "--user", "1001:1002", "--shm-size=2g", "--stop-timeout", "360",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
            "--tmpfs", "/tmp:rw,exec,nosuid,nodev,mode=1777",
            "--mount", f"type=bind,src={self.model},dst=/model,readonly",
            "--mount", f"type=bind,src={self.input},dst=/voices,readonly",
            "--mount", f"type=bind,src={driver},dst={driver},readonly",
        ]
        if service:
            expected += ["--publish", f"127.0.0.1:{port}:8000",
                         "--mount", f"type=bind,src={self.token},dst=/secrets/token,readonly"]
        else:
            expected += ["--network=none", "--mount", f"type=bind,src={self.output},dst=/out"]
        expected += ["--group-add", "1002", "--group-add", "1010"]
        for name in ("davinci" + card, "davinci_manager", "devmm_svm", "hisi_hdc"):
            expected += ["--device", f"/dev/{name}:/dev/{name}:rw"]
        if info:
            expected += ["--mount", "type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly"]
        self.assertEqual(flags, expected)

    def test_batch_mounts_only_order_file_and_writes_offline_audio(self):
        self.token.unlink()
        jobs = self.root / "list of orders.jsonl"
        jobs.write_text("{}\n")
        (self.input / "voices.json").write_text("{}")
        prefix = ("batch", self.model, self.input, self.output, jobs, "3", "--")
        flags, cmd = self.deploy(*prefix, "--workers", "12", "--price-per-hour", "2.5",
                                 "--reuse-speech-tokens", "--eos-retries", "1", "--max-batch", "8",
                                 "--offline-pipeline")
        self.assertIn("--network=none", flags)
        self.assertNotIn("--publish", flags)
        self.assertIn(f"type=bind,src={jobs},dst=/jobs.jsonl,readonly", flags)
        self.assertIn(f"type=bind,src={self.output},dst=/out", flags)
        settings = self.entry(cmd)
        self.assertEqual((settings.action, settings.workers, settings.price_per_hour), ("batch", 12, 2.5))
        self.assertEqual((settings.requests, settings.output_dir), ("/jobs.jsonl", "/out/audio"))
        self.assertTrue(settings.reuse_speech_tokens and settings.offline_pipeline)
        self.deploy(*prefix, "--studio", reject=True)
        self.deploy(*prefix, "--output-dir", "/other", reject=True)
        _, cmd = self.deploy(*prefix, "--workers", "4", *self.receipts())
        self.assertEqual(self.entry(cmd).optimization, Path("/voices"))

    def test_optimize_default_no_voice_files_no_token_or_listener(self):
        self.token.unlink()
        flags, command = self.deploy("optimize", self.model, self.input, self.output)
        self.check_flags(flags, card="0")
        self.assertEqual(command, ["optimize", "--source", "/model", "--device", "npu:0",
                                   "--requests", "/voices/requests.jsonl", "--output", "/out/optimized"])
        settings = self.entry(command)
        self.assertIsNone(settings.voice_pack or settings.voices or settings.calibration or settings.candidates)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_optimize_manifest_fit_and_candidate_file(self):
        (self.host / "etc/ascend_install.info").touch()
        (self.input / "voices.json").write_text("{}")
        (self.input / "options.json").write_text("[]")
        options = ["--precision", "bf16", "--allow-approximate", "--fit-w8a8", "bf16", "--fit-steps", "12",
                   "--npu-base-format", "--workers", "2", "--warmup", "1", "--repeat", "3",
                   "--buffer-ms", "80", "--timeout", "25", "--max-ttfa-ms", "500", "--min-voice-cosine", ".9",
                   "--input-id", "cv2-" + "b"*64, "--speech-tokenizer-sha256", "a"*64, "--campplus-sha256", "c"*64]
        flags, command = self.optimize(*options)
        self.check_flags(flags, info=True)
        self.assertEqual(command, ["optimize", "--source", "/model", "--voices", "/voices/voices.json",
                                   "--device", "npu:0", "--requests", "/voices/requests.jsonl",
                                   "--output", "/out/optimized", *options, "--candidates", "/voices/options.json"])
        args = self.entry(command)
        self.assertEqual((args.fit_w8a8, args.fit_steps, args.workers, args.npu_base_format), ("bf16", 12, 2, True))

    def test_optimize_pinned_voice_pack_and_existing_calibration(self):
        pack = self.input / "voices.safetensors"
        scales = self.input / "calibration.safetensors"
        pack.write_bytes(b"synthetic voice pack")
        scales.write_bytes(b"synthetic gains")
        pins = ["--voice-pack-sha256", verify.digest(pack)]
        _, cmd = self.optimize(*pins)
        self.assertIsNone(self.entry(cmd).calibration)
        options = [*pins, "--calibration-sha256", verify.digest(scales), "--allow-approximate"]
        self.optimize("--voice-pack-sha256", "f"*63, reject=True)
        self.optimize(*pins, "--calibration-sha256", "f"*63, "--allow-approximate", reject=True)
        flags, command = self.optimize(*options)
        self.check_flags(flags)
        self.assertEqual(command, ["optimize", "--source", "/model", "--voice-pack", "/voices/voices.safetensors",
                                   "--device", "npu:0", "--requests", "/voices/requests.jsonl",
                                   "--output", "/out/optimized", *options, "--calibration",
                                   "/voices/calibration.safetensors"])
        args = self.entry(command)
        self.assertEqual(args.calibration_sha256, verify.digest(scales))
        self.assertEqual(args.voice_pack_sha256, verify.digest(pack))
        self.optimize(*options, "--fit-w8a8", "bf16", reject=True)
        self.optimize("--npu-base-format", reject=True)
        (self.input / "voices.json").write_text("{}")
        self.optimize(*pins, reject=True)

    def receipts(self):
        path = self.input / "optimization.json"
        path.write_text('{"synthetic":true}')
        (self.input / "tuning.json").write_text("{}")
        return ["--optimization-sha256", verify.digest(path)]

    def test_up_uses_receipt_instead_of_autoloading_an_embedded_voice_pack(self):
        pins = self.receipts()
        options = ["--npu-base-format", *pins, "--concurrency", "4", "--queue-size", "8", "--timeout", "45"]
        for packed in (False, True):
            if packed:
                (self.input / "voices.safetensors").write_bytes(b"synthetic pack")
            flags, command = self.up(*options)
            self.check_flags(flags, service=True)
            self.assertEqual(command, ["serve", "--model-dir", "/model", "--optimization", "/voices", "--device",
                                       "npu:0", "--host", "0.0.0.0", "--port", "8000",
                                       "--token-file", "/secrets/token", *options])
            args = self.entry(command)
            self.assertEqual((args.optimization, args.optimization_sha256), (Path("/voices"), pins[1]))
            self.assertIsNone(args.voice_pack or args.voices or args.tuning or args.calibration)
            self.assertTrue(args.npu_base_format)
            self.assertEqual(args.concurrency, 4)

    def test_docker_embedded_speaker_without_voice_files(self):
        speakers = self.model / "spk2info.pt"
        speakers.write_bytes(b"synthetic trained table")
        flags, cmd = self.up("--studio")
        self.check_flags(flags, service=True)
        args = self.entry(cmd)
        self.assertTrue(args.studio)
        self.assertFalse(args.cosyvoice_api or args.voices or args.voice_pack)
        speakers.unlink()
        speakers.symlink_to(self.input / "requests.jsonl")
        self.up("--studio", reject=True)

    def test_docker_quick_graph_reference(self):
        (self.input / "requests.jsonl").write_text("{}")
        _, cmd = self.optimize("--quick", "--graph-reference")
        args = self.entry(cmd)
        self.assertTrue(args.quick and args.graph_reference)

    def test_studio_with_per_request_recordings(self):
        self.up("--studio", reject=True)
        flags, cmd = self.up("--studio", "--cosyvoice-api", "--npu-prompts")
        self.check_flags(flags, service=True)
        args = self.entry(cmd)
        self.assertTrue(args.studio and args.cosyvoice_api and args.npu_prompts)
        self.assertIsNone(args.voice_pack or args.voices)

    def test_up_legacy_paths_preserve_option_lists(self):
        manifest = self.input / "voices.json"
        manifest.write_text("{}")
        flags, cmd = self.deploy("up", self.model, self.input, self.token)
        self.check_flags(flags, service=True, card="0", port="8000")
        self.assertEqual(self.entry(cmd).voices, Path("/voices/voices.json"))
        manifest.unlink()
        path = self.input / "voices.safetensors"
        path.write_bytes(b"pack")
        _, cmd = self.up("--voice-pack-sha256", verify.digest(path), "--profile", "graph",
                         "--flow-graph-frames", "256", "512", "--flow-encoder-graph", "--concurrency", "3",
                         "--max-batch", "3", "--continuous", "--warmup-requests", "/voices/warmup data.jsonl")
        args = self.entry(cmd)
        self.assertEqual(args.voice_pack, Path("/voices/voices.safetensors"))
        self.assertEqual(args.flow_graph_frames, [256, 512])
        self.assertEqual(args.warmup_requests, "/voices/warmup data.jsonl")
        self.assertTrue(args.continuous and args.flow_encoder_graph)

    def test_controlled_values_cannot_be_replaced_by_extra_flags(self):
        for option in ("--device", "--source", "--model-dir", "--voice-pack", "--output", "--requests",
                       "--voices", "--candidates", "--calibration", "--port", "--token-file", "--host",
                       "--publish", "--mount", "--network", "--env", "--entrypoint", "--privileged",
                       "--concurrency", "--optimization", "--fit-steps=8", "--", "unexpected"):
            with self.subTest(option=option):
                self.optimize(option, "override", reject=True)
        self.optimize("--repeat", "2", "--repeat", "3", reject=True)
        self.optimize("--timeout", "--allow-approximate", reject=True)
        self.optimize("--workers", reject=True)
        for tail in (("3", "--"), ("3", "--workers", "2"), ("-1",), ("3,4",)):
            self.deploy("optimize", self.model, self.input, self.output, *tail, reject=True)
        (self.input / "voices.json").write_text("{}")
        for pair in (("--device", "cpu"), ("--token-file", "other"), ("--host", "other"),
                     ("--workers", "2"), ("--optimization", "/other"), ("--allow-approximate",),
                     ("--flow-graph-frames", "text"), ("--port", "80"), ("--network=host",)):
            self.up(*pair, reject=True)

    def test_incorrect_or_conflicting_pin_options(self):
        pins = self.receipts()
        for invalid in ([], ["g"*64], ["f"*63], ["0"*65], ["--npu-base-format"], ["0"*64, *pins]):
            self.up("--optimization-sha256", *invalid, reject=True)
        for extra in (("--tuning", "/voices/tuning.json"), ("--tuning-sha256", "f"*64),
                      ("--voice-pack-sha256", "f"*64), ("--calibration-sha256", "f"*64),
                      ("--profile", "graph"), ("--max-batch", "2"), ("--w8a8",),
                      ("--calibration", "scales"), ("--skip-layers", "0", "1"),
                      ("--continuous",), ("--flow-graph-frames", "256", "512")):
            with self.subTest(conflict=extra[0]):
                self.up(*pins, *extra, reject=True)
        for name in ("optimization.json", "tuning.json"):
            file = self.input / name
            data = file.read_bytes()
            file.unlink()
            self.up(*pins, reject=True)
            file.symlink_to(self.input / "requests.jsonl")
            self.up(*pins, reject=True)
            file.unlink()
            file.write_bytes(data)
        self.optimize(*pins, reject=True)
        self.optimize("--voice-pack-sha256", "f"*64, reject=True)
        self.optimize("--calibration-sha256", "f"*64, "--allow-approximate", reject=True)
        (self.input / "voices.json").write_text("{}")
        self.optimize("--voice-pack-sha256", "f"*64, reject=True)
        for flag in ("--calibration-sha256", "--campplus-sha256", "--speech-tokenizer-sha256"):
            self.optimize(flag, "bad", reject=True)

    def test_input_file_requirements_and_symlinks(self):
        path = self.input / "requests.jsonl"
        path.unlink()
        self.deploy("optimize", self.model, self.input, self.output, reject=True)
        path.symlink_to(self.token)
        self.deploy("optimize", self.model, self.input, self.output, reject=True)
        path.unlink()
        path.write_text("{}\n")
        for name, args in (("options.json", []), ("voices.json", []),
                           ("voices.safetensors", ["--voice-pack-sha256", verify.digest(path)]),
                           ("calibration.safetensors", ["--calibration-sha256", verify.digest(path)])):
            link = self.input / name
            for dest in (path, self.root / "absent"):
                link.symlink_to(dest)
                self.optimize("--allow-approximate", *args, reject=True)
                link.unlink()

    def test_writable_mount_must_be_new_private_and_separate(self):
        def invoke(path):
            self.deploy("optimize", self.model, self.input, path, reject=True)

        for mode in (0o777, 0o750, 0o710, 0o500):
            self.output.chmod(mode)
            invoke(self.output)
        self.output.chmod(0o700)
        (self.output / ".hidden").touch()
        invoke(self.output)
        (self.output / ".hidden").unlink()
        alias = self.root / "symlink"
        alias.symlink_to(self.output, target_is_directory=True)
        for bad in (alias, self.model, self.input, self.base, self.token, self.root / "missing"):
            invoke(bad)
        for path in (self.model / "child", self.input / "child", self.root / "bad,name",
                     self.root / 'bad"name', self.root / "path\nbreak"):
            path.mkdir(mode=0o700)
            invoke(path)
        self.deploy("optimize", self.base, self.input, self.output, reject=True)
        self.deploy("optimize", self.root, self.input, self.output, reject=True)

    def test_owner_check_cannot_be_satisfied_by_mode_alone(self):
        # Exercise the false ownership branch without chown or elevated rights.
        mock_owner = ('-O "$third"', '-O "$HOST/no-such-owner"')
        script = self.host_script((*PROBES, mock_owner))
        proc = self.invoke(script, self.launcher, "optimize", self.model, self.input, self.output)
        self.assertEqual(proc.returncode, 2)
        self.assertIn(b"private writable output", proc.stderr)
        self.assertFalse(self.calls.exists())

    def test_resolved_paths_must_not_silently_select_a_different_source(self):
        # Command substitution strips trailing newlines. Both siblings exist,
        # so a lossy realpath would silently mount the other model or input.
        for i, path in enumerate((self.model, self.input, self.token)):
            sibling = path.with_name(path.name + "\n")
            alias = self.root / ("alias" + str(i))
            if path.is_dir():
                sibling.mkdir()
            else:
                sibling.write_bytes(b"test")
            alias.symlink_to(sibling)
            args = [self.model, self.input, self.output if i < 2 else self.token]
            args[i] = alias
            if i == 2:
                (self.input / "voices.json").write_text("{}")
            self.deploy("optimize" if i < 2 else "up", *args, reject=True)

    def test_hardware_and_package_gates_are_live(self):
        node = self.host / "dev/davinci3"
        node.unlink()
        self.optimize("--workers", "1", reject=True)
        node.touch()
        driver = self.host / "usr/local/Ascend/driver"
        driver.rmdir()
        self.optimize("--workers", "1", reject=True)
        driver.mkdir()
        (self.base / verify.ARCHIVE).write_bytes(b"changed")
        self.optimize("--workers", "1", reject=True)
        (self.runtime / "runtime.sha256").write_bytes(b"0"*64 + b"  entrypoint.sh\n")
        proc = self.invoke(ENTRY, self.entrypoint, "optimize")
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(self.app.exists())

    def test_wheel_package_and_local_dispatch(self):
        # Construct a second input for the real verify.py --wheels branch. The
        # synthetic wheel is never installed, built or sent to any registry.
        self.base = self.root / "wheel package"
        (self.base / "app").mkdir(parents=True)
        (self.base / "wheels").mkdir()
        self.launcher = self.base / "deploy.sh"
        for name in ("verify.py", "deploy.sh", "entrypoint.sh"):
            (self.base / name).write_bytes((package.HERE / name).read_bytes())
        (self.base / "app/__init__.py").write_text("# fixture\n")
        (self.base / "wheels/synthetic.whl").write_bytes(b"synthetic")
        (self.base / "runtime.sha256").write_bytes(manifest(self.base, "entrypoint.sh", "app/__init__.py"))
        (self.base / "wheels.sha256").write_bytes(manifest(self.base, "wheels/synthetic.whl"))
        names = [p.relative_to(self.base).as_posix() for p in self.base.rglob("*") if p.is_file()]
        (self.base / "SHA256SUMS").write_bytes(manifest(self.base, *names))
        verify.verify(self.base, wheels=True)
        flags, cmd = self.deploy("optimize", self.model, self.input, self.output)
        self.check_flags(flags, card="0")
        self.assertEqual(self.entry(cmd).source, Path("/model"))

        # Execute the release verifier unchanged and record only local module
        # dispatch. The local branch must not try to use Docker.
        self.calls.unlink()
        self.env["INTERPRETER"] = sys.executable
        self.env["LOCAL_APP"] = str(self.base / "app")
        shim = self.bin / "python3"
        shim.unlink()
        shim.write_text(r'''#!/bin/bash
set -eu
if [[ "$1" == -I ]]; then exec "$INTERPRETER" "$@"; fi
[[ "$PWD" == "$LOCAL_APP" ]]
printf '%s\0' "$@" > "$APP"
''')
        shim.chmod(0o700)
        for action, expected in (("optimize", ["tools.cv2_optimize"]), ("inspect", ["sdk.cosyvoice2", "inspect"])):
            self.app.unlink(missing_ok=True)
            result = self.invoke(self.host_script(), self.launcher, "local", action, "--help")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(arguments(self.app), ["-B", "-m", *expected, "--help"])
            self.assertFalse(self.calls.exists())


if __name__ == "__main__":
    unittest.main()
