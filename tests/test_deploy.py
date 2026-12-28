"""Docker launcher argument boundaries and live loopback readiness, without a daemon."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"app"))
import service_health as health
sys.path.insert(0, str(ROOT/"tools"))
import verify_release


@contextmanager
def replies():
    routes, seen = {}, []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            port = self.server.server_port
            seen.append((port, self.path, self.headers["Host"]))
            code, value = routes[port]
            data = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=UTF-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    servers = []
    threads = []
    try:
        for _ in range(2):
            s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            servers.append(s)
            t = threading.Thread(target=s.serve_forever, args=(.02,), daemon=True)
            t.start()
            threads.append(t)
        yield [s.server_port for s in servers], routes, seen
    finally:
        for s in servers:
            s.shutdown()
            s.server_close()
        for t in threads:
            t.join(2)


class Health(unittest.TestCase):
    def test_general(self):
        with replies() as (ports, routes, seen):
            for mode in ("F0", "eager"):
                ready = dict(mode=mode, languages=["zh", "en"], pid=os.getpid(), ports=ports)
                if mode == "eager":
                    ready["execution_plan"] = dict(engine="eager")
                for i, port in enumerate(ports):
                    routes[port] = 200, dict(ready, ready=True, max_samples=480000, lane="shared" if mode=="eager" else i)
                self.assertEqual(health.check(ready), ports)
                self.assertEqual(seen[-2:], [(p, "/healthz", f"127.0.0.1:{p}") for p in ports])
                right = ports[1]
                reply = routes[right][1]
                for key, bad in (("pid", 0), ("lane", True), ("ready", 1), ("languages", ["ja"]),
                                 ("max_samples", 0), ("mode", None)):
                    with self.subTest(key=key, mode=mode), self.assertRaises(ValueError):
                        routes[right] = 200, dict(reply, **{key:bad})
                        health.check(ready)
                for status, data in ((503, reply), (200, b'{}'), (200, b'{"ready":true,"ready":true}'), (200, b"")):
                    with self.assertRaises(ValueError):
                        routes[right] = status, data
                        health.check(ready)
            for pair in ([], [ports[0]]*2, [ports[0], False], [1, 70000], [0, 55], "12"):
                with self.assertRaises(ValueError):
                    health.check(dict(ready, ports=pair))

    def test_short(self):
        with replies() as (ports, routes, seen):
            ready = dict(ports812=ports, model="lv3-x", state="ready", run_id="serve-"+"2"*32, route812="W_stage,D")
            for p in ports:
                routes[p] = 200, dict(ready)
            self.assertEqual(health.check(ready), ports)
            self.assertEqual(seen, [(p, "/readyz", f"127.0.0.1:{p}") for p in ports])
            for key, bad in (("state", "warming"), ("model", "other"), ("run_id", "serve-"+"a"*32),
                             ("route812", "W_flow,A"), ("ports812", ports[::-1])):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    routes[ports[0]] = 200, dict(ready, **{key:bad})
                    health.check(ready)
            with self.assertRaises(ValueError):
                health.check(dict(ready, ports=ports))


@unittest.skipUnless(os.name=="posix" and shutil.which("bash") and shutil.which("realpath"), "need POSIX bash")
class Deploy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="host mounts ")
        self.addCleanup(tmp.cleanup)
        p = self.p = Path(tmp.name)
        self.shell = p/"deploy.sh"
        self.shell.write_bytes((ROOT/"deployment/image/deploy-template.sh").read_bytes())
        self.env = dict(PATH=str(p)+os.pathsep+os.environ["PATH"], CAPTURE=str(p/"args"), ASR_READY_SECONDS="5")
        self.mock("uname", 'if [[ "$1" == -m ]];then echo aarch64;else echo Linux;fi')
        self.mock("id", 'echo "${HOST_UID:-0}"')
        self.mock("fuser", 'exit 77')
        self.mock("timeout", """
printf '%s\\0' timeout "$@" >>"$CAPTURE"
printf '\\n' >>"$CAPTURE"
echo 'private process details' >&2
exit "${FUSER_RC:-0}"
""")
        self.mock("docker", """
printf '%s\\0' "$@" >>"$CAPTURE"
printf '\\n' >>"$CAPTURE"
case "$1 $2" in
    "image inspect") echo 'sha256:__IMAGE_ID__' ;;
    "container ls")
        if [[ -n "$BUSY" ]];then echo ascendvox-card-0;fi
        if [[ -n "$DENIED" ]];then exit 1;fi ;;
    "container inspect")
        if [[ "$4" == *State.Running* ]];then echo true
        elif [[ "$4" == *State.Status* ]];then echo "${STATUS:-running}"
        elif [[ "$4" == *ascendvox.task* ]];then echo "${TASK-up}"
        elif [[ "$4" == *ascendvox.run* ]];then echo "${RUN_LABEL-up-card-0-20261225T020000Z-7}"
        else printf '%064d sha256:__IMAGE_ID__\\n' 5;fi ;;
    "run "*) if [[ -n "$BAD_ID" ]];then echo bad;else printf '%064d\\n' 5;fi ;;
    "exec "*)
        if [[ -n "$REFUSE" ]];then exit 1;fi
        echo "${HEALTH-Loopback ports [1234, 5678]}" ;;
esac
""")

    def mock(self, name, script):
        path = self.p/name
        path.write_text("#!/bin/bash\n"+script+"\n")
        path.chmod(0o700)

    def cli(self, *args, ok=True, **env):
        cap = self.p/"args"
        cap.write_text("")
        r = subprocess.run(["bash", self.shell, *args], env=dict(self.env, **env),
                           capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode == 0, ok, (r.stdout, r.stderr))
        self.stdout = r.stdout
        self.stderr = r.stderr
        return [line.split("\0")[:-1] for line in cap.read_text().splitlines()]

    def test_probe_tuning_and_prompt(self):
        for sub in (["probe","--source","/models/tiny"], ["tune-batch","--device","cpu"],
                    ["transcribe","--device=cpu"], ["fetch","tiny","--check"], ["doctor","--resources"]):
            run = self.cli(*sub)[-1]
            self.assertEqual(run[0], "run")
            self.assertIn("TORCH_DEVICE_BACKEND_AUTOLOAD=0", run)
            self.assertIn("ASCENDVOX_CPU_ONLY=1", run)
            self.assertEqual(run[run.index("--network")+1], "none")
            self.assertIn("type=bind,src="+str(self.p/"models")+",dst=/models,readonly", run)
            self.assertEqual(run[-len(sub):], sub)
        # CPU as ordinary text must not remove a required device.
        calls = self.cli("transcribe","--initial-prompt","cpu",BUSY="yes",ok=False)
        self.assertEqual(calls[-1][:2], ["container", "ls"])
        self.assertNotIn("run", [r[0] for r in calls])

    def test_card_reservation_keeps_owners_and_process_details_private(self):
        for arg in (dict(ASR_CARD="00"), dict(ASR_CARD="-1"), dict(ASR_REQUIRE_IDLE="2")):
            self.assertEqual(self.cli("doctor", "--npu", ok=False, **arg), [])
        for arg in (dict(BUSY="1"), dict(DENIED="1"), dict(ASR_REQUIRE_IDLE="1", HOST_UID="1")):
            calls = self.cli("doctor", "--npu", ASR_CARD="4", ok=False, **arg)
            self.assertIn("name=^/ascendvox-card-4$", calls[-1])
            self.assertFalse(any(r[0] in ("run", "stop", "timeout") for r in calls))
        for code in ("0", "1", "124"):
            calls = self.cli("doctor", "--npu", ASR_CARD="4", ASR_REQUIRE_IDLE="1", FUSER_RC=code, ok=False)
            self.assertEqual(calls[-1], ["timeout", "5", "fuser", "/dev/davinci4"])
            self.assertNotIn("private process details", self.stderr)
            self.assertFalse(any(r[0] in ("run", "stop") for r in calls))
        for args in (["doctor", "--help", "--npu"], ["up", "--help"], ["online", "--check"],
                     ["online", "--help"], ["replay-registered", "--help"]):
            calls = self.cli(*args, ASR_DETACH="1", ASR_REQUIRE_IDLE="1")
            self.assertFalse(any(r[0] in ("container", "timeout") for r in calls))
            run = calls[-1]
            self.assertEqual(run[run.index("--network")+1], "none")
            self.assertIn("ASCENDVOX_CPU_ONLY=1", run)
            self.assertNotIn("-d", run)

    def test_control_checks_managed_service_and_live_owner(self):
        for task in ("offline", "unknown", "python", "doctor"):
            for subcommand in ("stop", "status"):
                calls = self.cli(subcommand, TASK=task, ok=False)
                self.assertFalse(any(r[0] in ("exec", "stop", "logs") for r in calls))
        for opt in (dict(RUN_LABEL="up-card-1-20261225T020000Z-7"),dict(RUN_LABEL=""),
                    dict(STATUS="exited"),dict(TASK="online",RUN_LABEL="../logs")):
            calls = self.cli("status",ok=False,**opt)
            self.assertFalse(any(r[0] in ("exec", "stop", "logs") for r in calls))
        for reply in ("", "ok", "Loopback ports [9, 9]", "Loopback ports [1, 70000]"):
            self.assertEqual(self.cli("status", HEALTH=reply, ok=False)[-1][0], "exec")
        self.assertEqual(self.cli("status", TASK="")[-1][0], "exec")
        run = self.cli("online","--device=cpu","--run","/state/my/serve-02",ASR_DETACH="1")[-1]
        self.assertIn("io.ascendvox.task=online", run)
        self.assertIn("io.ascendvox.run=my/serve-02", run)
        self.assertIn("-d", run)
        probe = self.cli("status",TASK="online",RUN_LABEL="my/serve-02")[-1]
        self.assertEqual(probe[-1], "/state/my/serve-02/ready.json")
        calls = self.cli("up","--device","cpu",BAD_ID="1",ok=False)
        self.assertFalse(any(r[0] in ("exec","stop")for r in calls))
        self.assertNotIn("READY ",self.stdout)

    def test_public_download_excludes_customer_inventory(self):
        run = self.cli("fetch","tiny","--download")[-1]
        self.assertEqual(run[run.index("--network")+1], "bridge")
        self.assertEqual(run.count("--mount"), 1)
        self.assertIn("type=bind,src="+str(self.p/"state/sources")+",dst=/state/sources", run)
        self.assertIn("--read-only", run)
        self.assertNotIn("--device", run)
        for mode in ("--check","--help"):
            self.assertNotIn("run",[r[0]for r in self.cli("fetch","tiny","--download",mode,ok=False)])
        for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","ASCENDVOX_OFFLINE"):
            self.assertNotIn("run", [r[0] for r in self.cli("fetch","tiny","--download",ok=False, **{k:"yes"})])
        root = self.p/"state"
        (root/"sources").rmdir()
        (root/"sources").symlink_to(self.p/"data")
        self.assertNotIn("run", [r[0] for r in self.cli("fetch","tiny","--download",ok=False)])

    def test_nested_directories(self):
        for path in (self.p, self.p/"models/child", self.p/"data"):
            with self.subTest(path=path):
                calls = self.cli("probe", ok=False, ASR_STATE=str(path))
                self.assertNotIn("run", [r[0] for r in calls])

    def test_up_requires_both_listeners(self):
        calls = self.cli("up","--device","cpu")
        self.assertIn("READY ", self.stdout)
        probe = calls[-1]
        self.assertEqual(probe[:5], ["exec", "5".zfill(64), "python", "-IBS", "/opt/whisper/app/service_health.py"])
        self.assertTrue(probe[-1].endswith("/ready.json"))
        run = next(c for c in calls if c[0]=="run")
        self.assertIn("io.ascendvox.run="+Path(probe[-1]).parent.name, run)
        self.assertEqual(self.cli("status")[-1][:5], probe[:5])
        calls = self.cli("up","--device=cpu", REFUSE="yes", ASR_READY_SECONDS="1", ok=False)
        self.assertNotIn("READY ", self.stdout)
        self.assertEqual(calls[-1], ["stop","--time","180","5".zfill(64)])
        self.assertEqual(self.cli("stop")[-1], calls[-1])


@unittest.skipUnless(os.name == "posix" and shutil.which("bash") and shutil.which("sha256sum"), "need Linux utilities")
class Acceptance(unittest.TestCase):
    """Run the production verification shell with inert host and container command fixtures."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="container checks ")
        self.addCleanup(tmp.cleanup)
        p = self.root = Path(tmp.name)
        (p / "examples").mkdir()
        for key in verify_release.ARTIFACTS:
            (p / key).write_bytes(b"placeholder")
        shutil.copyfile(ROOT / "tools/verify_container.sh", p / "verify_container.sh")
        fake = p / "docker"
        fake.write_text(r'''#!/bin/bash
set -eu
[[ "$1 $2" == "image inspect" && "$5" == "$IMAGE" ]]
echo "$IMAGE linux/arm64 ${LAYERS:-8}"
''')
        fake.chmod(0o700)
        (p / "deploy.sh").write_text(r'''#!/bin/bash
set -eu
echo "$1" >>"$CAPTURE"
if [[ "$1" == load ]]; then echo "loaded"; echo "$IMAGE"; exit 0; fi
for x in "$ASR_MODELS" "$ASR_DATA" "$ASR_STATE"; do
    [[ "$x" != "$PRIVATE" && "$x" == "$TMPDIR/"* ]]
    mkdir -p -- "$x"
done
case "$1" in
    doctor)
        message='{"ok": true,"cpu":"aarch64","system":"linux","python":"3.11.14","stack":{"torch":"2.9.0","torch-npu":"2.9.0"},"tools":{"gcc":true},"cann":"fixture","resources":{"cpu":1},"npu":{"device":"npu","card":"910B3","torch_npu":"2.9.0","total_bytes":1000}}'
        echo "driver ready"
        if [[ "$2" == --npu ]]; then
            echo npu-probe >>"$CAPTURE"
            if [[ "$BAD" == npu ]]; then message=${message/910B3/910B1}; fi
        fi
        if [[ "$BAD" == target ]]; then message=${message/aarch64/x86_64}; fi
        if [[ "$BAD" == duplicate ]]; then echo "$message"; fi
        echo "$message"
        echo "done"
        ;;
    python)
        shift
        if [[ "$2" == *DOCTOR_RECEIPT_OK* ]]; then exec "$PY" -IBS "$@"; fi
        [[ "$2" == *WhisperForConditionalGeneration* && "$3" == --device=cpu ]]
        echo 'SDK_READY {"av":"test"}'
        if [[ "$BAD" != sdk ]]; then echo 'TORCH_CPU_OK 2.9.0'; fi
        if [[ "$BAD" == failed ]]; then exit 7; fi
        ;;
    *)
        if [[ "$BAD" != cli ]]; then
            echo 'tiny.en --source --validation-manifest --fast-run --native-run --registered --calibration --manifest --registry --profile'
        fi
        ;;
esac
''')
        listing = p / "SHA256SUMS"
        listing.write_text("".join(sha256((p / k).read_bytes()).hexdigest() + "  " + k + "\n"
                                   for k in sorted(verify_release.ARTIFACTS)))
        self.env = dict(PATH=str(p)+os.pathsep+os.environ["PATH"], IMAGE="sha256:"+"1"*64,
                        ASR_RELEASE_SHA256=sha256(listing.read_bytes()).hexdigest(), BAD="", PY=sys.executable,
                        CAPTURE=str(p/"capture"), TMPDIR=str(p), ASR_MODELS="customer", ASR_DATA="customer",
                        ASR_STATE="customer", PRIVATE="customer")

    def cli(self, *args, **env):
        (self.root / "capture").write_text("")
        result = subprocess.run(["bash", self.root / "verify_container.sh", *args], cwd=self.root,
                                env=dict(self.env, **env), capture_output=True, text=True, timeout=20)
        self.called = (self.root / "capture").read_text().splitlines()
        return result

    def test_empty_mounts_and_optional_device_receipt(self):
        for opts in ((), ("--npu",)):
            trial = self.cli(*opts)
            self.assertEqual(trial.returncode, 0, trial.stderr)
            self.assertIn("RELEASE_DIGEST_CHECKED", trial.stdout)
            self.assertIn("CONTAINER_CPU_PASS", trial.stdout)
            self.assertEqual("npu-probe" in self.called, bool(opts))
            self.assertEqual("CONTAINER_NPU_PROBE_PASS" in trial.stdout, bool(opts))

    def test_failure_reports_stage_and_never_claims_npu(self):
        for fault, stage in (("target","target"), ("duplicate","target"), ("cli","cli"), ("sdk","sdk"),
                             ("failed","sdk"), ("image","image"), ("npu","npu")):
            with self.subTest(fault=fault):
                trial = self.cli("--npu", BAD=fault, LAYERS="7" if fault=="image" else "8")
                self.assertNotEqual(trial.returncode, 0)
                self.assertIn("stage="+stage, trial.stderr)
                self.assertNotIn("CONTAINER_NPU_PROBE_PASS", trial.stdout)
                if stage != "npu":
                    self.assertNotIn("CONTAINER_CPU_PASS", trial.stdout)
                    self.assertNotIn("npu-probe", self.called)

    def test_wrong_manifest_or_changed_helper_blocks_first_launch(self):
        for options in (dict(ASR_RELEASE_SHA256="0"*64), dict(ASR_RELEASE_SHA256="")):
            if not options["ASR_RELEASE_SHA256"]:
                (self.root/"verify_release.py").write_bytes(b"changed")
            result = self.cli("--npu", **options)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("stage=release", result.stderr)
            self.assertFalse(self.called)

    def test_entry_rejects_missing_pin_and_stale_compiler_volume(self):
        # Stop at the inventory boundary. No CANN script or interpreter is invoked.
        entry = (ROOT/"deployment/image/entrypoint.sh").read_text().split('if [[ "${1:-}" == fetch')[0]
        self.assertIn("exit 65", entry)
        gate = entry.replace("cd /opt/whisper/app", "cd .")
        def call(pin):
            return subprocess.run(["bash","-c",gate], cwd=self.root, capture_output=True,
                                  env=dict(self.env, WHISPER_INVENTORY=pin)).returncode
        self.assertEqual(call(self.env["ASR_RELEASE_SHA256"]), 0)
        for pin in ("", "0"*64):
            self.assertEqual(call(pin), 65)
        (self.root/"deploy.sh").write_bytes(b"changed")
        self.assertEqual(call(self.env["ASR_RELEASE_SHA256"]), 65)


if __name__ == "__main__":
    unittest.main(verbosity=2)
