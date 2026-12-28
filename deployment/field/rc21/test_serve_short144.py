"""Tests for the label-free Direct foreground launcher and two-port client."""
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import http.server
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch, Mock
import wave

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2]), str(HERE.parents[2]/"app")]
import serve_short144 as service
from sdk.ascend import ShortSession

MODEL = "lv3-" + "0" * 64


class Listener(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        h = self.headers
        buf = self.rfile.read(int(h["Content-Length"]))
        interim = h["X-Interim"] == "1"
        self.server.seen.append((h["X-Model-Id"], h.get("X-Run-Id"), h.get("X-Draft9"), buf))
        ids = [8] if interim else [8, 9]
        payload = json.dumps(dict(request_id=h["X-Request-Id"], port773=self.server.server_port,
                                  pcm_sha256=hashlib.sha256(buf).hexdigest(), preview804=interim,
                                  language=h["X-Language"], model_id=MODEL, run_id="cpu_owner",
                                  ok=True, eos=True, truncated=False, possible_cap=False, text="sample",
                                  tokens=ids, tokens9=ids, accepted9=0 if interim else 1,
                                  token_count=len(ids), timing_ms={})).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)


class Live(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        self.lib = service.helper()
        self.base = self.lib.BUILTIN_PIPE
        (self.p / MODEL).mkdir()
        self.cal = self.p / "prepared"
        self.cal.mkdir()
        self.lib.save(self.cal/"calibration_data.json", dict(
            prepared_for=MODEL, roles={"warm":16, "parity":8, "fc1":20}, sha256="cal"))
        self.args = ["--registered",str(self.p/MODEL),"--expect-id",MODEL,"--calibration",str(self.cal),
                     "--run",str(self.p/"new")]
        self.files = dict(check="files_only", device_verified=False, calibrated=False, model_id=MODEL,
                          sources=self.base.sources, route=self.lib.ROUTE, profile="short144", calibration="cal",
                          parity=8, warm=16, fc1=20, graph_key="graph", weights_sha256="weight", languages=["en"])

    def test_loopback_and_timing(self):
        servers = []
        for _ in range(2):
            srv = http.server.HTTPServer(("127.0.0.1",0), Listener)
            srv.seen = []
            t = threading.Thread(target=srv.serve_forever, args=(.02,), daemon=True)
            t.start()
            self.addCleanup(srv.server_close)
            self.addCleanup(t.join, 2)
            self.addCleanup(srv.shutdown)
            servers.append(srv)
        wav = self.p / 'test.wav'
        pcm = b"\x12\x00" * 16000 + b"\xab\xcd" * 24500
        with wave.open(str(wav),"wb") as f:
            f.setparams((1,2,16000,0,"NONE","NONE"))
            f.writeframes(pcm)
        result = service.trial(self.lib, service.audio(wav,self.lib),
                               [s.server_port for s in servers], "en", MODEL, ShortSession)
        self.assertEqual(result,[dict(preview_tokens=1,final_tokens=2)] * 2)
        for s in servers:
            self.assertEqual(s.seen,[(MODEL,None,None,pcm[:32000]),(MODEL,"cpu_owner","8",pcm)])

    def test_reservations_and_language(self):
        with service.reserve(None) as pair:
            self.assertEqual(len(set(pair)),2)
            with self.assertRaises(OSError), service.reserve(pair):
                pass
        with service.reserve(pair) as requested:
            self.assertEqual(requested,pair)
        with redirect_stderr(io.StringIO()):
            for option in (["--try-wav","voice.wav"],["--ports","31000","31000"],["--language","en"]):
                with self.assertRaises(SystemExit):
                    service.parse(self.args + option)

    def test_reuse_only_the_measured_build(self):
        prior = self.p/"prior"
        files = prior/"app/live812"
        files.mkdir(parents=True)
        (files/"candidate.so").write_bytes(b"fixture")
        (files/"not-imported").write_bytes(b"unmeasured")
        (prior/"service").mkdir()
        outputs = {"candidate.so":self.lib.sha(files/"candidate.so")}
        self.lib.save(files/"built812.json",dict(outputs=outputs))
        self.lib.save(prior/"service/metadata.json",dict(runtime=dict(libraries=outputs)))
        self.lib.save(prior/"result.json",dict(kernel_verified=True,drained=True,stage="completed",
                      model_id=MODEL,variant="pipe20-vec40",direct_sha256=self.base.direct,
                      build_sha256=self.lib.sha(files/"built812.json")))
        def record(app,*unused):
            self.assertEqual(outputs["candidate.so"],self.lib.sha(app/"live812/candidate.so"))
            return self.lib.read(app/"live812/built812.json")
        def reuse():
            service.reuse_build(self.lib,prior,self.p/"rebuilt","pipe20-vec40",self.base,MODEL)
        with patch.object(self.lib,"build_record",record):
            reuse()
            self.assertEqual({x.name for x in (self.p/"rebuilt/live812").iterdir()},{"candidate.so","built812.json"})
            self.lib.save(files/"built812.json",dict(outputs=outputs,changed=True))
            with self.assertRaisesRegex(self.lib.Invalid,"different_tuning_build"):
                reuse()

    def test_bound_route(self):
        target = self.lib.recipe(self.base, "pipe20-vec40")
        plan = service.verify_plan(self.lib, self.files, MODEL, "cal", target)
        self.assertEqual(plan["calibration_inputs"],"cal")
        for key in ("model_id","calibration","route","sources"):
            with self.assertRaises(self.lib.Invalid):
                service.verify_plan(self.lib, dict(self.files, **{key:"changed"}), MODEL, "cal", target)

    def test_idle_race_retries_once_before_service_exists(self):
        self._foreground(refusals=1)

    def test_busy_again_or_started_owner_is_never_replayed(self):
        self._foreground(refusals=2)
        self._foreground(refusals=1,created=True)
        self._foreground(refusals=1,reason=b"RuntimeError: other failure")

    def test_foreground_and_drain(self):
        self._foreground()

    def _foreground(self,refusals=0,created=False,reason=b"RuntimeError: an idle, healthy 910B3 is required"):
        """One service, no benchmark, no references, stop after the first readiness report."""
        a = service.parse(self.args[:-1]+[str(self.p/f"run-{len(list(self.p.iterdir()))}")])
        root = self.p/"root"
        out = service.inputs(a, root, self.lib)
        state = {}
        child = Mock()
        child.poll.return_value = None
        holder = dict(starts=0)
        def spawn(argv, **kwargs):
            holder["launch"] = argv
            live = out/"service"
            holder["starts"] += 1
            if holder["starts"] <= refusals:
                if created:
                    live.mkdir()
                kwargs["stdout"].write(reason+b"\n")
                kwargs["stdout"].flush()
                failed = Mock()
                failed.poll.return_value = 1
                return failed
            live.mkdir()
            self.lib.save(live/"ready.json",{})
            return child
        def ready(*args):
            self.lib.interrupted()
            return ["cpu_owner","key","cal"]
        with patch.multiple(self.lib, idle=Mock(), stage_app=Mock(), configure_variant=Mock(return_value={}),
                            command=Mock(), output=Mock(return_value=self.files), build_record=Mock(),
                            ready=ready, finish=Mock(return_value=0), verify_kernel=Mock(return_value=(2,3)),
                            drained=Mock(return_value={"stats":{"admitted":7,"http_200":7}})):
            with patch.object(service.shutil,"which",return_value="tool"), patch.object(service.sp,"Popen",spawn):
                with redirect_stdout(io.StringIO()) as buf, redirect_stderr(io.StringIO()):
                    if refusals>1 or created or reason.endswith(b"other failure"):
                        with self.assertRaisesRegex(self.lib.Invalid,"no_service_ready"):
                            service.run(a,root,Path(sys.executable),self.base,out,state,self.lib)
                        self.assertEqual(holder["starts"],min(2,refusals))
                        return
                    service.run(a,root,Path(sys.executable),self.base,out,state,self.lib)
                self.assertTrue(json.loads(buf.getvalue())["ready"])
            self.assertEqual(holder["starts"],1+refusals)
            self.assertEqual(self.lib.idle.call_count,1+refusals)
            self.assertEqual(bool(state.get("idle_retry")),bool(refusals))
            self.lib.finish.assert_called_once_with(child)
        self.assertEqual(self.lib.read(out/"status.json"),state)
        self.assertFalse(state["ready"])
        self.assertTrue(state["drained"])
        self.assertEqual((state["requests"],state["graph_replays"]),(7,5))
        self.assertIn("short144",holder["launch"])
        self.assertNotIn("--manifest",holder["launch"])


if __name__ == "__main__":
    unittest.main()
