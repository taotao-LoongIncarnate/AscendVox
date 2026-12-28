"""Verify CLI acceptance with local simulated workers and real receipt formats."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index+1]).resolve(strict=True)
    del sys.argv[index:index+2]
APP = ROOT / "app"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP), str(APP / "kit/app"),
                str(ROOT / "tools")]
from core.graph import runtime_key
from eager_backend import One, offline, online
from model_runtime import Binding
from model_shape import canonical, digest, emit, load
import offline752
from online_owner_fixture import Sim, make_manifest, make_owner
import replay_online as replay
import serve142 as web
from test_registered import new_card
import verify_model as verify


class Verification(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = make_manifest(self.root)
        snap = self.root / "snap"
        snap.mkdir()
        self.card = new_card(snap)
        self.card["spec"]["prompts"]["en"] = [50258, 50259, 50360, 50364]
        self.key = self.card["model_id"]
        self.reg = self.root / self.key
        self.reg.mkdir()
        emit(self.reg / "model.json", self.card)
        self.ctx = Binding(self.card, snap, self.root, "910B3", "direct")
        self.plan = self.ctx.plan
        self.ctx.runtime = dict(code_sha256=digest(APP / "SHA256SUMS"),
                                npu=dict(card="910B3", total_bytes=64 << 30))
        self.ctx.cache_key = runtime_key("whisper", self.plan, self.ctx.runtime)
        self.loaded = dict(model_id=self.key, cache_key=self.ctx.cache_key, parameters_checked=123456,
                           probes=5, probe_sha256="b"*64, dtype="float16", device="npu",
                           encoder_layers=32, decoder_layers=32, projection=51866)
        self.capture = dict(model_id=self.key, cache_key=self.ctx.cache_key, slots=self.plan["slots"],
                            kv_planes=self.plan["slots"]*self.ctx.geom.kv_planes, dimensions=self.plan["cache"],
                            graphs=self.plan["graphs"], operators=self.plan["operators"])
        self.ports = [30301, 30302]
        self.case = 0
        self.real = False
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)

    def inject(self, name, original):
        if not self.fault or self.fault[0] != name:
            return original
        self.triggered = True
        result = deepcopy(original)
        target = result
        for key in self.fault[1:-2]:
            target = target[key]
        target[self.fault[-2]] = self.fault[-1]
        return result

    def bind(self, role):
        root = self.run_dir / role
        root.mkdir()
        self.ctx.run = root
        self.ctx.loaded = None
        self.ctx.begin(root)
        self.ctx.loaded = self.loaded
        emit(root / "loaded.json", self.loaded)
        emit(root / "capture.json", self.inject(role + "_capture", self.capture))
        return root

    def backend(self):
        return One(self.ctx, Sim(self.ctx.spec["prompts"]))

    def offline(self, *args, **kw):
        root = self.bind("batch")
        outputs = root / "outputs"
        outputs.mkdir()
        start, ready = time.monotonic_ns(), time.monotonic_ns()
        broker = SimpleNamespace(owners=[self.backend()], prep=SimpleNamespace(count=0))
        order = offline752.process(broker, self.plan, self.manifest, "ranked", outputs, 0,
                                   threading.Event(), start)
        summary = dict(**self.ctx.evidence(), engine=offline752.COMPILATION, start_ns=start, ready_ns=ready,
                       exit_ns=time.monotonic_ns(), orders=[order], errors=[], broker_failed=None, handled=3,
                       drained=True, stopped_cleanly=True, model_cleanup="closed")
        emit(root / "summary.json", self.inject("batch", summary))
        return SimpleNamespace(returncode=0)

    def online(self, *args, **kw):
        root = self.bind("live")
        shared = dict(**self.ctx.evidence(), pid=os.getpid(), mode="DEXQ", release="AscendVox", active=5)
        ready = dict(**shared, languages=self.plan["languages"], ports=self.ports)
        # The real listener publishes both receipts by atomic rename. A bare
        # exclusive open here would expose a zero-byte file to the drain reader.
        web.save(root / "ready.json", self.inject("ready", ready))

        def wait(timeout):
            self.assertTrue((root / "STOP").exists())
            counts = ([s.owner.stats() for s in self.servers] if self.real
                      else [{"accepted": 3, "200": 3} for _ in self.ports])
            final = dict(**shared, errors=[], failed=None, handled=6, responses=counts,
                         drained=True, stopped_cleanly=True, model_cleanup="closed")
            web.save(root / "exit.json", self.inject("exit", final))

        return SimpleNamespace(pid=os.getpid(), wait=wait, poll=lambda: None, returncode=0)

    def simulated_request(self, port, path, timeout, audio=None, lang=None, rid=None):
        if audio is None:
            info = dict(pid=os.getpid(), ready=True, mode="DEXQ", languages=self.plan["languages"],
                        max_samples=480000, lane=self.ports.index(port))
            return self.inject("health" + str(info["lane"]), info)
        self.requests += 1
        _, f = self.backend().submit(audio, lang, rid)
        result = f.result()[2]
        return self.inject("reply", dict(result, language=lang, request_id=rid, ok=True, mode="DEXQ", error=None))

    def probe(self, fault=None):
        self.requests, self.triggered, self.fault = 0, False, fault
        self.case += 1
        self.run_dir = self.root / str(self.case)
        with patch.object(verify.subprocess, "run", self.offline), patch.object(verify.subprocess, "Popen", self.online), \
                patch.object(verify, "get", verify.get if self.real else self.simulated_request), \
                redirect_stdout(io.StringIO()):
            return verify.main(["--registered", str(self.reg), "--expect-id", self.key, "--manifest", str(self.manifest),
                                "--device", "910B3", "--engine", "direct", "--run", str(self.run_dir)])

    @contextmanager
    def endpoints(self):
        self.servers, threads, self.real = [], [], True
        try:
            for side in range(2):
                cfg = dict(mode="DEXQ", languages=self.plan["languages"], max_samples=480000,
                           max_connections=16, queue_capacity=20, idle_timeout_s=2)
                owner = web.Owner(cfg)
                owner.accepting, owner.lane = True, side

                def submit(*args, caller=owner, backend=self.backend()):
                    code, future = backend.submit(*args)
                    with caller.lock:
                        caller.events["accepted"] += 1
                        caller.events["200"] += 1
                    return code, future

                owner.submit = submit
                listener = web.HTTP(owner, 0)
                self.servers.append(listener)
                self.ports[side] = listener.server_port
                threads.append(threading.Thread(target=listener.serve_forever, args=(.01,)))
                threads[-1].start()
            yield
        finally:
            for listener in self.servers:
                listener.drain()
            for worker in threads:
                worker.join(5)
                self.assertFalse(worker.is_alive())

    def test_real_http_and_serial_order_evidence(self):
        with self.endpoints():
            self.assertEqual(self.probe(), 0)
        result = load(self.run_dir / "acceptance.json")
        self.assertEqual(result["engine"], "direct")
        self.assertEqual((result["offline"], result["online"]), (3, 6))
        self.assertEqual(result["ports"], self.ports)
        self.assertTrue(result["equal"])
        self.assertEqual([s.owner.stats() for s in self.servers], [{"accepted": 3, "200": 3}]*2)

    def test_direct_replay_rechecks_capture_at_stop(self):
        for change in (False, True):
            self.fault = None
            self.run_dir = self.root / str(change)
            self.run_dir.mkdir()
            live = self.run_dir / "live"
            stop = live / "STOP"
            with self.subTest(changed=change), self.endpoints(), redirect_stdout(io.StringIO()), ThreadPoolExecutor(1) as workers:
                self.offline()
                service = self.online()

                def finalize():
                    deadline = time.monotonic() + 15
                    while not stop.exists():
                        if time.monotonic() >= deadline:
                            raise TimeoutError("replay did not request a drain")
                        time.sleep(.01)
                    if change:
                        (live / "capture.json").write_bytes(canonical(dict(self.capture, kv_planes=1)))
                    service.wait(1)

                task = workers.submit(finalize)
                try:
                    result = replay.run(SimpleNamespace(owner=live, output=self.run_dir / "replay",
                                        manifest=self.manifest, expect_id=self.key, engine="direct", device="910B3",
                                        reference=self.run_dir / "batch", clients=2, repeats=1, interval_ms=0,
                                        timeout=10, stop=True, stop_timeout=10, require_width=None))
                finally:
                    stop.touch()
                    task.result(15)
                self.assertEqual(result["total"]["successful"], 6)
                self.assertEqual(result["ok"], not change)
                self.assertEqual(result["accounting"], "failed" if change else "matched")
                self.assertEqual(result["complete_audio_x"] is None, change)

    def test_valid_output_changes_keep_their_distinct_status(self):
        self.assertEqual(self.probe(("reply", "text", "updated text")), 3)
        result = load(self.run_dir / "acceptance.json")
        self.assertFalse(result["equal"])
        self.assertEqual(len(result["differences"]), 6)
        self.assertTrue(all(r["text"] and not r["tokens"] for r in result["differences"]))

    def test_internally_consistent_cache_cannot_relabel_the_card(self):
        for hardware in (dict(card="910B2", total_bytes=64 << 30), dict(card="910B3", total_bytes=True)):
            with self.subTest(hardware=hardware):
                self.ctx.runtime["npu"] = hardware
                key = runtime_key("whisper", self.plan, self.ctx.runtime)
                self.ctx.cache_key = self.loaded["cache_key"] = self.capture["cache_key"] = key
                with self.assertRaises(ValueError):
                    self.probe()
                self.assertFalse((self.run_dir / "acceptance.json").exists())
                self.assertEqual(self.requests, 0)

    def test_eager_offline_tail_and_both_real_listeners(self):
        folder = self.root / "eager"

        def batch(*args, **kw):
            ctx, one, _ = make_owner(self.root / "base", "offline", 2, run=folder / "batch")
            self.assertEqual(offline(ctx, one, [self.manifest], time.monotonic_ns()), 0)
            return SimpleNamespace(returncode=0)

        def start(*args, **kw):
            ctx, one, _ = make_owner(self.root / "owner", "online", 2, run=folder / "live")
            running = pool.submit(online, ctx, one, [0, 0], time.monotonic_ns())
            return SimpleNamespace(pid=os.getpid(), poll=lambda: running.result() if running.done() else None,
                                   wait=running.result, returncode=0)

        with patch.object(verify.subprocess, "run", batch), patch.object(verify.subprocess, "Popen", start), \
                patch("device_runtime.resolve_device", return_value=("cpu", "fixture")) as device, \
                redirect_stdout(io.StringIO()), ThreadPoolExecutor(1) as pool:
            self.assertEqual(verify.main(["--registered", str(self.reg), "--expect-id", self.key,
                                          "--manifest", str(self.manifest), "--device", "auto", "--engine", "eager",
                                          "--batch-size", "2", "--run", str(folder), "--timeout", "10"]), 0)
        device.assert_called_once_with("auto", files_only=False)
        result = load(folder / "acceptance.json")
        self.assertTrue(result["equal"])
        self.assertEqual(result["offline_widths"], {"2": 1, "1": 1})
        self.assertEqual(result["online_widths"], {"1": 6})

    def faults(self, cases, *, before_audio):
        for fault in cases:
            with self.subTest(fault=fault):
                with self.assertRaises(ValueError):
                    self.probe(fault)
                self.assertTrue(self.triggered)
                self.assertFalse((self.run_dir / "acceptance.json").exists())
                if before_audio:
                    self.assertEqual(self.requests, 0)

    def test_bad_offline_proof_prevents_live_traffic(self):
        self.faults([("batch", "handled", 2), ("batch", "drained", False), ("batch", "errors", ["failure"]),
                     ("batch", "model_cleanup", "retained"), ("batch", "broker_failed", "Worker"),
                     ("batch", "execution_plan", "operators", {}), ("batch", "orders", 0, "failed", 1),
                     ("batch", "engine", "eager"), ("batch_capture", "kv_planes", 1),
                     ("batch_capture", "dimensions", {})], before_audio=True)

    def test_wrong_ready_or_health_prevents_traffic_on_both_ports(self):
        self.faults([("ready", "pid", os.getpid()+1), ("ready", "mode", "other"), ("ready", "active", 4),
                     ("ready", "bound_model", "probe_sha256", "d"*64), ("ready", "release", "other"),
                     ("ready", "execution_plan", "device", "cpu"), ("ready", "languages", ["en"]),
                     ("live_capture", "graphs", {}), ("live_capture", "operators", {}),
                     ("health1", "pid", os.getpid()+1), ("health0", "lane", False), ("health1", "lane", 0),
                     ("health1", "mode", "other"), ("health0", "max_samples", 1),
                     ("health1", "ready", False), ("health0", "languages", ["en"])], before_audio=True)

    def test_invalid_reply_or_unclean_termination_never_publishes_acceptance(self):
        self.faults([("reply", "error", "unexpected"), ("reply", "tokens", [23.0]), ("reply", "mode", "other"),
                     ("exit", "pid", os.getpid()+1), ("exit", "release", "other"), ("exit", "active", 4),
                     ("exit", "bound_model", "projection", 1), ("exit", "execution_plan", "device", "cpu"),
                     ("exit", "model_cleanup", "retained"), ("exit", "restart_required", True),
                     ("exit", "drained", False), ("exit", "handled", 5), ("exit", "failed", "Worker"),
                     ("exit", "errors", ["Worker"]), ("exit", "responses", 1, "worker_start_failed", 1),
                     ("exit", "responses", 0, "write_failed", 1), ("exit", "responses", 0, "200", 2),
                     ("exit", "responses", 1, "accepted", 4),
                     ("exit", "responses", [{"accepted": 4, "200": 4}, {"accepted": 2, "200": 2}])],
                    before_audio=False)


if __name__ == "__main__":
    unittest.main()
