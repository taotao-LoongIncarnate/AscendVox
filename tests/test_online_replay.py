"""Short144 replay contract and optional full-duration CPU loopback exercise.

The HTTP connection, scheduling, response parsing and evidence files are real.
The model and device are simulated. Timings here cannot certify capacity.
"""
import argparse
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from time import process_time

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True)
    del sys.argv[index:index+2]
APP = ROOT / "app"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP), str(ROOT/"tools")]
import check_registered_loopback as loop
import performance_check as pc
from benchmarks.transport import drive
import test_registered as fixtures


def synthetic(case):
    for i, size in enumerate((33001, 38685, 46843, 52384, 63770), 1):
        fixtures.wav(case.root, i, size)
    manifest = fixtures.order(case.root/"order", 5)
    labels = case.root/"labels"
    labels.write_text("".join(json.dumps(dict(request_id=f"request{i}", reference="fixture"))+"\n"
                              for i in range(1, 6)), encoding="utf-8")
    return manifest, labels


@contextmanager
def loopback(bound, *, emulate=loop.emulate):
    """Use the actual two-port handler and decoder stub with one shared queue."""
    ports = loop.allocate()
    cfg = NS(queue_size=128, batch_size=16, wait_ms=0, request_timeout=10., port=ports[0])
    ctrl = loop.serve.Controller(cfg)
    env = dict(ASR_HTTP773="on", ASR812_PORT_B=str(ports[1]), ASR812_FALLBACK="0", SPEC9_MAX="12")
    with patch.dict(os.environ, env), bound.scope(), patch.object(loop.serve, "LocalServer", loop.local_http.LocalServer):
        loop.http773.install(loop.serve)
        loop.routes(ctrl, bound)
        worker = threading.Thread(target=emulate, args=(ctrl,250), daemon=True)
        worker.start()
        try:
            with loop.serve.LocalServer(ctrl, ports[0]) as server:
                listener = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
                listener.start()
                try:
                    yield ports, ctrl
                finally:
                    server.shutdown()
                    listener.join(5)
                    if listener.is_alive():
                        raise RuntimeError("stuck listener")
        finally:
            ctrl.close("stopping")
            worker.join(5)
            ctrl.replies.drain()
            if ctrl.active or ctrl.queue or worker.is_alive() or ctrl.replies.count:
                raise RuntimeError("incomplete drain")


def run_cli(case, bound, ports, lanes, seconds, *, driver="threads"):
    manifest, labels = synthetic(case)
    output = case.root/"report"
    with patch.object(pc, "registration", return_value=bound), redirect_stdout(io.StringIO()):
        status = pc.main(["--registered", str(case.snap.parent), "--expect-id", bound.key,
                          "--calibration", str(case.cal), "--manifest", str(manifest),
                          "--references", str(labels), "--run", str(output),
                          "--driver", driver,
                          "--lanes", str(lanes), "--seconds", str(seconds),
                          "--ports", *map(str, ports)])
    result = json.loads((output/"replay.json").read_bytes())
    trace = (output/"events.jsonl").read_bytes()
    if not (sha256(trace).hexdigest() == result["trace_sha256"] and
            trace.count(b"\n") == result["planned"] == result["requests"] and
            result["simulation"] and result["device_verified"] is False and
            result["labels_sha256"] == sha256(labels.read_bytes()).hexdigest()):
        raise RuntimeError("evidence mismatch")
    return status, result, trace


class Replay(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.ModelBoundary()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.bound = self.case.plan()
        self.events = [(step + side*.001, side, 0, 0, 0, cut, not final, final)
                       for step,cut,final in ((0.,16000,False), (.02,33001,True))
                       for side in (0,1)]

    def test_real_registered_replay_path(self):
        with loopback(self.bound) as (ports,ctrl), patch.object(pc,"schedule",return_value=self.events):
            status, result, trace = run_cli(self.case,self.bound,ports,2,30)
        self.assertEqual(status, 0 if result["timing_pass"] else 2)
        self.assertEqual(result["owner_check"], "ok")
        self.assertIs(result["backend_drain_checked"],True)
        self.assertEqual(result["accounting_check"],"ok")
        self.assertEqual(result["server_counts"],dict(admitted=4,http_200=4,http_422=0,
                         http_503=0,http_504=0,http_timeouts=0,queue_full=0,
                         expired_before_admission=0,duplicate_active_id=0))
        self.assertEqual(result["failures"], {})
        self.assertEqual(ctrl.stats["admitted"], 4)
        self.assertEqual(result["reused"], 4)
        self.assertEqual(result["stage_count"], 4)
        self.assertEqual(result["calibration_inputs"], self.bound.data.digest)
        self.assertEqual(result["weights_sha256"], self.bound.sha)
        self.assertFalse(result["quality_approved"])
        self.assertNotIn(b"fixture", trace)
        self.assertNotIn(b"request", trace)
        entries = list(map(json.loads,trace.splitlines()))
        self.assertEqual([e["i"] for e in entries], list(range(4)))
        self.assertNotIn("errors", entries[0])
        self.assertEqual([(e["errors"],e["ref_words"]) for e in entries[2:]], [(0,1)]*2)
        for event,row in zip(self.events, entries, strict=True):
            self.assertAlmostEqual(sum(row[k] for k in pc._STAGES), pc.elapsed_ms(row["end_s"],event[0]))

    def test_owner_switch_fails_closed_and_keeps_rows(self):
        original = pc.replay
        with loopback(self.bound) as (ports,ctrl), patch.object(pc, "schedule", return_value=self.events):
            def swapped(*args, **kwargs):
                rows = original(*args, **kwargs)
                ctrl.run_id = "replacement"
                return rows
            with patch.object(pc, "replay", side_effect=swapped):
                status, result, trace = run_cli(self.case,self.bound,ports,2,30)
        self.assertEqual(status, 2)
        self.assertFalse(result["timing_pass"])
        self.assertEqual(result["owner_check"], "changed")
        self.assertIs(result["backend_drain_checked"],False)
        self.assertEqual(result["accounting_check"],"unavailable")
        self.assertIsNone(result["server_counts"])
        self.assertEqual(trace.count(b"\n"), 4)

    def test_external_work_on_same_owner_cannot_pass(self):
        from sdk.ascend import ShortSession
        original = pc.replay
        with loopback(self.bound) as (ports,ctrl), patch.object(pc,"schedule",return_value=self.events):
            # Earlier traffic on this persistent owner must not be charged to
            # the timed run. A concurrent request from outside the plan must.
            with ShortSession(ports[0],"fr") as external:
                external.feed(b"\x01\x00",final=True)
                def extra(*args,**kwargs):
                    rows = original(*args,**kwargs)
                    external.feed(b"\x02\x00",final=True)
                    return rows
                with patch.object(pc,"replay",side_effect=extra):
                    status,result,trace = run_cli(self.case,self.bound,ports,2,30)
        self.assertEqual(status,2)
        self.assertEqual(ctrl.stats["admitted"],6)
        self.assertEqual(result["failures"],{})
        self.assertEqual(result["owner_check"],"ok")
        self.assertEqual(result["accounting_check"],"mismatch")
        self.assertFalse(result["timing_pass"])
        self.assertEqual(result["server_counts"]["admitted"],5)
        self.assertEqual(result["server_counts"]["http_200"],5)
        self.assertEqual(trace.count(b"\n"),4)

    def test_route_readback_and_owner_identity_are_bound_before_timing(self):
        from contextlib import closing
        from http.client import HTTPConnection
        with loopback(self.bound) as (ports,ctrl), closing(HTTPConnection("127.0.0.1",ports[0],timeout=5)) as conn:
            registration = ctrl.info["registration"]
            registration["calibration_key"] = "b"*64
            registration["cache_key"] = pc.identity([registration["calibration_key"],registration["selected"]])
            # Exercise the real digest branch exclusively on the CPU fixture.
            ctrl.info["simulation"] = False
            details = {}
            pc.health(conn,self.bound,ports,True,details=details)
            self.assertEqual(details["selected_sha256"],pc.identity(registration["selected"]))
            self.assertIs(details["device_verified"],False)
            registration["selected"]["fc1"] = "unexpected"
            with self.assertRaisesRegex(ValueError,"calibration readback"):
                pc.health(conn,self.bound,ports,True)
            ctrl.info["registration"] = None
            with self.assertRaisesRegex(ValueError,"wrong registration"):
                pc.health(conn,self.bound,ports,True)
            self.assertFalse(ctrl.stats["admitted"])

    def test_early_reply_cannot_hide_an_unverified_batch(self):
        from contextlib import closing
        from http.client import HTTPConnection
        with loopback(self.bound) as (ports,ctrl), closing(HTTPConnection("127.0.0.1",ports[1],timeout=5)) as conn:
            ctrl.batch_index = 1
            def finish(_):
                ctrl.stats["batches"] += 1
            with patch.object(pc,"time",NS(sleep=finish)):
                details = {}
                pc.health(conn,self.bound,ports,True,details=details)
            self.assertEqual(ctrl.stats["batches"],1)
            self.assertIs(details["backend_drain_checked"],True)
            ctrl.batch_index = 2
            with patch.object(pc,"time",NS(sleep=finish)), patch.object(pc,"clock",side_effect=[1.,101.]):
                with self.assertRaisesRegex(ValueError,"drained"):
                    pc.health(conn,self.bound,ports,True)
            def replace(_):
                ctrl.run_id = "replacement"
                finish(_)
            with patch.object(pc,"time",NS(sleep=replace)):
                with self.assertRaisesRegex(ValueError,"changed"):
                    pc.health(conn,self.bound,ports,True)
            ctrl.batch_index = 3
            with patch.object(pc,"time",NS(sleep=lambda _:ctrl.close("engine_failed"))):
                with self.assertRaisesRegex(ValueError,"wrong registration"):
                    pc.health(conn,self.bound,ports,True)

    def test_legacy_owner_does_not_claim_a_backend_completion_check(self):
        with loopback(self.bound) as (ports,ctrl), patch.object(pc,"schedule",return_value=self.events):
            old = ctrl.health
            def legacy():
                message = old()
                message.pop("backend_active")
                return message
            with patch.object(ctrl,"health",side_effect=legacy):
                _, result, _ = run_cli(self.case,self.bound,ports,2,30)
        self.assertEqual(result["owner_check"],"ok")
        self.assertIs(result["backend_drain_checked"],False)

    def test_event_loop_reuses_verified_connections(self):
        with loopback(self.bound) as (ports,ctrl), patch.object(pc,"schedule",return_value=self.events):
            status, result, trace = run_cli(self.case,self.bound,ports,2,30,driver="asyncio")
        self.assertEqual(status,0 if result["timing_pass"] else 2)
        self.assertEqual(result["driver"],"asyncio")
        self.assertEqual(result["failures"],{})
        self.assertEqual(result["reused"],4)
        self.assertEqual(result["stage_count"],4)
        self.assertTrue(all(json.loads(row)["reused"] for row in trace.splitlines()))
        self.assertEqual(ctrl.stats["http_200"],4)

    def test_plain_baseline_uses_same_driver_with_no_drafts_or_fold(self):
        manifest, _ = synthetic(self.case)
        pool = pc.samples(manifest,self.bound)
        with loopback(self.bound) as (ports,ctrl):
            def verify(msg,rid,port,lang,digest,final,draft,bound):
                self.assertEqual(draft, [])
                self.assertEqual(msg["accepted9"], 0)
                self.assertEqual(msg["request_id"], rid)
                msg.pop("fold802")
                return msg["tokens"]
            snapshot = (ctrl.run_id,"simulated","simulated")
            for driver in ("threads","asyncio"):
                rows = pc.replay(self.events,pool,self.bound,ports,2,snapshot,
                                 verify_owner=pc.health, verify_reply=verify, drafts=False,driver=driver)
                self.assertEqual(len(rows),4)
                for end,sent,error,_,kept,packed in rows:
                    self.assertGreaterEqual(end,sent)
                    self.assertIsNone(error)
                    self.assertTrue(kept)
                    self.assertFalse(packed)

    def test_failed_validation_cannot_be_retried_or_marked_reused(self):
        manifest, _ = synthetic(self.case)
        pool = pc.samples(manifest,self.bound)
        with loopback(self.bound) as (ports,ctrl):
            snapshot = (ctrl.run_id,"simulated","simulated")
            def verify(msg,rid,port,lang,digest,final,draft,bound):
                if not final:
                    raise ValueError("unsuccessful preview")
                self.assertFalse(draft)
                return pc.check_response(msg,rid,port,lang,digest,final,draft,bound)
            for driver in ("threads","asyncio"):
                rows = pc.replay(self.events,pool,self.bound,ports,2,snapshot,
                                 verify_reply=verify,driver=driver)
                self.assertEqual([row[2] for row in rows],["ValueError","ValueError",None,None])
                self.assertFalse(any(row[4] for row in rows))
            self.assertEqual(ctrl.stats["admitted"],8)

    def test_verify_failure_stops_before_first_planned_request(self):
        manifest, _ = synthetic(self.case)
        pool = pc.samples(manifest,self.bound)
        with loopback(self.bound) as (ports,ctrl):
            for driver in ("threads","asyncio"):
                with self.assertRaisesRegex(ValueError,"changed worker"):
                    pc.replay(self.events,pool,self.bound,ports,2,None,driver=driver)
            self.assertFalse(ctrl.stats["admitted"])

    def test_larger_lane_plan_is_possible_without_claiming_capacity(self):
        manifest, _ = synthetic(self.case)
        argv = ["--registered", str(self.case.snap.parent), "--expect-id", self.bound.key,
                "--calibration", str(self.case.cal), "--manifest", str(manifest),
                "--run", str(self.case.root/"plan"), "--seconds", "30", "--plan-only", "--lanes"]
        with patch.object(pc, "registration", return_value=self.bound), redirect_stdout(io.StringIO()) as text:
            self.assertEqual(pc.main([*argv, "256"]), 0)
            plan = json.loads(text.getvalue())
            self.assertEqual(plan["lanes"], 256)
            self.assertNotIn("timing_pass", plan)
            self.assertEqual(plan["check"], "plan_only")
            for bad in ("1", "145", "258"):
                with self.assertRaises(ValueError):
                    pc.main([*argv, bad])


class Evidence(unittest.TestCase):
    def test_boundary_is_inclusive_and_bound_uses_each_request(self):
        events,rows,phases = [],[],[]
        for side in (0,1):
            for i in range(20):
                for first in (True,False):
                    due = 1. + i + (0 if first else .5)
                    ms = 120 if first else 200
                    if first and side==1 and i<2:
                        ms += 10 if i==0 else 20
                    sent, end = due+.001, due+ms/1000
                    events.append((due,side,0,i,0,16000 if first else 32000,first,not first))
                    rows.append((end,sent,None,("a",(1,)),True,False))
                    phases.append(pc.stage_times(dict(ingress_clock=10.,dispatch_clock=10.02,
                                                      reply_clock=10.021),due,sent,end))
        def stats():
            return pc.metrics(events,rows,[("x","en",32000,None)],30,{}, {}, phases=phases)
        result = stats()
        self.assertEqual(pc.elapsed_ms(30.2,30.),200.)
        self.assertEqual(result["on_time_finals"],40)
        self.assertTrue(result["windows"][0]["passed"])
        self.assertFalse(result["timing_pass"])
        cell = result["windows"][1]["first"]
        self.assertEqual(cell["late_excess"], 1)
        self.assertEqual(cell["fixed_trace"]["queue_ms"],dict(p95_without_ms=110.,recovered=2))
        self.assertEqual(cell["fixed_trace"]["owner_ms"],dict(p95_without_ms=129.,recovered=0))
        phases[40] = None
        cell = stats()["windows"][1]["first"]
        self.assertEqual(cell["missing_stages"],1)
        self.assertNotIn("fixed_trace",cell)

    def test_bad_stage_data_cannot_produce_optimistic_evidence(self):
        for dispatch in (None, float("nan"), -1., 1.1, 1e308, 10**400):
            self.assertIsNone(pc.stage_times(dict(ingress_clock=0.,dispatch_clock=dispatch,
                                                  reply_clock=1.),0.,0.,1.))
        self.assertIsNone(pc.stage_times(dict(ingress_clock=0.,dispatch_clock=.1,
                                              reply_clock=1.),0.,0.,.5))

    def test_native_digest_matches_consumed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"outputs").mkdir()
            summary = dict(model="own", stopped_cleanly=True, engine="eager", orders=[{}],
                           bound_model=dict(model_id="own"), plain_eager=True,
                           execution_plan=dict(weights_sha256="weights"))
            (root/"summary.json").write_text(json.dumps(summary))
            output = root/"outputs/000.jsonl"
            row = dict(ok=True,eos=True,text="answer",index=0,request_id="x",language="en",
                       samples=32000,pcm_sha256="audio",tokens=[1])
            output.write_text(json.dumps(row)+"\n")
            digests = {}
            pc.references([("x","en",32000,{32000:(None,"audio")})], NS(key="own",sha="weights"),
                          root,None,digests=digests)
            self.assertEqual(digests,dict(native_sha256=sha256(output.read_bytes()).hexdigest(),
                                          labels_sha256=None))

    def test_failing_rows_are_preserved_and_cannot_receive_quality_credit(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp)/"events.jsonl"
            event = (1.,0,0,0,0,32000,False,True)
            pc.write_events(trace,[event],[(2.,1.,"http_504",None,False,False)],
                            [("x","en",32000,None)],{"x":["answer"]})
            data = json.loads(trace.read_bytes())
            self.assertEqual(data["error"],"http_504")
            self.assertFalse(data["nonempty"])
            self.assertNotIn("ref_words",data)
            self.assertNotIn("words_prefix",data)
            self.assertNotIn("chars_prefix",data)
            with self.assertRaises(FileExistsError):
                pc.write_events(trace,[],[],[],{})

    def test_revision_evidence_is_private_and_bound_to_one_lane_and_turn(self):
        records = [
            (0,0,0,True,False," ? ",[0,0,0],[0,0,0]),
            (0,0,0,False,False,"测试",[1,0,1],[2,0,2]),
            (1,0,0,True,False,"Testing ONE.",[2,0,2],[10,0,10]),
            (0,1,0,True,False,"测试",[1,0,1],[2,0,2]),
            (0,0,0,False,False,"测试中",[1,0,0],[3,2,2]),
            (1,0,0,False,False,None,None,None),
            (1,0,0,False,False,"TESTING onion",[2,1,1],[12,9,9]),
            (0,0,0,False,False,"",[0,0,0],[0,0,0]),
            (0,0,0,False,True,"测试",[1,0,1],[2,0,2]),
            (0,0,1,True,True,"测试",[1,0,1],[2,0,2]),
            (0,1,1,False,True,"测试",[1,0,1],[2,0,2]),
            (1,0,0,True,False,None,None,None),
            (1,0,0,False,True,"Testing one",[2,0,2],[10,0,10])]
        events, rows = [], []
        for i,(side,lane,turn,first,final,text,_,_) in enumerate(records):
            events.append((i,side,lane,turn,0,32000,first,final))
            rows.append((i+.11,i+.01,"http_503" if text is None else None,(text,()),True,False))
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp)/"events.jsonl"
            digest = pc.write_events(trace,events,rows,[],{})
            raw = trace.read_bytes()
            self.assertEqual(digest,sha256(raw).hexdigest())
            self.assertNotIn("测试".encode(),raw)
            self.assertNotIn(b"testing",raw.lower())
            for data, row in zip(map(json.loads,raw.splitlines()),records,strict=True):
                self.assertEqual(data.get("words_prefix"),row[-2])
                self.assertEqual(data.get("chars_prefix"),row[-1])


class Wire(unittest.TestCase):
    def test_broken_frames_and_reconnects_are_accounted_on_both_drivers(self):
        from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
        calls = []

        class Local(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length","2")
                self.end_headers()
                self.wfile.write(b"ok")

            def do_POST(self):
                fault = self.rfile.read(int(self.headers["Content-Length"])).decode()
                calls.append(fault)
                self.send_response(429 if fault=="busy" else 200)
                if fault!="missing":
                    self.send_header("Content-Length",{"partial":"3","large":"1048577"}.get(fault,"2"))
                if fault=="duplicate":
                    self.send_header("Content-Length","2")
                if fault!="ok":
                    self.send_header("Connection","close")
                self.end_headers()
                self.wfile.write(b"ok")

        def verify(conn):
            conn.request("GET","/readyz")
            self.assertEqual(conn.getresponse().read(),b"ok")

        faults = ["ok","partial","ok","missing","large","duplicate","busy","ok"]
        with ThreadingHTTPServer(("127.0.0.1",0), Local) as server:
            thread = threading.Thread(target=server.serve_forever,args=(.05,),daemon=True)
            thread.start()
            try:
                for driver in ("threads","asyncio"):
                    replies = []
                    calls.clear()
                    def prepare(index):
                        def complete(start,sent,raw,error,kept):
                            replies.append((index,raw,error,kept))
                            return error is None
                        return faults[index].encode(), {"Content-Type":"application/octet-stream"}, complete
                    drive([(server.server_port,[(0.,i) for i in range(len(faults))])],
                          verify,prepare,time.perf_counter,driver)
                    self.assertEqual(calls,faults)
                    self.assertEqual([r[0] for r in replies],list(range(len(faults))))
                    self.assertEqual([r[2] is None for r in replies],[v=="ok" for v in faults])
                    self.assertEqual(replies[6][2],"http_429")
                    self.assertEqual([r[3] for r in replies],[True]+[False]*7)
            finally:
                server.shutdown()
                thread.join(5)
                self.assertFalse(thread.is_alive())


@contextmanager
def process_usage():
    """Linux process totals across the client command, excluding listener startup."""
    import resource
    counters = {}
    before = resource.getrusage(resource.RUSAGE_SELF)
    started = process_time()
    yield counters
    cpu = process_time()-started
    after = resource.getrusage(resource.RUSAGE_SELF)
    counters.update(process_cpu_s=cpu,maxrss_kib=after.ru_maxrss,
                    voluntary_switches=after.ru_nvcsw-before.ru_nvcsw,
                    involuntary_switches=after.ru_nivcsw-before.ru_nivcsw)


def serve_fixture(pipe):
    """Create the same synthetic fixtures independently in the server process."""
    case = fixtures.ModelBoundary()
    case.setUp()
    try:
        with loopback(case.plan()) as (ports,ctrl), process_usage() as usage:
            pipe.send(ports)
            pipe.recv()
        pipe.send((dict(ctrl.stats),usage))
    finally:
        pipe.close()
        case.doCleanups()


@contextmanager
def independent_owner():
    # The deployed driver and server do not share a GIL or a GC policy.
    # Spawn a clean interpreter, with the same source/staged import root.
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=serve_fixture, args=(child,), daemon=True)
    with patch.object(sys, "argv", [sys.argv[0],"--stage",str(ROOT)]):
        worker.start()
    child.close()
    ctrl = NS()
    try:
        if not parent.poll(60):
            raise TimeoutError("simulated service startup timed out")
        ports = parent.recv()
        try:
            yield ports, ctrl
        finally:
            parent.send("stop")
            if not parent.poll(30):
                raise TimeoutError("simulated service drain timed out")
            ctrl.stats,ctrl.usage = parent.recv()
    finally:
        parent.close()
        worker.join(30)
        if worker.exitcode!=0:
            raise RuntimeError("simulated service did not exit cleanly")


def soak():
    parser = argparse.ArgumentParser()
    parser.add_argument("--soak",action="store_true")
    parser.add_argument("--lanes",type=int,default=144)
    parser.add_argument("--seconds",type=int,default=30)
    parser.add_argument("--driver",choices=("threads","asyncio"),default="threads")
    parser.add_argument("--shared",action="store_true",help="also share the driver interpreter")
    a = parser.parse_args()
    case = fixtures.ModelBoundary()
    case.setUp()
    try:
        bound = case.plan()
        with (loopback(bound) if a.shared else independent_owner()) as (ports,ctrl), process_usage() as usage:
            status,result,_ = run_cli(case,bound,ports,a.lanes,a.seconds,driver=a.driver)
        summary = {key:result[key] for key in ("lanes","seconds","simulation","device_verified",
              "owner_check","planned","requests","failures","reused","stage_count","send_lag_p95_ms",
              "first","final","paired_pass","paired_total","span_seconds","timing_pass")}
        summary.update(shared=a.shared,driver=a.driver,admitted=ctrl.stats.get("admitted",0),**usage,
                       server_usage=None if a.shared else ctrl.usage,
                       accounting_check=result.get("accounting_check"),
                       backend_drain_checked=result.get("backend_drain_checked"),
                       first_failure=next((w for w in result["windows"] if not w["passed"]),None))
        print(json.dumps(summary))
        if (summary["admitted"]!=result["planned"] or result["reused"]!=result["planned"]
                or result["stage_count"]!=result["planned"]):
            return 2
        return status
    finally:
        case.doCleanups()


if __name__ == "__main__":
    if "--soak" in sys.argv:
        raise SystemExit(soak())
    unittest.main(verbosity=2)
