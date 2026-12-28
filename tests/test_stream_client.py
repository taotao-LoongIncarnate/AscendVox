"""Exercise both RC3 HTTP handlers with real loopback sockets and simulated models."""
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/"tools/stream_client.py"
CLIENT = runpy.run_path(str(SCRIPT))
StreamClient, RecognitionError = CLIENT["StreamClient"], CLIENT["RecognitionError"]
sys.path[:0] = [str(ROOT/"tests"),str(ROOT)]
# The legacy name reexports this SDK. Avoid importing the unrelated NumPy
# media decoder from faster_whisper.__init__ in the standard-library suite.
import sdk.ascend as transport
previous = sys.modules.setdefault("faster_whisper.ascend", transport)
try:
    from test_online_replay import fixtures, loopback
finally:
    if previous is transport:
        del sys.modules["faster_whisper.ascend"]

PCM = b"\x01\x00"*16000
MODEL = "wsp-"+"1"*64

# Keep the real selected(), foreground loop, status checks and stop policy.
# Only the tuner and Direct control commands are simulated. Audio still goes
# to the two real HTTP handlers below, never through this launcher.
LAUNCHER = r'''
import json, os, shutil, signal, sys, threading
from pathlib import Path
home = Path(__file__).parent
op, *args = sys.argv[1:]
with (home/"ops").open("a") as dest:
    print(json.dumps(sys.argv[1:]), file=dest)
state = json.loads((home/"receipt.json").read_text())
fault = (home/"fault").read_text()
if op=="serve":
    assert args[-1]=="--foreground"
    if "--tune" in args:
        root = Path(args[args.index("--out")+1])
        root.mkdir()
        report = json.loads((home/"report.json").read_text())
        report.update(folder=str(root))
        if fault=="review":
            report.update(status="review")
        (root/"report.json").write_text(json.dumps(report))
        print(json.dumps(dict(event="tuning", status=report["status"], folder=str(root))),flush=True)
        if fault=="review":
            sys.exit(1)
        shutil.copytree(home/"short",root/"short")
    else:
        assert args[0]=="--reuse" and len(args)==3
        root = Path(args[1])
    script = home/"Optimize/tools/reuse_live.py"
    os.execv(sys.executable,[sys.executable,"-IBS",str(script),str(root),"--foreground"])
elif args[0]=="python":
    assert op=="direct" and "--variant" in args and "--calibration" in args
    stopping=threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    state.update(stage="ready",ready=True,drained=False)
    print(json.dumps(state),flush=True)
    assert stopping.wait(20)
    (home/"terminated").touch()
    state.update(stage="completed",ready=False,drained=True,service_exit=0)
    if fault=="wrong_run":
        state["run_id"]="other"
    print(json.dumps(state),flush=True)
else:
    assert op.startswith("direct") and args[0] in ("up","status","stop")
    state.update(state="stopped" if args[0]=="stop" else "ready")
    if fault=="replacement":
        state["run"]="other"
    print(json.dumps(state),flush=True)
'''


class General:
    """The same owner interface called by the actual serve142.Handler."""
    accepting = True
    requested = False
    lane = "shared"

    def __init__(self):
        self.cfg = dict(mode="eager",options={"model":MODEL},languages=["en","fr"],max_samples=64000,
                        max_connections=32,idle_timeout_s=5)
        self.lock = threading.Lock()
        self.events = Counter()
        self.calls = []
        self.mode = "ok"
        self.started = threading.Event()
        self.release = threading.Event()
        self.barrier = None

    def submit(self,pcm,lang,key):
        with self.lock:
            self.calls.append((key,lang,pcm))
        self.started.set()
        if self.barrier:
            self.barrier.wait(timeout=4)
        if self.mode=="hold":
            self.release.wait(timeout=5)
        if self.mode=="reject":
            return 429,"queue_full"
        now = time.monotonic_ns()
        f = Future()
        row = dict(text="fixture",tokens=[7],eos=True)
        if self.mode=="empty":
            row.update(text="",tokens=[])
        elif self.mode=="wrong_pcm":
            row["pcm_sha256"]="0"*64
        elif self.mode=="wrong_tokens":
            row["tokens"]=[51864]
        elif self.mode=="no_eos":
            row["eos"]=False
        code,reason = (422,"no_eos") if self.mode=="no_eos" else (200,None)
        f.set_result((code,reason,row,now,now,now))
        return 0,f


@contextmanager
def general(count=2,connections=32):
    web=runpy.run_path(str(ROOT/"app/kit/app/serve142.py"))
    owner=General()
    owner.cfg["max_connections"]=connections
    servers=[web["HTTP"](owner,0) for _ in range(count)]
    owner.servers=servers
    threads=[threading.Thread(target=s.serve_forever,args=(.02,)) for s in servers]
    for t in threads:
        t.start()
    try:
        yield [s.server_port for s in servers],owner
    finally:
        owner.release.set()
        for s,t in zip(servers,threads):
            s.drain()
            t.join(timeout=5)
            assert not t.is_alive()


class Streams(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix="客户 local ' ")
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.register()

    def register(self,workers=1,native=None):
        p=self.root
        def save(name,**obj):
            path=p/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(obj))
        model=native.key if native else MODEL
        if native:
            route="native"
            config={}
            (p/"native/best/calibration").mkdir(parents=True,exist_ok=True)
            prompts={"fr":[50258,50265,50360,50364]}
        else:
            route="general"
            config=dict(workers=workers,batch_size=8,batch_wait_ms=1,queue_capacity=48,connections_per_port=64,
                        fitted=False,repeat_guard=False,early_eos="dispatch")
            prompts={"en":[1,2],"fr":[1,3]}
        choice=dict(lanes=64,seeds=[1579,3141],variant="native" if native else "graded",config=config)
        save(model+"/model.json",model_id=model,spec=dict(prompts=prompts,vocab=51864,geometry=dict(max_target_positions=448)))
        save("report.json",schema="ascendvox-optimize-v1",status="selected",backend="direct",route=route,
             folder=str(p),model_id=model,registered=str(p/model),selection=choice)
        save(("native" if native else "short")+"/report.json",status="selected",model_id=model,
             selection=choice,trials=[dict(choice,passed=True,directory="best")])

    def launcher(self, ports, run_id=None, fault=""):
        tools = self.root/"Optimize/tools"
        tools.mkdir(parents=True)
        for name in ("reuse_live.py","recommend_short.py","sweep_short.py"):
            shutil.copyfile(ROOT/"tools"/name,tools/name)
        report = json.loads((self.root/"report.json").read_text())
        state = dict(model_id=report["model_id"],ports=ports)
        if run_id:
            state.update(run_id=run_id,variant=report["selection"]["variant"])
        else:
            state.update(run="ours")
        (self.root/"receipt.json").write_text(json.dumps(state))
        (self.root/"fault").write_text(fault)
        (self.root/"launch.py").write_text(LAUNCHER)
        entry = self.root/"start.sh"
        entry.write_text('here=$(dirname "$0")\nexec python3 -IBS -Werror "$here/launch.py" "$@" 2>>"$here/log"\n')
        return entry

    def ops(self):
        return [json.loads(line) for line in (self.root/"ops").read_text().splitlines()]

    def test_serve_waits_for_active_stream_and_only_drains_its_own_foreground(self):
        with general() as (ports,owner), ThreadPoolExecutor(2) as pool:
            entry = self.launcher(ports)
            with StreamClient.serve(self.root,language="en",launcher=entry) as client:
                self.assertTrue(client.owns_service)
                self.assertEqual(client.ports,tuple(ports))
                with StreamClient(self.root,ports) as other, other.open("fr") as stream:
                    self.assertFalse(other.owns_service)
                    self.assertTrue(stream.feed(PCM,final=True).final)
                self.assertIsNone(other.exit)
                owner.mode="hold"
                owner.started.clear()
                stream=client.open()
                active=pool.submit(stream.feed,PCM,final=True)
                try:
                    self.assertTrue(owner.started.wait(3))
                    drain=pool.submit(client.close)
                    with self.assertRaises(TimeoutError):
                        drain.result(timeout=.1)
                    self.assertNotIn("stop",[op[1] for op in self.ops()])
                finally:
                    owner.release.set()
                self.assertTrue(active.result(timeout=3).final)
                self.assertTrue(drain.result(timeout=5)["drained"])
            self.assertEqual(client.close()["run"],"ours")
            self.assertEqual(self.ops()[0],["serve","--reuse",str(self.root),"--foreground"])
            self.assertEqual([op[:2] for op in self.ops()[1:]],
                             [["direct",op] for op in ("up","status","status","stop")])

    def test_tune_forwards_model_options_then_opens_the_selected_four_ports(self):
        self.register(workers=2)
        for base in (self.root,self.root/"short"):
            file=base/"report.json"
            data=json.loads(file.read_text())
            data["selection"]["config"]["connections_per_port"]=320
            file.write_text(json.dumps(data))
        out=self.root/"new tune"
        with general(4) as (ports,owner):
            entry=self.launcher(ports)
            with StreamClient.tune("weights","calls",out=out,language="fr",languages=["fr","en"],
                                   lanes=[64,128],seconds=120,from_long=True,pyav=True,adapter="local LoRA",
                                   expect_base_id=MODEL,max_wer_rise_pp=0,launcher=entry) as client:
                self.assertEqual(client.tuning_dir,out)
                self.assertEqual(client.direct_mode,"direct-wide")
                streams=[client.open() for _ in range(4)]
                replies=[stream.feed(PCM,final=True) for stream in streams]
                self.assertCountEqual([(r.port,r.language) for r in replies],[(p,"fr") for p in ports])
                self.assertNotEqual(ports.index(replies[0].port)//2,ports.index(replies[1].port)//2)
            self.assertTrue(client.exit["drained"])
            self.assertEqual(self.ops()[0],["serve","weights","--tune","calls","--out",str(out),
                "--languages","fr","en","--lanes","64","128","--language","fr","--adapter","local LoRA",
                "--expect-base-id",MODEL,"--max-wer-rise-pp","0","--seconds","120","--from-long",
                "--pyav","--foreground"])
            self.assertEqual([op[0] for op in self.ops()[1:]],["direct-wide"]*4)

    def test_tune_passes_queue_and_graph_to_the_common_entry(self):
        for request,value in (("auto","auto"),(144,"144"),(None,None)):
            with patch.object(StreamClient,"_launch") as launch:
                StreamClient.tune("weights","calls",out=self.root/"tune",language="en",
                                  live_graph="pinned",live_queue=request,resume_from="earlier")
            options = launch.call_args.args[1]
            for name,expected in (("--live-graph","pinned"),("--resume-from","earlier"),("--live-queue",value)):
                if expected is None:
                    self.assertNotIn(name,options)
                else:
                    self.assertEqual(options[options.index(name)+1],expected)

    def test_known_install_failure_before_service_does_not_require_a_report(self):
        entry = self.root/"stopped.sh"
        failure = dict(event="tuning", status="incomplete", reason="install_space", stage="baseline",
                       action="Keep 3 GiB free.")
        entry.write_text(f"echo '{json.dumps(failure)}'\nexit 2\n")
        with self.assertRaisesRegex(RuntimeError,"install_space.*3 GiB"):
            StreamClient.tune("weights","audio",out=self.root/"absent",launcher=entry)

    def test_tune_invalid_options_and_review_never_launch_service(self):
        entry=self.launcher([11001,11002],fault="review")
        out=self.root/"review"
        for opts in ({"languages":"en"},{"lanes":[]},{"timeout":0}):
            with self.assertRaises(ValueError):
                StreamClient.tune("weights","clips",out=out,launcher=entry,**opts)
        with self.assertRaisesRegex(RuntimeError,"did not select"):
            StreamClient.tune("weights","clips",out=out,launcher=entry)
        self.assertEqual(len(self.ops()),1)
        self.assertFalse((out/"short").exists())

    def test_serve_never_stops_a_replacement(self):
        with general() as (ports,owner):
            entry=self.launcher(ports)
            with self.assertRaisesRegex(RuntimeError,"receipt"):
                with StreamClient.serve(self.root,launcher=entry) as client:
                    (self.root/"fault").write_text("replacement")
            self.assertEqual([op[1] for op in self.ops()[1:]],["up","status","status"])
            self.assertFalse(owner.calls)

    def test_serve_native_binds_announced_run_and_verifies_terminal_receipt(self):
        with self.native() as (ports,ctrl):
            entry=self.launcher(ports,ctrl.run_id)
            with StreamClient.serve(self.root,launcher=entry) as client, client.open() as a, client.open() as b:
                self.assertEqual((a.port,b.port),tuple(ports))
                self.assertTrue(a.feed(PCM,final=True).final)
                self.assertTrue(b.feed(PCM,final=True).final)
            self.assertTrue((self.root/"terminated").is_file())
            self.assertEqual((client.exit["run_id"],client.exit["service_exit"]),(ctrl.run_id,0))
            self.assertEqual([op[1] for op in self.ops()],["--reuse","python"])
            (self.root/"fault").write_text("wrong_run")
            with self.assertRaisesRegex(RuntimeError,"drain"):
                with StreamClient.serve(self.root,launcher=entry) as failed:
                    pass
            self.assertIsNone(failed.exit)

    def test_serve_native_mismatch_closes_only_its_foreground_without_audio(self):
        with self.native() as (ports,ctrl):
            entry=self.launcher(ports,"different")
            with StreamClient.serve(self.root,launcher=entry) as client, self.assertRaises(RecognitionError):
                client.open()
            self.assertEqual(ctrl.stats["admitted"],0)
            self.assertTrue(client.exit["drained"])
            state=self.root/"receipt.json"
            state.write_text(json.dumps(dict(json.loads(state.read_text()),model_id="other")))
            (self.root/"terminated").unlink()
            with self.assertRaisesRegex(RuntimeError,"differs"):
                StreamClient.serve(self.root,launcher=entry)
            self.assertTrue((self.root/"terminated").is_file())

    def test_read_only_status_uses_selected_direct_mode(self):
        self.register(workers=2)
        for mode,cap in (("direct",64),("direct-wide",320),("direct-select",512),
                         ("direct-capacity",576),("direct-pcm16",576)):
            for base in (self.root,self.root/"short"):
                path = base/"report.json"
                data = json.loads(path.read_text())
                data["selection"]["config"]["connections_per_port"] = cap
                if cap >= 512:
                    data["selection"]["config"].update(tiny_graph="select-pcm",batch_size=32,
                                                       queue_capacity=96,early_eos=None)
                if mode=="direct-pcm16":
                    data["direct_mode"] = mode
                    data["selection"]["config"].update(tiny_graph="select-pcm16", queue_capacity=128,
                        runtime_sha256="11dbcfa37a9420b536af51cf063a2b31705ec7d273b685a2895bfc7eae88cbde")
                path.write_text(json.dumps(data))
            ports=[11001,11002,11003,11004]
            info=dict(model_id=MODEL,ports=ports)
            with patch("subprocess.run") as invoke:
                invoke.return_value=subprocess.CompletedProcess([],0,json.dumps(info).encode())
                with StreamClient(self.root) as client:
                    self.assertEqual(client.ports,tuple(ports))
                self.assertEqual(invoke.call_args.args[0][2:],[mode,"status"])
                self.assertEqual(invoke.call_count,1)
                invoke.return_value.stdout=b'{"state":"stopped"}'
                with self.assertRaises(ValueError):
                    StreamClient(self.root)

    @contextmanager
    def native(self,emulate=None):
        case=fixtures.ModelBoundary()
        case.setUp()
        try:
            bound=case.plan()
            self.register(native=bound)
            opts={"emulate":emulate} if emulate else {}
            with loopback(bound,**opts) as state:
                yield state
        finally:
            case.doCleanups()

    def test_general_prefix_final_and_next_utterance(self):
        with general() as (ports,owner), StreamClient(self.root,ports) as client, client.open("en") as stream:
            self.assertFalse(owner.calls)
            owner.mode="empty"
            first=stream.feed(PCM,captured_ns=time.monotonic_ns()-3_000_000)
            self.assertFalse(first.visible or first.final)
            self.assertGreaterEqual(first.first_ms,3)
            self.assertIsNone(first.final_ms)
            owner.mode="ok"
            mid=stream.feed(b"\x02\x00"*10)
            last=stream.feed(PCM,final=True)
            self.assertEqual((first.port,first.samples,last.samples,last.final),(ports[0],16000,32010,True))
            self.assertEqual(last.first_ms,first.first_ms)
            self.assertFalse(last.first_visible)
            self.assertTrue(last.visible)
            self.assertEqual(last.final_ms,last.elapsed_ms)
            self.assertEqual(mid.utterance_id,last.utterance_id)
            self.assertEqual(last.utterance_id,first.request_id)
            self.assertEqual(last.tokens,(7,))
            self.assertEqual(owner.calls[-1][2],PCM+b"\x02\x00"*10+PCM)
            new=stream.feed(PCM,final=True)
            self.assertNotEqual(new.utterance_id,last.utterance_id)
            self.assertIsNone(new.first_ms)
            self.assertIsNone(new.first_visible)
            self.assertEqual(owner.calls[-1][2],PCM)

    def test_general_four_port_concurrency_release_and_owner_drain(self):
        self.register(workers=2)
        with general(4) as (ports,owner), StreamClient(self.root,ports) as client, ExitStack() as stack:
            streams=[stack.enter_context(client.open("fr")) for _ in range(8)]
            order = [s.port for s in streams[:4]]
            self.assertCountEqual(order, ports)
            self.assertEqual([s.port for s in streams],order*2)
            self.assertTrue(all(ports.index(order[i])//2 != ports.index(order[i+1])//2 for i in range(3)))
            owner.barrier=threading.Barrier(8)
            with ThreadPoolExecutor(8) as workers:
                jobs=[workers.submit(s.feed,PCM,final=True) for s in streams]
                results=[f.result(timeout=6) for f in jobs]
            self.assertEqual(len({r.request_id for r in results}),8)
            streams[5].close()
            again=client.open("en")
            self.assertEqual(again.port,streams[5].port)
            client.close()
            with self.assertRaisesRegex(RuntimeError,"closed"):
                again.feed(PCM)
            with self.assertRaisesRegex(RuntimeError,"closed"):
                client.open("en")
            owner.barrier=None
            with StreamClient(self.root,ports).open("en") as other:
                self.assertTrue(other.feed(PCM,final=True).final)

    def test_four_ports_balance_workers_after_churn_and_keep_stream_affinity(self):
        self.register(workers=2)
        with general(4) as (ports,_):
            for start in range(4):
                with patch.object(CLIENT["os"], "urandom", return_value=bytes([start])):
                    client = StreamClient(self.root, ports)
                with client:
                    self.assertEqual(client.ports, tuple(ports))
                    first = client.open("en")
                    chosen = ports.index(first.port)
                    self.assertEqual(chosen, (0,2,1,3)[start])
                    preview = first.feed(PCM)
                    others = [client.open("en") for _ in range(3)]
                    for stream in others:
                        stream.close()
                    second = client.open("fr")
                    self.assertNotEqual(chosen//2, ports.index(second.port)//2)
                    hits = Counter()
                    for _ in range(8):
                        with client.open("fr") as temporary:
                            hits[temporary.port] += 1
                    remaining = set(ports)-{first.port,second.port}
                    self.assertEqual(hits, Counter({p:4 for p in remaining}))
                    last = first.feed(PCM, final=True)
                    self.assertEqual((preview.port,last.port), (first.port,first.port))
                    self.assertEqual(last.samples, 32000)

    def test_four_ports_rotate_both_pairs_across_independent_waves(self):
        self.register(workers=2)
        with general(4) as (ports,_), StreamClient(self.root, ports) as client:
            counts = Counter()
            for _ in range(8):
                with client.open("fr") as a, client.open("en") as b:
                    self.assertNotEqual(ports.index(a.port)//2, ports.index(b.port)//2)
                    counts.update((a.port,b.port))
            self.assertEqual(counts, Counter({p:4 for p in ports}))

    def test_general_http_and_identity_failures_no_retry_or_reset(self):
        with general() as (ports,owner), StreamClient(self.root,ports) as client:
            for mode,status in (("reject",429),("wrong_pcm",200),("wrong_tokens",200),("no_eos",422),("empty",200)):
                with self.subTest(case=mode),client.open("en") as stream:
                    before=len(owner.calls)
                    owner.mode=mode
                    with self.assertRaises(RecognitionError) as failed:
                        stream.feed(PCM,final=True)
                    self.assertEqual(failed.exception.status,status)
                    if mode=="reject":
                        self.assertEqual(failed.exception.partial["error"],"queue_full")
                    with self.assertRaisesRegex(RuntimeError,"closed"):
                        stream.feed(PCM,final=True)
                    self.assertEqual(len(owner.calls),before+1)
            owner.cfg["options"]["model"]="other"
            with client.open("fr") as stream,self.assertRaises(RecognitionError) as failed:
                stream.feed(PCM)
            self.assertEqual(failed.exception.status,409)

    def test_connection_limit_is_not_a_malformed_reply(self):
        with general(connections=1) as (ports,owner), StreamClient(self.root,ports) as client:
            a,b=client.open("fr"),client.open("en")
            with self.assertRaises(RecognitionError) as failed:
                client.open("en")
            self.assertEqual((failed.exception.status,failed.exception.partial["error"]),(503,"connection_limit"))
            self.assertFalse(owner.calls)
            self.assertTrue(a.feed(PCM,final=True).final and b.feed(PCM,final=True).final)

    def test_invalid_configuration_language_and_chunk_never_dispatch_audio(self):
        with general() as (ports,owner):
            for invalid in ([ports[0]]*2,ports[:1],[ports[0],0],["host",ports[1]]):
                with self.assertRaises(ValueError):
                    StreamClient(self.root,invalid)
            with StreamClient(self.root,ports) as client:
                with self.assertRaises(ValueError):
                    client.open("xx")
                for data in (PCM[:-2],PCM*4+b"\x00\x00",PCM+b"1"):
                    with client.open("fr") as stream,self.assertRaises(ValueError):
                        stream.feed(data)
                owner.lane="wrong"
                with self.assertRaises(RecognitionError):
                    client.open("fr")
            self.assertFalse(owner.calls)

    def test_close_waits_for_in_flight_response(self):
        with general() as (ports,owner), StreamClient(self.root,ports) as client, ThreadPoolExecutor(2) as workers:
            owner.mode="hold"
            stream=client.open("en")
            active=workers.submit(stream.feed,PCM,final=True)
            self.assertTrue(owner.started.wait(2))
            drained=workers.submit(client.close)
            try:
                with self.assertRaises(TimeoutError):
                    drained.result(timeout=.05)
            finally:
                owner.release.set()
            self.assertTrue(active.result(timeout=2).final)
            drained.result(timeout=2)
            self.assertEqual(len(owner.calls),1)

    def test_timeout_is_terminal_for_this_stream(self):
        with general() as (ports,owner), StreamClient(self.root,ports,timeout=.25) as client:
            owner.mode="hold"
            with client.open("en") as stream:
                try:
                    with self.assertRaises(TimeoutError):
                        stream.feed(PCM)
                finally:
                    owner.release.set()
                with self.assertRaisesRegex(RuntimeError,"closed"):
                    stream.feed(PCM)
            self.assertEqual(len(owner.calls),1)

    def test_server_close_never_migrates_a_prefix(self):
        with general() as (ports,owner), StreamClient(self.root,ports) as client:
            with client.open("en") as stream:
                owner.servers[0].closing=True
                self.assertTrue(stream.feed(PCM).visible)
                with self.assertRaisesRegex(RuntimeError,"closed"):
                    stream.feed(PCM,final=True)
            self.assertEqual(len(owner.calls),1)

    def test_explicit_reset_with_an_in_flight_request(self):
        with general() as (ports,owner), StreamClient(self.root,ports) as client, ThreadPoolExecutor(1) as workers:
            owner.mode="hold"
            with client.open("en") as stream:
                task=workers.submit(stream.feed,PCM)
                try:
                    self.assertTrue(owner.started.wait(3))
                    stream.reset()
                    with self.assertRaisesRegex(RecognitionError,"cancelled"):
                        task.result(timeout=2)
                finally:
                    owner.release.set()
                with self.assertRaisesRegex(RuntimeError,"closed"):
                    stream.feed(PCM,final=True)
            self.assertEqual(len(owner.calls),1)

    def test_native_draft_reset_identity_and_no_implicit_retry(self):
        seen=[]
        def emulate(ctrl,token):
            while not ctrl.stop.is_set():
                for job in ctrl.take():
                    seen.append((job.pcm,job.draft9,job.preview804))
                    job.dispatch8=time.perf_counter()
                    ctrl.finish(job,200,language=job.lang,text="ok",tokens9=[token],token_count=1,
                                eos=True,truncated=False,accepted9=int(list(job.draft9)==[token]))
        with self.native(emulate) as (ports,ctrl), StreamClient(self.root,ports) as client:
            with client.open() as stream:
                one=stream.feed(PCM)
                two=stream.feed(PCM,final=True)
                three=stream.feed(PCM)
                self.assertEqual((one.tokens,two.tokens,three.tokens),((250,),)*3)
                self.assertEqual(seen,[(PCM,(),True),(PCM*2,(250,),False),(PCM,(),True)])
                ctrl.run_id="replacement"
                with self.assertRaises(RecognitionError) as error:
                    stream.feed(PCM,final=True)
                self.assertEqual(error.exception.status,409)
                self.assertEqual(len(seen),3)
            with self.assertRaises(RecognitionError):
                client.open()

    def test_native_discovery_binds_the_announced_run_before_sending_audio(self):
        with self.native() as (ports,ctrl):
            folder = self.root/"native/serve.current/run"
            folder.mkdir(parents=True)
            model = json.loads((self.root/"report.json").read_text())["model_id"]
            ready = dict(stage="ready",ready=True,model_id=model,variant="native",run_id=ctrl.run_id,ports=ports)
            path = folder/"status.json"
            path.write_text(json.dumps(ready))
            old = self.root/"native/serve.previous/run"
            (old/"service").mkdir(parents=True)
            (old/"status.json").write_text(json.dumps(ready))
            (old/"service/exit.json").touch()
            with StreamClient(self.root) as client,client.open() as stream:
                self.assertEqual(client.ports,tuple(ports))
                self.assertTrue(stream.feed(PCM,final=True).final)
            path.write_text(json.dumps(dict(ready,run_id="previous")))
            with StreamClient(self.root) as client,self.assertRaises(RecognitionError):
                client.open()
            self.assertEqual(ctrl.stats["admitted"],1)
            path.write_text(json.dumps(dict(ready,stage="completed",ready=False)))
            with self.assertRaisesRegex(ValueError,"native service"):
                StreamClient(self.root)

    def test_native_two_ports_and_explicit_empty_commit(self):
        with self.native() as (ports,ctrl), StreamClient(self.root,ports) as client:
            with client.open() as a,client.open() as b:
                self.assertEqual((a.port,b.port),tuple(ports))
                a.feed(PCM)
                last=a.feed(b"",final=True)
                self.assertEqual((last.samples,last.visible,last.final),(16000,True,True))
                self.assertEqual(b.feed(PCM*2,final=True).samples,32000)
            self.assertFalse(ctrl.stop.is_set())
            self.assertEqual(ctrl.stats["admitted"],3)

    def test_cli_withholds_text_and_does_not_stop_live_owner(self):
        wav=self.root/"a.wav"
        with wave.open(str(wav),"wb") as f:
            f.setparams((1,2,16000,0,"NONE","NONE"))
            f.writeframes(PCM*2)
        with general() as (ports,owner):
            cmd=[sys.executable,"-IBS",SCRIPT,self.root,wav,"--language","fr","--ports",*map(str,ports)]
            result=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=5)
            first,last=map(json.loads,result.stdout.splitlines())
            self.assertNotIn("text",last)
            self.assertNotIn("tokens",first)
            self.assertEqual((first["final"],last["final"],last["samples"]),(False,True,32000))
            result=subprocess.run([*cmd,"--show-text"],check=True,capture_output=True,text=True,timeout=5)
            self.assertEqual(json.loads(result.stdout.splitlines()[-1])["text"],"fixture")
            self.assertEqual(len(owner.calls),4)
            owner.mode="reject"
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=5)
            error=json.loads(result.stdout)
            self.assertEqual((result.returncode,error["status"],error["reason"]),(1,429,"queue_full"))
            self.assertEqual(len(owner.calls),5)

    def test_isolated_delivery_phone_input_and_both_protocols(self):
        stage=self.root/"Optimize"
        for rel in ("tools/stream_client.py","tools/reuse_live.py","tools/recommend_short.py",
                    "tools/voice_table.py","tools/regional_score.py","audio/_phone_decoder.py",
                    "sdk/ascend.py","models/__init__.py","models/whisper/__init__.py",
                    "models/whisper/shape.py","models/whisper/draft.py"):
            target=stage/rel
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/rel,target)
        raw=self.root/"phone.raw"
        raw.write_bytes(bytes(range(256))*64)
        for service in (general(),self.native()):
            with service as (ports,owner):
                cmd=[sys.executable,"-IBS",stage/"tools/stream_client.py",self.root,raw,
                     "--language","fr","--codec","pcma","--ports",*map(str,ports)]
                proc=subprocess.run(cmd,cwd=stage,capture_output=True,text=True,timeout=6)
                self.assertEqual(proc.returncode,0,proc.stderr)
                first,last=map(json.loads,proc.stdout.splitlines())
                self.assertEqual((first["samples"],last["samples"],last["final"]),(16000,32768,True))
                self.assertEqual((first["first_ms"],first["first_visible"]),(last["first_ms"],True))


if __name__=="__main__":
    unittest.main()
