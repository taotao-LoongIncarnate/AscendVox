"""Device-free checks for full-window model batching, memory sizing and receipts."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index+1]).resolve(strict=True)
    del sys.argv[index:index+2]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools")]
import eager_backend
import launcher
import model_cli
import model_runtime
import offline752
import test_registered as fixture
from core.memory import available_host_bytes
from models.whisper.batches import batch_request, bind_width, choose_width
from models.whisper.shape import ABI, execution_plan


class Sim:
    eos = 50257

    def __init__(self, prompts):
        self.prompts = prompts
        self.widths = []

    def infer(self, queries):
        self.widths.append(len(queries))
        values = []
        for query in queries:
            i = query.pcm[0]
            values.append(dict(tokens=[i], text=f"{query.lang}{i}", eos=i != 26,
                               auto_language=False, prompt=self.prompts[query.lang]))
        return values, dict(batch_size=len(queries), decoder_ms=1.25)


class Batches(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.snap = self.root / "reg" / "snap"
        self.snap.mkdir(parents=True)
        self.card = fixture.new_card(self.snap)
        self.card["spec"]["prompts"]["en"] = [50258, 50259, 50360, 50364]
        self.ctx = model_runtime.Binding(self.card,self.snap,self.root/"run","cpu","eager")
        self.ctx.configure_batch("offline", 2)
        self.sim = Sim(self.ctx.spec["prompts"])
        self.one = eager_backend.One(self.ctx, self.sim)
        self.order = self.root / "order.jsonl"
        self.entries = []
        for i, n in enumerate((4, 3, 8, 1, 2), 23):
            name = self.root / f"{i}.pcm"
            pcm = bytes((i, 0)) * n
            name.write_bytes(pcm)
            self.entries.append(dict(path=name.name, language="fr" if i % 2 else "en",
                                     pcm_sha256=hashlib.sha256(pcm).hexdigest(), request_id=f"id{i}"))
        self.write()

    def write(self):
        self.order.write_text("".join(json.dumps(i)+"\n" for i in self.entries))

    def test_reorder_then_restore_mixed_prompts_eos_and_remainder(self):
        self.entries[1]["pcm_sha256"] = "0"*64
        self.entries.extend([dict(self.entries[3],language="de"), None, self.entries[-1]])
        self.write()
        self.ctx.cache_key, self.ctx.runtime = "cpu-test", {}
        with patch("eager_backend.backend",return_value=self.sim):
            code = model_runtime.execute(self.ctx, "offline", [self.order], [], 0)
        self.assertEqual(code,2)
        self.assertEqual(self.sim.widths,[2,2,1])
        result = json.loads((self.ctx.run/"summary.json").read_bytes())
        self.assertEqual(result["physical_widths"], {"1":1, "2":2})
        self.assertEqual(result["stage_ms"]["decoder_ms"], 3.75)
        self.assertEqual(result["calls"], 5)
        summary = result["orders"][0]
        self.assertEqual((summary["failed"], summary["no_eos"]), (4,1))
        self.assertIsNone(summary["complete_x"])
        outputs = self.ctx.run/"outputs"
        actual = [json.loads(line) for line in (outputs/"000.jsonl").read_bytes().splitlines()]
        self.assertEqual([r["index"] for r in actual], list(range(8)))
        self.assertEqual([r["text"] for r in actual], ["fr23","","fr25","en26","fr27","","","fr27"])
        self.assertEqual([r["error"] for r in actual], [None, "pcm_digest_changed", None, "no_eos",
                                                        None, "unsupported_language", "invalid_row", None])
        trace = json.loads((outputs/"000.trace.json").read_bytes())["rows"]
        self.assertEqual([t[0] for t in trace], [2,0,4,7,3])
        self.assertEqual([t[-1] for t in trace], [200,200,200,200,422])
        for t in trace:
            self.assertEqual(t[1:-1], sorted(t[1:-1]))

    def test_singleton_and_batch_validate_the_same_contract(self):
        r = (b"\x17\0", "fr")
        self.assertEqual(self.one.transcribe(*r),self.one.transcribe_batch([r])[0])
        rows, stats = self.sim.infer([NS(pcm=r[0],lang=r[1])])
        for update in (dict(prompt=self.ctx.spec["prompts"]["en"]),dict(tokens=[12]),dict(eos=1),
                       dict(tokens=[True]),dict(tokens=[50257]),dict(tokens=[1]*500),dict(auto_language=True)):
            with patch.object(self.sim,"infer",return_value=([dict(rows[0],**update)],stats)):
                with self.assertRaises(ValueError):
                    self.one.transcribe(*r)
        for response in [([],stats),(rows,dict(batch_size=True)),(rows,dict(batch_size=2))]:
            with patch.object(self.sim,"infer",return_value=response):
                with self.assertRaises(ValueError):
                    self.one.transcribe_batch([r])
        for req in [[],[r]*3,[r,(b"","fr")],[(b"a","fr")],[(r[0],"xx")]]:
            with self.assertRaises(ValueError):
                self.one.transcribe_batch(req)
        self.assertEqual(self.one.calls,2)

    def test_stopped_before_dispatch_and_short_batch_are_not_success(self):
        rows, tasks = offline752.ingest(self.order,["en","fr"])
        halt = threading.Event()
        halt.set()
        self.assertFalse(offline752.execute_batched(self.one,tasks,2,halt))
        self.assertEqual({r["error"] for r in rows},{"owner_stopped"})
        halt.clear()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            offline752.execute_batched(NS(transcribe_batch=lambda _: []),tasks,2,halt)
        with self.assertRaisesRegex(ValueError,"digest"):
            offline752.execute_batched(NS(transcribe_batch=lambda q:[{"pcm_sha256":"bad"}]*len(q)),tasks,2,halt)

    def test_memory_limits_cgroup_and_cpu_request(self):
        meminfo = self.root/"meminfo"
        meminfo.write_text("MemAvailable: 8192 kB\n")
        self.assertEqual(available_host_bytes(meminfo,self.root),8<<20)
        (self.root/"memory.max").write_text(str(5<<20))
        self.assertIsNone(available_host_bytes(meminfo,self.root))
        (self.root/"memory.current").write_text(str(2<<20))
        self.assertEqual(available_host_bytes(meminfo,self.root),3<<20)
        (self.root/"memory.current").write_text(str(6<<20))
        self.assertEqual(available_host_bytes(meminfo,self.root),0)
        (self.root/"memory.max").write_text("max")
        self.assertEqual(available_host_bytes(meminfo,self.root),8<<20)
        meminfo.write_text("unexpected")
        self.assertIsNone(available_host_bytes(meminfo,self.root))

    def test_bound_width_is_in_cache_identity_with_consistent_tensor_shapes(self):
        plan = execution_plan(self.card,"910B3","eager")
        original = plan["graph_key"]
        for free, expected in ((None,1),(1<<20,1),(64<<30,16)):
            width, ev = choose_width(ABI,1550000000,plan,"offline","auto",free)
            self.assertEqual(width,expected)
            self.assertGreater(ev["estimated_row_bytes"],0)
        self.assertEqual(choose_width(ABI,0,plan,"online","auto",64<<30)[0],8)
        self.assertEqual(choose_width(ABI,0,plan,"offline",7,None)[0],7)
        self.assertEqual(choose_width(ABI,0,self.ctx.plan,"offline","auto",64<<30)[0],4)
        bind_width(plan,"auto",4)
        self.assertNotEqual(original,plan["graph_key"])
        self.assertEqual(plan["cache"]["self"][2],4)
        self.assertEqual(plan["cache"]["cross"][2],4)
        self.assertEqual(plan["graphs"]["encoder_input"],[4,128,3000])
        self.assertEqual(plan["graphs"]["encoder_output"],[4,1500,1280])
        self.assertEqual(plan["slots"],1)
        self.assertEqual(batch_request("online","20"),20)
        for width in ["0","21","-1","3.5",True,"３",1.0]:
            with self.assertRaises(ValueError):
                batch_request("online",width)
        with self.assertRaises(ValueError):
            bind_width(execution_plan(self.card),2,2)
        self.ctx.cache_key = "already_loaded"
        with self.assertRaises(ValueError):
            self.ctx.configure_batch("offline",4)
        with patch.dict(os.environ,{"ASCENDVOX_CPU_THREADS":"0"}):
            with self.assertRaisesRegex(ValueError,"THREADS"):
                self.ctx.prepare_inputs()

    def test_file_only_contract_and_explicit_conflicts(self):
        args = ["offline","--registered",str(self.snap.parent),"--manifest",str(self.order),
                "--run",str(self.root/"out"),"--batch-size"]
        with patch.object(launcher,"digest",side_effect=AssertionError), \
                patch("model_registry.registration_path",return_value=self.snap.parent):
            self.assertEqual(launcher.route(args+["auto"]), "none")
        with patch.object(model_cli,"verify",return_value=(self.card,self.snap)), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            for width in ["auto","32"]:
                model_cli.cli(args+[width,"--check"],0)
                result=json.loads(out.getvalue().splitlines()[-1])
                self.assertFalse(result["device_verified"])
                self.assertEqual(result["plan"]["engine"],"eager")
                self.assertEqual(result["batch_selection_deferred"],width=="auto")
            self.assertEqual(result["plan"]["batch_size"],32)
            for tail in [["33"],["0"],["1","--engine","direct"],["auto","--calibration-manifest","x"],
                         ["2","--selection","x"],["3","--offline-policy","fast"]]:
                with self.assertRaises(SystemExit):
                    model_cli.cli(args+tail+["--check"],0)

    def test_warmup_exercises_all_widths_and_has_distinct_accounting(self):
        from serving.warmup import bind, verify
        plan = self.ctx.plan
        old_key = plan["graph_key"]
        bind(plan,True)
        self.assertNotEqual(plan["graph_key"],old_key)
        self.sim.sync = unittest.mock.Mock()
        info = self.one.warmup(lambda: False,iter([10,15]).__next__)
        self.sim.sync.assert_called_once()
        self.assertEqual(self.sim.widths,[1,2])
        self.assertEqual(self.one.calls,0)
        self.assertFalse(self.one.widths)
        self.assertFalse(self.one.stage_ms)
        self.assertEqual(self.one.frontend_evidence()["rows"],0)
        record = dict(execution_plan=plan,warmup=info,start_ns=2,ready_ns=16)
        self.assertEqual(verify(record)["calls"],3)
        for broken in (dict(calls=True),dict(physical_widths={"1":1}),dict(language=None),
                       dict(end_ns=20),dict(eos_rows=4),dict(begin_ns=0),dict(samples_per_row=0)):
            with self.subTest(broken=broken),self.assertRaises(ValueError):
                verify(dict(record,warmup=dict(info,**broken)))
        with self.assertRaisesRegex(ValueError,"unexpected"):
            verify(dict(record,execution_plan={}))
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            self.one.warmup(lambda:True,lambda:10)
        self.one.transcribe(b"\x17\x00", "en")
        self.assertEqual(self.one.calls,1)
        with self.assertRaises(ValueError):
            self.one.warmup(lambda:False,lambda:10)

    def test_offline_encoder_validation_matches_published_widths_and_fails_closed(self):
        from models.whisper.encoder_attention import Work, bind, validate_work
        plan=self.ctx.plan
        bind(plan,self.ctx.geom,"packed")
        model_runtime.bind_eager_options(plan,threads=1)
        tracker=self.one.encoder_work=Work(plan["encoder_trial"],2)
        tracker.nbytes=tracker.spec["packed_bytes"]
        infer=self.sim.infer
        def attend(batch):
            tracker.position=tracker.spec["layers"]
            return infer(batch)
        self.sim.infer=attend
        self.ctx.run.mkdir()
        # One negative EOS fixture means rc=2, but the owner and both
        # physical widths are valid and must pass the receipt check.
        self.assertEqual(eager_backend.offline(self.ctx,self.one,[self.order],0),2)
        report=json.loads((self.ctx.run/"summary.json").read_bytes())
        self.assertTrue(report["stopped_cleanly"])
        self.assertEqual(report["physical_widths"],{"1":1,"2":2})
        validate_work(plan,report)
        self.ctx.run=self.root/"rejected"
        self.ctx.run.mkdir()
        tracker.nbytes+=1
        with self.assertRaisesRegex(ValueError,"encoder trial execution"):
            eager_backend.offline(self.ctx,self.one,[self.order],0)
        self.assertFalse(json.loads((self.ctx.run/"summary.json").read_bytes())["stopped_cleanly"])

    def test_encoder_warmup_and_live_attention_are_reported_separately(self):
        from models.whisper.encoder_attention import Work, bind, validate_work
        from serving.warmup import bind as warm, verify
        plan = self.ctx.plan
        bind(plan,self.ctx.geom,"packed")
        model_runtime.bind_eager_options(plan,threads=1)
        warm(plan,True)
        self.sim.sync=unittest.mock.Mock()
        tracker = self.one.encoder_work = Work(plan["encoder_trial"],2)
        tracker.nbytes = tracker.spec["packed_bytes"]
        infer = self.sim.infer
        def attend(batch):
            self.assertEqual(tracker.live,len(batch))
            tracker.position=tracker.spec["layers"]
            return infer(batch)
        self.sim.infer=attend
        info=self.one.warmup(lambda:False,iter([10,15]).__next__)
        record=dict(execution_plan=plan,warmup=info,start_ns=2,ready_ns=16)
        proof=verify(record)["encoder_work"]
        self.assertEqual(proof["batches"],{"1":1,"2":1})
        self.assertEqual(tracker.evidence()["calls"],0)
        with self.assertRaises(ValueError):
            tracker.mark_warm()
        self.one.transcribe(b"\x01\x00","en")
        self.assertEqual(proof["physical_rows"],3)
        self.assertEqual(tracker.evidence()["batches"],{"1":1})
        validate_work(plan,dict(physical_widths={"1":1},calls=1,encoder_work=tracker.evidence()))
        with self.assertRaises(ValueError):
            verify(dict(record,warmup=dict(info,encoder_work=tracker.evidence())))
        with self.assertRaises(ValueError):
            validate_work(plan,dict(physical_widths={"1":1},calls=1,encoder_work=proof))

    def test_short_window_up_expands_to_the_registered_online_plan(self):
        import start_service
        from models.whisper.shape import emit
        inputs=["--registered",str(self.snap.parent),"--run",str(self.root/"out"),
                "--profile","general","--short-window","--batch-size","4"]
        profile=self.root/"short-profile.json"
        emit(profile,dict(model_id=self.card["model_id"],teacher_rows=4,calibration_sha256="a"*64,
                          schema="whisper-c288-v1",method="position_fit4_v1",
                          positions=list(range(206,282)),mass=[17.0]*72+[16.0]*4))
        pin=hashlib.sha256(profile.read_bytes()).hexdigest()
        with patch("model_registry.registration_path",return_value=self.snap.parent), \
                patch.object(model_cli,"verify",return_value=(self.card,self.snap)), patch.dict(os.environ), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            for fitted in (False, True):
                flags=["--short-profile",str(profile),"--short-profile-sha256",pin] if fitted else []
                args=start_service.online(inputs+flags)
                self.assertEqual("--short-positions" in args,not fitted)
                self.assertEqual(launcher.route(args),"none")
                self.assertEqual(model_cli.cli([args[0],*args[3:],"--check"],0),0)
                plan=json.loads(out.getvalue().splitlines()[-1])["plan"]
                self.assertEqual((plan["encoder_trial"]["mode"],plan["decoder_trial"]["mode"],
                                  plan["eager_frontend"],plan["eos_interval"],plan["batch_size"]),
                                 ("short-graph","vector-graph","npu-dft",4,4))
                window=plan["short_window"]
                self.assertEqual(window["method"],"position_fit4_v1" if fitted else "graded_5_2_v1")
                self.assertEqual(window.get("profile_sha256"),pin if fitted else None)
            boosted=start_service.online(inputs+["--preview-boost-ms","24","--early-eos","dispatch"])
            self.assertEqual(model_cli.cli([boosted[0],*boosted[3:],"--check"],0),0)
            self.assertEqual(json.loads(out.getvalue().splitlines()[-1])["plan"]["preview_boost_ms"],24)
            for mode in ("shadow","dispatch"):
                args=start_service.online(inputs+["--early-eos",mode])
                check=[args[0],*args[3:],"--check"]
                self.assertEqual(model_cli.cli(check,0),0)
                plan=json.loads(out.getvalue().splitlines()[-1])["plan"]
                self.assertEqual(plan["early_eos"],mode)
                with patch.dict(os.environ,ASCENDVOX_EAGER_FRONTEND="full"), self.assertRaises(ValueError):
                    model_cli.cli(check,0)
            with self.assertRaises(SystemExit):
                start_service.online(inputs+["--device","cpu"])

    def test_fitted_c256_selects_each_physical_route_without_a_width_override(self):
        import start_service
        from models.whisper.shape import digest, emit
        profile = self.root/"short-profile.json"
        emit(profile,dict(model_id=self.card["model_id"],teacher_rows=4,calibration_sha256="a"*64,
                          schema="whisper-c256-v1",method="position_fit4_v1",
                          positions=list(range(206,250)),mass=[29.0]*32+[30.0]*12))
        inputs=["--registered",str(self.snap.parent),"--run",str(self.root/"out")]
        flags=["--short-profile",str(profile),"--short-profile-sha256",digest(profile),"--short-repeat-guard"]
        with patch("model_registry.registration_path",return_value=self.snap.parent), \
                patch.object(model_cli,"verify",return_value=(self.card,self.snap)), \
                patch.dict(os.environ,ASCENDVOX_EAGER_FRONTEND="npu-dft"), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            for frames, extra in [(288, []), (256, ["--short-frames","256"])]:
                with patch.object(model_cli,"prepare_short",return_value={}) as prepare:
                    model_cli.cli(["prepare-short",*inputs,"--manifest",str(self.order),
                                   "--expect-id",self.card["model_id"],*extra],0)
                    self.assertEqual(prepare.call_args.args[0].short_frames,frames)
            for task,width in [("offline",1),("offline",8),("online",8)]:
                if task=="online":
                    online = start_service.online([*inputs,*flags,"--profile","general","--short-window",
                                                   "--batch-size",str(width),"--early-eos","dispatch"])
                    cmd=[online[0],*online[3:]]
                else:
                    cmd=[task,*inputs,*flags,"--manifest",str(self.order),"--batch-size",str(width),
                         "--encoder-attention","short-graph","--decoder-mode","vector-graph","--eos-interval","4"]
                self.assertEqual(model_cli.cli(cmd+["--check"],0),0)
                plan=json.loads(out.getvalue().splitlines()[-1])["plan"]
                self.assertEqual(plan["short_window"]["profile_sha256"],digest(profile))
                self.assertEqual(plan["encoder_trial"]["rows"],256)
                self.assertEqual(plan["graphs"]["encoder_output"][:2],[width,256])
                self.assertEqual(plan["cache"]["cross"][-2],256)
                self.assertEqual(plan["decoder_trial"]["cross_kernel"],"av_cross256")
                self.assertEqual(plan.get("early_eos"),"dispatch" if task=="online" else None)
                self.assertIn("short_repeat_guard",plan)

    def test_online_launchers_agree_on_eager_batch_width(self):
        import start_service
        inputs=["--registered",str(self.snap.parent),"--run",str(self.root/"out"),"--device","cpu"]
        with patch("model_registry.registration_path",return_value=self.snap.parent), \
                patch.object(model_cli,"verify",return_value=(self.card,self.snap)), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            warm=start_service.online(inputs+["--profile","general","--warmup"])
            self.assertIn("--warmup",warm)
            self.assertEqual(warm[warm.index("--batch-size")+1],"1")
            self.assertEqual(model_cli.cli(["online",*inputs,"--warmup","--check"],0),0)
            receipt=json.loads(out.getvalue().splitlines()[-1])
            self.assertEqual(receipt["plan"]["online_warmup"],"silence_all_widths_v1")
            self.assertEqual(launcher.route(["online","--registered",str(self.snap.parent),"--warmup"]),"none")
            trace=["--diagnose-batches"]
            traced=start_service.online(inputs+["--profile","general",*trace])
            self.assertIn("--diagnose-batches",traced)
            self.assertEqual(traced[traced.index("--batch-size")+1],"1")
            self.assertEqual(launcher.route(["online",*inputs,*trace]),"none")
            self.assertEqual(model_cli.cli(["online",*inputs,*trace,"--check"],0),0)
            plan=json.loads(out.getvalue().splitlines()[-1])["plan"]
            self.assertEqual((plan["engine"],plan["batch_trace"]),("eager","replay_batches_v1"))
            with self.assertRaises(SystemExit):
                start_service.online(inputs+["--profile","short144",*trace])
            with self.assertRaises(SystemExit):
                model_cli.cli(["online",*inputs,*trace,"--engine","direct","--check"],0)
            enc=start_service.online(inputs+["--profile","general","--encoder-attention","packed"])
            self.assertEqual(enc[enc.index("--batch-size")+1],"1")
            self.assertEqual(enc[enc.index("--encoder-attention")+1],"packed")
            self.assertEqual(launcher.route(["online",*inputs,"--encoder-attention","packed"]),"none")
            self.assertEqual(model_cli.cli(["online",*inputs,"--encoder-attention","packed","--check"],0),0)
            self.assertEqual(json.loads(out.getvalue().splitlines()[-1])["plan"]["encoder_trial"]["mode"],"packed")
            for option in (["--encoder-attention","packed"],["--eos-interval","2"]):
                self.assertEqual(launcher.route(["offline","--registered",str(self.snap.parent),*option]),"none")
            wait=["--batch-wait-ms","4","--eos-interval","2","--batch-size","4"]
            launched=start_service.online(inputs+["--profile","general",*wait])
            for key,value in zip(wait[::2],wait[1::2],strict=True):
                self.assertEqual(launched[launched.index(key)+1],value)
            for pair in (wait[:2],wait[2:4]):
                self.assertEqual(launcher.route(["online",*inputs,*pair]),"none")
            self.assertEqual(model_cli.cli(["online",*inputs,*wait,"--check"],0),0)
            bound=json.loads(out.getvalue().splitlines()[-1])["plan"]
            self.assertEqual((bound["batch_wait_ms"],bound["eos_interval"],bound["batch_size"]),(4,2,4))
            for bad in (["--batch-wait-ms","-1"],["--batch-wait-ms","21"],["--eos-interval","3"]):
                with self.assertRaises(SystemExit):
                    start_service.online(inputs+bad)
                with self.assertRaises(SystemExit):
                    model_cli.cli(["online",*inputs,*bad,"--check"],0)
            queue=["--queue-capacity","48"]
            wide=start_service.online(inputs+["--profile","general",*queue])
            self.assertEqual(wide[wide.index("--queue-capacity")+1],"48")
            self.assertEqual(wide[wide.index("--batch-size")+1],"1")
            self.assertEqual(launcher.route(["online",*inputs,*queue]),"none")
            self.assertEqual(model_cli.cli(["online",*inputs,*queue,"--check"],0),0)
            plan=json.loads(out.getvalue().splitlines()[-1])["plan"]
            self.assertEqual((plan["engine"],plan["queue_capacity"],plan["batch_size"]),("eager",48,1))
            with self.assertRaises(SystemExit):
                start_service.online(inputs+["--queue-capacity","65"])
            with self.assertRaises(SystemExit):
                model_cli.cli(["online",*inputs,*queue,"--engine","direct","--check"],0)
            for width in ["1","20","auto"]:
                args=start_service.online(inputs+["--profile","general","--batch-size",width])
                self.assertEqual(launcher.route(args),"none")
                self.assertEqual(args[args.index("--batch-size")+1],width)
                pairs=args[0:1]+args[3:]+["--check"]
                self.assertEqual(model_cli.cli(pairs,0),0)
                receipt=json.loads(out.getvalue().splitlines()[-1])
                self.assertEqual(receipt["plan"]["engine"],"eager")
                self.assertEqual(receipt["batch_selection_deferred"],width=="auto")
            for tail in [["21"],["auto","--profile","short144"],["2","--calibration","x"],
                         ["3","--engine","direct"],["1","--selection","x"]]:
                with self.assertRaises(SystemExit):
                    start_service.online(inputs+["--batch-size"]+tail)


if __name__ == "__main__":
    unittest.main(verbosity=2)
