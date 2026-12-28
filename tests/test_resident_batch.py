"""Resident Direct order handoff without an accelerator or third-party packages."""
from contextlib import contextmanager
import io
import hashlib
import wave
import json
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TOOL = runpy.run_path(str(ROOT / "tools/resident_batch.py"))
QUEUE = NS(**runpy.run_path(str(ROOT / "deployment/field/rc21/native_dhi_queue.py")))
Session = TOOL["session_type"](QUEUE)
MODEL = "wsp-" + "0"*64
WEIGHT = "1"*64


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


class Resident(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        save(root/MODEL/"model.json", dict(model_id=MODEL, files={"model.safetensors": WEIGHT}))
        self.winner = dict(route="short-graded", batch_size=32, exit_code=0, eligible=True, weights_sha256=WEIGHT,
                           frames=288, repeat_guard=False)
        self.report = dict(schema="ascendvox-optimize-v1", status="selected", selection=self.winner, backend="direct",
                           registered=str(root/MODEL), folder=str(root), details=str(root/"batch/report.json"),
                           route="batch", inspected_registration=True, preview_only=False, model_id=MODEL,
                           command="do not execute this field")
        self.details = dict(schema="ascendvox-auto-batch-v1", status="selected", selection=self.winner,
                            trials=[self.winner], model_id=MODEL)
        self.a = self.select()
        self.a.run = root/"session"
        self.a.manifest = root/"first.jsonl"
        self.a.manifest.write_bytes(b"first")
        self.a.idle_seconds = 1
        self.plan = dict(model_id=MODEL, weights_sha256=WEIGHT, device="910B3", dtype="float16",
                         batch_size=32, eager_frontend="npu-dft", eos_interval=4,
                         short_window=dict(method="graded_5_2_v1",rows=288),
                         encoder_trial=dict(mode="short-graph"), decoder_trial=dict(mode="vector-graph"))

    def select(self):
        save(self.root/"report.json", self.report)
        save(self.root/"batch/report.json", self.details)
        return TOOL["selection"](self.root)

    def test_route_and_registration(self):
        with patch("subprocess.run", side_effect=AssertionError):
            self.assertEqual(self.select().winner, self.winner)
        for field, value in (("status","review"),("backend","docker"),("preview_only",True),
                             ("route","general"),("model_id","other"),("selection",dict(self.winner, batch_size=8))):
            with self.subTest(field=field),patch.dict(self.report,{field:value}),self.assertRaises(ValueError):
                self.select()
        with patch.dict(self.winner, weights_sha256="3"*64), self.assertRaisesRegex(ValueError,"wrong_weights"):
            self.select()

    def test_fitted_window_and_dhi(self):
        profile = self.root/"file with spaces"
        profile.write_bytes(b"verified fit")
        self.winner.update(route="short-fitted-256",repeat_guard=True,frames=256,
                           profile=str(profile),profile_sha256=TOOL["sha"](profile))
        self.assertEqual(self.select().winner, self.winner)
        profile.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError,"wrong_fit"):
            self.select()
        large = "lv3-"+"2"*64
        self.report.update(registered=str(self.root/large),model_id=large)
        self.details["model_id"] = large
        save(self.root/large/"model.json",dict(model_id=large, files={"model.safetensors":WEIGHT}))
        self.winner.update(route="dhi",calibration_sha256="4"*64)
        fit = self.root/"batch/dhi/calibration/calibration_data.json"
        save(fit,dict(prepared_for=large,sha256="4"*64))
        self.assertEqual(self.select().calibration,fit.parent)
        save(fit,dict(prepared_for=MODEL,sha256="4"*64))
        with self.assertRaisesRegex(ValueError,"wrong_calibration"):
            self.select()

    def test_wrong_execution_plan(self):
        check = TOOL["check_plan"]
        check(self.a,self.plan)
        for key,value in (("model_id","other"),("batch_size",31),("eos_interval",1),
                          ("short_window",dict(method="graded_5_2_v1",rows=256)),("eager_frontend","full")):
            with self.subTest(key=key),self.assertRaises(ValueError):
                check(self.a,dict(self.plan,**{key:value}))

    @contextmanager
    def session(self):
        events = io.BytesIO()
        with (self.root/"stdout").open("wb") as channel:
            s = Session(self.a, events, channel.fileno())
            s.first_pin = TOOL["sha"](self.a.manifest)
            yield s,events

    def trace(self, session, i, failed=0):
        p = session.live/"outputs"/f"{i:03d}"
        entry = dict(number=i,count=1,sample_count=16000,success_samples=16000*(1-failed),
                     begin=1,finish=1000000001,elapsed_s=1.,failed=failed,empty=0,no_eos=failed,
                     all_complete=not failed)
        save(p.with_suffix(".trace.json"),dict(summary=entry))
        save(p.with_suffix(".jsonl"),dict(ok=not failed))
        return entry

    def test_orders_are_dynamic_and_partial_delivery_is_visible(self):
        with self.session() as (s,events):
            gen=s.eager_orders()
            self.assertEqual(next(gen),self.a.manifest)
            first = self.trace(s,0)
            def more():
                self.assertEqual(s.receipts[0]["state"], "complete")
                if s.sent == 1:
                    later=self.root/"second.jsonl"
                    later.write_bytes(b"new order")
                    return later
                s.reason="eof"
            s.next_path=more
            self.assertEqual(next(gen).read_bytes(),b"new order")
            second = self.trace(s,1,failed=1)
            self.assertEqual(list(gen), [])
            self.assertEqual(s.receipts[1]["state"],"incomplete")
            self.assertIsNone(s.receipts[1]["complete_x"])
            self.assertEqual([json.loads(x)["event"] for x in events.getvalue().splitlines()],
                             ["ready","accepted","order","accepted","order"])
            summary = dict(execution_plan=self.plan,engine="eager",model=MODEL,orders=[first,second],
                           start_ns=QUEUE.START,ready_ns=QUEUE.START+10,exit_ns=QUEUE.START+20,stopped_cleanly=True)
            save(s.live/"summary.json",summary)
            self.assertEqual(s.complete(2)["native_exit"],2)

    def test_cache_uses_only_this_batch_and_counts_padding(self):
        widths, seen = {32: 1, 11: 1}, []
        def infer(rows):
            seen.append(rows)
            return list(rows)
        call = TOOL["CachedTail"](NS(widths=widths, transcribe_batch=infer))
        self.assertEqual(call([1, 2, 3]), [1, 2, 3])
        self.assertEqual(seen[-1], [1, 2, 3] + [1]*8)
        self.assertEqual(call(list(range(17))), list(range(17)))
        self.assertEqual(seen[-1], list(range(17)) + [0]*15)
        self.assertEqual(call([9]*11), [9]*11)
        self.assertEqual(call([7]*32), [7]*32)
        self.assertEqual(call.padding, 23)
        widths.clear()
        self.assertEqual(call([5, 6]), [5, 6])
        self.assertEqual(call.padding, 23)

    def test_directory_and_csv_keep_every_recording(self):
        self.a.run.mkdir()
        self.a.language = None
        self.a.prompts = ["en","ig"]
        folder = self.root/"订单"
        for lang in ("en","ig"):
            (folder/lang).mkdir(parents=True)
            for i in range(9):
                with wave.open(str(folder/lang/f"{i}.wav"),"wb") as f:
                    f.setparams((1,2,16000,0,"NONE","NONE"))
                    f.writeframes(bytes(160))
        prepare = TOOL["order_manifest"]
        path = prepare(self.a,folder,0)
        entries = list(map(json.loads,path.read_text().splitlines()))
        self.assertEqual(len(entries),18)
        self.assertEqual(entries[-1],dict(request_id="ig/8.wav", language="ig",
                                          path=str(folder/"ig/8.wav")))
        self.assertEqual(path,prepare(self.a,path,1))
        self.assertEqual(len(list(self.a.run.glob("*"))),1)
        table=folder/"order.csv"
        table.write_text("request_id,path,language\nx,ig/1.wav,ig\ny,en/1.wav,en\n")
        result=prepare(self.a,table,1)
        self.assertEqual([x["request_id"] for x in map(json.loads,result.read_text().splitlines())],["x","y"])
        with self.assertRaisesRegex(ValueError,"language"):
            prepare(self.a,folder/"en/0.wav",2)
        self.a.prompts=["en"]
        self.assertEqual(json.loads(prepare(self.a,folder/"en/0.wav",3).read_bytes())["language"],"en")

    def test_partitioned_orders_keep_prompts_and_reject_an_unregistered_language(self):
        self.a.run.mkdir()
        self.a.language = "en"
        self.a.prompts = ["en", "ig"]
        source = self.root/"mixed"
        for rel in ("test/ig/call.wav","test/wav/base.wav"):
            path = source/rel
            path.parent.mkdir(parents=True)
            with wave.open(str(path),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","NONE"))
                f.writeframes(bytes(160))
        order = TOOL["order_manifest"](self.a, source, 0)
        rows = [json.loads(line) for line in order.read_text().splitlines()]
        self.assertEqual([r["language"] for r in rows],["ig","en"])
        self.a.prompts = ["en"]
        with self.assertRaisesRegex(ValueError,"use_registered_language"):
            TOOL["order_manifest"](self.a, source, 1)

    def test_production_uses_the_tuning_decoder_for_phone_audio(self):
        self.a.run.mkdir()
        self.a.language = None
        self.a.prompts = ["en"]
        raw = self.root/"clip.raw"
        raw.write_bytes(bytes(range(256))*40)
        wav = self.root/"8k.wav"
        with wave.open(str(wav),"wb") as f:
            f.setparams((1,2,8000,0,"NONE","NONE"))
            f.writeframes(raw.read_bytes())
        table=runpy.run_path(str(ROOT/"tools/voice_table.py"))
        order=self.root/"phone.csv"
        order.write_text("path,codec\nclip.raw,pcma\nclip.raw,pcmu\nclip.raw,s16le\n8k.wav,wav\n")
        items=list(map(json.loads,TOOL["order_manifest"](self.a,order,0).read_bytes().splitlines()))
        self.assertEqual(len(items),4)
        for row,codec in zip(items,("pcma","pcmu","s16le","wav")):
            pcm,_,_=table["audio"](wav if codec=="wav" else raw,codec,table["decoder"]())
            self.assertEqual(row["pcm_sha256"],hashlib.sha256(pcm).hexdigest())
            with wave.open(row["path"]) as f:
                self.assertEqual(f.getparams()[:3],(1,2,16000))
                self.assertEqual(f.readframes(f.getnframes()),pcm)
        order.write_text("path,codec,pcm_sha256\nclip.raw,pcma,"+"0"*64+"\n")
        with self.assertRaisesRegex(ValueError,"pcm_mismatch"):
            TOOL["order_manifest"](self.a,order,1)

    def test_parallel_phone_conversion_preserves_row_ids_and_pins(self):
        self.a.run.mkdir()
        self.a.language, self.a.prompts = "en", ["en"]
        raw = self.root/"bytes.raw"
        raw.write_bytes(bytes(range(256)))
        table = runpy.run_path(str(ROOT/"tools/voice_table.py"))
        pins = {codec: hashlib.sha256(table["audio"](raw, codec, table["decoder"]())[0]).hexdigest()
                for codec in ("pcma","pcmu","s16le","pcm16k")}
        order = self.root/"phone.csv"
        expected = [*pins]*16+["pcma"]
        rows = [f"id-{i},bytes.raw,{c},{pins[c]}\n" for i,c in enumerate(expected,1)]
        header = "request_id,path,codec,pcm_sha256\n"
        order.write_text(header+"".join(rows))
        result = TOOL["order_manifest"](self.a,order,0)
        records = list(map(json.loads,result.read_bytes().splitlines()))
        self.assertEqual(len(records),65)
        for i,(item,c) in enumerate(zip(records,expected),1):
            self.assertEqual(item["request_id"],f"id-{i}")
            self.assertEqual(Path(item["path"]).name,f"{i:06d}.wav")
            with wave.open(item["path"]) as f:
                self.assertEqual(hashlib.sha256(f.readframes(f.getnframes())).hexdigest(),pins[c])
        rows[39] = rows[39].replace(pins["pcm16k"],"0"*64)
        order.write_text(header+"".join(rows))
        with self.assertRaisesRegex(ValueError,"pcm_mismatch"):
            TOOL["order_manifest"](self.a,order,1)

    def test_auto_tail_probes_once_and_returns_exact_on_difference(self):
        for changed in (False, True):
            seen = []
            def infer(rows):
                seen.append(len(rows))
                return [dict(tokens=[x + int(changed and len(rows)==8)]) for x in rows]
            call = TOOL["CachedTail"](NS(widths={8:1}, transcribe_batch=infer), "auto")
            self.assertEqual(call([1,2]), [dict(tokens=[1]),dict(tokens=[2])])
            self.assertEqual(seen, [2,8])
            self.assertEqual((call.probe,call.padding), (2,6))
            self.assertEqual(call.policy,"exact" if changed else "reuse")
            call.reset()
            self.assertEqual(call([9]), [dict(tokens=[9])])
            self.assertEqual((call.probe,call.padding), (0,0 if changed else 7))
            self.assertEqual(seen, [2,8,1 if changed else 8])

    def test_changed_and_missing_orders(self):
        with self.session() as (s,events):
            gen=s.eager_orders()
            path=next(gen)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(QUEUE.Invalid,"manifest_changed"):
                next(gen)
        with self.session() as (s,events):
            self.a.manifest.unlink()
            self.assertEqual(list(s.eager_orders()),[])
            self.assertEqual(s.reason,"missing_manifest")

    def test_dhi_cold_start_b1_does_not_fake_a_batch(self):
        self.a.winner["route"]="dhi"
        with self.session() as (s,events):
            p=s.live/"outputs/000"
            save(p.with_suffix(".trace.json"),dict(count=1,failed=0,empty=0,elapsed_s=1.,begin=1,
                finish=1000000001,schedule=[],trace=[dict(b1=True)],complete_x=10,cold_s=2.))
            save(p.with_suffix(".engine.json"),dict(choice="DHI",order_calls=0))
            save(p.with_suffix(".jsonl"),dict(ok=True))
            s.dhi_commit(0,self.a.manifest,s.first_pin)
            r=s.receipts[0]
            self.assertEqual((r["state"],r["count"],r["tail"],r["cold_s"]),("complete",1,"b1",2.))
            save(p.with_suffix(".engine.json"),dict(choice="DHI",order_calls=30))
            with self.assertRaisesRegex(QUEUE.Invalid,"invalid_remainder"):
                s.dhi_commit(0,self.a.manifest,s.first_pin)

    def test_dhi_dispatch_only_changes_minimum_for_this_session(self):
        @contextmanager
        def bindings(target,**data):
            with patch.object(target,"eligible",data["eligible"]):
                yield
        wav = runpy.run_path(str(ROOT/"offline/orders.py"))["wav_orders"]
        original = lambda rows,key,langs:wav(rows,langs,10)
        fast = NS(eligible=original)
        args = NS(manifest=self.a.manifest,prompts=["ig"],expect_id=MODEL)
        def emit(suffix="wav", language="ig", count=1):
            args.manifest.write_text((json.dumps(dict(language=language,path="clip."+suffix))+"\n")*count)
        with patch.dict("sys.modules",{"offline.orders":NS(wav_orders=wav),
                        "registered_rank":NS(_bindings=bindings),"fast807":fast}):
            emit()
            with TOOL["resident_dispatch"](args):
                self.assertTrue(fast.eligible([args.manifest],MODEL,["ig"]))
                self.assertFalse(fast.eligible([args.manifest],"other",["ig"]))
                self.assertFalse(fast.eligible([args.manifest],MODEL,["en"]))
                self.assertFalse(fast.eligible([self.root/"elsewhere"],MODEL,["ig"]))
                emit("pcm")
                self.assertFalse(fast.eligible([args.manifest],MODEL,["ig"]))
            self.assertIs(fast.eligible,original)
            emit(count=10)
            with TOOL["resident_dispatch"](args):
                self.assertIs(fast.eligible,original)

    def test_dhi_accepts_small_b1_followups(self):
        self.a.winner["route"]="dhi"
        with self.session() as (s,events):
            model=NS(key=MODEL,sha=WEIGHT,langs=["en"],data=NS(digest="cal"),result=dict(calibration_key="k"))
            save(s.live/"performance-ready.json",dict(native_ready=True,profile="fast",route="DHI",model_id=MODEL,
                    weights_sha256=WEIGHT,calibration_inputs="cal",calibration_key="k"))
            later=self.root/"second.jsonl"
            later.write_text("second")
            followups=iter([later,None])
            s.next_path=lambda:next(followups)
            limits=[]
            def check(files,langs,minimum):
                limits.append(minimum)
                return True
            with patch.dict("sys.modules",{"offline.orders":NS(wav_orders=check)}):
                gen=s.orders(self.a.manifest,model)
                for i,n,path in ((0,12,self.a.manifest),(1,2,later)):
                    self.assertEqual(next(gen),path)
                    p=s.live/"outputs"/f"{i:03d}"
                    save(p.with_suffix(".trace.json"),dict(count=n,failed=0,empty=0,elapsed_s=1.,begin=1,
                        finish=1000000001,schedule=[],trace=[dict(b1=True)]*n,complete_x=10,cold_s=2.))
                    save(p.with_suffix(".engine.json"),dict(choice="DHI",order_calls=30 if not i else 0))
                    save(p.with_suffix(".jsonl"),dict(ok=True))
                self.assertEqual(list(gen),[])
            self.assertEqual(limits,[1,1])
            self.assertEqual([r["state"] for r in s.receipts],["complete","complete"])
            self.assertEqual(s.receipts[-1]["tail"],"b1")
            self.assertEqual(s.receipts[-1]["fc1_calls"],0)
            t=TOOL["read"](p.with_suffix(".trace.json"))
            t["trace"][0]["b1"]=False
            save(p.with_suffix(".trace.json"),t)
            with self.assertRaisesRegex(QUEUE.Invalid,"invalid_b1_remainder"):
                s.dhi_commit(1,later,TOOL["sha"](later))


if __name__ == "__main__":
    unittest.main()
