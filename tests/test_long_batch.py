"""Synthetic recordings and real local Resident pipes, no model or device."""
import csv
import hashlib
import json
from pathlib import Path
import random
import runpy
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/"tools/long_batch.py"
TOOL = runpy.run_path(str(SCRIPT))
RATE = 16000

# Keep the production manifest reader, receipt construction and stdin lifecycle.
# Replace only model execution, final engine summary and the Direct launcher.
CHILD = r'''
import hashlib, json, os, runpy, sys, wave
from pathlib import Path
from types import SimpleNamespace
q = SimpleNamespace(**runpy.run_path(str(ROOT/"deployment/field/rc21/native_dhi_queue.py")))
batch = runpy.run_path(str(ROOT/"tools/resident_batch.py"))
ingest = runpy.run_path(str(ROOT/"offline/ingest.py"))["ingest"]
op,root,first,*args = sys.argv[1:]
assert op=="resident"
mode = (Path(root)/"mode").read_text()
a = batch["selection"](Path(root))
a.run = Path(args[args.index("--out")+1])
assert all((a.run.parent/f"{name}.jsonl").is_file() for name in ("sources","segments"))
a.run.mkdir()
a.language = None
a.idle_seconds = 10
a.manifest = batch["order_manifest"](a,Path(first),0)

class Synthetic(batch["session_type"](q)):
    def invoke(self):
        self.first_pin = q.sha(a.manifest)
        for i,path in enumerate(self.eager_orders()):
            if mode == "dead" and i == 1:
                os._exit(1)
            rows,tasks = ingest(path,a.prompts)
            assert len(rows)==len(tasks)
            for row,wav in tasks:
                with wave.open(str(wav)) as f:
                    pcm=f.readframes(f.getnframes())
                assert hashlib.sha256(pcm).hexdigest()==row["pcm_sha256"]
                part=int(row["request_id"].split("-")[-1])
                row.update(text=" repeat " if mode=="repeat" else f" p{part} ",tokens=[part+1],
                           ok=True,eos=True,error=None)
            failed = int(mode=="partial" and i==0)
            if failed:
                rows[0].update(ok=False,eos=False,error="no_eos",text="unfinished")
            if mode=="duplicate":
                rows[-1]=rows[0]
            if mode=="missing":
                rows.pop()
            if mode=="changed":
                rows[0]["pcm_sha256"]="0"*64
            if mode=="wrong_lang":
                rows[0]["language"]="xx"
            n=sum(r["samples"] for r in rows)
            prefix=self.live/"outputs"/f"{i:03d}"
            prefix.with_suffix(".jsonl").write_bytes(b"".join(q.line(r) for r in reversed(rows)))
            summary=dict(number=i,count=len(rows),failed=failed,empty=0,no_eos=failed,
                         all_complete=not failed,begin=1,finish=1000001,elapsed_s=0.001,
                         sample_count=n,success_samples=n)
            prefix.with_suffix(".trace.json").write_bytes(q.line(dict(summary=summary)))
        return 0
    def complete(self,rc):
        return dict(native_exit=rc)
    def notify(self,event,**fields):
        if event=="order" and mode=="sha":
            fields["output_sha256"]="f"*64
        super().notify(event,**fields)
with (a.run/"events.jsonl").open("xb") as fp:
    session=Synthetic(a,fp,1)
    out=session.live/"outputs"
    out.mkdir(parents=True)
    session.notify("session",folder=str(a.run),model_id="other" if mode=="owner" else a.expect_id,
                   route=session.route,output_dir=str(out))
    sys.exit(session.run())
'''


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def signal(samples, amp=1):
    return (struct.pack("<hh",amp,-amp)*((samples+1)//2))[:samples*2]


class LongBatch(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="本地 ' , ")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base/"tuned"
        self.root.mkdir()
        self.out = self.base/"result"
        self.launcher = self.base/"start.sh"
        self.launcher.write_text('exec python3 -IBS "$2/controller.py" "$@"\n')
        (self.root/"controller.py").write_text(f'from pathlib import Path\nROOT=Path({str(ROOT)!r})\n'+CHILD)
        self.mode = self.root/"mode"
        self.mode.write_text("ok")
        self.register()

    def register(self,route="full-graph",prompts=("en","zh")):
        def save(name,**data):
            path=self.root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(data))
        model=("lv3-" if route=="dhi" else "wsp-")+"1"*64
        choice=dict(route=route,exit_code=0,eligible=True,batch_size=8,weights_sha256="2"*64)
        if route=="dhi":
            choice["calibration_sha256"]="3"*64
            save("batch/dhi/calibration/calibration_data.json",prepared_for=model,sha256="3"*64)
        if route=="short-graded":
            choice.update(frames=288,repeat_guard=False)
        save(model+"/model.json",model_id=model,spec=dict(prompts=dict.fromkeys(prompts,[])),
             files={"model.safetensors":"2"*64})
        save("report.json",schema="ascendvox-optimize-v1",route="batch",backend="direct",
             folder=str(self.root),registered=str(self.root/model),details=str(self.root/"batch/report.json"),
             status="selected",selection=choice,model_id=model,preview_only=False,inspected_registration=True)
        save("batch/report.json",schema="ascendvox-auto-batch-v1",status="selected",selection=choice,
             model_id=model,trials=[choice])

    def wav(self,name,pcm):
        path=self.base/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with wave.open(str(path),"wb") as f:
            f.setparams((1,2,RATE,0,"NONE","NONE"))
            f.writeframes(pcm)
        return path

    def call(self,*paths,out=None,**opts):
        return TOOL["transcribe"](self.root,paths,out or self.out,launcher=self.launcher,**opts)

    def restored(self,index):
        data=bytearray()
        for p in rows(self.out/"segments.jsonl"):
            if p["source"]!=index:
                continue
            self.assertEqual(p["start_sample"],len(data)//2)
            with wave.open(str(self.out/p["path"])) as f:
                pcm=f.readframes(f.getnframes())
            self.assertEqual(hashlib.sha256(pcm).hexdigest(),p["pcm_sha256"])
            data.extend(pcm)
            self.assertEqual(p["end_sample"],len(data)//2)
        return data

    def test_media_decodes_once_and_preserves_the_last_sample(self):
        src = self.base/"audio.m4a"
        src.write_bytes(b"compressed track")
        pcm = signal(9*RATE+137)
        calls = []
        def media(path):
            calls.append(path)
            yield pcm[:12998]
            yield pcm[12998:]
        with patch.dict(TOOL["LONG"]["chunks"].__globals__,media=media):
            report = self.call(src,language="en",window_seconds=4,pyav=True,subtitles="both")
        self.assertEqual((report["exit_code"],calls),(0,[src]))
        self.assertEqual(self.restored(1),pcm)
        self.assertEqual(rows(self.out/"sources.jsonl")[0]["codec"],"pyav")
        self.assertEqual(report["subtitles"]["files"],2)

    def test_two_files_multiple_orders_ordering_and_exact_pcm(self):
        a,b=signal(60*RATE+127),signal(31*RATE,2)
        one=self.wav("a/同名.wav",a)
        two=self.wav("b/同名.wav",b)
        table=self.base/"work.csv"
        with table.open("w",encoding="utf-8",newline="") as f:
            writer=csv.writer(f)
            writer.writerows([["path","language","request_id"],[one,"en","same"],["b/同名.wav","zh","same"]])
        report=self.call(table,max_order=2,subtitles="both")
        self.assertEqual((report["reported_orders"],report["resident_exit"]["reported"],report["exit_code"]),(3,3,0))
        self.assertEqual(report["completed_samples"],len(a+b)//2)
        self.assertEqual((self.restored(1),self.restored(2)),(a,b))
        first,second=rows(self.out/"sources.jsonl")
        self.assertEqual(first["request_id"],second["request_id"])
        self.assertEqual((first["text"],second["text"]),("p0 p1 p2","p0p1"))
        self.assertEqual(len({x["request_id"] for x in rows(self.out/"segments.jsonl")}),5)
        self.assertEqual(report["subtitles"],dict(formats=["srt","vtt"],files=4,failed=0))
        self.assertEqual(first["subtitles"]["srt"],"subtitles/000001.srt")
        self.assertEqual(second["subtitles"]["vtt"],"subtitles/000002.vtt")
        self.assertIn("00:01:00,008\np2",(self.out/first["subtitles"]["srt"]).read_text())
        self.assertIn("00:00:31.000\np1",(self.out/second["subtitles"]["vtt"]).read_text())

    def test_short_exact_limits_and_unpadded_last_sample(self):
        self.register("short-graded",prompts=("en",))
        lengths=[RATE,4*RATE,4*RATE+1,RATE-1]
        files=[self.wav(f"{n}.wav",signal(n)) for n in lengths]
        report=self.call(*files)
        self.assertEqual((report["window_seconds"],report["source_counts"],report["exit_code"]),
                         (4,{"complete":3,"failed":1},1))
        parts=rows(self.out/"segments.jsonl")
        self.assertEqual([p["samples"] for p in parts], [RATE,4*RATE,3*RATE+1,RATE,RATE-1])
        self.assertNotIn("order_index",parts[-1])
        for i,n in enumerate(lengths,1):
            self.assertEqual(self.restored(i),signal(n))

    def test_plan_keeps_original_clock_for_unaligned_phone_tail(self):
        raw=self.base/"a.raw"
        data=bytes([0x55,0xd5])*17000+b"\xd5"
        raw.write_bytes(data)
        table=self.base/"work.csv"
        table.write_text("path,codec,language\na.raw,pcma,en\n")
        report=self.call(table,window_seconds=4,plan=True)
        self.assertEqual((report["samples"],report["reported_orders"]),(2*len(data),0))
        self.assertFalse((self.out/"session").exists())
        phone=TOOL["LONG"]["TABLE"]["decoder"]()("pcma",backend="python")
        full=b"".join(phone.feed(data[i:i+8000],final=i+8000>=len(data)) for i in range(0,len(data),8000))
        self.assertEqual(self.restored(1),full)
        parts=rows(self.out/"segments.jsonl")
        self.assertEqual(parts[-1]["original_end"],len(data))
        self.assertTrue(all(p["start_sample"]==2*p["original_start"] for p in parts))
        self.assertFalse(list(self.out.rglob("*.pcm")))

    def test_flat_pcm_and_alaw_no_session(self):
        wav=self.wav("flat.wav",bytes(66*RATE*2))
        (self.base/"sil.raw").write_bytes(b"\xd5"*8001)
        table=self.base/"work.csv"
        table.write_text("path,codec\nsil.raw,pcma\n")
        self.launcher.unlink()
        report=self.call(wav,table,language="en",subtitles="vtt")
        self.assertEqual(report["source_counts"],{"flat":2})
        self.assertEqual(report["flat_samples"],report["samples"])
        self.assertEqual(report["completed_samples"],0)
        self.assertIsNone(report["resident_exit"])
        self.assertEqual(report["subtitles"]["files"],0)
        self.assertFalse((self.out/"subtitles").exists())

    def test_preserve_repeated_text_and_identical_audio(self):
        self.mode.write_text("repeat")
        wav=self.wav("call.wav",signal(RATE*8))
        self.call(wav,wav,window_seconds=4,language="en")
        self.assertEqual([s["text"] for s in rows(self.out/"sources.jsonl")],["repeat repeat"]*2)
        self.assertEqual(len(rows(self.out/"order-000.jsonl")),4)

    def test_scalar_csv_keeps_flat_middle_and_bad_pin_separate(self):
        self.mode.write_text("repeat")
        pcm=signal(RATE*4)+bytes(RATE*8)+signal(RATE*4)
        self.wav("call.wav",pcm)
        table=self.base/"one.csv"
        table.write_text("path,language,pcm_sha256\ncall.wav,en,"+hashlib.sha256(pcm).hexdigest()+
                         "\ncall.wav,en,"+"0"*64+"\n")
        report=TOOL["transcribe"](self.root,str(table),self.out,window_seconds=4,launcher=self.launcher)
        self.assertEqual((report["completed_samples"],report["flat_samples"],report["exit_code"]),
                         (RATE*8,RATE*4,1))
        self.assertEqual(self.restored(1),pcm)
        self.assertEqual([p["status"] for p in rows(self.out/"segments.jsonl")],["complete","flat","complete"])
        one,two=rows(self.out/"sources.jsonl")
        self.assertEqual(one["text"],"repeat repeat")
        self.assertIn("digest",two["error"])

    def test_gap_duplicate_and_lost_tail_never_submitted(self):
        path=self.wav("call.wav",signal(RATE*4))
        self.launcher.unlink()
        policies=[[(0,RATE),(RATE+1,RATE*4)],[(0,RATE),(RATE-1,RATE*4)],[(0,RATE*4-1)]]
        for i,policy in enumerate(policies):
            def bad_cuts(x,limit):
                return [(s,e,"fault") for s,e in policy]
            with self.subTest(mode=i), patch.dict(TOOL["prepare"].__globals__,cuts=bad_cuts):
                out=self.base/f"bad-{i}"
                report=self.call(path,language="en",out=out)
                self.assertEqual((report["exit_code"],report["orders"],report["segments"]),(1,0,0))
                self.assertFalse(list((out/"audio").iterdir()))

    def test_pause_search_looks_beyond_the_current_piece(self):
        # Taking the last possible quiet gap near 4 s would force an active
        # cut before the second pause. Retain every non-grid tail sample.
        quiet = [(137,163),(188,198),(205,225),(397,417)]
        levels = [0 if any(a<=i<b for a,b in quiet) else 1024 for i in range(562)]
        sample = SimpleNamespace(samples=562*320+13,levels=levels,units=[])
        spans = list(TOOL["cuts"](sample,4*RATE))
        self.assertEqual(spans[0][0],0)
        self.assertEqual(spans[-1][1],sample.samples)
        self.assertTrue(all(RATE<=b-a<=4*RATE for a,b,_ in spans))
        self.assertTrue(all(t=="pause" for _,_,t in spans[:-1]))
        self.assertTrue(all(levels[b//320-1]==levels[b//320]==0 for _,b,_ in spans[:-1]))
        self.assertEqual(len(spans),4)

    def test_flat_gap_beats_a_longer_low_energy_spoken_stretch(self):
        # 6 s, both candidate boundaries satisfy a 4 s maximum. A 60 ms
        # flat gap near 2.5 s is clearer than a 480 ms breath at 3.5 s.
        levels = [0 if 124<=i<127 else 37 if 160<=i<184 else 1500 for i in range(300)]
        cuts = TOOL["pause_cuts"](levels,6*RATE,4*RATE)
        self.assertEqual(len(cuts),1)
        self.assertIn(cuts[0][0]//320,(125,126))
        self.assertEqual(cuts[0][1],"pause")

    def test_random_partition_never_leaves_a_short_tail(self):
        rng=random.Random(72)
        for _ in range(1000):
            limit=rng.randint(2,30)*RATE
            n=rng.randint(RATE,60*RATE)
            hints=[(0,j,0) for j in sorted(rng.sample(range(n//320),20))]
            spans=list(TOOL["cuts"](SimpleNamespace(samples=n,units=hints),limit))
            self.assertEqual((spans[0][0],spans[-1][1]),(0,n))
            self.assertTrue(all(RATE<=b-a<=limit for a,b,_ in spans))
            self.assertTrue(all(left[1]==right[0] for left,right in zip(spans,spans[1:])))
            if _ < 100:
                levels = [rng.choice((0,0,32,1024,4096)) for i in range(n//320)]
                spans = list(TOOL["cuts"](SimpleNamespace(samples=n,units=hints,levels=levels),limit))
                self.assertEqual((spans[0][0],spans[-1][1]),(0,n))
                self.assertTrue(all(RATE<=b-a<=limit for a,b,_ in spans))
                self.assertTrue(all(left[1]==right[0] for left,right in zip(spans,spans[1:])))

    def test_partial_order_exposes_failure_no_partial_full_text(self):
        self.mode.write_text("partial")
        wav=self.wav("call.wav",signal(RATE*8))
        report=self.call(wav,wav,window_seconds=4,language="en",max_order=2,subtitles="srt")
        self.assertNotEqual(report["exit_code"],0)
        self.assertEqual(report["reported_orders"],2)
        first,second=rows(self.out/"sources.jsonl")
        self.assertIsNone(first["text"])
        self.assertEqual(second["text"],"p0 p1")
        parts=rows(self.out/"segments.jsonl")
        self.assertEqual([p["status"] for p in parts],["failed","complete","complete","complete"])
        self.assertEqual(parts[0]["error"],"no_eos")
        self.assertNotIn("subtitles",first)
        self.assertEqual(list((self.out/"subtitles").iterdir()),[self.out/second["subtitles"]["srt"]])

    def test_caption_failure_does_not_fabricate_a_longer_window_or_remove_valid_text(self):
        wav = self.wav("tiny.wav",signal(3))
        report = self.call(wav,language="en",subtitles="both")
        self.assertEqual((report["exit_code"],report["subtitles"]["failed"]),(1,1))
        source = rows(self.out/"sources.jsonl")[0]
        self.assertEqual((source["text"],source["samples"]),("p0",3))
        self.assertIn("millisecond",source["subtitle_error"])
        self.assertFalse((self.out/"subtitles").exists())

    def test_caption_boundaries_follow_the_pause_and_fractional_tail(self):
        n = 6*RATE+31
        pcm = signal(40000,1024) + bytes(2*1600) + signal(n-41600,1024)
        report = self.call(self.wav("pause.wav",pcm),language="en",window_seconds=4,subtitles="srt")
        self.assertEqual(report["cut_counts"],{"pause":1,"end":1})
        head,tail = rows(self.out/"segments.jsonl")
        at = head["end_sample"]
        self.assertTrue(40000 <= at <= 41600)
        self.assertEqual((tail["start_sample"],tail["end_sample"]),(at,n))
        srt = (self.out/"subtitles/000001.srt").read_text()
        self.assertEqual(srt.count(f"00:00:02,{at*1000//RATE-2000:03d}"),2)
        self.assertIn(" --> 00:00:06,002\np1",srt)

    def test_dead_owner_preserves_first_receipt(self):
        self.mode.write_text("dead")
        wav=self.wav("call.wav",signal(RATE*12))
        report=self.call(wav,window_seconds=4,language="en",max_order=1)
        self.assertEqual((report["exit_code"],report["reported_orders"]),(2,1))
        self.assertIsNone(rows(self.out/"sources.jsonl")[0]["text"])
        self.assertEqual([p["status"] for p in rows(self.out/"segments.jsonl")],
                         ["complete","failed","not_submitted"])

    def test_never_publish_mismatched_rows(self):
        wav=self.wav("call.wav",signal(RATE*8))
        for mode in ("duplicate","missing","owner","changed","wrong_lang","sha"):
            with self.subTest(mode=mode):
                self.mode.write_text(mode)
                out=self.base/mode
                report=self.call(wav,window_seconds=4,language="en",out=out)
                self.assertEqual((report["exit_code"],report["completed_samples"]),(2,0))
                self.assertIsNone(rows(out/"sources.jsonl")[0]["text"])

    def test_cli_plan_directory_and_invalid_sources(self):
        self.wav("jobs/one.wav",signal(RATE*34,1000))
        table=self.base/"work.csv"
        table.write_text("path,language,role\nmissing.wav,en,\njobs/one.wav,xx,\njobs/one.wav,en,fit\n")
        proc=subprocess.run([sys.executable,"-IBS",SCRIPT,self.root,self.base/"jobs",table,
                             "--language","en","--out",self.out,"--plan","--subtitles","both"],
                            capture_output=True,text=True,timeout=7)
        self.assertEqual(proc.returncode,1,proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["source_counts"],{"planned":1,"failed":3})
        self.assertNotIn("one.wav",proc.stdout)
        self.assertFalse((self.out/"subtitles").exists())
        self.assertIn("candidate",{p["cut"] for p in rows(self.out/"segments.jsonl")})
        with self.assertRaises(FileExistsError):
            self.call(table,plan=True)

    def test_dhi_singleton_first_order_delegated_to_launcher(self):
        self.register("dhi",prompts=("en",))
        wav=self.wav("call.wav",signal(RATE*2))
        report=self.call(wav)
        self.assertEqual((report["route"],report["reported_orders"],report["exit_code"]),("dhi",1,0))


if __name__ == "__main__":
    unittest.main()
