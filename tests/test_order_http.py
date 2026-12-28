"""Real loopback HTTP and OrderPool with the existing reversed-output simulator."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import runpy
import select
import shutil
import signal
import struct
import subprocess
import sys
import unittest
import wave

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent/"tools"
FIXTURES = runpy.run_path(str(HERE/"test_order_pool.py"))
API = "/v1/audio/transcriptions"

# Replace only the optional decoder in the temporary delivery. Four-byte
# tags select synthetic containers with test PCM in place of compressed data.
MEDIA = r'''
def media_backend():
    if Path("missing-decoder").exists():
        raise InputError("missing test backend")
    return type("Backend",(),{"__version__":"fixture"})

def media(path):
    assert path.name == "upload" and path.parent.name.startswith("av-upload-")
    blob = path.read_bytes()
    with Path("media-calls").open("a") as calls:
        print(blob[:4].hex(),file=calls)
    if blob == b"over":
        yield bytes(RATE*4*2+2)
        raise AssertionError("continued decoding after the duration limit")
    if blob == b"late":
        yield bytes(RATE*2)
        raise InputError("private decoder details")
    if blob.startswith(b"RIFF"):
        with wave.open(str(path)) as f:
            assert f.getnchannels() == 2, "standard WAV must stay on its original path"
            data = f.readframes(f.getnframes())
            pcm = bytearray(len(data)//2)
            pcm[0::2],pcm[1::2] = data[0::4],data[1::4]
    elif blob[:4] in (b"fLaC",b"OggS",b"ID3!",b"ftyp"):
        pcm = blob[4:]
    else:
        raise InputError("private decoder details")
    for i in range(0,len(pcm),4094):
        yield pcm[i:i+4094]
'''


def recording(n=16000, value=1, rate=16000):
    pcm = bytes([value, 0])*(n-1) + b"\r\n"
    return as_wav(pcm, rate), digest(pcm)


def as_wav(pcm, rate=16000):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "NONE"))
        f.writeframes(pcm)
    return out.getvalue()


def g711(raw, codec):
    fmt = struct.pack("<HHIIHH",codec,1,8000,8000,1,8)
    body = b"WAVEfmt "+struct.pack("<I",len(fmt))+fmt+b"data"+struct.pack("<I",len(raw))+raw+b"\0"*(len(raw)%2)
    return b"RIFF"+struct.pack("<I",len(body))+body


def digest(pcm):
    return hashlib.sha256(pcm).hexdigest()[:10]


def segment(n):
    # Quiet but not flat. Force exact four-second boundaries in the short graph.
    return struct.pack("<hh", n, -n)*32000


def multipart(fields):
    chunks = []
    for name, value in fields:
        head = f'--abc123\r\nContent-Disposition: form-data; name="{name}"'
        if name == "file":
            head += '; filename="../../ignored.wav"\r\nContent-Type: application/octet-stream'
        chunks.append((head + "\r\n\r\n").encode())
        chunks.append(value if isinstance(value, bytes) else value.encode())
        chunks.append(b"\r\n")
    return b"".join(chunks) + b"--abc123--\r\n"


def run_resident_queue():
    """Child for the two-order regression. Real eager orders and drain, no device model."""
    from collections import Counter
    from contextlib import redirect_stdout
    from types import SimpleNamespace as NS
    root = HERE.parent
    sys.path[:0] = [str(root/"app"),str(root)]
    import eager_backend
    q = NS(**runpy.run_path(str(root/"deployment/field/rc21/native_dhi_queue.py")))
    batch = runpy.run_path(str(TOOLS/"resident_batch.py"))
    _, tuning, first, *_ = sys.argv[1:]
    a = batch["selection"](Path(tuning))
    a.run, a.language, a.idle_seconds = Path(tuning)/"session", "en", 10
    a.run.mkdir()
    a.manifest = batch["order_manifest"](a,Path(first),0)
    plan = dict(model_id=a.expect_id, weights_sha256=a.winner["weights_sha256"], languages=a.prompts,
                batch_size=a.winner["batch_size"], device="910B3", dtype="float16", eager_frontend="npu-dft",
                context=dict(encoder=1500), encoder_trial=dict(mode="fused-graph"),
                decoder_trial=dict(mode="vector-graph"), eos_interval=4)
    owner = NS(calls=0, widths=Counter(), stage_ms={}, frontend_evidence=dict,
               decoder_work=None, encoder_work=None, fixed_decoder=None)

    def decode(requests):
        owner.calls += len(requests)
        owner.widths[len(requests)] += 1
        return [dict(text={1:"good",2:"private partial",3:" "}[pcm[0]],eos=pcm[0]!=2,
                     tokens=[pcm[0]]*(256 if pcm[0]==2 else 1)) for pcm,_ in requests]
    owner.transcribe_batch = decode

    class Session(batch["session_type"](q)):
        def invoke(self):
            self.live.mkdir()
            self.first_pin = q.sha(a.manifest)
            ctx = NS(plan=plan,run=self.live,evidence=lambda:dict(model=a.expect_id,execution_plan=plan))
            with redirect_stdout(io.StringIO()):
                return eager_backend.offline(ctx,owner,self.eager_orders(),q.START)

    with (a.run/"events.jsonl").open("xb") as events:
        session = Session(a,events,1)
        session.notify("session",output_dir=str(session.live/"outputs"),model_id=a.expect_id,route=session.route)
        sys.exit(session.run())


class HTTPOrders(unittest.TestCase):
    def setUp(self):
        self.case = FIXTURES["Pool"]()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.root = self.case.root
        # Include the identity fields emitted by the real resident_batch.
        controller = self.root/"controller.py"
        controller.write_text(controller.read_text().replace('output_dir=str(a.run)',
            'output_dir=str(a.run), model_id=a.expect_id, route=a.winner["route"]'))
        self.wav, self.text = recording()
        self.case.wav[0].write_bytes(self.wav)
        self.script = TOOLS/"order_http.py"

    def start(self, *args):
        cmd = [sys.executable, "-IBS", "-Werror", self.script, self.root, "--launcher", self.case.start, *args]
        self.proc = subprocess.Popen(cmd, cwd=self.root, start_new_session=True, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=0)
        self.addCleanup(self.cleanup)
        self.assertTrue(select.select([self.proc.stdout], [], [], 6)[0])
        self.info = json.loads(self.proc.stdout.readline())
        self.assertEqual(self.info["event"], "ready", self.info)
        self.port = self.info["port"]
        self.assertEqual(self.info["host"], "127.0.0.1")
        self.assertGreater(self.port, 0)

    def cleanup(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
        try:
            self.proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.communicate()
            raise

    def stop(self, code=0, send=True):
        if send:
            self.proc.send_signal(signal.SIGINT)
        out, err = self.proc.communicate(timeout=6)
        self.assertEqual(err, b"")
        result = json.loads(out)
        self.assertEqual((result["event"], result["exit_code"], self.proc.returncode), ("exit", code, code))
        return result

    def request(self, body=None, *, path=API, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=8)
        try:
            conn.request("GET" if body is None else "POST", path, body, headers or {})
            with conn.getresponse() as reply:
                data = reply.read()
                self.assertEqual(len(data), int(reply.headers["Content-Length"]))
                plain = reply.headers.get_content_type() in ("text/plain","application/x-subrip","text/vtt")
                return reply.status, data.decode() if plain else json.loads(data), reply.headers
        finally:
            conn.close()

    def post(self, *fields):
        return self.request(multipart(fields), headers={"Content-Type":'multipart/form-data; boundary="abc123"'})

    def stage(self, *extra):
        stage = self.root/"Optimize"
        for name in ("order_http", "order_pool", "resident_client", "resident_batch", "voice_table",
                     "auto_batch", "regional_score", "local_orders", *extra):
            target = stage/"tools"/(name+".py")
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(TOOLS/target.name, target)
        (stage/"audio").mkdir()
        for name in ("_phone_decoder.py","subtitles.py"):
            shutil.copyfile(TOOLS.parent/"audio"/name, stage/"audio"/name)
        self.script = stage/"tools/order_http.py"

    def media(self):
        self.stage("long_batch","long_samples")
        with self.script.with_name("long_samples.py").open("a") as stub:
            stub.write(MEDIA)
        self.calls = self.root/"media-calls"

    def transcribe(self, name, files, *extra, code=0):
        out = self.root / name
        cmd = [sys.executable, "-IBS", "-Werror", self.script.with_name("long_batch.py"),
               self.root, *files, "--out", out, "--language", "en", "--launcher", self.case.start, *extra]
        result = subprocess.run(cmd, capture_output=True, timeout=10)
        self.assertEqual(result.returncode,code,result.stderr)
        self.assertEqual(result.stderr,b"")
        self.assertNotIn(self.text.encode(),result.stdout)
        return json.loads(result.stdout)

    def test_auto_attach_across_cli_calls_and_http_shares_one_owner(self):
        self.stage("long_batch","long_samples")
        file = self.case.wav[0]
        self.start("--language","en","--max-batch","4","--wait-ms","0","--warmup",file)
        self.assertTrue(self.info["local_orders"])
        self.assertEqual(self.info["phone_backend"], "python")  # -S still works on a bare host
        first = self.transcribe("new", [file]*6, "--max-order","3")
        self.assertTrue(first["shared_resident"])
        self.assertEqual((first["reported_orders"], first["resident_exit"]),(2,None))
        self.assertEqual(first["source_counts"],{"complete":6})
        self.assertEqual(self.post(("file",self.wav))[0],200)
        second = self.transcribe("again",[file],"--require-resident")
        self.assertEqual((second["shared_resident"],second["completed_samples"]),(True,16000))
        groups = []
        for name in ("new","again"):
            sources = (self.root/name/"sources.jsonl").read_text().splitlines()
            self.assertTrue(all(json.loads(r)["text"]==self.text for r in sources))
            for order in sorted((self.root/name/"session").glob("*.jsonl")):
                groups.append([json.loads(r)["order_index"] for r in order.read_text().splitlines()])
        self.assertEqual(groups, [[1]*3,[2]*3,[4]])
        self.assertEqual(self.stop()["receipt"]["reported"],5)
        no_service = self.transcribe("absent",[file],"--require-resident",code=2)
        self.assertEqual(no_service["source_counts"],{"failed":1})
        self.assertIn("start api",no_service["error"])
        self.assertFalse((self.root/"absent/session").exists())

    def test_simultaneous_clients_share_one_batch_and_preserve_call_boundaries(self):
        self.start("--max-batch","4","--wait-ms","2400")
        a,b=self.case.wav
        b.write_bytes(recording(value=2)[0])
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(self.transcribe, str(i), files) for i,files in enumerate(([a,b],[b,a]))]
            self.assertTrue(all(job.result()["shared_resident"] for job in jobs))
        texts = [[json.loads(s)["text"] for s in (self.root/str(i)/"sources.jsonl").read_text().splitlines()]
                 for i in range(2)]
        self.assertEqual(texts,[[self.text,recording(value=2)[1]],[recording(value=2)[1],self.text]])
        self.assertEqual(self.stop()["receipt"]["reported"],1)

    def test_wrong_resident_settings_never_fall_back_to_another_process(self):
        self.start("--tail","exact")
        report = self.transcribe("refused",[self.case.wav[0]],"--tail","reuse",code=2)
        self.assertIn("different resident settings", report["error"])
        self.assertEqual(report["reported_orders"],0)
        self.assertIsNone(self.stop()["receipt"])

    def test_shared_short_profile_uses_local_cuts_even_with_short_http_limit(self):
        self.short_graph()
        self.start("--max-batch","2")
        pcm = b"".join(segment(i) for i in range(1,5))
        path = self.case.wav[0]
        path.write_bytes(as_wav(pcm))
        result = self.transcribe("split",[path],"--require-resident")
        self.assertEqual(result["segment_counts"],{"complete":4})
        self.assertEqual(result["completed_samples"],len(pcm)//2)
        self.assertEqual(self.stop()["receipt"]["reported"],2)

    def test_isolated_delivery_health_warmup_text_and_drain(self):
        self.stage()
        self.start("--port","0","--language","ig","--warmup",self.case.wav[0],"--out",self.root/"outputs")
        self.assertEqual(self.info["warmup"]["count"], 1)
        status, health, _ = self.request(path="/health")
        self.assertEqual((status,health["status"],health["port"],health["warmed"]),(200,"ready",self.port,True))
        self.assertNotIn("warmup", health)
        self.assertEqual((health["batch_size"],health["max_batch"],health["wait_ms"],health["capacity"]),(16,16,20,256))
        self.assertEqual(health["batches"]["orders"],0)
        self.assertIsNone(health["batches"]["active_x"])
        self.assertIsNone(health["batches"]["last_wait_s"])
        status, text, h = self.post(("file",self.wav),("model",health["model"]),("response_format","text"))
        self.assertEqual((status,text,h["X-Order-Index"],h["X-Order-Count"]),(200,self.text,"1","1"))
        row = json.loads((self.root/"outputs/input-001.jsonl").read_text())
        self.assertEqual((row["language"],row["request_id"]), ("ig",h["X-Request-Id"]))
        self.assertEqual(Path(row["path"]).name, "clip.wav")
        self.assertFalse(Path(row["path"]).exists())
        self.assertEqual(self.stop()["receipt"]["reported"], 2)

    def test_resident_report_does_not_start_load_or_stop_service(self):
        cmd = [sys.executable, "-IBS", str(TOOLS/"tuning_report.py"), str(self.root), "--resident"]
        def report(*extra):
            return subprocess.run(cmd+list(extra),capture_output=True,text=True,timeout=10)
        missing = report()
        self.assertEqual(missing.returncode,1)
        self.assertIn("start api",missing.stderr)
        self.start("--language","en")
        cold = report("--en")
        self.assertEqual(cold.returncode,0,cold.stderr)
        self.assertIn("Waiting for first batch",cold.stdout)
        self.assertNotIn("×",cold.stdout)
        self.assertFalse(self.request(path="/health")[1]["warmed"])
        self.assertEqual(self.post(("file",self.wav))[0],200)
        warm = report()
        self.assertEqual(warm.returncode,0,warm.stderr)
        self.assertIn("成功音频 1.000 s",warm.stdout)
        self.assertIn("最近一批 1.000 s",warm.stdout)
        self.assertIn("失败行 0",warm.stdout)
        self.assertNotIn(self.text,warm.stdout)
        self.assertNotIn(str(self.root),warm.stdout)
        self.assertEqual(self.post(("file",self.wav))[0],200)
        self.assertEqual(self.stop()["batches"]["orders"],2)

    def test_one_batch_reversed_rows_mixed_languages_and_repeated_files(self):
        self.start("--max-batch","16","--wait-ms","4000")
        self.assertFalse(self.request(path="/health")[1]["warmed"])
        def post(i):
            audio, expected = recording(value=i//2+1)
            lang = ("ig","en")[i%2]
            status, row, h = self.post(("language",lang),("file",audio))
            self.assertEqual((status,row,h["X-Order-Index"],h["X-Order-Count"]),(200,{"text":expected},"0","16"))
            return h["X-Request-Id"], (lang,expected)
        with ThreadPoolExecutor(16) as workers:
            submitted = dict(workers.map(post, range(16)))
        self.assertEqual(len(submitted), 16)
        self.assertTrue(self.request(path="/health")[1]["warmed"])
        self.assertEqual(self.stop()["receipt"]["reported"], 1)
        rows = (self.root/"session/000.jsonl").read_text().splitlines()
        delivered = [json.loads(line) for line in rows]
        self.assertEqual([r["index"] for r in delivered],list(reversed(range(16))))
        self.assertEqual(submitted,{r["request_id"]:(r["language"],r["text"]) for r in delivered})

    def test_invalid_requests_do_not_reach_resident(self):
        self.start()
        self.assertEqual(self.request(path="/other")[0],404)
        file, lang = ("file",self.wav), ("language","en")
        for args, status in [([file],400),([file,lang,lang],400),([lang,file,file],400),
                             ([lang],400),([lang,file,("model","other")],409),
                             ([lang,file,("prompt","extra")],400),([lang,file,("response_format","ttml")],400),
                             ([file,("language","unknown")],400),([lang,("file",str(self.case.wav[0]))],422),
                             ([lang,("file",self.wav[:-1])],422),([lang,("file",self.wav+self.wav)],422),
                             ([lang,("file",recording(15999)[0])],422),
                             ([lang,("file",recording(480001)[0])],422)]:
            code, error, _ = self.post(*args)
            self.assertEqual(code, status, error)
            self.assertIn("code", error["error"])
        for typ, status in [("application/json",415),("multipart/form-data",400)]:
            self.assertEqual(self.request(b"{}",headers={"Content-Type":typ})[0], status)
        self.assertEqual(self.request(b"x"*(3<<20),headers={"Content-Type":"audio/wav"})[0],413)
        self.assertEqual(self.request(self.wav,headers={"Content-Type":"audio/wav","Origin":"null"})[0],403)
        self.assertFalse(self.request(path="/health")[1]["warmed"])
        self.assertIsNone(self.stop()["receipt"])
        self.assertFalse((self.root/"session").exists())

    def short_graph(self):
        for file in (self.root/"report.json",self.root/"batch/report.json"):
            data = json.loads(file.read_text())
            data["selection"].update(route="short-graded", frames=288, repeat_guard=False)
            if "trials" in data:
                data["trials"] = [data["selection"]]
            file.write_text(json.dumps(data))

    def test_short_window_checks_exact_samples_and_phone(self):
        self.short_graph()
        self.start("--language","en")
        self.assertEqual((self.info["min_seconds"],self.info["max_seconds"]),(1,4))
        self.assertEqual(self.post(("file",recording(64001)[0]))[0],422)
        self.assertEqual(self.post(("file",recording(64000)[0]))[0],200)
        self.assertEqual(self.post(("file",recording(8000,rate=8000)[0]))[0],200)
        self.assertEqual(self.stop()["receipt"]["reported"],2)
        self.assertEqual(json.loads((self.root/"session/001.jsonl").read_text())["samples"],16000)

    def test_optional_decoder_checked_before_warmup_and_never_loaded_by_default(self):
        self.media()
        (self.root/"missing-decoder").touch()
        failed = subprocess.run([sys.executable,"-IBS",self.script,self.root,"--pyav",
                                "--warmup",self.case.wav[0],"--launcher",self.case.start],
                                cwd=self.root,capture_output=True,timeout=6)
        self.assertEqual(failed.returncode,2,failed.stderr)
        self.assertEqual(json.loads(failed.stdout),dict(event="exit",exit_code=2,error="missing test backend"))
        self.start("--language","en")
        self.assertNotIn("pyav_version",self.info)
        clip = b"fLaC"+segment(2)
        self.assertEqual(self.request(clip,headers={"Content-Type":"audio/flac"})[0],415)
        self.assertEqual(self.post(("file",clip))[0],422)
        self.assertFalse(self.calls.exists())
        self.assertIsNone(self.stop()["receipt"])
        self.assertFalse((self.root/"session").exists())

    def test_pyav_multipart_and_raw_media_share_a_batch_with_native_wav_and_g711(self):
        self.media()
        pcm = segment(7)
        stereo = io.BytesIO()
        with wave.open(stereo,"wb") as dst:
            dst.setparams((2,2,16000,0,"NONE","NONE"))
            dst.writeframes(struct.pack("<hhhh",7,0,-7,0)*32000)
        raw = b"\x55\xd5"*4000
        decoder = runpy.run_path(str(TOOLS/"voice_table.py"))["decoder"]()("pcma",backend="python")
        cases = [(None,b"fLaC"+pcm,digest(pcm)),("audio/wav",stereo.getvalue(),digest(pcm)),
                 ("audio/mpeg",b"ID3!"+pcm,digest(pcm)),("audio/ogg; codecs=opus",b"OggS"+pcm,digest(pcm)),
                 ("audio/mp4",b"ftyp"+pcm,digest(pcm)),("audio/wav",self.wav,self.text),
                 ("audio/x-wav",g711(raw,6),digest(decoder.feed(raw,final=True)))]
        self.start("--pyav","--language","en","--max-batch",str(len(cases)),"--wait-ms","3000")
        self.assertEqual(self.info["pyav_version"],"fixture")
        self.assertEqual(self.request(path="/health")[1]["pyav_version"],"fixture")
        def submit(case):
            mime,blob,text = case
            status, data, h = (self.request(blob,headers={"Content-Type":mime}) if mime
                               else self.post(("file",blob)))
            self.assertEqual((status,data,h["X-Order-Count"]),(200,dict(text=text),str(len(cases))))
        with ThreadPoolExecutor(len(cases)) as pool:
            list(pool.map(submit,cases))
        self.assertEqual(self.stop()["receipt"]["reported"],1)
        self.assertCountEqual(self.calls.read_text().splitlines(),[data[:4].hex() for _,data,_ in cases[:5]])

    def test_pyav_duration_and_late_decode_failures_do_not_submit_or_disclose_details(self):
        self.media()
        self.short_graph()
        self.start("--pyav","--language","en")
        self.assertEqual(self.request(bytes(self.info["max_upload_bytes"]+1),
                                      headers={"Content-Type":"audio/flac"})[0],413)
        for blob,code in ((b"over","expected_1_to_4_seconds"),(b"late","invalid_audio"),
                          (b"fLaC"+bytes(31998),"expected_1_to_4_seconds"),(b"fLaCx","invalid_audio"),
                          (b"https://example.invalid/track","invalid_audio"),(self.wav[:-1],"invalid_wav")):
            status, data, _ = self.post(("file",blob))
            self.assertEqual((status,data["error"]["code"]),(422,code))
            self.assertNotIn("private",str(data))
        self.assertEqual(self.request(b"late",headers={"Content-Type":"text/uri-list"})[0],415)
        self.assertEqual(self.post(("model","wrong"),("file",b"late"))[0],409)
        self.assertEqual(len(self.calls.read_text().splitlines()),5)
        self.assertFalse(self.request(path="/health")[1]["warmed"])
        self.assertEqual(self.request(b"fLaC"+segment(1),headers={"Content-Type":"audio/flac"})[0],200)
        self.assertEqual(self.stop()["receipt"]["reported"],1)

    def test_pyav_stereo_upload_over_two_mib_uses_the_decoded_clock(self):
        self.media()
        self.start("--pyav","--max-audio-seconds","35","--language","en")
        data = io.BytesIO()
        with wave.open(data,"wb") as out:
            out.setparams((2,2,16000,0,"NONE","NONE"))
            out.writeframes(struct.pack("<hhhh",3,4,-3,-4)*(35*8000))
        self.assertGreater(len(data.getvalue()),2<<20)
        status, result, _ = self.post(("file",data.getvalue()),("response_format","verbose_json"))
        self.assertEqual((status,result["duration"],result["samples"]),(200,35,35*16000))
        self.assertEqual(self.stop()["receipt"]["reported"],1)
        self.assertEqual(self.check_audio(struct.pack("<hh",3,-3)*(35*8000),result["text"]),2)
        self.assertEqual(len(self.calls.read_text().splitlines()),1)

    def test_pyav_long_upload_decodes_once_before_cutting_and_preserves_timing(self):
        self.media()
        self.short_graph()
        self.start("--pyav","--language","en","--max-audio-seconds","12")
        pcm = segment(1)+bytes(4*32000)+segment(2)[:-14]
        upload = b"OggS"+pcm
        status, info, h = self.request(upload,headers={"Content-Type":"audio/opus","X-Response-Format":"verbose_json"})
        self.assertEqual((status,h["X-Segment-Count"],info["samples"]),(200,"3",len(pcm)//2))
        self.assertEqual(info["flat_samples"],64000)
        self.assertEqual([(s["start"],s["end"],s["text"]) for s in info["segments"]],
                         [(0,4,digest(segment(1))),(8,len(pcm)/32000,digest(segment(2)[:-14]))])
        status, vtt, _ = self.post(("file",upload),("response_format","vtt"))
        self.assertEqual(status,200)
        self.assertIn("00:00:08.000 --> 00:00:12.000",vtt)
        self.assertEqual(self.stop()["receipt"]["reported"],2)
        self.assertEqual(len(self.calls.read_text().splitlines()),2)

    def test_one_clip_phone_formats_share_one_batch_and_keep_the_sample_clock(self):
        self.stage("long_batch","long_samples")
        self.start("--language","ig","--max-batch","3","--wait-ms","3000")
        raw = b"\x55\xd5"*8002+b"\x55"
        audio = g711(raw,7)
        def request(kind):
            status, data, headers = self.post(("file",audio),("response_format",kind))
            self.assertEqual((status,headers["X-Order-Count"],headers["X-Timestamp-Basis"]),(200,"3","audio_slices"))
            return data,headers.get_content_type()
        with ThreadPoolExecutor(3) as pool:
            (info,a),(srt,b),(vtt,c) = pool.map(request,("verbose_json","srt","vtt"))
        self.assertEqual((a,b,c),("application/json","application/x-subrip","text/vtt"))
        self.assertEqual((info["language"],info["duration"],info["timestamp_basis"]),("ig",len(raw)/8000,"audio_slices"))
        self.assertEqual((info["original_rate_hz"],info["original_samples"]),(8000,len(raw)))
        self.assertEqual(info["segments"],[dict(id=0,text=info["text"],start=0,end=len(raw)/8000,
                                                start_sample=0,end_sample=len(raw)*2)])
        self.assertEqual(srt,f'1\n00:00:00,000 --> 00:00:02,001\n{info["text"]}\n\n')
        self.assertEqual(vtt,"WEBVTT\n\n"+srt.replace(",","."))
        self.assertEqual(self.stop()["receipt"]["reported"],1)

    def test_mismatched_result_duration_returns_json_error_instead_of_captions(self):
        controller = self.root/"controller.py"
        controller.write_text(controller.read_text().replace("samples=len(pcm)//2","samples=1234"))
        self.start("--language","en")
        status, data, headers = self.post(("file",self.wav),("response_format","vtt"))
        self.assertEqual((status,headers.get_content_type(),data["error"]["code"]),(503,"application/json","incomplete_recording"))
        self.assertNotIn("X-Timestamp-Basis",headers)
        self.assertEqual(self.stop()["receipt"]["reported"],1)

    def test_caption_text_cannot_inject_cues_and_empty_caption_is_a_json_failure(self):
        controller = self.root/"controller.py"
        controller.write_text(controller.read_text().replace("text=digest[:10]",
            r'text="你好 <b>\n\n-->\r&" if index==0 else "\x00"'))
        self.start("--language","en")
        status, data, _ = self.post(("file",self.wav),("response_format","vtt"))
        self.assertEqual(status,200)
        self.assertEqual(data,"WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\n你好 &lt;b&gt; --&gt; &amp;\n\n")
        status, data, h = self.post(("file",self.wav),("response_format","srt"))
        self.assertEqual((status,h.get_content_type(),data["error"]["code"]),(503,"application/json","invalid_caption"))
        self.assertEqual(self.stop()["receipt"]["reported"],2)

    def test_dhi_fit_outcome_is_visible_without_private_metadata(self):
        self.case.register(dhi=True)
        for file in [self.root/"report.json", self.root/"batch/report.json"]:
            saved = json.loads(file.read_bytes())
            for row in [saved["selection"], *saved.get("trials",[])]:
                row["dhi_fit"] = {"version":1}
            file.write_text(json.dumps(saved))
        controller = self.root/"controller.py"
        controller.write_text(controller.read_text().replace('emit("ready")',
            'emit("ready",dhi_fit="restored",calibration_key="private-calibration")'))
        self.start("--language","en","--warmup",self.case.wav[0])
        health = self.request(path="/health")[1]
        self.assertEqual(health["dhi_fit"],"restored")
        self.assertNotIn("private-calibration",json.dumps(health))
        text = subprocess.check_output([sys.executable, "-IBS", str(TOOLS/"tuning_report.py"),
                                        str(self.root), "--resident","--en"], text=True, timeout=10)
        self.assertIn("DHI reused the verified fit.",text)
        self.assertNotIn("private-calibration",text)
        mismatch = self.transcribe("force-fit",[self.case.wav[0]],"--dhi-teacher","10",code=2)
        self.assertIn("different resident settings",mismatch["error"])
        self.assertEqual(self.stop()["receipt"]["reported"],1)

    def test_raw_wav_full_dhi_30s_model_and_language(self):
        self.case.register(dhi=True)
        self.start()
        audio, expected = recording(480000)
        h = {"Content-Type":"audio/wav","X-Language":"en","X-Model-Id":"other"}
        self.assertEqual(self.request(audio, headers=h)[0],409)
        h["X-Model-Id"] = self.info["model"]
        self.assertEqual((self.info["route"],self.info["max_seconds"]), ("dhi",30))
        self.assertEqual((self.info["batch_size"],self.info["min_dhi_batch"],self.info["max_batch"]),(None,10,200))
        self.assertEqual(self.request(audio,headers=h)[:2], (200, {"text":expected}))
        self.assertEqual(self.stop()["receipt"]["reported"],1)

    def hold_first(self):
        for name in ("entered","release"):
            os.mkfifo(self.root/name)
        arrived, release = [os.open(self.root/name,os.O_RDWR) for name in ("entered","release")]
        self.addCleanup(os.close, arrived)
        self.addCleanup(os.close, release)
        self.case.start.write_text('printf x > "$2/entered"\nread -r go < "$2/release"\n'+self.case.start.read_text())
        return arrived, release

    def test_full_queue_and_terminal_ctrl_c_flush_partial_tail(self):
        # Only the synthetic resident waits. Terminal SIGINT is sent to the
        # isolated test process group while a real order is still running.
        arrived, release = self.hold_first()
        self.start("--language","en","--max-batch","2","--capacity","3","--wait-ms","30000")
        with ThreadPoolExecutor(6) as workers:
            try:
                work = [workers.submit(self.post, ("file",self.wav)) for _ in range(2)]
                self.assertTrue(select.select([arrived], [], [], 4)[0])
                work += [workers.submit(self.post, ("file",self.wav)) for _ in range(4)]
                finished, pending = wait(work,timeout=4,return_when=FIRST_COMPLETED)
                self.assertEqual(len(finished),1)
                code, error, _ = next(iter(finished)).result()
                self.assertEqual((code,error["error"]["code"]),(429,"queue_full"))
                os.killpg(self.proc.pid, signal.SIGINT)
            finally:
                os.write(release, b"go\n")
            results = [f.result(timeout=6) for f in pending]
            self.assertTrue(all(code==200 and result=={"text":self.text} for code,result,h in results))
            self.assertEqual(sorted(h["X-Order-Count"] for _,_,h in results),["1","2","2","2","2"])
        self.assertEqual(self.stop(send=False)["receipt"]["reported"],3)

    def test_idle_exit_without_restart(self):
        self.case.mode.write_text("idle")
        self.start("--language","en")
        self.assertEqual(self.post(("file",self.wav))[0], 200)
        self.assertEqual(self.stop(send=False)["receipt"]["reason"], "idle")

    def test_tuning_changed_before_cold_start(self):
        self.start("--language","en")
        self.case.register(dhi=True)
        status, body, _ = self.post(("file",self.wav),("model",self.info["model"]))
        self.assertEqual((status,body["error"]["code"]), (503,"resident_identity_mismatch"))
        self.assertNotIn("text",body)
        self.assertEqual(self.stop(2,send=False)["error"],"resident_identity_mismatch")

    def test_incomplete_order_reports_failure_without_replay(self):
        self.case.mode.write_text("bad")
        self.start("--language","en")
        status, body, _ = self.post(("file",self.wav))
        self.assertEqual((status,body["error"]["code"]), (503,"order_unavailable"))
        self.assertNotIn("text",body)
        self.assertIn("incomplete order",self.stop(2,send=False)["error"])
        self.assertEqual(len(list((self.root/"session").glob("input-*.jsonl"))),1)

    def test_mixed_order_isolates_decode_failures_and_keeps_original_exit(self):
        self.case.mode.write_text("mixed")
        self.start("--language","en","--max-batch","3","--wait-ms","1000")
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda i: self.post(("file",recording(value=i)[0])),(1,2,3)))
        self.assertEqual(results[0][:2],(200,{"text":self.text}))
        for (status,body,h),reason in zip(results[1:],("no_eos","empty_transcript")):
            self.assertEqual((status,set(body),body["error"]["code"]),(422,{"error"},reason))
            self.assertNotIn("private partial",json.dumps(body))
        self.assertEqual(len({h["X-Request-Id"] for _,_,h in results}),3)
        self.assertEqual({(h["X-Order-Index"],h["X-Order-Count"]) for _,_,h in results},{("0","3")})
        self.assertTrue(self.request(path="/health")[1]["warmed"])
        status,body,h = self.post(("file",self.wav))
        self.assertEqual((status,body,h["X-Order-Index"]),(200,{"text":self.text},"1"))
        stats = self.request(path="/health")[1]["batches"]
        self.assertEqual((stats["orders"],stats["rows"],stats["failed_rows"]),(2,4,2))
        self.assertEqual((stats["completed_audio_s"],stats["last_audio_s"]),(2,1))
        self.assertAlmostEqual(stats["active_x"]*stats["active_s"],2)
        final = self.stop(2)
        self.assertEqual(final["batches"],stats)
        receipt = final["receipt"]
        self.assertEqual((receipt["exit_code"],receipt["reported"],receipt["incomplete_orders"]),(2,2,1))
        raw = (Path(final["output_dir"])/"000.jsonl").read_text()
        self.assertIn("private partial",raw)
        self.assertEqual(len(raw.splitlines()),3)

    def test_real_resident_order_trace_and_terminal_receipt_survive_partial_failure(self):
        script = str(Path(__file__).resolve())
        (self.root/"controller.py").write_text(f'import runpy\nrunpy.run_path({script!r})["run_resident_queue"]()\n')
        self.start("--language","en","--max-batch","3","--wait-ms","2000")
        with ThreadPoolExecutor(3) as workers:
            for values,expected in [((1,2,3),[200,422,422]),((1,1,1),[200]*3)]:
                results = workers.map(lambda i:self.post(("file",recording(value=i)[0])),values)
                self.assertEqual([status for status,_,_ in results],expected)
        end = self.stop(2)
        folder = self.root/"session"
        actual = json.loads((folder/"result.json").read_bytes())
        self.assertEqual(end["receipt"],dict(actual,event="exit"))
        self.assertEqual((actual["reported"],actual["incomplete_orders"],actual["native_exit"]),(2,1,2))
        orders = json.loads((folder/"batch/summary.json").read_bytes())["orders"]
        self.assertEqual([(r["count"],r["failed"],r["empty"],r["no_eos"]) for r in orders],
                         [(3,1,1,1),(3,0,0,0)])

    def test_bad_dhi_b1_request_does_not_cancel_an_already_queued_order(self):
        self.case.mode.write_text("mixed")
        self.case.register(dhi=True)
        arrived, release = self.hold_first()
        self.start("--language","en","--max-batch","1","--capacity","1")
        with ThreadPoolExecutor(3) as workers:
            try:
                bad = workers.submit(self.post, ("file",recording(value=2)[0]))
                self.assertTrue(select.select([arrived],[],[],4)[0])
                rest = [workers.submit(self.post, ("file",self.wav)) for _ in range(2)]
                done,pending = wait(rest,timeout=4,return_when=FIRST_COMPLETED)
                self.assertEqual(done.pop().result()[0],429)
            finally:
                os.write(release,b"go\n")
            self.assertEqual(bad.result()[0],422)
            status,data,h = pending.pop().result()
            self.assertEqual((status,data,h["X-Order-Index"]),(200,{"text":self.text},"1"))
        self.assertEqual(self.stop(2)["receipt"]["reported"],2)

    def test_cli_files_can_fill_two_dhi_orders_with_no_collection_timer(self):
        self.case.register(dhi=True)
        self.start("--language","en","--max-batch","32","--capacity","32","--wait-ms","0")
        report = self.transcribe("bulk",[self.case.wav[0]]*42,"--require-resident")
        self.assertTrue(report["shared_resident"])
        self.assertEqual(report["source_counts"],{"complete":42})
        groups = [json.loads(s) for s in (self.root/"bulk/session/000.jsonl").read_text().splitlines()]
        self.assertEqual([r["order_index"] for r in groups],[0]*32+[1]*10)
        self.assertEqual([r["index"] for r in groups],list(range(42)))
        self.assertEqual(self.stop()["receipt"]["reported"],2)

    def test_shared_csv_keeps_different_prompts_in_one_order(self):
        self.case.register(dhi=True)
        self.start("--wait-ms","0")
        languages = ["ig","en"]*10
        manifest = self.root/"mixed-language.csv"
        with manifest.open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path","language"])
            writer.writerows((self.case.wav[0],lang) for lang in languages)
        report = self.transcribe("multi",[manifest],"--require-resident")
        self.assertTrue(report["shared_resident"])
        rows = [json.loads(x) for x in (self.root/"multi/session/000.jsonl").read_text().splitlines()]
        self.assertEqual([r["language"] for r in rows],languages)
        self.assertEqual({r["order_count"] for r in rows},{20})
        self.assertEqual(self.stop()["receipt"]["reported"],1)

    def test_shared_file_order_isolates_the_failed_source_in_a_dhi_batch(self):
        self.case.mode.write_text("mixed")
        self.case.register(dhi=True)
        good,bad = self.case.wav
        bad.write_bytes(recording(value=2)[0])
        self.start("--language","en","--max-batch","10","--wait-ms","2000")
        report = self.transcribe("mixed",[good]*9+[bad],"--require-resident",code=1)
        self.assertEqual(report["source_counts"],{"complete":9,"failed":1})
        sources = [json.loads(line) for line in (self.root/"mixed/sources.jsonl").read_text().splitlines()]
        self.assertEqual([s["text"] for s in sources],[self.text]*9+[None])
        self.assertNotIn("private partial",(self.root/"mixed/session/000.jsonl").read_text())
        self.assertEqual(self.stop(2)["receipt"]["reported"],1)

    def test_only_consistent_decode_failures_allow_any_row_to_pass(self):
        self.case.mode.write_text("mixed")
        controller = self.root/"controller.py"
        original = controller.read_text()
        for i,(key,replacement) in enumerate([('error="no_eos"','error="owner_stopped"'),
                                              ('eos=False','eos=True'),('no_eos=failed','no_eos=0'),
                                              ('ok=False,','ok=False,pcm_sha256="0"*64,')]):
            with self.subTest(case=i):
                controller.write_text(original.replace(key,replacement))
                self.start("--language","en","--max-batch","2","--wait-ms","1500","--out",self.root/str(i))
                with ThreadPoolExecutor(2) as pool:
                    results = list(pool.map(lambda n:self.post(("file",recording(value=n)[0])),(1,2)))
                self.assertEqual([status for status,_,_ in results],[503,503])
                self.assertTrue(all("text" not in data for _,data,_ in results))
                self.assertIn("error",self.stop(2,send=False))

    def test_no_eos_during_warmup_still_prevents_readiness(self):
        self.case.mode.write_text("mixed")
        bad = self.case.wav[1]
        bad.write_bytes(recording(value=2)[0])
        cmd = [sys.executable,"-IBS",self.script,self.root,"--launcher",self.case.start,
               "--language","en","--warmup",bad]
        result = subprocess.run(cmd,capture_output=True,timeout=6)
        event = json.loads(result.stdout)
        self.assertEqual((result.returncode,event["event"]),(2,"exit"))
        self.assertIn("incomplete order",event["error"])

    def test_partial_exit_must_account_for_the_original_orders(self):
        self.case.mode.write_text("mixed")
        controller = self.root/"controller.py"
        controller.write_text(controller.read_text().replace("incomplete_orders=incomplete","incomplete_orders=0"))
        self.start("--language","en")
        self.assertEqual(self.post(("file",recording(value=3)[0]))[0],422)
        self.assertIn("drain",self.stop(2)["error"])

    def test_failed_drain_is_not_success(self):
        self.case.mode.write_text("drain")
        self.start("--language","en")
        self.assertEqual(self.post(("file",self.wav))[0],200)
        self.assertIn("drain",self.stop(2)["error"])

    def check_audio(self, pcm, text):
        rows = [json.loads(line) for path in (self.root/"session").glob("[0-9]*.jsonl")
                for line in path.read_text().splitlines()]
        rows.sort(key=lambda r: int(r["request_id"].split("-")[-1]))
        offset = 0
        for row in rows:
            end = offset+row["samples"]*2
            self.assertEqual(row["pcm_sha256"], hashlib.sha256(pcm[offset:end]).hexdigest())
            offset = end
        self.assertEqual(offset,len(pcm))
        self.assertEqual(text, " ".join(r["text"] for r in rows))
        return len(rows)

    def test_long_multipart_over_2mib_preserves_odd_tail_and_bounds(self):
        self.stage("long_batch", "long_samples")
        self.case.register(dhi=True)
        self.start("--max-audio-seconds","96","--language","en","--max-batch","2")
        health = self.request(path="/health")[1]
        self.assertEqual((health["window_seconds"],health["max_seconds"]),(30,96))
        self.assertEqual(self.post(("file",recording(96*16000+1)[0]))[0],422)
        self.assertFalse(self.request(path="/health")[1]["warmed"])
        pcm = b"".join(segment(i) for i in range(1,25))[:-31800]+b"\r\n"
        self.assertGreater(len(pcm),2<<20)
        status, data, h = self.post(("file",as_wav(pcm)),("model",health["model"]),("response_format","json"))
        self.assertEqual((status,set(data),h["X-Flat-Samples"]),(200,{"text"},"0"))
        self.assertEqual((int(h["X-Sample-Count"]),h["X-Request-Id"]),(len(pcm)//2,"pool-1"))
        self.assertIsNone(h.get("X-Order-Index"))
        self.assertEqual(self.stop()["receipt"]["reported"],2)
        self.assertEqual(self.check_audio(pcm,data["text"]),int(h["X-Segment-Count"]))

    def test_long_raw_alaw_preserves_filter_history_and_last_phone_sample(self):
        self.start("--max-audio-seconds","40","--language","en")
        raw = b"\x55\xd5"*124000+b"\xd5"
        status, data, h = self.request(g711(raw,6),headers={"Content-Type":"audio/wav","X-Response-Format":"verbose_json"})
        self.assertEqual((status,int(h["X-Sample-Count"])),(200,len(raw)*2))
        self.assertEqual((data["duration"],data["original_samples"]),(len(raw)/8000,len(raw)))
        self.assertEqual(data["segments"][-1]["end"],data["duration"])
        self.assertEqual(data["segments"][-1]["end_sample"],data["samples"])
        self.assertEqual(data["flat_intervals"],[])
        self.stop()
        decoder = runpy.run_path(str(TOOLS/"voice_table.py"))["decoder"]()("pcma",backend="python")
        pcm = b"".join(decoder.feed(raw[i:i+8000],final=i+8000>=len(raw)) for i in range(0,len(raw),8000))
        self.assertEqual(self.check_audio(pcm,data["text"]),int(h["X-Segment-Count"]))

    def test_long_and_short_share_order_without_mixing_text(self):
        self.case.register(prompts=("en","zh"))
        self.short_graph()
        self.start("--max-audio-seconds","12","--max-batch","7","--wait-ms","4000")
        def send(language, ids):
            clips = [segment(i) for i in ids]
            status, text, h = self.post(("language",language),("file",as_wav(b"".join(clips))),
                                        ("response_format","text"))
            expected = ("" if language=="zh" else " ").join(map(digest,clips))
            self.assertEqual((status,text),(200,expected))
            if len(ids)==1:
                self.assertEqual((h["X-Order-Index"],h["X-Order-Count"]),("0","7"))
            else:
                self.assertEqual((h["X-Segment-Count"],h["X-Sample-Count"]),("3","192000"))
            return h["X-Request-Id"]
        with ThreadPoolExecutor(3) as threads:
            ids = list(threads.map(send, ["en","zh","en"],[(3,1,3),(4,2,2),(5,)]))
        self.assertEqual(len(set(ids)),3)
        self.assertEqual(self.stop()["receipt"]["reported"],1)

    def test_long_flat_accounting_repeats_and_no_label_field(self):
        self.short_graph()
        self.start("--max-audio-seconds","16","--language","en")
        flat = bytes(8*32000)
        self.assertEqual(self.post(("file",as_wav(flat)))[0],422)
        pcm = segment(3)+flat+segment(3)
        self.assertEqual(self.post(("file",as_wav(pcm)),("reference","ignored"))[0],400)
        self.assertFalse(self.request(path="/health")[1]["warmed"])
        status, data, h = self.post(("file",as_wav(pcm)))
        self.assertEqual((status,data),(200,{"text":" ".join([digest(segment(3))]*2)}))
        self.assertEqual((h["X-Segment-Count"],h["X-Sample-Count"],h["X-Flat-Samples"]),("4","256000","128000"))
        self.stop()
        self.assertEqual(len((self.root/"session/000.jsonl").read_text().splitlines()),2)

    def test_subtitles_match_attached_cli_without_collapsing_flat_gaps_or_repetitions(self):
        self.stage("long_batch","long_samples")
        self.short_graph()
        self.start("--language","en","--max-audio-seconds","16","--max-batch","8")
        path = self.case.wav[0]
        clip = segment(3)
        audio = as_wav(clip + bytes(8*32000) + clip)
        path.write_bytes(audio)
        status, info, headers = self.post(("file",audio),("response_format","verbose_json"))
        self.assertEqual((status,info["duration"],headers["X-Segment-Count"]),(200,16,"4"))
        self.assertEqual((info["samples"],info["rate_hz"],info["flat_samples"]),(256000,16000,128000))
        self.assertEqual([(p["start"],p["end"]) for p in info["flat_intervals"]],[(4,8),(8,12)])
        self.assertEqual([(p["id"],p["start"],p["end"],p["text"]) for p in info["segments"]],
                         [(0,0,4,digest(clip)),(1,12,16,digest(clip))])
        self.assertEqual(info["text"]," ".join([digest(clip)]*2))
        for key in ("tokens","words","path","pcm_sha256","request_id","confidence","avg_logprob"):
            self.assertNotIn(f'"{key}"',json.dumps(info))
        report = self.transcribe("export",[path],"--subtitles","both","--require-resident")
        self.assertEqual(report["subtitles"],dict(formats=["srt","vtt"],files=2,failed=0))
        source = json.loads((self.root/"export/sources.jsonl").read_text())
        for kind,marker in (("srt",","),("vtt",".")):
            status, data, _ = self.post(("file",audio),("response_format",kind))
            self.assertEqual(status,200)
            self.assertEqual(data,(self.root/"export"/source["subtitles"][kind]).read_text())
            self.assertIn(f"00:00:12{marker}000 --> 00:00:16{marker}000",data)
            self.assertEqual(data.count(digest(clip)),2)
        self.assertEqual(self.stop()["receipt"]["reported"],4)

    def test_long_failure_on_second_order_no_partial_text_or_replay(self):
        self.short_graph()
        controller = self.root/"controller.py"
        controller.write_text(controller.read_text().replace('mode=="bad"', 'index==1'))
        self.start("--max-audio-seconds","12","--language","en","--max-batch","1")
        status, body, _ = self.post(("file",as_wav(segment(1)*3)),("response_format","text"))
        self.assertEqual(status,503)
        self.assertEqual(set(body),{"error"})
        self.assertIn("incomplete order",self.stop(2,send=False)["error"])
        self.assertEqual(len(list((self.root/"session").glob("input-*.jsonl"))),2)

    def test_no_eos_mid_call_has_no_partial_captions_and_next_order_succeeds(self):
        self.case.mode.write_text("mixed")
        self.short_graph()
        self.start("--max-audio-seconds","12","--language","en","--max-batch","1")
        audio = as_wav(segment(1)+segment(2)+segment(5))
        status,body,h = self.post(("file",audio),("response_format","vtt"))
        self.assertEqual((status,set(body),body["error"]["code"]),(422,{"error"},"no_eos"))
        self.assertEqual((h.get_content_type(),h["X-Order-Index"]),("application/json","1"))
        status,body,h = self.post(("file",self.wav))
        self.assertEqual((status,body,h["X-Order-Index"]),(200,{"text":self.text},"2"))
        self.assertEqual(self.stop(2)["receipt"]["reported"],3)

    def test_long_queue_full_only_before_first_segment(self):
        self.short_graph()
        arrived, release = self.hold_first()
        self.start("--max-audio-seconds","12","--language","en","--max-batch","1","--capacity","1")
        with ThreadPoolExecutor(3) as threads:
            clips = [("file",as_wav(segment(i)*3)) for i in range(1,4)]
            try:
                first = threads.submit(self.post, clips[0])
                self.assertTrue(select.select([arrived], [], [], 4)[0])
                rest = [threads.submit(self.post, clip) for clip in clips[1:]]
                done, pending = wait(rest,timeout=4,return_when=FIRST_COMPLETED)
                self.assertEqual(len(done),1)
                self.assertEqual(next(iter(done)).result()[0],429)
            finally:
                os.write(release, b"go\n")
            for job in [first,*pending]:
                status, row, h = job.result(timeout=5)
                self.assertEqual((status,len(row["text"].split()),h["X-Segment-Count"]),(200,3,"3"))
        self.assertEqual(self.stop()["receipt"]["reported"],6)

    def test_long_empty_segment_never_yields_partial_text(self):
        self.short_graph()
        controller = self.root/"controller.py"
        controller.write_text(controller.read_text().replace('text=digest[:10]', 'text=digest[:10] if rows else ""'))
        self.start("--max-audio-seconds","12","--language","en")
        status, body, _ = self.post(("file",as_wav(segment(1)*3)))
        self.assertEqual((status,set(body)),(503,{"error"}))
        self.assertIn("incomplete",self.stop(2,send=False)["error"])

    def test_long_ctrl_c_drains_even_segments_not_yet_queued(self):
        self.short_graph()
        arrived, release = self.hold_first()
        self.start("--max-audio-seconds","20","--language","en","--max-batch","2","--capacity","2",
                   "--wait-ms","30000")
        with ThreadPoolExecutor(1) as thread:
            pcm = b"".join(segment(i) for i in range(1,6))
            future = thread.submit(self.post,("file",as_wav(pcm)))
            try:
                self.assertTrue(select.select([arrived], [], [], 4)[0])
                os.killpg(self.proc.pid, signal.SIGINT)
            finally:
                os.write(release, b"go\n")
            status, body, _ = future.result(timeout=6)
        self.assertEqual(status,200)
        self.assertEqual(self.stop(send=False)["receipt"]["reported"],3)
        self.assertEqual(self.check_audio(pcm, body["text"]),5)


if __name__ == "__main__":
    unittest.main()
