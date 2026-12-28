"""Local pipes and the real RC3 order converter. No weights or accelerator."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from queue import Full
import runpy
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
import wave

TOOLS = Path(__file__).resolve().parents[1]/"tools"
SCRIPT = TOOLS/"order_pool.py"
OrderPool = runpy.run_path(str(SCRIPT))["OrderPool"]

# Read real CSV orders including phone conversion. Deliver deliberately reordered
# output. Only the accelerator response and the Direct launcher are simulated.
CONTROLLER = r'''
import hashlib, json, runpy, sys, wave
from pathlib import Path
def emit(event, **kw):
    print(json.dumps(dict(event=event, **kw)), flush=True)
op, root, name, *opts = sys.argv[1:]
assert op == "resident"
root = Path(root)
rise = float(opts[opts.index("--max-wer-rise-pp")+1]) if "--max-wer-rise-pp" in opts else None
a = batch["selection"](root, rise)
a.run = Path(opts[opts.index("--out")+1]) if "--out" in opts else root/"session"
a.run.mkdir()
a.language = opts[opts.index("--language")+1] if "--language" in opts else None
mode = (root/"mode").read_text()
emit("session", output_dir=str(a.run))
emit("ready")
index = incomplete = 0
while name:
    if mode == "dead":
        sys.exit(2)
    manifest = batch["order_manifest"](a, Path(name), index)
    output = a.run/f"{index:03d}.jsonl"
    rows = []
    for line in manifest.read_text().splitlines():
        job = json.loads(line)
        with wave.open(job["path"]) as audio:
            pcm = audio.readframes(audio.getnframes())
        digest = hashlib.sha256(pcm).hexdigest()
        assert job.get("pcm_sha256",digest) == digest
        rows.append(dict(request_id=job["request_id"], language=job["language"], samples=len(pcm)//2,
                         pcm_sha256=digest, tokens=[pcm[0]], text=digest[:10], index=len(rows),
                         error=None, ok=True, eos=True))
        if mode == "mixed" and pcm[0] == 2:
            rows[-1].update(ok=False, eos=False, error="no_eos", text="private partial", tokens=[2]*256)
        if mode == "mixed" and pcm[0] == 3:
            rows[-1].update(text=" ", tokens=[])
    if mode == "duplicate":
        rows[-1] = rows[0]
    if mode == "language":
        rows[-1]["language"] = "other"
    if mode == "digest":
        rows[-1]["pcm_sha256"] = "0"*64
    if mode == "missing":
        rows.pop()
    output.write_text("".join(json.dumps(row)+"\n" for row in reversed(rows)))
    failed = sum(not r["ok"] for r in rows) if mode=="mixed" else 0
    empty = sum(r["ok"] and not r["text"].strip() for r in rows) if mode=="mixed" else 0
    incomplete += int(bool(failed or empty))
    if a.winner["route"] == "dhi":
        measured = dict(fc1_calls=1) if len(rows)>=10 else dict(fc1_calls=0, tail="b1")
    else:
        measured = dict(no_eos=failed)
    emit("order", index=index, count=len(rows), state="incomplete" if mode=="bad" or failed or empty else "complete",
         output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), failed=failed, empty=empty, **measured)
    index += 1
    if mode == "idle":
        break
    name = sys.stdin.readline().rstrip("\n")
code = 2 if incomplete else int(mode=="drain")
emit("exit", exit_code=code, submitted=index, reported=index, incomplete_orders=incomplete,
     reason="idle" if mode=="idle" else "eof")
sys.exit(code)
'''


class Pool(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="本地, ' ")
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        self.mode = root/"mode"
        self.mode.write_text("ok")
        self.start = root/"start.sh"
        self.start.write_text('exec python3 -IBS "$2/controller.py" "$@"\n')
        (root/"controller.py").write_text(
            f'import runpy\nbatch = runpy.run_path({str(TOOLS/"resident_batch.py")!r})\n'+CONTROLLER)
        self.wav = [root/part/"a, 音.wav" for part in ("a","b")]
        self.pin = []
        for i, path in enumerate(self.wav,1):
            path.parent.mkdir()
            pcm = bytes([i,0])*160
            self.pin.append(hashlib.sha256(pcm).hexdigest())
            with wave.open(str(path),"wb") as dest:
                dest.setparams((1,2,16000,0,"NONE","NONE"))
                dest.writeframes(pcm)
        self.raw = root/"call.raw"
        self.raw.write_bytes(bytes(range(80)))
        self.register()

    def register(self, dhi=False, prompts=("en","ig")):
        def write(name, **data):
            path = self.root/name
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(json.dumps(data))
        key = ("lv3-" if dhi else "wsp-")+"1"*64
        winner = dict(route="dhi" if dhi else "full-graph", eligible=True, exit_code=0,
                      batch_size=16, weights_sha256="2"*64)
        if dhi:
            winner["calibration_sha256"] = "3"*64
            write("batch/dhi/calibration/calibration_data.json", prepared_for=key, sha256="3"*64)
        write(key+"/model.json", model_id=key, spec=dict(prompts=dict.fromkeys(prompts,[])),
              files={"model.safetensors":"2"*64})
        write("report.json", schema="ascendvox-optimize-v1", route="batch", backend="direct",
              folder=str(self.root), registered=str(self.root/key), details=str(self.root/"batch/report.json"),
              status="selected", selection=winner, model_id=key, preview_only=False, inspected_registration=True)
        write("batch/report.json", schema="ascendvox-auto-batch-v1", status="selected", selection=winner,
              model_id=key, trials=[winner])

    def pool(self, **opts):
        return OrderPool(self.root, launcher=self.start, **opts)

    def command(self, *opts):
        return [sys.executable, "-IBS", SCRIPT, self.root, "--launcher", self.start, *opts]

    def test_single_order_seals_earlier_rows_and_preserves_fifo(self):
        rows = [dict(path=p, pcm_sha256=pin, request_id=str(i), language="ig")
                for i,(p,pin) in enumerate(zip(self.wav,self.pin))]
        with self.pool(wait_ms=30000, max_batch=20) as pool:
            jobs = [pool.submit(self.wav[0],"en"), *pool.submit_order(rows),
                    *pool.submit_order(rows), pool.submit(self.wav[1],"en"), *pool.submit_order(rows)]
            self.assertFalse(jobs[-1].cancel())
            got = [j.result(timeout=5) for j in jobs]
            self.assertEqual([r["order_index"] for r in got],[0,1,1,2,2,3,4,4])
            self.assertEqual([r["order_count"] for r in got],[1,2,2,2,2,1,2,2])

    def test_file_tail_wakes_an_idle_owner_without_a_fill_delay(self):
        rows = [dict(path=p, pcm_sha256=pin, request_id=str(i), language="ig")
                for i,(p,pin) in enumerate(zip(self.wav,self.pin))]
        with self.pool(wait_ms=0, max_batch=4) as pool:
            jobs = pool.submit_order(rows,merge=True)
            self.assertEqual([j.result(timeout=5)["order_count"] for j in jobs],[2,2])

    def test_file_tail_can_share_a_batch(self):
        rows = [dict(path=p, pcm_sha256=pin, request_id=str(i), language="ig")
                for i,(p,pin) in enumerate(zip(self.wav,self.pin))]
        with self.pool(wait_ms=30000, max_batch=3, capacity=4) as pool:
            jobs = [pool.submit(self.wav[0],"en"), *pool.submit_order(rows,merge=True)]
            self.assertEqual([j.result(timeout=5)["order_count"] for j in jobs],[3,3,3])

    def test_threads_repeated_keys_names_languages_and_tail(self):
        def add(i):
            return pool.submit(self.wav[i%2], ("en","ig")[i%2], request_id="same",
                               pcm_sha256=self.pin[i%2], block=True)
        with self.pool(wait_ms=20000, max_batch=65, capacity=65) as pool, ThreadPoolExecutor(12) as threads:
            self.assertIsNone(pool.warmup)
            jobs = list(threads.map(add, range(4096)))
        rows = [j.result() for j in jobs]
        self.assertEqual(len({r["resident_request_id"] for r in rows}), 4096)
        self.assertEqual({r["order_index"]:r["order_count"] for r in rows},
                         {i:65 if i<63 else 1 for i in range(64)})
        for i,r in enumerate(rows):
            self.assertEqual((r["request_id"], r["language"], r["tokens"]), ("same", ("en","ig")[i%2], [1+i%2]))
        self.assertEqual(pool.close()["reported"],64)
        with self.assertRaisesRegex(RuntimeError,"closed"):
            add(0)

    def test_cli_real_pcma_csv_warmup_and_91_submissions(self):
        warm = self.root/"warm.csv"
        warm.write_text("path,codec,language\n"+"call.raw,pcma,en\n"*64)
        self.register(prompts=("en",))
        data = "".join(json.dumps(dict(path=str(self.raw), codec="pcma", request_id="same"))+"\n" for _ in range(91))
        process = subprocess.run(self.command("--warmup",warm,"--max-batch","65","--wait-ms","10000"),
                                 input=data,text=True,stdout=subprocess.PIPE,check=True,timeout=15)
        pre,*rows,end = map(json.loads, process.stdout.splitlines())
        self.assertEqual((pre["event"],pre["receipt"]["index"],pre["receipt"]["count"]), ("warmup",0,64))
        pins = [json.loads(line)["pcm_sha256"] for line in Path(pre["receipt"]["output"]).read_text().splitlines()]
        self.assertEqual(len(pins),64)
        self.assertEqual([(r["line"], r["order_index"], r["order_count"]) for r in rows],
                         [(i,1,65) if i<=65 else (i,2,26) for i in range(1,92)])
        self.assertTrue(all(r["samples"]==160 and r["pcm_sha256"]==pins[0] for r in rows))
        self.assertEqual((end["event"], end["receipt"]["reported"], end["exit_code"]), ("exit",3,0))
        stats = end["batches"]
        self.assertEqual((stats["orders"],stats["completed_audio_s"],stats["last_audio_s"]),(2,.91,.26))
        self.assertGreater(stats["active_s"],stats["last_active_s"])
        self.assertAlmostEqual(stats["active_x"]*stats["active_s"],.91)
        self.assertAlmostEqual(stats["last_active_x"]*stats["last_active_s"],.26)
        self.assertGreaterEqual(stats["last_wait_s"],0)

    def test_one_csv_mixes_wav_and_raw_codecs(self):
        with self.pool(wait_ms=10000,language="ig") as pool:
            self.assertEqual(pool.max_batch,16)
            jobs = [pool.submit(self.raw, codec=c) for c in ("pcma","pcmu","s16le","pcm16k")]
            jobs.append(pool.submit(self.wav[0],"en",pcm_sha256=self.pin[0].upper()))
            with self.assertRaisesRegex(ValueError,"codec"):
                pool.submit(self.raw)
        rows = [j.result() for j in jobs]
        self.assertEqual([r["samples"] for r in rows], [160,160,80,40,160])
        self.assertEqual([r["language"] for r in rows], ["ig"]*4+["en"])
        self.assertEqual(len({r["pcm_sha256"] for r in rows}), 5)
        self.assertEqual(pool.client.exit["reported"],1)

    def test_cli_result_before_eof_and_invalid_line_isolated(self):
        with subprocess.Popen(self.command("--language","ig","--wait-ms","5"),stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,bufsize=0) as proc:
            line = json.dumps({"path":str(self.wav[0])}).encode()+b"\n"
            proc.stdin.write(line)
            self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
            first = json.loads(proc.stdout.readline())
            self.assertEqual((first["line"], first["language"], first["order_index"]), (1,"ig",0))
            self.assertIsNone(proc.poll())
            data,_ = proc.communicate(b"not-json\n"+line,timeout=5)
            error,second,end = map(json.loads,data.splitlines())
            self.assertEqual((error["line"],error["ok"],second["line"],second["ok"]), (2,False,3,True))
            self.assertEqual((proc.returncode,end["exit_code"]), (1,1))

    def test_dhi_no_synthetic_first_order(self):
        self.register(dhi=True)
        with self.pool(language="ig", max_batch=8, wait_ms=10000) as cold:
            short = [cold.submit(self.wav[0]) for _ in range(9)]
        self.assertEqual([job.result()["order_count"] for job in short],[8]*8+[1])
        with self.pool(language="ig", max_batch=10, wait_ms=10000, out=self.root/"full") as pool:
            first = [pool.submit(self.wav[0]) for _ in range(10)]
            self.assertEqual(first[-1].result(timeout=5)["order_count"],10)
            single = pool.submit(self.wav[0])
        self.assertEqual((single.result()["order_count"],single.result()["order_index"]), (1,1))

    def test_dhi_explicit_first_order_then_singleton(self):
        self.register(dhi=True)
        with self.pool(warmup=self.wav[0], language="en") as cold:
            self.assertEqual(cold.warmup["count"],1)
        warm = self.root/"first.csv"
        warm.write_text("path,language\n"+'"a/a, 音.wav",ig\n'*10)
        with self.pool(warmup=warm, out=self.root/"hot", max_batch=1) as pool:
            self.assertEqual(pool.warmup["count"], 10)
            result = pool.submit(self.wav[1],"en").result(timeout=5)
            self.assertEqual((result["order_index"],result["tokens"]), (1,[2]))

    def test_cli_failed_session_reports_every_line_and_terminates(self):
        self.mode.write_text("bad")
        lines = "".join(json.dumps(dict(path=str(self.wav[0]), request_id=f"job{i}"))+"\n" for i in range(5))
        proc = subprocess.run(self.command("--max-batch","2","--language","en"),
                              input=lines,text=True,stdout=subprocess.PIPE,timeout=6)
        *rows,end = map(json.loads,proc.stdout.splitlines())
        self.assertEqual([(r["line"], r["request_id"], r["ok"]) for r in rows],
                         [(i+1, f"job{i}", False) for i in range(5)])
        self.assertIn("incomplete order", end["error"])
        self.assertEqual((proc.returncode, end["exit_code"]), (2,2))

    def test_default_pool_still_requires_complete_orders(self):
        self.mode.write_text("mixed")
        pool = self.pool(max_batch=2,language="en")
        jobs = [pool.submit(w,pcm_sha256=p) for w,p in zip(self.wav,self.pin)]
        with self.assertRaisesRegex(RuntimeError,"incomplete order"):
            pool.close()
        self.assertTrue(all(isinstance(f.exception(),RuntimeError) for f in jobs))

    def test_async_and_cancellation(self):
        async def run():
            with self.pool(language="en",wait_ms=5000,max_batch=3) as pool:
                cancel = pool.submit(self.wav[0])
                self.assertTrue(cancel.cancel())
                return await asyncio.gather(*(asyncio.wrap_future(pool.submit(f)) for f in self.wav))
        rows = asyncio.run(run())
        self.assertEqual([r["tokens"] for r in rows],[[1],[2]])
        self.assertEqual(rows[0]["order_count"],2)

    def test_capacity_and_close_blocked_producer(self):
        with self.pool(max_batch=1, capacity=1, language="en") as pool:
            accepted, release = threading.Event(), threading.Event()
            original = pool.client.submit
            def hold(order):
                accepted.set()
                release.wait(5)
                return original(order)
            pool.client.submit = hold
            first = pool.submit(self.wav[0])
            self.assertTrue(accepted.wait(3))
            second = pool.submit(self.wav[1])
            with self.assertRaises(Full):
                pool.submit(self.wav[1])
            with ThreadPoolExecutor(2) as workers:
                blocked = workers.submit(pool.submit, self.wav[0], block=True)
                closed = workers.submit(pool.close)
                try:
                    with self.assertRaisesRegex(RuntimeError,"closed"):
                        blocked.result(timeout=2)
                finally:
                    release.set()
                self.assertEqual(closed.result(timeout=5)["reported"],2)
            self.assertEqual([first.result()["tokens"],second.result()["tokens"]],[[1],[2]])

    def test_no_partial_success_for_mismatched_rows_or_child_failure(self):
        for mode in ("duplicate","language","missing","digest","bad","dead"):
            with self.subTest(case=mode):
                self.mode.write_text(mode)
                pool = self.pool(max_batch=2,language="en",out=self.root/mode)
                jobs = [pool.submit(self.wav[0],pcm_sha256=self.pin[0]) for _ in range(7)]
                with self.assertRaises(RuntimeError):
                    pool.close()
                self.assertTrue(all(j.done() and isinstance(j.exception(), RuntimeError) for j in jobs))
                with self.assertRaisesRegex(RuntimeError,"failed"):
                    pool.submit(self.wav[0])

    def test_drain_idle_and_input_errors(self):
        self.mode.write_text("idle")
        pool = self.pool(warmup=self.wav[0],language="en")
        pool.client.proc.wait(timeout=4)
        failed = pool.submit(self.wav[0])
        with self.assertRaisesRegex(RuntimeError,"idle"):
            pool.close()
        self.assertIsInstance(failed.exception(), RuntimeError)
        self.mode.write_text("drain")
        with self.assertRaisesRegex(RuntimeError,"drain"):
            with self.pool(out=self.root/"second") as pool:
                for opts in ({},{"language":"xx"},{"language":"ig","codec":"bad"},{"language":"en","request_id":0}):
                    with self.assertRaises(ValueError):
                        pool.submit(self.wav[0],**opts)
                job = pool.submit(self.wav[0],"ig")
        self.assertTrue(job.result()["ok"])


if __name__ == "__main__":
    unittest.main()
