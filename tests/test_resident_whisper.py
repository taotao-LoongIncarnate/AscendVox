"""The real HTTP listener and OrderPool, with only the device controller simulated."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import gc
import io
import json
import os
from pathlib import Path
import runpy
import select
import shlex
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

HERE = Path(__file__).resolve().parent
HTTP = runpy.run_path(str(HERE/"test_order_http.py"))
sdk = runpy.run_path(str(HERE.parent/"tools/resident_whisper.py"))
Client, APIError = sdk["ResidentWhisper"], sdk["APIError"]


class ResidentPython(unittest.TestCase):
    def setUp(self):
        api = self.api = HTTP["HTTPOrders"]()
        api.setUp()
        self.addCleanup(api.doCleanups)
        self.root, self.file = api.root, api.case.wav[0]
        self.launcher = self.root/"API launcher.sh"
        cmd = shlex.join([sys.executable, "-IBS", "-Werror", str(api.script)])
        self.launcher.write_text('set -eu\ntest "$1" = api\nshift\nexec '+cmd+' "$@" --launcher '+
                                 shlex.quote(str(api.case.start))+'\n')

    def start(self, **kwargs):
        return Client(self.root, launcher=self.launcher, **kwargs)

    def test_tighter_group_budget_reuses_labelled_trials_and_binds_both_clients(self):
        self.api.case.register(dhi=True)
        path = self.root/"batch/report.json"
        report = json.loads(path.read_bytes())
        identity = self.root/"report.json"
        source = json.loads(identity.read_bytes())
        def trial(route, errors, speed):
            measured = dict(word_errors=errors, words=1000, wer_percent=errors/10,
                            failed=0, missing=0, empty=0)
            return dict(report["selection"], route=route, speedup=speed, word_errors=errors,
                        wer_percent=errors/10, critical_missed=0, groups={"business":measured},
                        languages={"ig":measured})
        arms = [trial("ordinary",100,10),trial("full-graph",100,120),trial("dhi",104,200)]
        source["selection"] = arms[-1]
        report.update(trials=arms, selection=arms[-1], references=True, objective="warm", max_wer=None,
                      routes=[row["route"] for row in arms], max_wer_rise_pp=.5)
        identity.write_text(json.dumps(source))
        path.write_text(json.dumps(report))
        original = path.read_bytes(),identity.read_bytes()
        with self.start(max_wer_rise_pp=0,language="ig") as model:
            self.assertEqual(model.route,"full-graph")
            self.assertEqual(model.reselection["original_route"],"dhi")
            self.assertFalse(model.reselection["new_measurement"])
            with Client(self.root,require_resident=True,max_wer_rise_pp=0) as peer:
                self.assertEqual(peer.port,model.port)
                self.assertEqual(peer.reselection,model.reselection)
                self.assertEqual(peer.transcribe(self.file)[1].language,"ig")
            with self.assertRaisesRegex(RuntimeError,"different resident"):
                Client(self.root,require_resident=True)
        self.assertEqual((path.read_bytes(),identity.read_bytes()),original)
        with self.assertRaisesRegex(ValueError,"tuning directory"):
            Client(port=1,max_wer_rise_pp=0)

    def test_tune_starts_warm_api_then_reuses_without_optimizing(self):
        original = self.launcher.read_text()
        self.launcher.write_text('set -eu\nif test "$1" = optimize;then\n'
            '  printf "%s\\n" "$@" > '+shlex.quote(str(self.root/"opts"))+'\n'
            '  cat '+shlex.quote(str(self.root/"report.json"))+'\n  exit 0\nfi\n'+original)
        model = self.root/"local weights"
        with Client.tune(model,self.root/"inputs",out=self.root,language="en",max_wer=19.5,
                         languages=["en","ig"],expect_base_id="base",expect_sha256="digest",max_batch=32,
                         adapter="merge lora",expect_adapter_id="adapter",warmup=self.file,launcher=self.launcher) as client:
            self.assertTrue(client.owns_service)
            self.assertEqual(client.tuning_dir,self.root)
            self.assertEqual(client.max_batch,32)
            with self.assertRaisesRegex(ValueError,"smaller order limit"):
                self.start(language="en",require_resident=True,max_batch=33)
            self.assertTrue(client.health()["warmed"])
            opts = (self.root/"opts").read_text().splitlines()
            self.assertEqual(opts,["optimize",str(model),str(self.root/"inputs"),"--mode","batch",
                                   "--objective","warm","--out",str(self.root),"--languages","en","ig",
                                   "--language","en","--adapter","merge lora","--expect-base-id","base",
                                   "--expect-sha256","digest","--expect-adapter-id","adapter","--max-wer","19.5"])
            with self.start(language="en",require_resident=True,max_batch=32) as attached:
                self.assertEqual(attached.port,client.port)
                attached.transcribe(self.file)
        self.assertEqual(client.exit["receipt"]["reported"],2)
        self.launcher.write_text(original)
        # The simulated device always uses root/session. Real runs get a new directory.
        (self.root/"session").rename(self.root/"previous-session")
        with self.start(language="en") as fresh:
            fresh.transcribe(self.file)
            self.assertEqual(fresh.model_id,client.model_id)

    def test_tune_language_subset_needs_a_sequence(self):
        for subset in ("en", [], iter([])):
            with self.assertRaisesRegex(ValueError,"languages"):
                Client.tune("model","samples",out=self.root,languages=subset,launcher=self.launcher)

    def test_tune_surfaces_known_installation_error(self):
        failure = dict(event="tuning",status="incomplete",reason="install_space",stage="inspect",
                       action="Keep 3 GiB free.")
        self.launcher.write_text('test "$1" = optimize || exit 4\necho '+shlex.quote(json.dumps(failure))+'\nexit 2\n')
        with self.assertRaisesRegex(RuntimeError,"inspect.*install_space.*3 GiB"):
            Client.tune("model","samples",out=self.root/"new",launcher=self.launcher)

    def test_tune_review_does_not_launch_anything(self):
        report = json.dumps(dict(status="review",reason="no_eligible_batch_setting"))
        self.launcher.write_text('set -eu\ntest "$1" = optimize\necho '+shlex.quote(report)+'\nexit 1\n')
        with self.assertRaisesRegex(RuntimeError,"no_eligible_batch_setting"):
            Client.tune("model","samples",out=self.root/"new",launcher=self.launcher)

    def test_owned_warmup_and_two_ways_to_share_one_process(self):
        with self.start(warmup=self.file, language="en") as own:
            self.assertTrue(own.owns_service)
            self.assertTrue(own.health()["warmed"])
            self.assertEqual(own.warmup["count"], 1)
            with Client(self.root, require_resident=True) as shared, Client(port=own.port) as explicit:
                self.assertFalse(shared.owns_service or explicit.owns_service)
                self.assertEqual(shared.port, own.port)
                segments, info = shared.transcribe(self.file, language="ig")
                self.assertEqual([(s.id,s.start,s.end,s.text) for s in segments],[(0,0,1,self.api.text)])
                self.assertEqual((info.language, info.model_id, info.route, info.order_index),
                                 ("ig", own.model_id, "full-graph", 1))
                self.assertEqual(explicit.transcribe(self.api.wav)[1].order_index, 2)
            self.assertIsNone(shared.exit)
            self.assertEqual(own.transcribe(self.file)[1].order_index, 3)
        self.assertEqual(own.close()["receipt"]["reported"], 4)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            own.transcribe(self.file)
        with self.assertRaisesRegex(RuntimeError, "start api"):
            self.start(require_resident=True)

    def test_shared_client_concurrent_uploads_are_independently_matched(self):
        self.api.start("--max-batch","12","--wait-ms","3000")
        def submit(i):
            wav, expected = HTTP["recording"](value=i//2+1)
            lang = ("en","ig")[i%2]
            segments, info = model.transcribe(wav, language=lang)
            self.assertEqual((segments[0].text, info.text, info.language), (expected, expected, lang))
            self.assertEqual((info.order_index, info.order_count), (0,12))
            return info.request_id
        with Client(self.root) as model, ThreadPoolExecutor(12) as workers:
            self.assertEqual(len(set(workers.map(submit,range(12)))),12)
        self.assertEqual(self.api.stop()["receipt"]["reported"],1)

    def test_many_fills_orders_with_bounded_input_and_preserves_order(self):
        self.api.start("--max-batch","12","--wait-ms","2000","--language","en")
        wavs, texts = zip(*(HTTP["recording"](value=i+1) for i in range(24)))
        consumed = []
        def feed():
            for i, audio in enumerate(wavs):
                consumed.append(i)
                yield audio
        with Client(self.root) as model:
            results = model.transcribe_many(feed())
            self.assertFalse(consumed)
            first = next(results)
            self.assertEqual(len(consumed),12)
            rows = [first,*results]
            self.assertEqual([r.text for _,r in rows],list(texts))
            self.assertEqual({r.order_count for _,r in rows},{12})
            self.assertEqual(len({r.request_id for _,r in rows}),24)
            stats = model.health()["batches"]
            self.assertEqual((stats["orders"],stats["rows"],stats["largest"],stats["last"]),(2,24,12,12))
            self.assertEqual((model.batch_size,model.max_batch),(16,12))
        self.assertEqual(self.api.stop()["receipt"]["reported"],2)

    def test_many_accepts_paths_and_bytes_and_handles_empty_source(self):
        with self.start(language="en") as model:
            self.assertEqual(list(model.transcribe_many([])),[])
            self.assertFalse(model.health()["warmed"])
            with self.assertRaises(TypeError):
                next(model.transcribe_many(self.file))
            with self.assertRaises(ValueError):
                next(model.transcribe_many([self.file],workers=0))
            a,b = model.transcribe_many([self.file,self.file.read_bytes()],workers=2)
            self.assertEqual(a[1].text,b[1].text)
            self.assertNotEqual(a[1].request_id,b[1].request_id)
            self.assertEqual(model.health()["batches"]["rows"],2)

    def test_binary_streams_use_current_position_allow_short_reads_and_stay_open(self):
        class Chunks(io.BytesIO):
            def read(self, n):
                return super().read(min(n, 307))

        source = Chunks(b"skip"+self.api.wav)
        source.seek(4)
        self.api.start("--language","en","--wait-ms","0")
        with Client(port=self.api.port) as model, self.file.open("rb") as other:
            rows = list(model.transcribe_many([source,other,self.api.wav,self.file],
                                             languages=["ig","en","en","ig"]))
            self.assertEqual([(info.text,info.language) for _,info in rows],
                             [(self.api.text,lang) for lang in ("ig","en","en","ig")])
            self.assertFalse(source.closed or other.closed)
            self.assertEqual((source.tell(),other.tell()),(4+len(self.api.wav),len(self.api.wav)))
            source.seek(4)
            self.assertEqual(model.transcribe(source)[1].text,self.api.text)
        self.assertEqual(source.tell(),4+len(self.api.wav))
        self.api.stop()

    def test_streams_bound_reads_and_invalid_inputs_do_not_warm_service(self):
        with self.start(language="en") as model:
            big = io.BytesIO(b"x"*(model.max_upload_bytes+100))
            with self.assertRaisesRegex(ValueError,"bytes"):
                model.transcribe(big)
            self.assertEqual(big.tell(),model.max_upload_bytes+1)
            for source in (io.StringIO("text"),io.BytesIO(b"")):
                with self.assertRaises((TypeError,ValueError)):
                    model.transcribe(source)
                self.assertFalse(source.closed)
            one = io.BytesIO(self.api.wav)
            with self.assertRaises(TypeError):
                list(model.transcribe_many(one))
            self.assertEqual(one.tell(),0)
            self.assertFalse(model.health()["warmed"])

    @unittest.skipIf(np is None,"NumPy is optional")
    def test_mono_array_pcm_and_float_have_identical_samples_and_boundaries(self):
        signed = np.arange(-32768,32768,dtype="<i2")
        normalized = signed.astype(np.float32)/32768
        normalized[-1] = 1
        normalized.flags.writeable = False
        expected = HTTP["digest"](signed.tobytes())
        with self.start(language="en") as model:
            for audio in (signed, normalized, signed.astype(">i2"), normalized.astype(">f4")):
                segments, info = model.transcribe(audio)
                self.assertEqual((info.text,info.samples,segments[0].end_sample),(expected,65536,65536))
            reverse = normalized[::-2]
            self.assertEqual(model.transcribe(reverse)[1].text, HTTP["digest"](signed[::-2].tobytes()))
            ties = np.array([-1.5,-.5,.5,1.5,2.5]*3200,dtype=np.float32)/32768
            before = ties.copy()
            self.assertEqual(model.transcribe(ties)[1].text,HTTP["digest"](
                np.array([-2,0,0,2,2]*3200,dtype="<i2").tobytes()))
            np.testing.assert_array_equal(ties,before)

    @unittest.skipIf(np is None,"NumPy is optional")
    def test_memory_inputs_keep_long_audio_clock_and_service_limit(self):
        self.api.short_graph()
        clip = HTTP["segment"](3)
        pcm = clip + bytes(4*32000) + clip[:-14]
        with self.start(max_audio_seconds=12, language="en") as model:
            wav = HTTP["as_wav"](pcm)
            array = np.frombuffer(pcm,dtype="<i2")
            for audio in (array, io.BytesIO(wav)):
                segments, info = model.transcribe(audio)
                self.assertEqual([(s.start_sample,s.end_sample) for s in segments],[(0,64000),(128000,191993)])
                self.assertEqual((info.samples, info.flat_samples), (191993,64000))
            with self.assertRaises(APIError) as failed:
                model.transcribe(np.zeros(12*16000+1,"i2"))
            self.assertEqual((failed.exception.status, failed.exception.code), (422,"expected_1_to_12_seconds"))
        self.assertEqual(model.exit["receipt"]["reported"],2)

    @unittest.skipIf(np is None,"NumPy is optional")
    def test_array_shape_dtype_range_and_size_checked_before_upload(self):
        with self.start(language="en") as model:
            for audio in (np.ones(0,"i2"),np.zeros((2,16000),"f4"),np.zeros((),"i2"),
                          np.zeros(16000,"f8"),np.zeros(16000,"u2"),np.zeros(16000,"i4"),
                          np.ma.array(np.ones(16000,"i2"),mask=True),
                          np.broadcast_to(np.int16(1),(model.max_upload_bytes//2,))):
                with self.assertRaises((ValueError,TypeError)):
                    model.transcribe(audio)
            samples = np.zeros(16000,"f4")
            for x in (np.nan,np.inf,-np.inf,1.01,-1.01):
                samples[-1] = x
                with self.assertRaisesRegex(ValueError,"finite"):
                    model.transcribe(samples)
            with self.assertRaises(TypeError):
                list(model.transcribe_many(samples))
            self.assertFalse(model.health()["warmed"])

    @unittest.skipIf(np is None,"NumPy is optional")
    def test_many_array_stream_path_and_errors_keep_original_positions(self):
        self.api.case.mode.write_text("mixed")
        self.api.start("--language","en","--max-batch","4","--wait-ms","0")
        clip = np.frombuffer(self.api.wav[44:],dtype="<i2")
        bad = np.frombuffer(HTTP["recording"](value=2)[0][44:],dtype="<i2")
        inputs = [clip, bad, clip.astype("f8"), io.BytesIO(self.api.wav),self.file]
        with Client(self.root) as model:
            rows = list(model.transcribe_many(inputs,languages=["en","ig","en","ig","en"],
                                             return_exceptions=True))
            self.assertIsInstance(rows[1],APIError)
            self.assertEqual((rows[1].status,rows[1].code),(422,"no_eos"))
            self.assertIsInstance(rows[2],TypeError)
            self.assertEqual([(rows[i][1].text,rows[i][1].language) for i in (0,3,4)],
                             [(self.api.text,lang) for lang in ("en","ig","en")])
            self.assertEqual(model.health()["batches"]["rows"],4)
        self.assertEqual(self.api.stop(2)["receipt"]["incomplete_orders"],1)

    def test_order_dhi_32_local_windows_stay_together_without_wait_or_upload(self):
        self.api.case.register(dhi=True)
        paths, expected = [], []
        for i in range(32):
            samples = 255330 + (2*i-31)*3000
            wav, text = HTTP["recording"](n=samples,value=i+1)
            path = self.root/str(i)/"same.wav"
            path.parent.mkdir()
            path.write_bytes(wav)
            paths.append(path)
            expected.append((samples,text))
        self.assertEqual(sum(n for n,_ in expected),8170560)  # exactly 510.66 seconds
        self.api.start("--wait-ms","30000","--warmup",self.file,"--language","en")
        with Client(self.root, require_resident=True, timeout=5) as model:
            self.assertEqual(model.max_batch,200)
            rows = model.transcribe_order(iter(paths), language="ig")
            self.assertEqual([(s[0].end_sample,r.text) for s,r in rows], expected)
            self.assertEqual({(r.order_index,r.order_count,r.language) for _,r in rows},{(1,32,"ig")})
            self.assertEqual(len({r.request_id for _,r in rows}),32)
            batch = model.health()["batches"]
            self.assertEqual((batch["orders"],batch["last"],batch["fc1_calls"],batch["b1_only_orders"]),
                             (1,32,1,0))
        manifest = (self.root/"session/input-001.jsonl").read_text().splitlines()
        self.assertEqual([Path(json.loads(r)["path"]) for r in manifest],paths)
        self.assertEqual(self.api.stop()["receipt"]["reported"],2)

    def test_default_many_uses_local_orders_for_dhi_and_preserves_order(self):
        self.api.case.register(dhi=True)
        self.api.start("--wait-ms","30000","--language","ig","--max-batch","32")
        clips = []
        for i in range(42):
            data,text = HTTP["recording"](value=i+1)
            path = self.root/f"local-{i}.wav"
            path.write_bytes(data)
            clips.append((path,text))
        with Client(self.root,timeout=5) as model, patch.object(model,"transcribe",side_effect=AssertionError):
            self.assertTrue(model.health()["single_order"])
            paths,texts = zip(*clips)
            rows = list(model.transcribe_many(paths))
            self.assertEqual([i.text for _,i in rows],list(texts))
            self.assertEqual([i.order_count for _,i in rows],[32]*32+[10]*10)
            self.assertEqual(len({i.request_id for _,i in rows}),42)
            stats = model.health()["batches"]
            self.assertEqual((stats["orders"],stats["rows"],stats["fc1_calls"]),(2,42,2))
            self.assertEqual((stats["completed_audio_s"],stats["last_audio_s"]),(42,10))
            self.assertAlmostEqual(stats["last_active_x"]*stats["last_active_s"],10)
            self.assertGreater(stats["active_s"],stats["last_active_s"])
        self.assertEqual(self.api.stop()["receipt"]["reported"],2)

    def test_many_keeps_64_local_files_together_even_when_graph_and_upload_widths_are_smaller(self):
        self.api.start("--wait-ms","30000","--language","en","--max-batch","64")
        with Client(self.root,timeout=10) as model, patch.object(model,"transcribe",side_effect=AssertionError):
            self.assertEqual((model.batch_size,model.max_batch),(16,64))
            rows = list(model.transcribe_many([self.file]*64))
            self.assertEqual({info.order_count for _,info in rows},{64})
            self.assertEqual(model.health()["batches"]["orders"],1)
        self.assertEqual(self.api.stop()["receipt"]["reported"],1)

    def test_default_many_uses_dhi_capacity_without_creating_an_upload_thread_per_file(self):
        self.api.case.register(dhi=True)
        self.api.start("--wait-ms","30000","--language","en")
        with Client(self.root,timeout=10) as model, patch.object(model,"transcribe",side_effect=AssertionError):
            rows = list(model.transcribe_many([self.file]*240))
            self.assertEqual([i.order_count for _,i in rows],[200]*200+[40]*40)
            self.assertEqual(len({i.request_id for _,i in rows}),240)
            stats = model.health()["batches"]
            self.assertEqual((stats["orders"],stats["rows"],stats["b1_only_orders"]),(2,240,0))
        self.assertEqual(self.api.stop()["receipt"]["reported"],2)

    def test_many_and_whole_preserve_per_file_prompts_in_one_dhi_order(self):
        self.api.case.register(dhi=True)
        self.api.start("--wait-ms","0","--language","en")
        paths = [self.file]*175
        codes = ["en","ig"]*87+["ig"]
        with Client(self.root) as model:
            for wrong in (codes[:-1], codes+["en"], ["no"]+codes[1:], "en"):
                with self.assertRaises(ValueError):
                    list(model.transcribe_many(paths,languages=wrong))
                with self.assertRaises(ValueError):
                    model.transcribe_order(paths,languages=wrong)
            with self.assertRaises(ValueError):
                model.transcribe_order(paths,language="en",languages=codes)
            self.assertEqual(model.health()["batches"]["rows"],0)
            for rows in (list(model.transcribe_many(paths,languages=codes)),
                         model.transcribe_order(paths,languages=tuple(codes))):
                self.assertEqual([info.language for _,info in rows],codes)
                self.assertEqual({info.order_count for _,info in rows},{175})
                self.assertEqual(len({info.request_id for _,info in rows}),175)
            self.assertEqual(model.health()["batches"]["orders"],2)
            uploads = [self.file.read_bytes(),self.file]
            for opts in ({},{"workers":2}):
                rows = list(model.transcribe_many(uploads,languages=["ig","en"],**opts))
                self.assertEqual([info.language for _,info in rows],["ig","en"])
        self.assertEqual(self.api.stop()["receipt"]["incomplete_orders"],0)

    @unittest.skipIf(np is None,"NumPy is optional")
    def test_mixed_memory_inputs_keep_32_rows_and_prompts_together(self):
        self.api.case.register(dhi=True)
        self.api.start("--wait-ms","30000","--warmup",self.file,"--language","en")
        clips, expected = [], []
        codes = ["ig","en"]*16
        for i,code in enumerate(codes):
            n = 255330 + (2*i-31)*3000
            data,text = HTTP["recording"](n=n,value=i+1)
            pcm = np.frombuffer(data,dtype="<i2",offset=44)
            clips.append((data, bytearray(data), pcm, pcm.astype("f4")/32768)[i%4])
            expected.append((n,text,code))
        self.assertEqual(sum(n for n,_,_ in expected),8170560)
        with Client(self.root,timeout=6) as model, patch.object(model,"transcribe",side_effect=AssertionError):
            self.assertTrue(model.health()["memory_order"])
            for index,rows in enumerate((model.transcribe_order(clips,languages=codes),
                                         list(model.transcribe_many(clips,languages=codes))),1):
                self.assertEqual([(s[0].end_sample,r.text,r.language) for s,r in rows],expected)
                self.assertEqual({(r.order_index,r.order_count) for _,r in rows},{(index,32)})
                self.assertEqual(len({r.request_id for _,r in rows}),32)
            stats = model.health()["batches"]
            self.assertEqual((stats["orders"],stats["rows"],stats["fc1_calls"]),(2,64,2))
        self.assertEqual(self.api.stop()["receipt"]["reported"],3)

    def test_many_keeps_http_for_streams_explicit_workers_old_service_and_small_orders(self):
        self.api.case.register(dhi=True)
        self.api.start("--language","en","--wait-ms","0")
        with Client(self.root) as model, patch.object(model,"_send_order",side_effect=AssertionError):
            self.assertEqual(len(list(model.transcribe_many([self.file]*2))),2)
            self.assertEqual(len(list(model.transcribe_many([self.file]*10,workers=4))),10)
            stream = io.BytesIO(self.api.wav)
            with patch.object(model,"_order_rows",side_effect=AssertionError):
                self.assertEqual(len(list(model.transcribe_many([self.api.wav]*9+[stream]))),10)
            self.assertEqual(stream.tell(),len(self.api.wav))
            self.assertFalse(stream.closed)
            rows = list(model.transcribe_many([self.api.wav]*9+[b"bad"],return_exceptions=True))
            self.assertEqual((rows[-1].status,rows[-1].code),(422,"invalid_wav"))
            self.assertEqual([r.text for _,r in rows[:-1]],[self.api.text]*9)
            bad = self.root/"missing.wav"
            rows = list(model.transcribe_many([self.file]*9+[bad],return_exceptions=True))
            self.assertIsInstance(rows[-1],FileNotFoundError)
            self.assertTrue(all(info.text for _,info in rows[:-1]))
            model._order_min = None
            self.assertEqual(len(list(model.transcribe_many([self.file]*10))),10)
        self.assertEqual(self.api.stop()["receipt"]["incomplete_orders"],0)

    def test_many_recovers_local_orders_after_stream_and_bad_wav_groups(self):
        self.api.start("--max-batch","4","--wait-ms","0")
        wavs, texts = zip(*(HTTP["recording"](value=i+1) for i in range(17)))
        stream = io.BytesIO(wavs[1])
        clips = list(wavs)
        clips[1],clips[4],clips[10] = stream,self.file,b"bad"
        languages = ["en","ig"]*8+["ig"]
        with Client(self.root) as model, patch.object(model,"transcribe",wraps=model.transcribe) as upload, \
                patch.object(model,"_send_order",wraps=model._send_order) as order:
            results = model.transcribe_many(clips,languages=languages,return_exceptions=True)
            self.assertEqual(stream.tell(),0)
            rows = [next(results) for _ in range(4)]
            self.assertEqual((stream.tell(),upload.call_count,order.call_count),(len(wavs[1]),4,0))
            rows.extend(results)
            self.assertEqual((upload.call_count,order.call_count),(9,2))
            self.assertEqual((rows[10].status,rows[10].code),(422,"invalid_wav"))
            for i,row in enumerate(rows):
                if i!=10:
                    self.assertEqual((row[1].text,row[1].language),
                                     (self.api.text if i==4 else texts[i],languages[i]))
            for start in (4,12):
                group = rows[start:start+4]
                self.assertEqual({r.order_count for _,r in group},{4})
                self.assertEqual(len({r.order_index for _,r in group}),1)
            self.assertEqual(model.health()["batches"]["rows"],16)
        self.api.stop()

    @unittest.skipIf(np is None,"NumPy is optional")
    def test_many_invalid_array_stops_or_resumes_at_the_next_order(self):
        self.api.start("--max-batch","2","--wait-ms","0","--language","en")
        pcm = np.frombuffer(self.api.wav,dtype="<i2",offset=44)
        clips = (self.file,pcm.astype("f8"),pcm,pcm.astype("f4")/32768)
        with Client(self.root) as model, patch.object(model,"_send_order",wraps=model._send_order) as order:
            results = model.transcribe_many(clips)
            self.assertEqual(next(results)[1].text,self.api.text)
            with self.assertRaises(TypeError):
                next(results)
            order.assert_not_called()
            for workers in (1,None):
                rows = list(model.transcribe_many(clips,workers=workers,return_exceptions=True))
                self.assertIsInstance(rows[1],TypeError)
                self.assertEqual([r[1].text for r in rows[2:]],[self.api.text]*2)
                self.assertEqual(order.call_count,0 if workers else 1)
            self.assertEqual(model.health()["batches"]["rows"],7)
        self.api.stop()

    def test_files_only_owner_keeps_file_orders_and_uploads_memory_over_http(self):
        self.api.stage("long_batch","long_samples")
        self.api.script.write_text(self.api.script.read_text().replace(", memory_order=True",""))
        self.api.start("--language","en","--max-batch","2","--wait-ms","0")
        with Client(self.root) as model:
            self.assertNotIn("memory_order",model.health())
            self.assertEqual(model.transcribe_order([self.file])[0][1].text,self.api.text)
            with self.assertRaisesRegex(ValueError,"in-memory orders"):
                model.transcribe_order([self.api.wav])
            with patch.object(model,"_send_order",wraps=model._send_order) as order:
                rows = list(model.transcribe_many([self.api.wav,self.file,self.file,self.file]))
                self.assertEqual([r.text for _,r in rows],[self.api.text]*4)
                order.assert_called_once()
            self.assertEqual(model.health()["batches"]["rows"],5)
        self.api.stop()

    def test_timeout_cleans_client_directory_and_admitted_order_still_drains(self):
        arrived, release = self.api.hold_first()
        with patch.dict(os.environ,TMPDIR=str(self.root)):
            self.api.start("--language","en","--max-batch","2")
        with Client(self.root) as model, patch("tempfile.tempdir",str(self.root)):
            try:
                model.timeout = .5
                with self.assertRaises(TimeoutError):
                    list(model.transcribe_many([self.api.wav]*2))
                self.assertTrue(select.select([arrived],[],[],4)[0])
                self.assertFalse(list(self.root.glob("av-submit-*")))
                pinned, = self.root.glob("av-pinned-*")
                self.assertEqual(pinned.stat().st_mode & 0o777,0o700)
                self.assertEqual([p.read_bytes() for p in pinned.glob("*.wav")],[self.api.wav]*2)
            finally:
                os.write(release,b"go\n")
            model.timeout = 6
            rows = model.transcribe_order([self.api.wav,self.file],languages=["ig","en"])
            self.assertEqual([(r.language,r.order_index) for _,r in rows],[("ig",1),("en",1)])
            self.assertEqual(model.health()["batches"]["rows"],4)
        self.assertEqual(self.api.stop()["receipt"]["reported"],2)
        self.assertFalse(list(self.root.glob("av-pinned-*")))
        self.assertFalse(list(self.root.glob("av-submit-*")))

    def test_cross_device_copy_and_missing_staged_row_never_submit_partial_order(self):
        self.api.stage("long_batch","long_samples")
        local = self.api.script.with_name("local_orders.py")
        self.assertIn("os.link(source, target)",local.read_text())
        local.write_text(local.read_text().replace("os.link(source, target)",
                                                  'raise OSError(errno.EXDEV, "cross device")'))
        with patch.dict(os.environ,TMPDIR=str(self.root)):
            self.api.start("--language","en","--max-batch","2")
        with Client(self.root) as model, patch("tempfile.tempdir",str(self.root)):
            send = model._send_order
            def remove_last(jobs, flag):
                Path(jobs[-1]["temporary_path"]).unlink()
                return send(jobs,flag)
            with patch.object(model,"_send_order",remove_last), self.assertRaisesRegex(RuntimeError,"staged WAV"):
                list(model.transcribe_many([self.api.wav]*2))
            self.assertFalse(model.health()["warmed"])
            self.assertFalse(list(self.root.glob("av-pinned-*")))
            self.assertFalse(list(self.root.glob("av-submit-*")))
            result = model.transcribe_order([self.api.wav,self.file])
            self.assertEqual([r.text for _,r in result],[self.api.text]*2)
            self.assertFalse(list(self.root.glob("av-pinned-*")))
            self.assertFalse(list(self.root.glob("av-submit-*")))
        self.assertEqual(self.api.stop()["receipt"]["reported"],1)

    def test_many_cannot_repeat_an_order_if_the_local_reply_is_lost(self):
        self.api.start("--language","en","--max-batch","4")
        with Client(self.root) as model, patch.object(model,"transcribe",side_effect=AssertionError):
            original = model._send_order
            def lose(*args):
                original(*args)
                raise ConnectionError("lost local reply")
            model._send_order = lose
            rows = list(model.transcribe_many([self.file]*4,return_exceptions=True))
            self.assertEqual(len(rows),4)
            self.assertTrue(all(isinstance(r,ConnectionError) for r in rows))
            with self.assertRaisesRegex(ConnectionError,"lost local reply"):
                list(model.transcribe_many([self.api.wav]*4))
            self.assertEqual(model.health()["batches"]["rows"],8)
        self.assertEqual(self.api.stop()["receipt"]["reported"],2)

    def test_order_preflight_is_all_or_nothing_even_with_long_uploads_enabled(self):
        self.api.short_graph()
        self.api.start("--language","en","--max-audio-seconds","60","--max-batch","2")
        bad = self.root/"wrong.wav"
        with Client(self.root) as model, Client(port=self.api.port) as tcp:
            self.assertEqual(model.window_seconds,4)
            with self.assertRaisesRegex(ValueError,"tuning directory"):
                tcp.transcribe_order([self.file])
            with self.assertRaises(ValueError):
                model.transcribe_order([self.file],language="auto")
            stream = io.BytesIO(self.api.wav)
            for paths in ([], [self.file]*3, self.file, self.api.wav, stream, [self.file,stream]):
                with self.assertRaises((ValueError,TypeError)):
                    model.transcribe_order(paths)
            self.assertEqual(stream.tell(),0)
            for data in (HTTP["recording"](15999)[0], HTTP["recording"](64001)[0],
                         HTTP["recording"](rate=8000)[0], self.api.wav+b"extra"):
                bad.write_bytes(data)
                with self.assertRaises(ValueError):
                    model.transcribe_order([self.file,bad], return_exceptions=True)
                with self.assertRaises(ValueError):
                    model.transcribe_order([self.api.wav,data], return_exceptions=True)
            self.assertFalse(model.health()["warmed"])
        self.assertIsNone(self.api.stop()["receipt"])

    def test_orders_do_not_mix_under_pressure_and_share_cli_and_http_owner(self):
        arrived, release = self.api.hold_first()
        self.api.start("--language","en","--max-batch","3","--capacity","3","--wait-ms","0")
        with Client(self.root) as model, ThreadPoolExecutor(3) as threads:
            first = threads.submit(model.transcribe, self.file)
            try:
                self.assertTrue(select.select([arrived],[],[],4)[0])
                later = [threads.submit(model.transcribe_order,[self.api.wav,self.file],language=lang)
                         for lang in ("en","ig")]
                rejected, queued = wait(later,timeout=4,return_when=FIRST_COMPLETED)
                self.assertEqual(len(rejected),1)
                with self.assertRaises(APIError) as failed:
                    rejected.pop().result()
                self.assertEqual((failed.exception.status,failed.exception.code),(429,"queue_full"))
            finally:
                os.write(release,b"go\n")
            self.assertEqual(first.result(timeout=6)[1].order_index,0)
            rows = queued.pop().result(timeout=6)
            self.assertEqual([(r.order_index,r.order_count) for _,r in rows],[(1,2)]*2)
            self.assertNotEqual(rows[0][1].request_id,rows[1][1].request_id)
            self.assertTrue(self.api.transcribe("cli",[self.file],"--require-resident")["shared_resident"])
            self.assertEqual(model.transcribe(self.file)[1].order_index,3)
        self.assertEqual(self.api.stop()["receipt"]["reported"],4)

    def test_order_keeps_individual_decode_errors_and_accepts_next_http_upload(self):
        script = str(HERE/"test_order_http.py")
        (self.root/"controller.py").write_text(f'import runpy\nrunpy.run_path({script!r})["run_resident_queue"]()\n')
        bad = self.root/"bad.wav"
        bad.write_bytes(HTTP["recording"](value=2)[0])
        self.api.start("--language","en")
        with Client(self.root) as model:
            rows = model.transcribe_order([self.file,bad,self.file],return_exceptions=True)
            self.assertEqual([rows[i][1].text for i in (0,2)],["good"]*2)
            self.assertIsInstance(rows[1],APIError)
            self.assertEqual((rows[1].status,rows[1].code,rows[1].order_index,rows[1].order_count),
                             (422,"no_eos",0,3))
            bad.write_bytes(HTTP["recording"](value=3)[0])
            with self.assertRaisesRegex(APIError,"empty_transcript"):
                model.transcribe_order([bad,self.file])
            self.assertEqual(model.transcribe(self.file)[1].order_index,2)
            self.assertEqual(model.health()["batches"]["failed_rows"],2)
        self.assertEqual(self.api.stop(2)["receipt"]["incomplete_orders"],2)
        batches = json.loads((self.root/"session/batch/summary.json").read_text())["orders"]
        self.assertEqual([(b["count"],b["failed"],b["empty"]) for b in batches],[(3,1,0),(2,0,1),(1,0,0)])

    def test_order_wrong_original_index_rejects_every_row_without_replay(self):
        controller = self.root/"controller.py"
        controller.write_text(controller.read_text().replace("index=len(rows)", "index=0"))
        self.api.start("--language","en")
        with Client(self.root) as model, self.assertRaisesRegex(RuntimeError,"output identity"):
            model.transcribe_order([self.file,self.file],return_exceptions=True)
        self.assertIn("error",self.api.stop(2,send=False))
        self.assertEqual(len(list((self.root/"session").glob("input-*.jsonl"))),1)

    def test_exact_clock_flat_intervals_and_phone_input(self):
        self.api.short_graph()
        clip = HTTP["segment"](3)
        self.file.write_bytes(HTTP["as_wav"](clip + bytes(4*32000) + clip[:-14]))
        with self.start(max_audio_seconds=12, language="en") as model:
            segments, info = model.transcribe(self.file)
            self.assertEqual([(s.start_sample,s.end_sample) for s in segments],[(0,64000),(128000,191993)])
            self.assertEqual((segments[-1].end, info.duration), (191993/16000,)*2)
            self.assertEqual((info.timestamp_basis, info.flat_samples), ("audio_slices",64000))
            self.assertEqual(info.flat_intervals[0]["start"],4)
            _, phone = model.transcribe(HTTP["g711"](b"\x55\xd5"*8001,6))
            self.assertEqual((phone.original_rate_hz,phone.original_samples,phone.samples),(8000,16002,32004))
        self.assertEqual(model.exit["receipt"]["reported"],2)

    def test_optional_media_is_decoded_by_the_existing_api(self):
        self.api.media()
        self.api.start("--language","en","--pyav")
        path = self.root/"audio.flac"
        path.write_bytes(b"fLaC"+HTTP["segment"](5))
        with Client(self.root, pyav=True) as model:
            segments, _ = model.transcribe(path)
            self.assertEqual(segments[0].text,HTTP["digest"](HTTP["segment"](5)))
        self.assertEqual(len(self.api.calls.read_text().splitlines()),1)
        self.assertEqual(self.api.stop()["receipt"]["reported"],1)

    def test_language_options_model_and_invalid_audio_do_not_launch_resident(self):
        self.api.start()
        for args in ({}, {"port":0}, {"port":65536}):
            with self.assertRaises(ValueError):
                Client(**args)
        with self.assertRaisesRegex(RuntimeError, "model"):
            Client(port=self.api.port, expected_id="wsp-"+"0"*64)
        for args in (dict(idle_seconds=10), dict(warmup=self.file), dict(pyav=True), dict(max_audio_seconds=31)):
            with self.assertRaises(ValueError):
                self.start(**args)
        with Client(port=self.api.port) as model:
            with self.assertRaises(ValueError):
                model.transcribe(self.file)
            with self.assertRaises(ValueError):
                model.transcribe(self.file, language="auto")
            with self.assertRaisesRegex(ValueError, "bytes"):
                model.transcribe(bytes(model.max_upload_bytes+1), language="en")
            for extra in (dict(beam_size=2), dict(word_timestamps=True), dict(task="translate")):
                with self.assertRaises(TypeError):
                    model.transcribe(self.file,language="en",**extra)
            with self.assertRaises(APIError) as failed:
                model.transcribe(b"broken",language="en")
            self.assertEqual((failed.exception.status,failed.exception.code), (422,"invalid_wav"))
            self.assertFalse(model.health()["warmed"])
        self.assertIsNone(self.api.stop()["receipt"])

    def test_changed_selection_does_not_start_a_second_model(self):
        self.api.start()
        with self.assertRaisesRegex(RuntimeError, "different API port"):
            Client(self.root, port=self.api.port+1)
        self.api.short_graph()
        with self.assertRaisesRegex(RuntimeError, "different resident settings"):
            self.start()
        with self.assertRaisesRegex(RuntimeError, "different resident settings"):
            Client(self.root, port=self.api.port)
        self.assertIsNone(self.api.stop()["receipt"])

    def test_collected_client_releases_its_own_cold_api(self):
        own = self.start()
        del own
        gc.collect()
        with self.assertRaisesRegex(RuntimeError, "start api"):
            self.start(require_resident=True)

    def test_rebound_port_rejects_each_upload_with_the_original_model_id(self):
        self.api.start("--language","en")
        with Client(self.root) as model:
            self.api.stop()
            self.api.case.register(dhi=True)
            self.api.start("--port",str(model.port),"--language","en")
            with self.assertRaisesRegex(RuntimeError, "model"):
                model.health()
            with self.assertRaises(APIError) as failed:
                model.transcribe(self.file)
            self.assertEqual((failed.exception.status,failed.exception.code),(409,"model_identity_mismatch"))
            with self.assertRaisesRegex(RuntimeError,"different resident settings"):
                model.transcribe_order([self.file])
        self.assertIsNone(self.api.stop()["receipt"])

    def test_idle_exit_does_not_restart_or_repeat_the_order(self):
        self.api.case.mode.write_text("idle")
        self.api.start("--language","en")
        with Client(self.root) as model:
            self.assertEqual(model.transcribe(self.file)[1].text,self.api.text)
            self.assertEqual(self.api.stop(send=False)["receipt"]["reason"],"idle")
            with self.assertRaises(OSError):
                model.transcribe(self.file)
        self.assertEqual(len(list((self.root/"session").glob("input-*.jsonl"))),1)

    def test_old_api_requests_an_explicit_port_and_stays_alive(self):
        self.api.stage("long_batch","long_samples")
        local = self.api.script.with_name("local_orders.py")
        local.write_text(local.read_text().replace('request.get("action") == "health"', "False")
                         .replace('whole = "single_order" in request', 'whole = False'))
        self.api.start("--language","en")
        with self.assertRaisesRegex(RuntimeError,"port="):
            self.start()
        with Client(self.root, port=self.api.port) as model:
            with self.assertRaisesRegex(RuntimeError,"does not support single orders"):
                model.transcribe_order([self.file])
            self.assertEqual(model.transcribe(self.file)[1].text,self.api.text)
        self.assertEqual(self.api.stop()["receipt"]["reported"],1)

    def test_close_waits_for_upload_before_draining(self):
        arrived, release = self.api.hold_first()
        with self.start(language="en") as model, ThreadPoolExecutor(2) as workers:
            work = workers.submit(model.transcribe,self.file)
            try:
                self.assertTrue(select.select([arrived],[],[],4)[0])
                done = workers.submit(model.close)
                self.assertFalse(done.done())
            finally:
                os.write(release,b"go\n")
            self.assertEqual(work.result(timeout=6)[1].text,self.api.text)
            self.assertEqual(done.result(timeout=6)["receipt"]["reported"],1)

    def test_busy_queue_is_reported_once(self):
        arrived, release = self.api.hold_first()
        self.api.start("--language","en","--max-batch","1","--capacity","1")
        with Client(self.root) as model, ThreadPoolExecutor(3) as workers:
            try:
                first = workers.submit(model.transcribe,self.file)
                self.assertTrue(select.select([arrived],[],[],4)[0])
                rest = [workers.submit(model.transcribe,self.file) for _ in range(2)]
                done, pending = wait(rest,timeout=4,return_when=FIRST_COMPLETED)
                self.assertEqual(len(done),1)
                with self.assertRaises(APIError) as failed:
                    done.pop().result()
                self.assertEqual((failed.exception.status,failed.exception.code),(429,"queue_full"))
            finally:
                os.write(release,b"go\n")
            for job in (first,*pending):
                self.assertEqual(job.result(timeout=6)[1].text,self.api.text)
        self.assertEqual(self.api.stop()["receipt"]["reported"],2)

    def test_many_reports_individual_decode_errors_without_losing_sibling_files(self):
        self.api.case.mode.write_text("mixed")
        clips = [HTTP["recording"](value=i)[0] for i in (1,2,3,1,1,1)]
        self.api.start("--language","en","--max-batch","3","--wait-ms","2000")
        with Client(self.root) as model:
            rows = list(model.transcribe_many(clips,return_exceptions=True))
            self.assertEqual([x.code for x in rows if isinstance(x,APIError)], ["no_eos","empty_transcript"])
            self.assertEqual([(x.status,x.order_index,x.order_count) for x in rows[1:3]],[(422,0,3)]*2)
            self.assertEqual(len({(x if isinstance(x,APIError) else x[1]).request_id for x in rows}),6)
            self.assertEqual([x[1].order_index for x in rows[3:]],[1]*3)
            self.assertEqual(model.health()["batches"]["failed_rows"],2)
        self.assertEqual(self.api.stop(2)["receipt"]["incomplete_orders"],1)

    def test_failed_order_preserves_http_error_and_never_retries(self):
        self.api.case.mode.write_text("bad")
        with self.assertRaises(APIError) as failed:
            with self.start(language="en") as model:
                model.transcribe(self.file)
        self.assertEqual((failed.exception.status,failed.exception.code),(503,"order_unavailable"))
        self.assertEqual(len(list((self.root/"session").glob("input-*.jsonl"))),1)
        self.assertEqual(model.exit["exit_code"],2)

    def test_failed_warmup_and_failed_drain_surface(self):
        self.api.case.mode.write_text("drain")
        with self.assertRaisesRegex(RuntimeError, "drain"):
            with self.start(language="en",warmup=self.file) as model:
                self.assertEqual(model.warmup["count"],1)
        self.assertEqual(model.exit["exit_code"],2)
        self.api.case.mode.write_text("dead")
        (self.root/"session").rename(self.root/"previous")
        with self.assertRaisesRegex(RuntimeError, "delivery"):
            self.start(language="en",warmup=self.file)
        with self.assertRaisesRegex(RuntimeError, "start api"):
            self.start(require_resident=True)


if __name__ == "__main__":
    unittest.main()
