"""Check absolute service deadlines, accounting of errors and real multipart requests."""
from contextlib import redirect_stdout
from copy import deepcopy
import gc
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from tools import parakeet_service as service
from tools import parakeet_bench as bench
import test_fastconformer as fixture


class ReplayTest(unittest.TestCase):
    def test_startup_gc_is_scoped_to_worker(self):
        from concurrent.futures import ThreadPoolExecutor
        from serving.worker_gc import freeze_startup

        def enter():
            with freeze_startup():
                self.fail("nested startup freeze")

        with ThreadPoolExecutor(1) as pool, self.assertRaisesRegex(RuntimeError, "dedicated"):
            pool.submit(enter).result()
        if not gc.isenabled() or gc.get_freeze_count():
            with self.assertRaises(RuntimeError):
                enter()
            return
        with self.assertRaisesRegex(ValueError, "simulated"):
            with freeze_startup() as receipt:
                self.assertTrue(gc.isenabled())
                self.assertGreater(gc.get_freeze_count(), 0)
                self.assertGreater(receipt["elapsed_ns"], 0)
                with self.assertRaises(RuntimeError):
                    enter()
                raise ValueError("simulated shutdown")
        self.assertTrue(gc.isenabled())
        self.assertEqual(gc.get_freeze_count(), 0)

    def test_recording_warmup_audit(self):
        settings = dict(profile="graph", batch_size=4, frame_bucket=128, max_graphs=24,
                        recording_seconds=30, frame_seconds=.08)
        receipt = dict(layout=dict(hop=160, factor=8, quantum=128, pad_to=0), wall_ns=123,
                       shapes=[[128, 163839], [256, 327679], [384, 480000]], slots=24, transducer=True,
                       counts=dict(encoder_batches=12, encoder_captures=12, decoder_captures=12))
        service.verify_warmup(settings, receipt)
        for changed in (dict(slots=23), dict(wall_ns=0), dict(shapes=receipt["shapes"][:-1]),
                        dict(counts=dict(receipt["counts"], graph_evictions=1)),
                        dict(layout=dict(receipt["layout"], hop=0)), dict(transducer=False)):
            with self.assertRaises(ValueError):
                service.verify_warmup(settings, dict(receipt, **changed))
        receipt.update(transducer=False, slots=12)
        receipt["counts"].pop("decoder_captures")
        service.verify_warmup(settings, receipt)
        with self.assertRaises(ValueError):
            service.verify_warmup(dict(settings, max_graphs=11), receipt)

    def test_grouped_receipt_disallows_cross_bucket_padding(self):
        layout = dict(hop=160, factor=8, quantum=128, pad_to=16)
        cfg = dict(profile="graph", frame_bucket=128, recording_layout=layout, frame_seconds=.08)
        rows = [dict(samples=n) for n in (16000, 163839, 163840)]
        service.verify_grouping(cfg, rows, dict(physical_mel_frames=3*4096), 3)
        with self.assertRaisesRegex(ValueError, "cross-bucket"):
            service.verify_grouping(cfg, rows, dict(physical_mel_frames=3*6144), 3)
        with self.assertRaisesRegex(ValueError, "layout"):
            service.verify_grouping(dict(cfg, profile="packed"), rows, {}, 1)
        cfg.update(fixed_width=True, batch_size=2)
        counters = dict(recording_batches=7, padding_rows=5, padding_frames=896)
        prior = dict(recording_batches=5, padding_rows=4, padding_frames=640)
        execution = dict(physical_mel_frames=6144, encoder_batches=2)
        service.verify_grouping(cfg, rows, execution, 1, counters, prior)
        for changed in (dict(recording_batches=6), dict(padding_frames=897), dict(padding_rows=4)):
            with self.assertRaisesRegex(ValueError, "fixed-width"):
                service.verify_grouping(cfg, rows, execution, 1, dict(counters, **changed), prior)
        with self.assertRaisesRegex(ValueError, "cross-bucket"):
            service.verify_grouping(cfg, rows, execution, 1, dict(counters, padding_frames=768), prior)

    def test_queueing_cannot_shift_deadlines(self):
        inputs = [dict(request_id="one", samples=16000, reference="two words")]
        records = [
            dict(request_id="one", index=0, sent_ns=20, received_ns=100000000, due_ns=0,
                 result=dict(text="two words", ids=[3, 4], frames=[4, 6], duration=1., model="m", profile="graph",
                             frame_seconds=.08, stop="end_of_audio")),
            dict(request_id="one", index=1, sent_ns=1400000000, received_ns=1410000000, due_ns=1000000000,
                 result=dict(error="http_429"))]
        exposure = dict(records=records, wall_ns=1500000000)
        cfg = dict(profile="graph", orders=2, rps=1, window=1, frame_seconds=.08)
        report = service.summarize(inputs, exposure, cfg, {"model_id": "m"}, 20)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["errors"], {"http_429": 1})
        self.assertEqual(report["completed_rtfx"], 2/3)
        self.assertEqual(report["all_latency"]["max_ms"], 410)
        self.assertEqual(report["success_latency"]["max_ms"], 100)
        self.assertEqual(report["windows"][1]["rtt"]["max_ms"], 10)
        self.assertEqual(report["orders"][1]["word_errors"], 2)
        self.assertEqual(report["unstable_clips"], 1)
        trace = dict(cfg, trace_gc=True)
        event = dict(generation=2, collected=0, start_ns=1000, end_ns=5001000)
        self.assertEqual(report, service.summarize(inputs, dict(exposure, gc_scans=[event]),
                                                   trace, {"model_id": "m"}, 20))
        for events in ([event, event], [dict(event, end_ns=5000999)], [dict(event, generation=3)],
                       [dict(event, end_ns=1600000000)]):
            with self.assertRaisesRegex(ValueError, "GC scan"):
                service.summarize(inputs, dict(exposure, gc_scans=events), trace, {"model_id": "m"}, 20)
        records[1]["due_ns"] += 1
        with self.assertRaises(ValueError):
            service.summarize(inputs, exposure, cfg, {"model_id": "m"}, 20)

    @unittest.skipIf(fixture.torch is None, "requires the parakeet extra")
    def test_loopback(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            proto = fixture.tokenizer()
            cfg = fixture.configuration(proto)
            model = fixture.export(root/"test.nemo", cfg, proto, fixture.tensors(cfg, proto))
            manifest = root/"manifest.jsonl"
            with manifest.open("w") as f:
                for i, n in enumerate((9876, 5431, 4352, 1761)):
                    file = root/f"{i}.wav"
                    with wave.open(str(file), "wb") as w:
                        w.setparams((1, 2, 16000, 0, "NONE", ""))
                        w.writeframes(b"\x04\x09"*n)
                    print(json.dumps(dict(path=file.name, cluster=str(i), request_id=str(i),
                                          language="en", reference="test", source="test")), file=f)
            out = root/"service.json"
            original_callbacks = gc.callbacks.copy()
            # Some Python builds start with a nonempty permanent generation.
            # Leave that process-wide state intact even for this integration test.
            allow_freeze = gc.isenabled() and not gc.get_freeze_count()
            with redirect_stdout(io.StringIO()):
                code = service.main(["--model", str(model), "--manifest", str(manifest), "--output", str(out),
                                     *(["--freeze-startup"] if allow_freeze else []), "--trace-gc", "--bounded-clients",
                                     "--batch-size", "2", "--clients", "2", "--orders", "2",
                                     "--threads", "1", "--rps", "100", "--deployment", "unknown"])
            self.assertEqual(code, 0)
            doc = service.verify(bench.load(out))
            self.assertEqual(gc.callbacks, original_callbacks)
            self.assertEqual("startup_gc" in doc, allow_freeze)
            if allow_freeze:
                self.assertGreater(doc["startup_gc"]["objects"], 0)
            self.assertIn("gc_scans", doc["measured"])
            self.assertEqual(doc["measured"]["summary"]["completed"], 8)
            self.assertEqual([r["due_ns"] for r in doc["measured"]["records"]],
                             [i*10_000_000 for i in range(8)])
            self.assertEqual(doc["measured"]["cumulative_service"]["counts"]["completed"], 12)
            self.assertIsNone(doc["cold"]["summary"]["client_lag"])
            self.assertEqual(out.stat().st_mode & 0o077, 0)
            modified = deepcopy(doc)
            modified["measured"]["records"][1]["result"]["model"] = "other"
            modified.pop("report_sha256")
            modified["report_sha256"] = bench.digest(modified)
            with self.assertRaisesRegex(ValueError, "unexpected recording"):
                service.verify(modified)


if __name__ == "__main__":
    unittest.main()
