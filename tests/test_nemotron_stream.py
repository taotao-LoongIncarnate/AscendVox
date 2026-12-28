"""Native streaming replay, PCM and timing evidence. No external recordings."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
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

from tools import nemotron_stream as streaming
from tools import parakeet_bench as bench
import test_fastconformer as fixture


def repin(doc):
    doc.pop("report_sha256", None)
    doc["report_sha256"] = bench.digest(doc)
    return doc


class ClockTest(unittest.TestCase):
    def test_first_packet_keeps_all_samples_and_final_partial(self):
        self.assertEqual(streaming.packets(200, 1280, 256), [(0, 200)])
        self.assertEqual(streaming.packets(1536, 1280, 256), [(0, 256), (256, 1536)])
        self.assertEqual(streaming.packets(1537, 1280, 256), [(0, 256), (256, 1536), (1536, 1537)])
        self.assertEqual(streaming.packets(2561, 1280), streaming.packets(2561, 1280, 1280))

    def setUp(self):
        self.item = dict(request_id="a", samples=1297, reference="one two")
        self.opts = dict(streams=1, packet_samples=1280, paced=True, blank=16)
        self.row = streaming.first_row(self.item)
        streaming.record(self.row, dict(offset=1280, text="", final=False, new_ids=[], new_frames=[],
                                       encoded_frames=0), 0, 1280, 81000000, 89000000, due=80000000)
        streaming.record(self.row, dict(offset=1297, text="one two", final=True, new_ids=[1, 10], new_frames=[0, 1],
                                       encoded_frames=2), 1280, 1297, 90000000, 94000000, due=81062500)

    def summary(self):
        return streaming.summarize([self.item], [dict(wall_ns=100000000, results=[self.row])], self.opts)

    def test_stream_warmup_coverage(self):
        spec = dict(right=3, hop=160, subsampling=8)
        opts = dict(batch_size=4, profile="graph", max_graphs=12, tail_block_size=2)
        counts = dict(stream_batches=4, stream_rows=10, new_encoder_frames=40, stream_encoder_captures=4,
                      decoder_captures=8, decoder_tail_warmups=4)
        info = dict(batch_size=4, samples=3840, chunk=4, counts=counts, slots=12, wall_ns=1000)
        streaming.verify_warmup(opts, spec, info)
        for edit in (dict(chunk=2), dict(slots=8), dict(samples=160), dict(wall_ns=0),
                     dict(counts=dict(counts, decoder_captures=4)), dict(counts=dict(counts, graph_evictions=1))):
            with self.assertRaisesRegex(ValueError, "stream warmup"):
                streaming.verify_warmup(opts, spec, dict(info, **edit))

    def test_late_packet_cannot_shift_clock(self):
        result = self.summary()
        self.assertEqual(result["quality"]["wer"], 0)
        self.assertEqual(result["first_nonempty_wall"]["p95_ms"], 94)
        self.assertEqual(result["first_nonempty_audio"]["p95_ms"], 81.0625)
        self.assertEqual(result["final_after_audio"]["p95_ms"], 12.9375)
        self.assertEqual(result["packet_clock_lag"]["max_ms"], 12.9375)
        self.assertEqual(result["packet_rtt"]["max_ms"], 8)
        for key, val in (("due_ns", 90000000), ("sent_ns", 84000000), ("final", False),
                         ("pcm_stop", 1296), ("new_ids", [1, 16]), ("new_frames", [1, 0])):
            with self.subTest(key=key):
                c = self.row["chunks"][-1]
                old, c[key] = c[key], val
                with self.assertRaises(ValueError):
                    self.summary()
                c[key] = old

    def test_failure_is_scored_as_missing(self):
        self.row["chunks"].pop()
        with self.assertRaises(ValueError):
            self.summary()
        self.row["error"] = "http_503"
        out = self.summary()
        self.assertEqual(out["quality"]["failed"], 1)
        self.assertEqual(out["quality"]["word_errors"], 2)
        self.assertEqual(out["completed_rtfx"], 0)
        self.assertIsNone(out["final_after_audio"])

    def test_continuous_slots_and_clock_attribution(self):
        opts = dict(self.opts, continuous_orders=3, streams=2)
        rows = [dict(deepcopy(self.row), slot=i % 2, start_ns=start, opened_ns=1000000,
                     released_ns=start+95000000) for i, start in enumerate((0, 0, 100000000))]
        waves = [dict(results=rows, wall_ns=200000000)]
        def summarize():
            return streaming.summarize([self.item], waves, opts)
        info = summarize()
        self.assertEqual(info["planned"], 3)
        self.assertEqual(info["first_nonempty_wall"]["max_ms"], 94)
        exposure = info["continuous"]
        self.assertEqual(exposure["peak_active"], 2)
        self.assertEqual(exposure["mean_active"], 1.395)
        self.assertEqual(exposure["full_width_ns"], 93000000)
        self.assertEqual(exposure["refill_gap"]["max_ms"], 5)
        self.assertEqual([s and s["n"] for s in exposure["clock_lag_by_third"]], [None, 4, 2])
        for key, value in (("start_ns", 94000000), ("slot", 2), ("released_ns", 190000000),
                           ("opened_ns", 90000000)):
            with self.subTest(key=key):
                before, rows[2][key] = rows[2][key], value
                with self.assertRaises(ValueError):
                    summarize()
                rows[2][key] = before
        rows[2]["error"] = "http_503"
        rows[2]["chunks"].clear()
        self.assertEqual(summarize()["completed"], 2)
        self.assertEqual(summarize()["continuous"]["unstable_inputs"], 1)

    def test_staggered_arrivals_can_overlap_the_first_refill(self):
        opts = dict(self.opts, continuous_orders=3, streams=2, start_spread_ms=220)
        rows = [dict(deepcopy(self.row), slot=i % 2, start_ns=start, opened_ns=1000000,
                     released_ns=start+95000000) for i, start in enumerate((0, 110000000, 100000000))]
        waves = [dict(results=rows, wall_ns=210000000)]
        info = streaming.summarize([self.item], waves, opts)
        self.assertEqual(info["continuous"]["refill_gap"]["p50_ms"], 5)
        self.assertEqual(info["continuous"]["full_width_ns"], 83000000)
        self.assertEqual(info["first_nonempty_wall"]["max_ms"], 94)
        rows[1]["start_ns"] += 1
        with self.assertRaisesRegex(ValueError, "initial stream"):
            streaming.summarize([self.item], waves, opts)


@unittest.skipIf(fixture.torch is None, "requires the parakeet extra")
class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.path = Path(cls.temp.name)
        proto = fixture.tokenizer()
        cfg = fixture.configuration(proto, kind="rnnt", causal=True, prompt=True)
        cls.model = fixture.export(cls.path/"test.nemo", cfg, proto, fixture.tensors(cfg, proto))
        cls.manifest = cls.path/"pcm.jsonl"
        with cls.manifest.open("w") as f:
            for i, n in enumerate((6752, 4279, 1431)):
                name = f"row{i}.wav"
                with wave.open(str(cls.path/name), "wb") as w:
                    w.setparams((1, 2, 16000, 0, "NONE", ""))
                    w.writeframes(b"\x02\x03"*n)
                row = dict(request_id=str(i), language="es", cluster=str(i), source="unit", reference="one",
                           path=name)
                print(json.dumps(row), file=f)
        cls.sdk = cls.invoke("sdk")
        cls.http = cls.invoke("http", "--paced")

    @classmethod
    def invoke(cls, mode, *extra):
        out = cls.path/("-".join([mode, *(s[2:] for s in extra if s.startswith("--"))])+".json")
        argv = ["run", "--deployment", "host", "--model", str(cls.model), "--manifest", str(cls.manifest),
                "--transport", mode, "--context", "6", "2", "--language", "es", "--runs", "2",
                "--streams", "2", "--batch-size", "2", "--threads", "1", "--wait-ms", "1",
                "--packet-ms", "61", "--output", str(out), *extra]
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            if streaming.main(argv) != 0:
                raise AssertionError("unexpected failed stream")
        return streaming.verify(bench.load(out))

    def test_tail_width_and_counts_are_verified(self):
        doc = deepcopy(self.sdk)
        doc["options"].update(tail_block_size=2)
        with self.assertRaisesRegex(ValueError, "decoder tail"):
            streaming.verify(repin(doc))
        doc["options"].update(profile="graph", replay_interval=1, block_size=9, max_graphs=12)
        with self.assertRaisesRegex(ValueError, "block accounting"):
            streaming.verify(repin(doc))

    def test_real_loopback(self):
        info = streaming.compare(self.sdk, self.http)
        agreements = info["modes"]["first_order"]["agreements"]
        self.assertEqual([a["all_equal"] for a in agreements], [3, 3])
        self.assertEqual(self.sdk["specification"]["prompt_id"], 1)
        self.assertIsNone(self.sdk["runs"][0]["summary"]["final_after_audio"])
        for r in self.http["runs"]:
            self.assertEqual(r["cumulative_service"]["streams"], 0)
            self.assertEqual(r["summary"]["final_after_audio"]["n"], 3)
            self.assertGreater(r["counts"]["new_encoder_frames"], 0)

    def test_first_packet_is_real_pcm_and_audited_in_both_transports(self):
        sdk = self.invoke("sdk", "--first-packet-ms", "16")
        http = self.invoke("http", "--first-packet-ms", "16", "--paced", "--keep-alive")
        info = streaming.compare(sdk, http)["modes"]["first_order"]["agreements"]
        self.assertEqual([a["all_equal"] for a in info], [3, 3])
        for r in http["runs"]:
            for row in streaming.flatten(r):
                first = row["chunks"][0]
                self.assertEqual((first["pcm_start"], first["pcm_stop"], first["due_ns"]), (0, 256, 16_000_000))
        for n in (0, 32001, True):
            with self.assertRaisesRegex(ValueError, "first packet"):
                streaming.validate_options(dict(http["options"], first_packet_samples=n))
        http["options"].pop("first_packet_samples")
        with self.assertRaises(ValueError):
            streaming.verify(repin(http))

    def test_duration_restores_manifest_and_checks_permutation(self):
        manifest = self.path/"increasing.jsonl"
        manifest.write_text("".join(reversed(self.manifest.read_text().splitlines(keepends=True))))
        doc = self.invoke("sdk", "--manifest", str(manifest), "--sdk-order", "duration")
        for r in doc["runs"]:
            self.assertEqual(r["indices"], [2, 1, 0])
            self.assertEqual([row["request_id"] for row in streaming.flatten(r)], list("210"))
            self.assertEqual([row["request_id"] for row in r["waves"][0]["results"]], list("01"))
        self.assertEqual(streaming.sdk_indices([dict(samples=n) for n in (2, 2, 3)]), [2, 0, 1])
        with self.assertRaisesRegex(ValueError, "offline SDK"):
            streaming.validate_options(dict(self.http["options"], sdk_order="duration"))
        for bad in ([0, 1, 2], [2, True, 0], [2, 1, 2]):
            doc["runs"][0]["indices"] = bad
            with self.assertRaisesRegex(ValueError, "indices"):
                streaming.verify(repin(doc))
        with self.assertRaisesRegex(ValueError, "permutation"):
            streaming.flatten(doc["runs"][0])

    def test_batched_subsampling_receipt(self):
        doc = self.invoke("sdk", "--batch-subsample")
        for run in doc["runs"]:
            counts = run["counts"]
            self.assertLess(counts["subsample_batches"], counts["subsample_rows"])
        for field, bad in (("subsample_batches", 0), ("subsample_rows", 999)):
            changed = deepcopy(doc)
            changed["runs"][0]["counts"][field] = bad
            with self.assertRaisesRegex(ValueError, "subsampling"):
                streaming.verify(repin(changed))
        doc["options"]["batch_subsample"] = False
        with self.assertRaisesRegex(ValueError, "subsampling"):
            streaming.verify(repin(doc))

    def test_coalesced_feature_accounting(self):
        doc = self.invoke("http", "--paced", "--coalesce-stream")
        comparisons = streaming.compare(self.sdk, doc)["modes"]["first_order"]["agreements"]
        self.assertEqual([a["all_equal"] for a in comparisons], [3, 3])
        for run in doc["runs"]:
            self.assertGreater(run["counts"]["deferred_packets"], 0)
        doc["runs"][0]["counts"]["frontend_calls"] += 1
        doc.pop("report_sha256")
        doc["report_sha256"] = bench.digest(doc)
        with self.assertRaisesRegex(ValueError, "frontend calls"):
            streaming.verify(doc)

    def test_one_connection_per_stream(self):
        doc = self.invoke("http", "--paced", "--keep-alive", "--coalesce-stream")
        agreements = streaming.compare(self.sdk, doc)["modes"]["first_order"]["agreements"]
        self.assertEqual([a["all_equal"] for a in agreements], [3, 3])
        rows = list(streaming.flatten(doc["runs"][0]))
        for row in rows:
            self.assertEqual(row["reused_packets"], len(row["chunks"]))
        rows[0]["reused_packets"] -= 1
        with self.assertRaisesRegex(ValueError, "connection evidence"):
            streaming.verify(repin(doc))
        with self.assertRaisesRegex(ValueError, "keep-alive"):
            streaming.validate_options(dict(self.sdk["options"], keep_alive=True))

    def test_loopback_immediate_refill(self):
        doc = self.invoke("http", "--paced", "--continuous-orders", "2")
        for r in doc["runs"]:
            self.assertEqual(len(r["waves"]), 1)
            self.assertEqual(r["summary"]["continuous"]["refills"], 4)
            self.assertEqual(r["summary"]["continuous"]["unique_inputs"], 3)
            self.assertEqual(r["summary"]["completed"], 6)
        info = streaming.compare(self.sdk, doc)
        self.assertEqual([a["all_equal"] for a in info["modes"]["first_order"]["agreements"]], [6, 6])
        reverse = streaming.compare(doc, self.sdk)
        self.assertEqual(reverse["modes"]["first_order"]["reference_quality"]["clips"], 3)
        for key, value in (("continuous_orders", True), ("continuous_orders", 101), ("paced", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                streaming.validate_options(dict(doc["options"], **{key: value}))
        doc["runs"][-1]["cumulative_service"]["streams"] = 1
        with self.assertRaisesRegex(ValueError, "unfinished"):
            streaming.verify(repin(doc))

    def test_loopback_scheduled_stream_open(self):
        doc = self.invoke("http", "--paced", "--continuous-orders", "2", "--start-spread-ms", "35")
        for r in doc["runs"]:
            first, second = r["waves"][0]["results"][:2]
            self.assertEqual((first["start_ns"], second["start_ns"]), (0, 17500000))
            self.assertEqual(r["summary"]["completed"], 6)
        for change in (dict(start_spread_ms=-1), dict(start_spread_ms=True), dict(streams=1),
                       dict(continuous_orders=0)):
            with self.assertRaisesRegex(ValueError, "initial spread"):
                streaming.validate_options(dict(doc["options"], **change))
        doc["options"]["start_spread_ms"] = 0
        with self.assertRaisesRegex(ValueError, "initial stream"):
            streaming.verify(repin(doc))

    def test_corrupt_summary_timing_and_binding(self):
        for target in ("summary", "counts", "context", "tail", "model"):
            r = deepcopy(self.http)
            one = r["runs"][0]
            if target == "summary":
                one["summary"]["quality"]["wer"] = 0.0195
            elif target == "counts":
                one["counts"]["new_mel_frames"] += 1
            elif target == "tail":
                one["waves"][0]["results"][0]["chunks"][-1]["encoded_frames"] += 1
            elif target == "context":
                r["specification"]["right"] += 1
            else:
                r["model_sha256"] = "0"*64
            with self.subTest(target=target), self.assertRaises(ValueError):
                streaming.compare(self.sdk, repin(r))

    def test_separate_native_tail_policies(self):
        ref = {k: self.sdk[k] for k in ("model_sha256", "specification", "inputs", "order_sha256")}
        ref.update(schema="ascendvox.nemotron.nemo-cache.v1", precomputed_features=True, modes={})
        data = []
        for r in streaming.flatten(self.sdk["runs"][0]):
            n = r["samples"]//160
            row = dict(request_id=r["request_id"], samples=r["samples"], valid_mel=n, processed_mel=n,
                       skipped_valid_mel=0, used_masked_mel=0, **streaming.decisions(r))
            row["chunks"] = [dict(mel_stop=n, new_encoder_frames=row["encoded_frames"],
                                  encoded_frames=row["encoded_frames"], text=row["text"],
                                  new_frames=row["frames"], new_ids=row["ids"])]
            data.append(row)
        for k in ("public", "drain"):
            ref["modes"][k] = dict(results=deepcopy(data), quality=bench.quality(zip(ref["inputs"], data)),
                                   skipped_valid_mel=0, masked_mel=0)
        result = streaming.compare(repin(ref), self.sdk)
        self.assertEqual(result["modes"]["drain"]["agreements"][0]["all_equal"], 3)
        ref["modes"]["drain"]["results"][-1]["processed_mel"] -= 1
        with self.assertRaises(ValueError):
            streaming.compare(repin(ref), self.sdk)


if __name__ == "__main__":
    unittest.main()
