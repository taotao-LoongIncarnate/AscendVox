"""Private-order and local ASR accounting checks, using only the standard library."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
import io
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import parakeet_bench as bench, parakeet_data as data
from tools import nvidia_paired_quality as paired


@dataclass(frozen=True)
class Execution:
    model_id: str = "example"
    family: str = "parakeet"
    device: str = "cpu"
    precision: str = "float32"
    profile: str = "eager"
    counts: dict = field(default_factory=dict)


OWNER = dict(model_id="example", family="parakeet", device="cpu", precision="float32")


def hypothesis(ids=(7,), text="Été", frames=(0,)):
    return SimpleNamespace(y_sequence=ids, text=text, timestamp=frames, execution=Execution())


class ParakeetTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.manifest = self.root / "order.jsonl"
        self.rows = []
        for i in range(3):
            row = dict(request_id=str(i), path=f"{i}.wav", source="test", language=("fr" if i < 2 else "en"),
                       cluster=str(i//2), reference="Été" if i < 2 else "how are you")
            data.write_wave(self.root / row["path"], bytes([i, 1]) * (1600 * (i+1)))
            self.rows.append(row)
        self.save()

    def save(self):
        self.manifest.write_text("".join(json.dumps(r)+"\n" for r in self.rows), encoding="utf-8")

    def test_frozen_order(self):
        original, files = bench.freeze(self.manifest)
        self.assertEqual([v["samples"] for v in original], [1600, 3200, 4800])
        for row, path in zip(self.rows, files):
            row["path"] = path
        self.save()
        self.assertEqual(bench.freeze(self.manifest), (original, files))
        self.rows[1]["path"] = self.rows[0]["path"]
        self.save()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bench.freeze(self.manifest)

    def test_exclusions_and_malformed_audio(self):
        inputs, _ = bench.freeze(self.manifest)
        for key in ("cluster", "reference", "request_id", "pcm_sha256"):
            other = dict.fromkeys(inputs[0], "unseen")
            other[key] = inputs[0][key] if key != "reference" else "ÉTÉ!!!"
            with self.assertRaisesRegex(ValueError, key):
                bench.disjoint(inputs, [other])
        file = self.root / "0.wav"
        file.write_bytes(file.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bench.freeze(self.manifest)

    def test_data_cache_is_offline_and_pinned(self):
        source = self.root / "test.tar.gz"
        with mock.patch.object(data, "urlopen") as network:
            with self.assertRaisesRegex(ValueError, "--fetch"):
                data.read_asset(self.root, source.name, "", 3, False)
            source.write_bytes(b"abcdef")
            self.assertEqual(data.read_asset(self.root, source.name, "", 3, False, prefix=True), b"abc")
            with self.assertRaisesRegex(ValueError, "wrong size"):
                data.read_asset(self.root, source.name, "", 3, False)
            with self.assertRaisesRegex(ValueError, "wrong size"):
                data.read_asset(self.root, source.name, "", 8, False, prefix=True)
            network.assert_not_called()
        with mock.patch.object(data, "read_asset", return_value=b"changed"):
            with self.assertRaisesRegex(ValueError, "changed"):
                data.fleurs_rows(self.root, self.root, "en_us-dev", 1, set(), False)

    def test_holdout_rejects_leakage_before_publishing(self):
        self.rows[0]["cluster"] = "fleurs-prompt-588"
        self.save()
        test = dict(self.rows[0], request_id="new", path="new.wav", cluster="fleurs-prompt-182",
                    source="fleurs-test", reference="different")
        extra = dict(self.rows[2], request_id="other", path="other.wav", cluster="reader-5",
                     source="libri-dev", reference="new label")

        def select(cache, output, key, count, prompts, fetch, *, suffix, extended):
            self.assertIn("588", prompts)
            self.assertTrue(extended)
            data.write_wave(output / test["path"], b"\x01\x05" * 800)
            data.write_wave(output / extra["path"], b"\x02\x04" * 800)
            return [test]

        self.assertEqual(set(data.HOLDOUT_PREFIX), {k for k in data.FLEURS if k.endswith("-test")})
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(data, "FLEURS", {"fr_fr-test": None}))
            stack.enter_context(mock.patch.object(data, "fleurs_rows", select))
            stack.enter_context(mock.patch.object(data, "joined", return_value=[extra]))
            stack.enter_context(mock.patch.object(data, "read_asset"))
            stack.enter_context(mock.patch.object(data.libri, "prepare"))
            args = dict(cache=self.root, exclude=[self.manifest])
            valid = self.root / "valid"
            files = data.holdout(output=valid, **args)
            self.assertEqual(files["holdout.jsonl"]["count"], 2)
            info = bench.load(valid / "provenance.json")
            self.assertEqual(info["excluded_orders"], [bench.digest(bench.freeze(self.manifest)[0])])
            self.assertEqual(info["order_sha256"], bench.digest(bench.freeze(valid / "holdout.jsonl")[0]))
            extra["reference"] = "HOW are you?"
            with self.assertRaisesRegex(ValueError, "reference"):
                data.holdout(output=self.root / "invalid", **args)
            self.assertFalse((self.root / "invalid/holdout.jsonl").exists())

    def test_fetch_continues_from_received_bytes(self):
        calls = []
        def serve(req, timeout):
            request = req.get_header("Range")
            calls.append(request)
            part = io.BytesIO(b"abc" if len(calls) == 1 else b"de")
            part.headers = {"Content-Range": request.replace("=", " ") + "/5"}
            return part
        with mock.patch.object(data, "urlopen", side_effect=serve):
            got = data.read_asset(self.root, "partial", "https://example.org/file", 5, True)
        self.assertEqual((got, calls), (b"abcde", ["bytes=0-4", "bytes=3-4"]))

    def test_fetch_uses_existing_cache_and_does_not_publish_partial_data(self):
        served = io.BytesIO(b"ab")
        served.headers = {"Content-Range": "bytes 0-3/4"}
        with mock.patch.object(data.time, "sleep"), mock.patch.object(
                data, "urlopen", side_effect=[served]+[OSError("interrupted")] * 4):
            with self.assertRaisesRegex(OSError, "interrupted"):
                data.read_asset(self.root, "input", "https://example.org/file", 4, True)
        self.assertFalse((self.root / "input").exists())
        self.assertFalse(list(self.root.glob(".part-*")))
        (self.root / "input").write_bytes(b"abcd")
        with mock.patch.object(data, "urlopen") as network:
            self.assertEqual(data.read_asset(self.root, "input", "", 4, True), b"abcd")
            network.assert_not_called()

    def test_ami_outage_fails_before_large_downloads(self):
        with mock.patch.object(data, "urlopen", side_effect=OSError("unavailable")) as network, \
                mock.patch.object(data.time, "sleep"):
            with self.assertRaisesRegex(OSError, "unavailable"):
                data.prepare(self.root, self.root / "output", True, keep_sources=True)
        self.assertEqual({call.args[0].full_url for call in network.call_args_list}, {data.ami.URLS[data.ami.WAV]})

    def test_switch_order_and_gap(self):
        left, right = self.rows[0], self.rows[-1]
        merged = data.language_switch(self.root, left, right)
        self.assertEqual(merged["language"], "fr+en")
        with wave.open(str(self.root / merged["path"])) as audio:
            self.assertEqual(audio.getnframes(), 1600 + 4000 + 4800)
            self.assertEqual(audio.readframes(1600), bytes([0, 1]) * 1600)
            self.assertEqual(audio.readframes(4000), bytes(8000))
            self.assertEqual(audio.readframes(4800), bytes([2, 1]) * 4800)
        self.assertEqual(merged["reference"], "Été how are you")

    def test_non_pcm16(self):
        with wave.open(str(self.root/"1.wav"), "wb") as audio:
            audio.setparams((1, 1, 8000, 0, "NONE", "NONE"))
            audio.writeframes(bytes(200))
        with self.assertRaises(ValueError):
            bench.freeze(self.manifest)

    def test_owner_and_alignment(self):
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            bench.decoded(hypothesis(), dict(OWNER, model_id="wrong"), None)
        with self.assertRaisesRegex(ValueError, "frames"):
            bench.decoded(hypothesis((1, 2), frames=(4, 1)), OWNER, None)
        with self.assertRaisesRegex(ValueError, "integer"):
            bench.decoded(hypothesis((True,)), OWNER, None)
        result = bench.decoded(hypothesis((0, 7), frames={"timestep": [0, 0]}), None, 8)
        self.assertEqual(result["frames"], [0, 0])
        self.assertIsNone(result["durations"])

    def test_ctc_native_labels(self):
        def argmax(dim):
            self.assertEqual(dim, -1)
            return [1, 1, 5, 1, 4, 5, 5]
        scores = SimpleNamespace(ndim=2, shape=(7, 6), argmax=argmax)
        actual = bench.decoded(hypothesis(scores), None, 5)
        self.assertEqual(actual["tokens"], [1, 1, 4])
        self.assertEqual(actual["frames"], [0, 3, 4])
        self.assertEqual(len(actual["frame_argmax"]), 7)

    def report(self, engine, api=None):
        inputs, files = bench.freeze(self.manifest)
        settings = dict(engine=engine, precision="float32", device="cpu", profile="auto",
                        batch_size=2, threads=4, runs=2)
        owner = OWNER if engine == "ascendvox" else None
        spec = dict(settings, files=files, ids=[item["request_id"] for item in inputs])
        if api is None:
            def api(batch):
                return [hypothesis(text=self.rows[int(Path(p).stem)]["reference"]) for p in batch]

        runs = []
        with mock.patch.object(bench, "perf_counter_ns", side_effect=itertools.count(0, 1000)):
            for _ in range(2):
                buffer = io.BytesIO()
                timings = bench.trial(spec, api, owner, 8, lambda: None, buffer)
                runs.append(dict(timings, results=[json.loads(r) for r in buffer.getvalue().splitlines()]))
        doc = dict(schema=bench.SCHEMA, inputs=inputs, order_sha256=bench.digest(inputs),
                   settings=settings, runs=runs, environment={}, load_ns=1000, process_ns=20000,
                   model_sha256="a"*64, excluded_orders=[], route={"ref": owner})
        return self.seal(doc)

    @staticmethod
    def seal(doc):
        doc.pop("report_sha256", None)
        doc["summary"] = bench.summarize(doc)
        doc["report_sha256"] = bench.digest(doc)
        return doc

    def whole(self, policy, width=2, engine="ascendvox", bad_plan=False):
        doc = self.report(engine)
        doc["settings"].update(whole_order=policy, batch_size=width)
        inputs, files = bench.freeze(self.manifest)
        sizes = [x["samples"] for x in inputs]
        spec = dict(doc["settings"], files=files, ids=[x["request_id"] for x in inputs], sample_counts=sizes)
        owner = OWNER if engine == "ascendvox" else None
        calls = []

        def api(batch):
            calls.append(batch)
            output = [hypothesis(text=x["reference"]) for x in inputs]
            groups = [0, 1, 2] if policy == "fifo" or bad_plan else [2, 1, 0]
            for i in range(0, len(groups), width):
                receipt = Execution(counts={"encoder_batches": 1})
                for index in groups[i:i+width]:
                    output[index].execution = receipt
            return output

        doc["runs"] = []
        with mock.patch.object(bench, "perf_counter_ns", side_effect=itertools.count(0, 1000)):
            for _ in range(doc["settings"]["runs"]):
                data = io.BytesIO()
                run = bench.trial(spec, api, owner, 8, lambda: None, data)
                doc["runs"].append(dict(run, results=[json.loads(x) for x in data.getvalue().splitlines()]))
        self.assertEqual(calls, [files, files])
        return self.seal(doc)

    def test_tuned_arm_keeps_target_and_kernel_explicit(self):
        from core.graph import fingerprint
        from sdk.nvidia_tuning import _SCHEMA, _choices, _schedules
        initial = _choices("npu:0", "tdt", "f"*64, gate=True, dft=True)
        plan = dict(schema=_SCHEMA, batch_limit=8, items=16, repeats=3, family="parakeet", kind="tdt",
                    model_id="b"*64, device="npu:0", precision="float16", kernel_id="f"*64, language=None,
                    environment={"threads": 4}, capabilities=dict(gate=True, dft=True), requested_order="throughput",
                    optimizations=dict(fuse_norm=False, fusion_attention=False, fuse_input=False),
                    order="throughput", batch_size=8, needs_kernel=True, selected="graph_fused_dft",
                    frame_tolerance=0, reference_digest="a"*64, selected_digest="a"*64,
                    trials={k: dict(mismatches=0, stable=True, max_frame_delta=0, output_digest="a"*64,
                                    differences=dict(text=0, y_sequence=0, timestamp=0, duration=0, stop=0),
                                    first_ns=100, warm_ns=[1 if k == "graph_fused_dft" else 2]*3)
                            for k in initial})
        plan["plan_id"] = fingerprint(plan)
        opts = dict(tuning=plan, engine="ascendvox", family="parakeet", head=None, profile="auto",
                    device="npu:0", precision="float16", threads=4, batch_size=None, whole_order=None,
                    expected_kernel_id="f"*64, kernel_dir=Path("trusted"), frontend=None, decoder=None,
                    block_size=None, max_graphs=None, frame_bucket=None, pack_gates=False, fuse_gates=False,
                    fuse_input=False, fuse_norm=False, fusion_attention=False, replay_interval=0)
        args = SimpleNamespace(**opts)
        self.assertEqual(bench.apply_tuning(args), plan)
        self.assertEqual((args.batch_size, args.whole_order, args.frontend), (8, "throughput", "dft"))
        self.assertTrue(args.pack_gates and args.fuse_gates and args.replay_interval == 1)
        expanded = deepcopy(plan)
        del expanded["plan_id"]
        expanded.update(items=45, requested_order="auto", fine_buckets=True, order="balanced",
                        selected="graph_fused_dft_balanced_b8_encoder")
        expanded["optimizations"].update(fuse_norm=True, fusion_attention=True)
        trials = expanded["trials"]
        policies = _schedules(expanded, initial, trials)
        for key in policies:
            trials.setdefault(key, deepcopy(trials["packed"]))
            trials[key]["warm_ns"] = [1 if key == expanded["selected"] else 2 if key == "graph_fused_dft" else 3]*3
        expanded["plan_id"] = fingerprint(expanded)
        args = SimpleNamespace(**{**opts, "tuning": expanded})
        self.assertEqual(bench.apply_tuning(args), expanded)
        self.assertEqual((args.whole_order, args.max_graphs, args.frame_bucket), ("balanced", 12, 8))
        self.assertTrue(args.fuse_norm and args.fusion_attention and args.fuse_gates)
        for count in (8, 16, 49):
            restricted = _schedules(dict(expanded, items=count), initial, trials)
            self.assertNotIn(expanded["selected"], restricted)
            self.assertIn("graph_fused_dft_compact_b8", restricted)
        for flag in (None, 1, "no"):
            with self.assertRaisesRegex(ValueError, "fine bucket"):
                _schedules(dict(expanded, fine_buckets=flag), initial, trials)
        for edit in (dict(device="cpu"), dict(threads=2), dict(whole_order="fifo"), dict(batch_size=2),
                     dict(kernel_dir=None), dict(expected_kernel_id="c"*64), dict(frame_bucket=8),
                     dict(fuse_input=True), dict(engine="nemo")):
            with self.assertRaises(ValueError):
                bench.apply_tuning(SimpleNamespace(**{**opts, **edit}))
        bad = self.report("ascendvox")
        bad["settings"]["tuning_id"] = plan["plan_id"]
        with self.assertRaisesRegex(ValueError, "tuning policy"):
            bench.verify(self.seal(bad))

    def test_startup_gc_in_load_cost(self):
        doc = self.report("ascendvox")
        doc["settings"]["freeze_startup"] = True
        doc["startup_gc"] = dict(objects=22, collected=0, elapsed_ns=999)
        bench.verify(self.seal(doc))
        for bad in (dict(elapsed_ns=1001), dict(objects=False), dict(collected=-1)):
            changed = dict(doc, startup_gc=dict(doc["startup_gc"], **bad))
            with self.assertRaisesRegex(ValueError, "startup GC"):
                bench.verify(self.seal(changed))
        doc["settings"]["freeze_startup"] = False
        with self.assertRaisesRegex(ValueError, "startup GC"):
            bench.verify(self.seal(doc))

    def test_flexible_widths_keep_distinct_graph_receipts(self):
        sizes = [x*8 - 1 for x in [32]*4 + [128]*3 + [256]*3]
        settings = dict(hop=1, factor=8, pad_to=0, quantum=32, slots=3)
        spec = dict(sample_counts=sizes, batch_size=4, whole_order="balanced", planner=settings)
        replies = [hypothesis() for _ in sizes]
        expected = [[7, 8, 9], [4, 5, 6], [0, 1, 2, 3]]
        for group in expected:
            receipt = Execution(counts={"planned_bucket_batches": 1,
                                        "physical_mel_frames": len(group)*(sizes[group[0]]+1)})
            for i in group:
                replies[i].execution = receipt
        observed = bench.observe_batches(spec, replies)
        self.assertEqual([g["indices"] for g in observed], expected)
        replies[7].execution.counts["physical_mel_frames"] += 8
        with self.assertRaisesRegex(ValueError, "physical padding"):
            bench.observe_batches(spec, replies)

    def test_compact_batch_evidence(self):
        sizes = [x*8 - 1 for x in (32, 32, 32, 32, 256)]
        settings = dict(hop=1, factor=8, pad_to=0, quantum=32, slots=2)
        spec = dict(sample_counts=sizes, batch_size=2, whole_order="compact", planner=settings)
        replies = [hypothesis() for _ in sizes]
        for group in ([4], [0, 1], [2, 3]):
            receipt = Execution(counts={"planned_bucket_batches": 1, "physical_mel_frames":
                                        2048 if len(group) == 1 else 512})
            for i in group:
                replies[i].execution = receipt
        observed = bench.observe_batches(spec, replies)
        self.assertEqual([g["indices"] for g in observed], [[4], [0, 1], [2, 3]])
        replies[4].execution.counts["physical_mel_frames"] = 1
        with self.assertRaisesRegex(ValueError, "physical padding"):
            bench.observe_batches(spec, replies)
        with self.assertRaisesRegex(ValueError, "planner"):
            bench.physical_plan(sizes, 2, "compact", dict(settings, slots=True))

    def test_single_sdk_call_and_physical_groups(self):
        for policy in ("fifo", "duration", "throughput"):
            doc = self.whole(policy)
            bench.verify(doc)
            group = doc["runs"][0]["batches"]
            self.assertEqual([g["indices"] for g in group], [[0, 1], [2]] if policy == "fifo" else [[2, 1], [0]])
            self.assertTrue(all("latency_ns" not in g for g in group))
            timing = doc["summary"]["all_orders"]
            self.assertEqual((timing["sdk_call_count"], timing["physical_batch_count"]), (2, 4))
            self.assertEqual(timing["sdk_call_p95_ms"], .001)
            self.assertIsNone(timing["batch_p95_ms"])
            self.assertEqual(doc["summary"]["first_quality"]["word_errors"], 0)
            group[0]["indices"].reverse()
            with self.assertRaisesRegex(ValueError, "physical batch"):
                bench.verify(self.seal(doc))
        failed = self.whole("duration", bad_plan=True)
        bench.verify(failed)
        self.assertEqual(failed["summary"]["all_orders"]["failed"], 6)
        self.assertIsNone(failed["summary"]["all_orders"]["physical_batch_count"])
        native = self.whole("fifo", engine="nemo")
        bench.verify(native)
        self.assertEqual(native["runs"][0]["batches"], [])
        self.assertIsNone(native["summary"]["all_orders"]["physical_batch_count"])
        with self.assertRaisesRegex(ValueError, "order policy"):
            bench.verify(self.whole("duration", engine="nemo"))

    def test_different_call_boundaries_only_allow_quality_comparisons(self):
        native = self.report("nemo")
        candidate = self.whole("throughput", width=1)
        same = bench.compare(candidate, candidate)
        self.assertFalse(same["quality_only"])
        self.assertGreater(same["candidate"]["paired_nonempty_rtfx"], 0)
        candidate["runs"].pop()
        candidate["settings"]["runs"] = 1
        checked = bench.compare(native, self.seal(candidate))
        self.assertTrue(checked["quality_only"])
        self.assertEqual(checked["paired_runs"], 1)
        self.assertEqual(checked["baseline"]["unpaired_runs"], 1)
        self.assertEqual(checked["unmatched_settings"], ["runs", "batch_size", "whole_order"])
        self.assertEqual(checked["all_runs"]["paired"], 3)
        self.assertIsNone(checked["candidate"]["paired_nonempty_rtfx"])
        with self.assertRaisesRegex(ValueError, "costs"):
            bench.cost_scenario(checked, (1, 1), "CNY")
        candidate["runs"][0]["results"].reverse()
        with self.assertRaisesRegex(ValueError, "misaligned"):
            bench.compare(native, self.seal(candidate))

    def test_paired_cer_timing_and_unpaired_repeat_identity(self):
        class Tokenizer:
            pieces = ("▁", "!", "2", "é", "Été!", "how are you", "how is you", "Été")

            def __len__(self):
                return len(self.pieces)

            def id_to_piece(self, i):
                return self.pieces[i]

            def decode_ids(self, ids):
                return "".join(self.pieces[i] for i in ids)

        config = self.frame_config()
        config["preprocessor"]["n_window_stride"] = 32
        config.update(joint={}, decoding=dict(model_type="tdt", durations=[0, 1], greedy=dict(max_symbols=10)))
        bundle = SimpleNamespace(tokenizer=Tokenizer(), container="a"*64, model_id="example", weights="test",
                                 config=config)
        base = self.report("nemo")
        candidate = self.whole("throughput", width=1)
        base["route"].update(model_type="tdt", blank_id=8)
        candidate["route"].update(head="tdt", ref=dict(OWNER, weights=bundle.weights))
        for doc in (base, candidate):
            for run in doc["runs"]:
                rows = run["results"]
                rows[0].update(tokens=[7, 1], text="Été!", frames=[1, 12 if doc is base else 8])
                rows[2].update(tokens=[5])
                if doc is candidate:
                    for row in rows:
                        row["durations"] = [1]*len(row["tokens"])
        candidate["runs"][0]["results"][2].update(text="how is you", tokens=[6])
        base["settings"]["runs"] = 1
        base["runs"].pop()
        result = paired.review(self.seal(base), self.seal(candidate), bundle, 20, 1217, self.root / "output")
        self.assertEqual(result["cer"]["overall"]["ref"], 15)
        self.assertEqual(result["cer"]["overall"]["clusters"], 2)
        self.assertEqual(result["cer"]["changed_outputs"],
                         [dict(request_id="2", word_error_delta=1, char_error_delta=3)])
        self.assertEqual(result["candidate"]["unpaired_runs"], 1)
        self.assertEqual(result["candidate"]["unstable_clips"], 1)
        self.assertEqual(result["candidate"]["frames"]["orders"][1]["duration_labels"], 4)
        self.assertEqual(result["baseline"]["frames"]["orders"][0]["encoded_frames"], 13+25+38)
        histogram = result["timing"][0]
        self.assertEqual(histogram["frames_compared"], 3)
        self.assertEqual(histogram["frames_identical"], 2)
        self.assertEqual(histogram["signed_frame_histogram"]["punctuation_or_symbol"], {"-4": 1})
        self.assertEqual(histogram["beyond_two_frames"][0]["index"], 1)
        self.assertEqual(histogram["clips"]["different_tokens"], 1)
        unpaired = candidate["runs"][1]["results"][0]
        unpaired["frames"] = [1, 13]
        with self.assertRaisesRegex(ValueError, "frame position"):
            paired.review(base, self.seal(candidate), bundle, 0, 0, self.root / "output")
        unpaired["frames"] = [1, 8]
        candidate["runs"][1]["results"][2].update(text="bad")
        with self.assertRaisesRegex(ValueError, "lexical decoding"):
            paired.review(base, self.seal(candidate), bundle, 0, 0, self.root / "output")
        candidate["runs"][1]["results"][2].update(tokens=[8])
        with self.assertRaisesRegex(ValueError, "outside lexical"):
            paired.review(base, self.seal(candidate), bundle, 0, 0, self.root / "output")
        base["route"]["model_type"] = "rnnt"
        with self.assertRaisesRegex(ValueError, "prediction head"):
            paired.review(self.seal(base), candidate, bundle, 0, 0, self.root / "output")

    def test_paired_missing_and_ambiguous_fields(self):
        self.assertEqual([paired.category(p) for p in ("▁", "▁É", "字2", "▁a-", "?", "$")],
                         ["space", "lexical", "lexical", "mixed", "punctuation_or_symbol", "punctuation_or_symbol"])
        records = [dict(request_id=0, error="error"), dict(request_id=1, tokens=[], frames=[]),
                   dict(request_id=2, tokens=[2], frames=None)]
        metric = paired.timing(dict(results=records), dict(results=records), {})
        self.assertEqual(metric["clips"], dict(failed=1, missing_frames=1, no_tokens=1))
        self.assertEqual(metric["frames_compared"], 0)
        self.assertEqual(paired.characters([({}, records[0], records[0])], {}, 0, 0, self.root),
                         {"status": "incomplete_pairs"})

    def test_tail_and_repeated_quality(self):
        base, candidate = self.report("nemo"), self.report("ascendvox")
        row = candidate["runs"][1]["results"][2]
        row.update(text="How, are you?", tokens=[6])
        self.seal(candidate)
        checked = bench.compare(base, candidate)
        self.assertEqual(checked["all_runs"]["paired"], 6)
        self.assertEqual(checked["all_runs"]["token_differences"], 1)
        self.assertEqual(checked["all_runs"]["normalized_differences"], 0)
        self.assertEqual(checked["first_quality"]["candidate"]["words"], 5)
        self.assertEqual(checked["differences"][0]["first_token_index"], 0)
        self.assertEqual(candidate["summary"]["unstable_clips"], 1)
        self.assertEqual(candidate["summary"]["hot_orders"]["completed_seconds"], .6)
        self.assertEqual(candidate["summary"]["all_orders"]["batch_count"], 4)

    def test_failure_and_empty_retained(self):
        def failed(batch):
            if len(batch) == 2:
                return [hypothesis()]
            return [hypothesis((), "", ())]
        result = bench.compare(self.report("nemo"), self.report("ascendvox", failed))
        self.assertEqual(result["all_runs"]["paired"], 2)
        self.assertEqual(result["all_runs"]["empty_either"], 2)
        self.assertEqual(result["candidate"]["paired_nonempty_rtfx"], 0)
        stats = result["first_quality"]["candidate"]
        self.assertEqual((stats["word_errors"], stats["words"], stats["failed"], stats["empty"]), (5, 5, 2, 1))
        self.assertEqual(result["groups"]["language"]["fr"]["delta_wer_pp"], 100)

    def test_independent_resampling_and_cost(self):
        base, candidate = self.report("nemo"), self.report("ascendvox")
        candidate["runs"][0]["results"][0]["text"] = "autre"
        self.seal(candidate)
        audit = bench.intervals(base, candidate, 60, 7, self.root / "paired.json")
        self.assertEqual(audit["overall"]["units"], 3)
        self.assertEqual(audit["overall"]["clusters"], 2)
        self.assertEqual(audit["overall"]["worse_units"], 1)
        self.assertEqual(audit["overall"]["delta_pp"], 20)
        self.assertIsNone(audit["stratified"]["paired95_pp"])
        paired = bench.compare(base, candidate)
        cost = bench.cost_scenario(paired, (1, 2), "USD")
        self.assertEqual(cost["paired_nonempty_seconds"], 1.2)
        self.assertAlmostEqual(cost["baseline"]["process_per_1000_hours"], 1000*(20000/1e9)/1.2)
        self.assertEqual(cost["candidate"]["orders_per_1000_hours"],
                         2*cost["baseline"]["orders_per_1000_hours"])
        with self.assertRaisesRegex(ValueError, "rates"):
            bench.cost_scenario(paired, (1, float("nan")), "USD")

    def test_no_delivery_is_not_free(self):
        failed = self.report("ascendvox", lambda _: [])
        base = self.report("nemo")
        result = bench.compare(base, failed)
        self.assertEqual(bench.intervals(base, failed, 0, 0, self.root / "trial.json")["status"], "incomplete_pairs")
        cost = bench.cost_scenario(result, (1, 2), "USD")
        for key in ("baseline", "candidate"):
            self.assertIsNone(cost[key]["process_per_1000_hours"])
            self.assertIsNone(cost[key]["orders_per_1000_hours"])

    def test_duplicate_fields_and_device(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bench.parse_json('{"request_id":"a","request_id":"b"}')
        with self.assertRaisesRegex(ValueError, "invalid"):
            bench.parse_json('{"duration":NaN}')
        self.assertTrue(bench.matches_device("npu", "npu:0"))
        self.assertFalse(bench.matches_device("npu:1", "npu:0"))

    def test_npu_registration_and_float_switches(self):
        backend = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2, current_device=lambda: 1,
                                  set_device=mock.Mock(), config=SimpleNamespace(allow_internal_format=True),
                                  matmul=SimpleNamespace(allow_hf32=True),
                                  conv=SimpleNamespace(allow_hf32=True))
        torch = SimpleNamespace(npu=backend)
        module = SimpleNamespace(_C=SimpleNamespace(_npu_getOption=lambda name: b"enable"))
        with mock.patch.dict(sys.modules, {"torch_npu": module}), mock.patch.object(
                bench.metadata, "version", return_value="2.9.0"):
            _, idx, detail = bench.accelerator(dict(device="npu:1", precision="float32"), torch)
            self.assertEqual(idx, 1)
            self.assertEqual(detail["allow_internal_format_before"], "enable")
            self.assertFalse(detail["matmul_allow_hf32"])
            self.assertFalse(detail["conv_allow_hf32"])
            backend.set_device.assert_called_once_with(1)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                bench.accelerator(dict(device="npu:2", precision="float32"), torch)
            backend.matmul.allow_hf32 = True
            _, _, half = bench.accelerator(dict(device="npu:1", precision="float16"), torch)
            self.assertTrue(half["matmul_allow_hf32"])
        self.assertEqual(bench.accelerator(dict(device="cpu"), None), (None, None, {}))

    def test_kernel_ownership_and_counts(self):
        identity = "e"*64
        owner = Execution(device="npu:0", profile="graph", precision="float16")
        head = SimpleNamespace(gates_packed=True)
        net = SimpleNamespace(ref=owner, kernel_id=identity, network=SimpleNamespace(head=head, kind="tdt"),
                              vocab_size=8192, depthwise=True, decision=True)
        spec = dict(model="artifact.nemo", device=owner.device, precision=owner.precision, engine="ascendvox",
                    profile=owner.profile, family="parakeet", head=None, options={}, batch_size=1,
                    kernel_requested=True, kernel_dir="/private/test-kernel", expected_kernel_id=identity,
                    pack_gates=True, files=["a"], ids=["1"])
        with ExitStack() as stack, mock.patch("ascendvox.open_model", return_value=nullcontext(net)) as opened:
            _, _, route, actual = bench.adapter(spec, stack, None)
            self.assertEqual(opened.call_args.kwargs["kernel_dir"], spec["kernel_dir"])
            self.assertEqual(opened.call_args.kwargs["expected_kernel_id"], identity)
            self.assertTrue(opened.call_args.kwargs["pack_gates"])
            self.assertNotIn(spec["kernel_dir"], json.dumps(route))
            self.assertEqual(route["kernel_id"], identity)
            with self.assertRaisesRegex(ValueError, "kernels differ"):
                bench.adapter(dict(spec, expected_kernel_id="f"*64), stack, None)
            head.gates_packed = False
            with self.assertRaisesRegex(ValueError, "gate packing"):
                bench.adapter(spec, stack, None)

        def call():
            hyp = hypothesis()
            hyp.execution = owner
            buf = io.BytesIO()
            bench.trial(spec, lambda batch: [hyp], actual, 8192, lambda: None, buf)
            return json.loads(buf.getvalue())

        owner.counts["ascendc_depthwise_silu"] = 24
        self.assertEqual(call()["error"], "ValueError")
        owner.counts["ascendc_decision"] = 8
        self.assertEqual(call()["tokens"], [7])
        owner.counts["ascendc_gather_joint"] = 8
        self.assertEqual(call()["execution"]["counts"]["ascendc_gather_joint"], 8)

    def test_encoder_fusion_execution_and_route_are_bound(self):
        enabled = dict(fuse_norm=True, fusion_attention=True)
        counts = dict(npu_add_layer_norm=92, npu_fusion_attention_layers=24)
        bench.check_encoder_fusions(enabled, counts)
        for option, key in bench.ENCODER_FUSIONS.items():
            with self.assertRaisesRegex(ValueError, "fusion counts"):
                bench.check_encoder_fusions(dict(enabled, **{option: False}), counts)
            for n in (True, 0, 1.5, -1):
                with self.assertRaisesRegex(ValueError, "fusion counts"):
                    bench.check_encoder_fusions(enabled, dict(counts, **{key: n}))
        doc = self.report("ascendvox")
        doc["settings"]["options"] = enabled
        with self.assertRaisesRegex(ValueError, "fusion route"):
            bench.verify(self.seal(doc))
        doc["route"].update(enabled)
        with self.assertRaisesRegex(ValueError, "fusion route"):
            bench.verify(self.seal(doc))
        target = dict(device="npu:0", precision="float16")
        doc["settings"].update(target)
        doc["route"]["ref"] = dict(OWNER, **target)
        for run in doc["runs"]:
            for row in run["results"]:
                row["execution"].update(target, profile="graph", counts=dict(counts))
        bench.verify(self.seal(doc))
        doc["runs"][0]["results"][0]["execution"]["counts"].pop("npu_add_layer_norm")
        with self.assertRaisesRegex(ValueError, "fusion counts"):
            bench.verify(self.seal(doc))

    def test_causal_kernel_only_when_selected(self):
        owner = Execution(family="nemotron", device="npu:0", profile="graph", precision="float16")
        net = SimpleNamespace(ref=owner, kernel_id="d"*64, decision=True, vocab_size=1024,
                              network=SimpleNamespace(kind="rnnt", head=None))
        spec = dict(model="checkpoint.nemo", device=owner.device, precision=owner.precision, engine="ascendvox",
                    profile=owner.profile, family=owner.family, head=None, options={}, batch_size=1,
                    kernel_requested=True, kernel_dir="kernels", expected_kernel_id=None,
                    pack_gates=False, ids=["1"], files=["a"])
        with ExitStack() as stack, mock.patch("ascendvox.open_model", return_value=nullcontext(net)):
            bench.adapter(spec, stack, None)
            self.assertEqual(spec["kernel_counts"], ["ascendc_decision"])
            net.causal_depthwise = True
            _, _, _, actual = bench.adapter(spec, stack, None)
            self.assertEqual(set(spec["kernel_counts"]), {"ascendc_causal9", "ascendc_decision"})
        owner.counts["ascendc_decision"] = 8
        reply = hypothesis()
        reply.execution = owner
        for count in (0, 24):
            owner.counts["ascendc_causal9"] = count
            buf = io.BytesIO()
            bench.trial(spec, lambda batch: [reply], actual, 1024, lambda: None, buf)
            self.assertEqual("error" in json.loads(buf.getvalue()), count == 0)

    def test_fused_gates_and_graph_capacity(self):
        owner = Execution(device="npu:0", profile="graph", precision="float16")
        head = SimpleNamespace(gates_packed=True)
        net = SimpleNamespace(ref=owner, kernel_id="a"*64, network=SimpleNamespace(head=head, kind="tdt"),
                              vocab_size=8192, gate=True, graphs=SimpleNamespace(capacity=32))
        spec = dict(model="artifact.nemo", device=owner.device, precision=owner.precision, engine="ascendvox",
                    profile=owner.profile, family="parakeet", head=None, options={"max_graphs": 32},
                    kernel_requested=True, kernel_dir="kernel", expected_kernel_id=None, pack_gates=True,
                    fuse_gates=True, batch_size=1, files=["a"], ids=["1"])
        with ExitStack() as stack, mock.patch("ascendvox.open_model", return_value=nullcontext(net)) as opened:
            _, _, route, actual = bench.adapter(spec, stack, None)
            self.assertTrue(opened.call_args.kwargs["fuse_gates"])
            self.assertEqual(opened.call_args.kwargs["max_graphs"], 32)
            self.assertTrue(route["fuse_gates"])
            self.assertEqual(route["max_graphs"], 32)
            for update in (dict(kernel_requested=False), dict(pack_gates=False), dict(fuse_gates=False),
                           dict(options={"max_graphs": 8})):
                with self.assertRaises(ValueError):
                    bench.adapter(dict(spec, **update), stack, None)
        for count in (0, 2):
            owner.counts["ascendc_lstm_gate"] = count
            reply = hypothesis()
            reply.execution = owner
            buf = io.BytesIO()
            bench.trial(spec, lambda group: [reply], actual, 8192, lambda: None, buf)
            self.assertEqual("error" in json.loads(buf.getvalue()), count == 0)
        doc = self.report("ascendvox")
        for n in (0, 129, True, 16):
            doc["settings"]["options"] = {"max_graphs": n}
            doc["route"]["max_graphs"] = 32 if n == 16 else n
            with self.assertRaisesRegex(ValueError, "capacity"):
                bench.verify(self.seal(doc))
        doc["route"]["max_graphs"] = 16
        doc["settings"].update(fuse_gates=True, pack_gates=True, kernel_requested=True)
        doc["route"].update(fuse_gates=True, pack_gates=True, kernel_id=net.kernel_id)
        with self.assertRaisesRegex(ValueError, "LSTM gate"):
            bench.verify(self.seal(doc))

    def test_decision_input_is_independent_of_gate_fusion(self):
        owner = Execution(device="npu:0", profile="graph", precision="float16")
        model = SimpleNamespace(
            ref=owner, kernel_id="a"*64, network=SimpleNamespace(head=SimpleNamespace(gates_packed=True), kind="rnnt"),
            vocab_size=1024, decision=True, decision_input=True, gate=False)
        spec = dict(model="checkpoint.nemo", device=owner.device, precision=owner.precision, engine="ascendvox",
                    profile=owner.profile, family="parakeet", head=None, options={}, batch_size=1, files=["a"],
                    kernel_requested=True, kernel_dir="kernels", expected_kernel_id=None, pack_gates=True,
                    fuse_input=True, fuse_gates=False, ids=["1"])
        with ExitStack() as stack, mock.patch("ascendvox.open_model", return_value=nullcontext(model)) as opened:
            _, _, route, actual = bench.adapter(spec, stack, None)
            self.assertTrue(opened.call_args.kwargs["fuse_input"])
            self.assertNotIn("fuse_gates", opened.call_args.kwargs)
            self.assertTrue(route["fuse_input"])
            self.assertEqual(spec["kernel_counts"], ["ascendc_decision_input"])
            self.assertFalse(route["fuse_gates"])
            for update in (dict(kernel_requested=False), dict(pack_gates=False), dict(fuse_input=False),
                           dict(head="ctc")):
                with self.assertRaises(ValueError):
                    bench.adapter(dict(spec, **update), stack, None)
            model.network.kind = "aux_ctc"
            with self.assertRaisesRegex(ValueError, "input fusion"):
                bench.adapter(spec, stack, None)
        for native, called in ((0, 0), (1, 2), (True, 1), (8, 8)):
            owner.counts.update(ascendc_decision_input=native, decoder_decision_input_calls=called)
            reply = hypothesis()
            reply.execution = owner
            buf = io.BytesIO()
            bench.trial(spec, lambda group: [reply], actual, 1024, lambda: None, buf)
            self.assertEqual("error" in json.loads(buf.getvalue()), native != 8)
        doc = self.report("ascendvox")
        bench.verify(doc)
        doc["settings"].update(fuse_input=True, pack_gates=True, kernel_requested=True)
        doc["route"].update(fuse_input=True, pack_gates=True, head="tdt", kernel_id=model.kernel_id)
        with self.assertRaisesRegex(ValueError, "input calls"):
            bench.verify(self.seal(doc))
        for run in doc["runs"]:
            for row in run["results"]:
                row["execution"]["counts"].update(ascendc_decision_input=3, decoder_decision_input_calls=3)
        bench.verify(self.seal(doc))
        dual = doc["runs"][0]["results"][0]["execution"]["counts"]
        dual["ascendc_decision"] = 3
        with self.assertRaisesRegex(ValueError, "input calls"):
            bench.verify(self.seal(doc))
        del dual["ascendc_decision"]
        doc["route"]["head"] = "ctc"
        with self.assertRaisesRegex(ValueError, "input fusion"):
            bench.verify(self.seal(doc))

    def test_dft_frontend_and_legacy_route(self):
        owner = Execution(device="npu:0", profile="graph", precision="float16")
        net = SimpleNamespace(ref=owner, network=SimpleNamespace(head=None, kind="tdt"), vocab_size=8192,
                              frontend="dft")
        spec = dict(model="artifact.nemo", device=owner.device, precision=owner.precision, engine="ascendvox",
                    profile=owner.profile, family="parakeet", head=None, options={}, batch_size=1,
                    kernel_requested=False, expected_kernel_id=None, pack_gates=False, frontend="dft",
                    files=["a"], ids=["1"])
        with ExitStack() as stack, mock.patch("ascendvox.open_model", return_value=nullcontext(net)) as opened:
            _, _, route, actual = bench.adapter(spec, stack, None)
            self.assertEqual((route["frontend"], opened.call_args.kwargs["frontend"]), ("dft", "dft"))
            with self.assertRaisesRegex(ValueError, "frontends differ"):
                bench.adapter(dict(spec, frontend="stft"), stack, None)
        for count in (0, 1):
            owner.counts["dft_batches"] = count
            reply = hypothesis()
            reply.execution = owner
            buf = io.BytesIO()
            bench.trial(spec, lambda group: [reply], actual, 8192, lambda: None, buf)
            self.assertEqual("error" in json.loads(buf.getvalue()), count == 0)
        doc = self.report("ascendvox")
        bench.verify(doc)
        doc["settings"]["frontend"] = "dft"
        with self.assertRaisesRegex(ValueError, "frontend mismatch"):
            bench.verify(self.seal(doc))
        doc["route"]["frontend"] = "dft"
        with self.assertRaisesRegex(ValueError, "DFT frontend"):
            bench.verify(self.seal(doc))
        for run in doc["runs"]:
            for row in run["results"]:
                row["execution"]["counts"]["dft_batches"] = 1
        bench.verify(self.seal(doc))

    def test_requested_replay_interval_and_missing_counters(self):
        owner = Execution(device="npu:0", profile="graph", precision="float16")
        net = SimpleNamespace(ref=owner, network=SimpleNamespace(head=None, kind="rnnt"), vocab_size=1024,
                              replay_interval=3)
        spec = dict(model="artifact.nemo", device=owner.device, precision=owner.precision, engine="ascendvox",
                    profile=owner.profile, family="parakeet", head=None, options={}, batch_size=1,
                    kernel_requested=False, expected_kernel_id=None, pack_gates=False, replay_interval=3,
                    files=["a"], ids=["1"])
        with ExitStack() as stack, mock.patch("ascendvox.open_nemo", return_value=nullcontext(net)) as opened:
            _, _, route, actual = bench.adapter(spec, stack, None)
            self.assertEqual(opened.call_args.kwargs["replay_interval"], 3)
            self.assertEqual(route["replay_interval"], 3)
            _, options, _, _ = bench.adapter(dict(spec, whole_order="throughput"), stack, None)
            self.assertEqual(options, {"order": "throughput"})
            self.assertNotIn("order", opened.call_args.kwargs)
            with self.assertRaisesRegex(ValueError, "NPU graph"):
                bench.adapter(dict(spec, device="cpu"), stack, None)
            with self.assertRaisesRegex(ValueError, "interval"):
                bench.adapter(dict(spec, replay_interval=5), stack, None)
        for count in (0, 4):
            owner.counts["decoder_borrowed_blocks"] = count
            reply = hypothesis()
            reply.execution = owner
            buf = io.BytesIO()
            bench.trial(spec, lambda group: [reply], actual, 1024, lambda: None, buf)
            self.assertEqual("error" in json.loads(buf.getvalue()), count == 0)

    def test_primary_and_hybrid_heads(self):
        class Node(dict):
            __getattr__ = dict.__getitem__

        decoder = SimpleNamespace(blank_id=8192)
        conf = Node(joint=True, decoding=Node(durations=[0, 1, 2]), aux_ctc=Node(decoding=Node(strategy="greedy")))
        model = SimpleNamespace(cfg=conf, decoding=decoder, ctc_decoding=decoder, cur_decoder="rnnt")
        model.change_decoding_strategy = lambda decoder_type, verbose: setattr(model, "cur_decoder", decoder_type)
        self.assertEqual(bench.native_decoding(model, None), ("tdt", conf.decoding, 8192))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            bench.native_decoding(model, "ctc")
        self.assertEqual(bench.native_decoding(model, "aux_ctc"), ("aux_ctc", conf.aux_ctc.decoding, 8192))
        base, candidate = self.report("nemo"), self.report("ascendvox")
        base["route"]["head"], candidate["route"]["head"] = "tdt", "aux_ctc"
        with self.assertRaisesRegex(ValueError, "prediction head"):
            bench.compare(self.seal(base), self.seal(candidate))
        base["route"]["head"] = "aux_ctc"
        self.assertEqual(bench.compare(self.seal(base), candidate)["all_runs"]["paired"], 6)

    @staticmethod
    def frame_config():
        return dict(preprocessor=dict(sample_rate=16000, window_stride=.01, n_window_size=400, n_fft=512),
                    encoder=dict(subsampling="dw_striding", subsampling_factor=4))

    def test_valid_frame_edges(self):
        config = self.frame_config()
        spec = bench.frame_rules(config)
        self.assertEqual([bench.frame_count(spec, n) for n in (160, 640, 799, 800, 1439, 1440)], [1, 1, 1, 2, 2, 3])
        with self.assertRaisesRegex(ValueError, "valid Mel"):
            bench.frame_count(spec, 159)
        config["preprocessor"].update(window_stride=None, n_window_stride=173, n_fft=400)
        config["encoder"].update(causal_downsampling=True, subsampling_factor=8)
        spec = bench.frame_rules(config)
        self.assertEqual([bench.frame_count(spec, n) for n in (173, 345, 346, 1729, 1730)], [1, 1, 2, 2, 3])
        config["preprocessor"]["snip_edges"] = True
        with self.assertRaisesRegex(ValueError, "geometry"):
            bench.frame_rules(config)
        config["preprocessor"].pop("snip_edges")
        config["encoder"]["subsampling_factor"] = 6
        with self.assertRaisesRegex(ValueError, "subsampling"):
            bench.frame_rules(config)

    def test_valid_ctc_and_auxiliary_frame_edges(self):
        config = self.frame_config()
        ctc = bench.frame_rules(config)
        config.update(joint={}, aux_ctc={"decoder": {}}, target="EncDecHybridRNNTCTCBPEModel",
                      decoding=dict(model_type="tdt", durations=[0, 1], greedy=dict(max_symbols=10)))
        for rules in (ctc, bench.frame_rules(config, "aux_ctc")):
            self.assertEqual(rules["max_symbols"], 1)
            row = dict(tokens=[7, 7], frames=[0, 2], durations=None, frame_argmax=[7, 8, 7])
            self.assertEqual(bench.check_frames(rules, 1600, row, 8, True), 3)
            with self.assertRaisesRegex(ValueError, "CTC frame count"):
                bench.check_frames(rules, 1600, dict(row, frame_argmax=[7, 8, 7, 8]), 8, True)
            row.pop("frame_argmax")
            with self.assertRaisesRegex(ValueError, "missing CTC"):
                bench.check_frames(rules, 1600, row, 8, True)
            with self.assertRaisesRegex(ValueError, "repeated CTC"):
                bench.check_frames(rules, 1600, dict(row, frames=[0, 1]), 8, False)
            with self.assertRaisesRegex(ValueError, "frame position"):
                bench.check_frames(rules, 1600, dict(row, frames=[0, 3]), 8, False)
            self.assertEqual(bench.check_frames(rules, 1600, dict(row, tokens=[6, 7], frames=[0, 1]), 8, False), 3)
        config["target"] = "EncDecRNNTBPEModel"
        with self.assertRaisesRegex(ValueError, "prediction head"):
            bench.frame_rules(config, "aux_ctc")

    def test_transducer_frame_steps_and_cap(self):
        config = self.frame_config()
        config.update(joint={}, decoding=dict(durations=[0, 1, 3, 4],
                                               greedy=dict(max_symbols=2, max_symbols_per_step=9)))
        rules = bench.frame_rules(config)
        self.assertEqual((rules["head"], rules["max_symbols"]), ("tdt", 2))
        row = dict(tokens=[7, 7, 7, 7], frames=[0, 0, 1, 4], durations=[0, 0, 3, 4])
        self.assertEqual(bench.check_frames(rules, 3200, row, 8, False), 5)  # final jump may cross the end
        self.assertEqual(bench.check_frames(rules, 3200, dict(row, durations=None), 8, True), 5)
        for bad in (dict(frames=[0, 0, 0, 4]), dict(frames=[0, 0, 1, 3]), dict(frames=[0, 0, 1, 5]),
                    dict(frames=None), dict(durations=[0, 0, 2, 4]), dict(durations=[1, 0, 3, 4]),
                    dict(durations=None)):
            with self.assertRaises(ValueError):
                bench.check_frames(rules, 3200, dict(row, **bad), 8, False)
        config["decoding"].update(durations=[1, 3])
        with self.assertRaisesRegex(ValueError, "jump"):
            bench.check_frames(bench.frame_rules(config), 3200, dict(row, durations=None), 8, True)
        config["decoding"].update(durations=[2, 5])
        sparse = bench.frame_rules(config)
        short = dict(tokens=[7, 1], frames=[0, 4], durations=[2, 5])
        self.assertEqual(bench.check_frames(sparse, 3200, short, 8, False), 5)
        with self.assertRaisesRegex(ValueError, "blank jump"):
            bench.check_frames(sparse, 3200, dict(short, frames=[0, 3]), 8, False)
        with self.assertRaisesRegex(ValueError, "blank jump"):
            bench.check_frames(sparse, 3200, dict(short, frames=[1, 3], durations=None), 8, True)
        config["decoding"].update(durations=[], greedy=dict(max_symbols_per_step=2))
        rnnt = bench.frame_rules(config)
        self.assertEqual(rnnt["head"], "rnnt")
        row["durations"] = [1, 1, 1, 1]
        self.assertEqual(bench.check_frames(rnnt, 3200, row, 8, False), 5)
        with self.assertRaisesRegex(ValueError, "symbol cap"):
            bench.check_frames(rnnt, 3200, dict(row, frames=[1, 1, 1, 4]), 8, False)
        with self.assertRaisesRegex(ValueError, "RNNT duration"):
            bench.check_frames(rnnt, 3200, dict(row, durations=[0, 1, 1, 1]), 8, False)

    def test_directory_digest_tracks_all_files_and_rejects_aliases(self):
        folders = [self.root / name for name in ("first", "second")]
        for folder in folders:
            folder.mkdir()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                bench.model_digest(folder)
            for name in ("model_config.yaml", "model_weights.ckpt", "tokenizer.model"):
                (folder / name).write_bytes(name.encode())
        first, other = folders
        shared = bench.model_digest(first)
        self.assertEqual(shared, bench.model_digest(other))
        (first / "tokenizer.model").write_bytes(b"changed")
        self.assertNotEqual(shared, bench.model_digest(first))
        (other / "extra").mkdir()
        (other / "extra/more.txt").write_bytes(b"test")
        self.assertNotEqual(shared, bench.model_digest(other))
        (first / "pointer").symlink_to(other / "tokenizer.model")
        with self.assertRaisesRegex(ValueError, "linked"):
            bench.model_digest(first)
        base, arm = self.report("nemo"), self.report("ascendvox")
        base["settings"]["unpacked"] = True
        with self.assertRaisesRegex(ValueError, "export format"):
            bench.compare(self.seal(base), arm)
        arm["settings"]["unpacked"] = 1
        with self.assertRaisesRegex(ValueError, "unpacked"):
            bench.verify(self.seal(arm))

    def test_model_bound_redecode_and_vocabulary(self):
        class Tokens(list):
            def id_to_piece(self, i):
                return self[i]

            def decode_ids(self, ids):
                return "".join(self[i] for i in ids)

        def bundle(n):
            return SimpleNamespace(model_id="example", weights="weights", config=self.frame_config(), vocabulary="abc",
                                   container="a"*64, tokenizer=Tokens([str(i) for i in range(7)] + ["Été"][:n]))
        model = self.root / "current.nemo"
        parent = self.root / "parent.nemo"
        model.touch()
        parent.touch()
        base, candidate = self.report("nemo"), self.report("ascendvox")
        base["route"]["blank_id"] = 8
        candidate["route"]["ref"] = dict(OWNER, weights="weights")
        for arm in (base, candidate):
            arm["route"]["head"] = "ctc"
            for record in arm["runs"]:
                record["results"][-1]["text"] = "Été"
                if arm is base:
                    for row, length in zip(record["results"], (3, 5, 8), strict=True):
                        row["frame_argmax"] = [7]+[8]*(length-1)
            self.seal(arm)
        candidate["runs"][1]["results"][0]["text"] = "incorrect"
        with mock.patch("models.fastconformer.source.load_nemo",
                        side_effect=lambda path, tensors: bundle(int(path == model))):
            evidence = bench.lexical_audit(base, candidate, model, parent)
            self.assertEqual(evidence["parent"]["common_prefix"], 7)
            self.assertEqual(evidence["frames"]["baseline"]["orders"][0]["encoded_frames"], 16)
            self.assertEqual(evidence["frames"]["baseline"]["orders"][0]["ctc_argmax_labels"], 16)
            self.assertEqual(evidence["frames"]["candidate"]["orders"][1]["frame_labels"], 3)
            self.assertEqual(evidence["candidate"][0]["added_token_clips"], 3)
            self.assertEqual(evidence["candidate"][0]["added_token_types"], 1)
            self.assertEqual(evidence["candidate"][1]["text_mismatches"], ["0"])
            row = base["runs"][0]["results"][0]
            row["frame_argmax"] = [7, 7, 8]
            bench.lexical_audit(base, candidate, model)
            row["frame_argmax"] = [8, 7, 8]
            with self.assertRaisesRegex(ValueError, "inconsistent CTC"):
                bench.lexical_audit(base, candidate, model)
            row["frame_argmax"] = [7, 7, 8]
            late = candidate["runs"][1]["results"][1]
            late["frames"] = [5]
            with self.assertRaisesRegex(ValueError, "frame position"):
                bench.lexical_audit(base, candidate, model)
            late["frames"] = [0]
            candidate["route"]["ref"]["weights"] = "other"
            with self.assertRaisesRegex(ValueError, "identity"):
                bench.lexical_audit(base, candidate, model)

    def test_binary_identity_and_partial_sample(self):
        first, _ = bench.freeze(self.manifest)
        path = self.root / "0.wav"
        path.write_bytes(path.read_bytes() + b"extra")
        second, _ = bench.freeze(self.manifest)
        self.assertEqual(first[0]["pcm_sha256"], second[0]["pcm_sha256"])
        self.assertNotEqual(first[0]["wav_sha256"], second[0]["wav_sha256"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            bench.disjoint(second, first)

    def test_legacy_heads_and_manifest_binding(self):
        base, candidate = self.report("nemo"), self.report("ascendvox")
        base["route"].update(model_type="tdt", model_class="EncDecRNNTBPEModel", durations=[0, 1])
        candidate["route"]["head"] = "tdt"
        bench.compare(self.seal(base), self.seal(candidate))
        candidate["route"]["head"] = "aux_ctc"
        with self.assertRaisesRegex(ValueError, "prediction head"):
            bench.compare(base, self.seal(candidate))
        base["route"].pop("model_type")
        with self.assertRaisesRegex(ValueError, "prediction head"):
            bench.compare(self.seal(base), candidate)
        base["route"]["durations"] = []
        self.assertEqual(bench.reported_head(base), "rnnt")
        base["route"]["model_class"] = "EncDecCTCModelBPE"
        self.assertEqual(bench.reported_head(base), "ctc")
        for field, bad in (("wav_sha256", None), ("pcm_sha256", "a"*63), ("language", " "),
                           ("source", ""), ("cluster", None), ("request_id", "")):
            doc = deepcopy(candidate)
            doc["inputs"][0][field] = bad
            doc["order_sha256"] = bench.digest(doc["inputs"])
            with self.assertRaisesRegex(ValueError, "input metadata"):
                bench.verify(self.seal(doc))
        for key, invalid in (("model_sha256", "short"), ("excluded_orders", ["short"]), ("tool_sha256", 0)):
            with self.assertRaisesRegex(ValueError, "digest"):
                bench.verify(self.seal(dict(candidate, **{key: invalid})))

    def test_strict_pairing_and_separate_replay_checks(self):
        base, candidate = self.report("nemo"), self.whole("throughput", width=1)
        base["runs"].pop()
        base["settings"]["runs"] = 1
        row = candidate["runs"][1]["results"][2]
        row.update(text="How, are you?", tokens=[6])
        result = bench.compare(self.seal(base), self.seal(candidate))
        extra = result["candidate"]["replays"][1]
        self.assertFalse(extra["paired"])
        self.assertEqual(extra["changes_from_first"]["text"], 1)
        self.assertEqual(extra["changes_from_first"]["tokens"], 1)
        self.assertTrue(bench.delivery_checks(result, False)["paired_raw_exact"])
        self.assertFalse(bench.delivery_checks(result, False)["failed"])
        strict = bench.delivery_checks(result, True)
        self.assertFalse(strict["fully_paired"])
        self.assertFalse(strict["exact_all_orders"])
        self.assertTrue(strict["failed"])
        row.update(text="", tokens=[], frames=None, durations=None)
        result = bench.compare(base, self.seal(candidate))
        self.assertTrue(bench.delivery_checks(result, False)["failed"])
        self.assertEqual(result["candidate"]["replays"][1]["empty"], 1)
        self.assertEqual(result["all_runs"]["empty_either"], 0)

    def test_pairwise_equality_does_not_imply_stable_replay(self):
        base, candidate = self.report("nemo"), self.report("ascendvox")
        for arm in (base, candidate):
            arm["runs"][1]["results"][2].update(text="How, are you?", tokens=[6])
            self.seal(arm)
        result = bench.compare(base, candidate)
        self.assertTrue(bench.delivery_checks(result, True)["exact_all_orders"])
        self.assertFalse(bench.delivery_checks(result, True)["failed"])
        self.assertEqual(result["baseline"]["replays"][1]["changes_from_first"]["tokens"], 1)
        self.assertEqual(result["candidate"]["summary"]["unstable_clips"], 1)

    def test_refuse_wrong_identity_or_broken_evidence(self):
        base, candidate = self.report("nemo"), self.report("ascendvox")
        for invalid in (dict(candidate, model_sha256="b"*64), dict(candidate, excluded_orders=["dev"])):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                bench.compare(base, self.seal(invalid))
        damaged = deepcopy(candidate)
        damaged["runs"][0]["results"].reverse()
        with self.assertRaisesRegex(ValueError, "digest"):
            bench.compare(base, damaged)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            bench.compare(base, self.seal(damaged))
        damaged = deepcopy(candidate)
        damaged["runs"][0]["order_ns"] = 100
        with self.assertRaisesRegex(ValueError, "timing"):
            bench.compare(base, self.seal(damaged))


class WindowEvidence(unittest.TestCase):
    def test_window_evidence_reconstructs_kept_spans(self):
        from copy import deepcopy
        from tools.parakeet_windows import check
        owner = dict(family="parakeet", model_id="a", device="cpu", precision="float32")
        hyp = dict(text="ok", tokens=[2, 3], frames=[0, 4], durations=[1, 2],
                   stop="end_of_audio", execution=owner)
        segment = dict(start=0, end=1000, shared=0, first=0, stop=2, hypothesis=hyp,
                       boundary="start", join="start", review=False)
        output = dict(windows=[segment], processed_samples=1000, complete=True, review=False,
                      text="ok", tokens=[2, 3], samples=[0, 400])
        args = (owner, 4, 100, 1000, 200)
        check(dict(samples=1000), output, *args)
        for key, value in (("first", 1), ("stop", 1), ("start", 2), ("shared", 1),
                           ("end", 900), ("review", True), ("hypothesis", None)):
            changed = deepcopy(output)
            changed["windows"][0][key] = value
            with self.assertRaises(ValueError):
                check(dict(samples=1000), changed, *args)
        for k in ("frames", "tokens", "durations"):
            changed = deepcopy(output)
            changed["windows"][0]["hypothesis"][k] = [4]
            with self.assertRaises(ValueError):
                check(dict(samples=1000), changed, *args)


if __name__ == "__main__":
    unittest.main()
