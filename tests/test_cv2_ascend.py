"""Arithmetic and input order for the public Ascend comparison. No external data."""
from itertools import islice
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from urllib.parse import parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.tts import MS, SECOND, PCMPlayback, Trial
from tools import cv2_modelzoo as zoo, cv2_sact as sact, cv2_sact_report as dashboard


def reply(samples, milliseconds):
    stream = PCMPlayback(24000, 120)
    stream.receive(100 * MS, b"\x00\x30" * samples)
    return stream.finish(0, 0, milliseconds * MS)


class Comparisons(unittest.TestCase):
    def test_single_request_protocol(self):
        self.assertEqual(list(islice(zoo.fixed_ends(0, 50, None), 4)), [50, 100, 150, 200])
        rows = [reply(24000, 300).metrics, reply(72000, 600).metrics]
        totals = zoo.aggregate(rows)
        self.assertAlmostEqual(totals["mean_rtf"], .25)
        self.assertAlmostEqual(totals["aggregate_rtf"], .225)
        self.assertAlmostEqual(totals["aggregate_realtime"], 4 / .9)

    def test_graph_sizes(self):
        args = SimpleNamespace(device="npu:0", profile="graph", steps=10, fast_decode=False,
                               stream_out=True, flow_graph_frames=None, prefill_graph_lengths=(), hift_graph_frames=None)
        self.assertEqual(zoo.settings(args)["flow_graph_frames"], (100, 200, 300, 400, 500, 700))
        args.flow_graph_frames = [64, 224, 384, 704, 1088, 1792]
        args.prefill_graph_lengths = [4, 5]
        plan = zoo.settings(args)
        self.assertEqual(plan["flow_graph_frames"], tuple(args.flow_graph_frames))
        self.assertEqual(plan["prefill_graph_lengths"], (4, 5))
        self.assertEqual(plan["hift_graph_frames"], (100, 108))
        args.hift_graph_frames = [24, 56, 100, 108]
        self.assertEqual(zoo.settings(args)["hift_graph_frames"], (24, 56, 100, 108))
        args.hift_graph_frames = [56, 24]
        with self.assertRaises(ValueError):
            zoo.settings(args)
        args.profile = "auto"
        with self.assertRaises(ValueError):
            zoo.settings(args)

    def test_service_inputs(self):
        texts = {"short": list("ABCDE"), "medium": list("FGHIJ"), "long": list("KLM")}
        for scene, expected in (("short", "ABCDEABCDEABCDEA"), ("mixed", "ABCDEFGHIJKLMABC"),
                                ("clone", "ABCDEFGHIJKLMABC")):
            speaker = "demo" if scene == "clone" else "中文女"
            rows = list(map(json.loads, sact.workload(texts, scene, speaker)))
            self.assertEqual("".join(r["text"] for r in rows), expected)
            mode = "zero_shot" if scene == "clone" else "sft"
            self.assertEqual({(r["mode"], r["voice"], r["seed"], r["stream"]) for r in rows},
                             {(mode, speaker, 9, True)})

    def test_multiple_prompt_order_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voices.json"
            rows = {}
            for name in ["ghana", "naija"]:
                wav = path.parent / (name + ".wav")
                wav.write_bytes(b"RIFFxxxxWAVE" + name.encode())
                rows[name] = {"prompt_text": name + " test", "prompt_wav": wav.name}
            path.write_text(json.dumps(rows))
            prompts = sact.prompt_set(path, 5)
            bodies = sact.workload(dict(short=["a"], medium=[], long=[]), "clone", prompts, 5)
            encoded, media = sact.peer_payload(bodies, prompts=prompts)
            self.assertTrue(media.startswith("multipart/form-data"))
            self.assertEqual(encoded[::2], [encoded[0]] * 3)
            self.assertIn(b"WAVEghana", encoded[0])
            self.assertIn(b"naija test", encoded[1])
            self.assertNotIn(b"WAVEghana", encoded[1])
            before = sact.workload_id(bodies, prompts)
            wav.write_bytes(b"RIFFxxxxWAVEchanged")
            self.assertNotEqual(before, sact.workload_id(bodies, sact.prompt_set(path, 5)))
            self.assertRaises(ValueError, sact.prompt_set, path, 1)

    def test_peer_sft_form_and_comparison(self):
        rows = sact.workload({"short": ["测试。"]}, "short", "中文女", 2)
        bodies, media = sact.peer_payload(rows)
        self.assertEqual(media, "application/x-www-form-urlencoded")
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(parse_qs(bodies[0].decode("ascii")), {
            "tts_text": ["测试。"], "spk_id": ["中文女"], "stream": ["true"],
            "speed": ["1.0"], "temperature": ["1.0"], "seed": ["9"]})
        results = sact.metrics([reply(24000, 300), reply(72000, 600)], 0, SECOND)
        base = dict(schema="cv2-sact-1", workload_sha256="same", script_sha256_lf=sact.SCRIPT,
                    scenario="short", concurrency=2, capture=True, buffer_ms=120,
                    sample_rate=24000, inputs=2, results=results)
        perf = dict(results, duration_s=2., qps=1., audio_s_per_s=2.)
        self.assertAlmostEqual(sact.comparison(dict(base, results=perf), base)["qps_ratio"], .5)
        with self.assertRaises(ValueError):
            sact.comparison(dict(base, capture=False), base)

    def test_report_pools_wall_time_and_keeps_distinct_workloads_separate(self):
        trials = [reply(24000, 300), reply(72000, 600)]
        base = dict(schema="cv2-sact-1", script_sha256_lf=sact.SCRIPT, scenario="short",
                    mode="sft", inputs=2, unique_inputs=1, seed=9, workload_sha256="test",
                    concurrency=2, capture=True, buffer_ms=120, sample_rate=24000, server="ascendvox",
                    trials=[t.metrics for t in trials])
        with tempfile.TemporaryDirectory() as directory:
            files = []
            for index, seconds in enumerate((1, 3, 2)):
                doc = dict(base, results=sact.metrics(trials, 0, seconds * SECOND))
                if index == 2:
                    doc["capture"] = False
                path = Path(directory) / f"{index}.json"
                path.write_text(json.dumps(doc))
                files.append(path)
            data = dashboard.collect([["candidate", *files]], "test</script>", published=True)
            self.assertEqual(len(data["tables"]), 2)
            self.assertIsNone(data["tables"][0]["public"])
            rows = data["tables"][0]["rows"]
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["qps"], rows[0]["speed"], rows[0]["ok"]), (1., 2., 4))
            self.assertNotIn(b"test</script>", dashboard.render(data))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                dashboard.collect([["repeated", files[0], files[0]]], "test")

    def test_http_successes_and_drain(self):
        trials = [reply(24000, 300), reply(72000, 600), Trial(0, 0, SECOND, error="timeout")]
        result = sact.metrics(trials, 0, 2 * SECOND)
        self.assertEqual(result["requests"], 3)
        self.assertEqual(result["successes"], 2)
        self.assertEqual(result["qps"], 1)
        self.assertEqual(result["audio_s_per_s"], 2)
        self.assertAlmostEqual(result["mean_rtf"], .25)
        self.assertEqual(result["mean_first_pcm_ms"], 100)
        self.assertEqual(result["playback"]["errors"], {"timeout": 1})


if __name__ == "__main__":
    unittest.main()
