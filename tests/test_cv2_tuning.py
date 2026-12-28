"""CPU-only tuning contracts and optional in-memory acoustic checks."""
from array import array
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index+1]).resolve(strict=True) / "app"
    del sys.argv[index:index+2]
sys.path.insert(0, str(ROOT))

from core.graph import fingerprint
from core.runtime import Unsupported
from models.cosyvoice2 import tuning
from tools import cv2_tune as tool


TARGET = dict(device="npu:0", precision="bf16", baseline="fused", hardware="a"*64, runtime="b"*64)
CPU = dict(TARGET, device="cpu", precision="fp32", baseline="eager")
INV = SimpleNamespace(model_id="cv2-" + "c"*64, verify=lambda: None, root=ROOT)
POLICY = dict(corpus="d"*64, rows=2, workers=2, stream=True, buffer_ms=120, warmup=1, repeat=2,
              allow_approximate=False, limits=tuning.LIMITS, timeout_s=20.)
BASE, PEER = tuning.candidates(TARGET, 2, False, [dict(profile="graph", max_batch=2)])
CONT = dict(PEER, continuous=True)
MIXED = {"prefill/1": 4, "replay/1": 6, "replay/2": 4, "join/1/1": 2}
REQUEST = dict(voice="private voice", text="private content", seed=9, stream=False)


def record(options=BASE, **changes):
    decode = MIXED.copy() if options["continuous"] else {str(options["max_batch"]): 4 // options["max_batch"]}
    stats = dict(load_ms=10., warmup_ms=100., wall_s=2., audio_s=8., trimmed_s=7., active_s=6.,
                 effective_s=5.8, ttfa_p95_ms=300., signal_p95_ms=400., stall_max_ms=0., stalled=0,
                 voice_min=.98, mel_min=.89, duration_delta=.05, pause_growth_ms=10., rms_delta_db=.2,
                 clip_fraction=0., peak_in_flight=2,
                 routes=dict(decode=decode, flow={"fp32/0/1/1": 4}, hift={"1": 4}))
    stats.update(changes)
    return dict(options=options, failed=None, attempted=4, completed=4, evidence=stats)


def pcm(level=6000, n=6000):
    # Deliberately synthetic, time-varying signal.
    samples = array("h", (int(level * math.sin(i*i / 50000)) for i in range(n)))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


class Selection(unittest.TestCase):
    def test_conservative_candidate_space(self):
        self.assertEqual(len(tuning.candidates(CPU, 1, False)), 1)
        self.assertEqual(len(tuning.candidates(TARGET, 1, False)), 3)
        self.assertEqual(len(tuning.candidates(TARGET, 4, False)), 8)
        self.assertEqual(tuning.candidates(TARGET, 3, False)[-1]["flow_batch_size"], 2)
        fast = tuning.candidates(TARGET, 4, True)[-1]
        self.assertEqual((fast["flow_batch_size"], fast["flow_graph_precision"]), (4, "fp16"))
        for entry in [dict(precision="fp16"), dict(device="cpu"), dict(extra=0), dict(max_batch=3),
                      dict(max_batch=True), dict(batch_wait_ms=float("nan")), dict(flow_graph_frames=[64]),
                      dict(profile="graph", flow_graph_frames=[256, 256]),
                      dict(profile="graph", flow_graph_frames=[32, 33]),
                      dict(profile="graph", flow_graph_frames=[128, 32]),
                      dict(profile="graph", flow_graph_frames=[True]),
                      dict(profile="graph", flow_graph_frames=[9999]),
                      dict(flow_batch_size=2), dict(flow_batch_size=True), dict(flow_graph_precision="fp16"),
                      dict(profile="graph", flow_graph_frames=[128], flow_batch_size=4),
                      dict(profile="graph", flow_graph_frames=[256], flow_graph_precision="fp16"),
                      dict(flow_steps=6), dict(first_hop=12), dict(profile="auto"), {}]:
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                tuning.candidates(TARGET, 2, False, [entry])
        self.assertRaises(ValueError, tuning.candidates, CPU, 1, True, [dict(profile="fused")])
        self.assertRaises(ValueError, tuning.candidates, TARGET, 2, False, [PEER, PEER])
        self.assertEqual(tuning.candidates(CPU, 1, True, [dict(flow_steps=6)])[1]["flow_steps"], 6)

    def test_fitted_schedule_is_opt_in(self):
        for steps in (4, 5, 6):
            cfg = dict(flow_steps=steps, flow_schedule="fitted")
            with self.assertRaises(ValueError):
                tuning.candidates(TARGET, 1, False, [cfg])
            base, candidate = tuning.candidates(TARGET, 1, True, [cfg])
            self.assertEqual(base["flow_schedule"], "cosine")
            self.assertEqual(candidate["flow_schedule"], "fitted")
            grid = tuning.flow_nodes(steps, "fitted")
            self.assertEqual((grid[0], grid[-1], len(grid)), (0., 1., steps + 1))
            self.assertEqual(sorted(set(grid)), list(grid))
        with self.assertRaises(ValueError):
            tuning.candidates(TARGET, 1, True, [dict(flow_schedule="fitted")])

    def test_shortlist_uses_measured_warmup_shapes(self):
        events = [dict(event="flow", frames=f) for f in (250, 350, 250, 490, 250, 1120)]
        events += [dict(event="hift", frames=f) for f in (76, 108, 76, 108, 164)]
        events += [dict(event="first_token", lengths=[17, 19, 17, 111, 617])]
        policy = dict(POLICY, warmup=1, workers=4, rows=8, allow_approximate=True)
        configs = tuning.shortlist(TARGET, policy, events, "c"*64)
        self.assertEqual(len(configs), 5)
        self.assertEqual(configs[0]["profile"], "fused")
        for config in configs[1:]:
            self.assertEqual(config["flow_graph_frames"], [256, 512])
            self.assertEqual(config["hift_graph_frames"], [76, 108])
            self.assertEqual(config["prefill_graph_lengths"], [17, 19, 111])
        self.assertEqual([cfg["max_batch"] for cfg in configs], [1, 1, 4, 4, 4])
        self.assertTrue(configs[2]["continuous"] and configs[3]["flow_encoder_graph"] and configs[4]["w8a8"])
        self.assertEqual(len(tuning.shortlist(TARGET, dict(policy, allow_approximate=False), events)), 3)

    def test_flow_buckets_minimise_weighted_padding(self):
        counts = {64: 2, 128: 1, 160: 2, 224: 12, 256: 1, 320: 8, 448: 2, 768: 5, 1216: 1}
        plans = (list(p) + [1216] for p in combinations(sorted(counts)[:-1], 5))

        def frames(plan):
            return sum(n * next(b for b in plan if b >= size) for size, n in counts.items())

        self.assertEqual(tuning._flow_buckets(counts), min(plans, key=frames))
        self.assertEqual(tuning._flow_buckets({}), [])

    def test_quick_recomputes_first_hop_shapes_from_final_token_counts(self):
        events = [dict(event="flow", final=False, frames=250, tokens=41),
                  dict(event="flow", final=True, frames=224, tokens=25),
                  dict(event="flow", final=True, frames=1036, tokens=175)]
        policy = dict(POLICY, rows=8, allow_approximate=True)
        cfg, fast = tuning.shortlist(TARGET, policy, events)[-2:]
        self.assertEqual((cfg["flow_schedule"], cfg["flow_steps"], cfg["first_hop"]), ("fitted", 6, 22))
        self.assertEqual(fast, dict(cfg, flow_schedule="multistep", flow_steps=4))
        self.assertEqual(cfg["flow_graph_frames"], [224, 768, 832, 1088])
        self.assertEqual(cfg["hift_graph_frames"], [44, 108, 208])
        self.assertTrue(cfg["continuous"])
        short = tuning.shortlist(TARGET, policy, events[:2], chunk_size=40)[-1]
        self.assertEqual(short["hift_graph_frames"], [44])
        other = tuning.shortlist(TARGET, policy, events, chunk_size=40)[-1]
        self.assertEqual(other["hift_graph_frames"], [44, 168])
        offline = tuning.shortlist(TARGET, dict(policy, stream=False), events)[-1]
        self.assertEqual(offline["flow_graph_frames"], [224, 1088])
        self.assertIsNone(offline["first_hop"])
        self.assertFalse(offline["hift_graph_frames"])
        self.assertEqual(offline["flow_schedule"], "multistep")
        self.assertTrue(all(c["flow_steps"] == 10 for c in tuning.shortlist(TARGET, POLICY, events)))

    def test_quick_search_compares_batched_bf16_under_load(self):
        warm = [dict(event="flow", final=True, frames=424, tokens=125)]
        policy = dict(POLICY, workers=12, rows=36, allow_approximate=True)
        choices = tuning.shortlist(TARGET, policy, warm)
        paired, acoustic, batch = choices[-3:]
        self.assertTrue(batch["fast_decode"] and batch["continuous"])
        self.assertEqual((batch["max_batch"], batch["flow_batch_size"]), (8, 4))
        self.assertEqual(acoustic, dict(paired, max_batch=8, flow_batch_size=4))
        self.assertEqual(batch, dict(acoustic, fast_decode=True))
        for target, load in [(dict(TARGET, precision="fp16"), policy), (TARGET, dict(policy, workers=3)),
                             (TARGET, dict(policy, allow_approximate=False))]:
            self.assertFalse(any(c["fast_decode"] for c in tuning.shortlist(target, load, warm)))

    def test_quick_only_narrows_regular_candidates_for_width_specific_drift(self):
        policy = dict(POLICY, workers=4, rows=8, allow_approximate=True)
        warm = [dict(event="flow", final=True, frames=424, tokens=125)]
        for single_delta, expected in ((.21, 4), (.04, 1)):
            cfgs = tuning.shortlist(TARGET, policy, warm)
            results = [record(cfgs[0]), record(cfgs[1], duration_delta=single_delta),
                       record(cfgs[2], duration_delta=.21)]
            tool._adapt_width(cfgs, results, policy, ["duration_delta"])
            regular = 3 if expected == 1 else 4
            self.assertEqual([c["max_batch"] for c in cfgs[3:]], [expected] * regular + [4])
            self.assertEqual([c["continuous"] for c in cfgs[4:]], [expected > 1] * (regular-1) + [True])
            self.assertEqual(cfgs[-1]["flow_batch_size"], 4)
            tool._adapt_width(cfgs, results, policy, ["unobserved_continuous_join"])
            self.assertFalse(any(c["continuous"] for c in cfgs[3:]))

    def test_quick_offline_uses_observed_lanes_without_rewriting_evidence(self):
        target = dict(TARGET, baseline="graph")
        policy = dict(POLICY, workers=8, rows=8, stream=False, allow_approximate=True)
        warm = [dict(event="flow", final=True, frames=300, tokens=72),
                dict(event="hift", frames=144), dict(event="hift", frames=144)]
        configs = tuning.shortlist(target, policy, warm)
        self.assertTrue(configs[-1]["offline_pipeline"])
        self.assertFalse(configs[-1]["hift_graph_frames"])
        self.assertFalse(tuning.shortlist(target, dict(policy, stream=True), warm)[-1]["offline_pipeline"])
        before = deepcopy(configs[:3])
        results = [record(cfg) for cfg in configs[:3]]
        routes = results[-1]["evidence"]["routes"]
        routes.update(decode={"1": 1, "2": 1, "6": 1, "7": 1}, flow={"fp32/320/8/5": 1, "fp32/320/8/3": 1})
        tool._fit_observed_lanes(configs, results, policy, ["unobserved_decode_width", "unobserved_flow_width"])
        self.assertEqual(configs[:3], before)
        self.assertEqual(results[-1]["options"]["max_batch"], 8)
        self.assertTrue(all(cfg["max_batch"] == 4 and cfg["continuous"] for cfg in configs[3:]))
        self.assertEqual(configs[-1]["flow_batch_size"], 4)
        results.extend(record(cfg) for cfg in configs[3:-1])
        results[-1]["evidence"]["routes"]["flow"] = {"fp16+encoder/320/4/3": 2}
        tool._fit_observed_lanes(configs, results, policy, ["unobserved_flow_width"])
        self.assertEqual(configs[-1]["flow_batch_size"], 2)
        for cfg in configs:
            self.assertEqual(tuning.configuration(cfg, target, 8, True), cfg)
        self.assertRaises(ValueError, tuning.configuration, dict(configs[-1], hift_graph_frames=[100]), target, 8, True)
        self.assertRaises(ValueError, tuning.configuration, dict(configs[-1], flow_batch_size=1), target, 8, True)
        self.assertRaisesRegex(ValueError, "streaming", tuning.select, target, dict(POLICY, allow_approximate=True),
                               [record(dict(BASE, profile="graph")), record(dict(PEER, offline_pipeline=True,
                                flow_graph_frames=[32], flow_batch_size=2))])

    def test_quick_graph_reference_is_explicit_and_reopens_as_measured(self):
        target = dict(TARGET, baseline="graph")
        base = dict(BASE, profile="graph")
        self.assertEqual(tuning.shortlist(target, dict(POLICY, workers=1), []), [base])
        warm = [dict(event="flow", final=True, frames=424, tokens=125)]
        configs = tuning.shortlist(target, POLICY, warm)
        self.assertEqual(configs[0], base)
        self.assertNotEqual(configs[1], base)
        self.assertRaises(tuning.TuningError, tuning.make_plan, INV, target, POLICY, [record()])
        plan = tuning.make_plan(INV, target, POLICY, [record(base), record(PEER, signal_p95_ms=350.)])
        with TemporaryDirectory() as tmp, patch.object(tuning, "target_for", return_value=target) as resolve:
            path = Path(tmp) / "tuning.json"
            path.write_text(json.dumps(plan))
            self.assertEqual(tuning.load_tuning(path, INV, device="npu:0"), PEER)
            self.assertIs(resolve.call_args.kwargs["graph_reference"], True)
            resolve.return_value = TARGET
            self.assertRaises(tuning.TuningError, tuning.load_tuning, path, INV, device="npu:0")

    def test_continuous_candidates_are_matched_and_explicit(self):
        for target, workers in ((CPU, 4), (dict(TARGET, precision="fp32", baseline="eager"), 3), (TARGET, 1)):
            self.assertFalse(any(c["continuous"] for c in tuning.candidates(target, workers, True)))
        for workers in (2, 3, 8, 32):
            for approximate in (False, True):
                cfg = tuning.candidates(TARGET, workers, approximate)
                fixed = [v for v in cfg if v["profile"] == "graph" and not v["continuous"]]
                live = [v for v in cfg if v["continuous"]]
                self.assertEqual(len(live), 6 if approximate else 3)
                self.assertEqual(live, [dict(v, continuous=True) for v in fixed])
                self.assertTrue(all(v["max_batch"] == workers for v in live))
                self.assertEqual(any(v["flow_graph_precision"] == "fp16" for v in live), approximate)
        explicit = dict(profile="graph", max_batch=2, continuous=True)
        self.assertEqual(tuning.candidates(TARGET, 2, False, [explicit]), [BASE, CONT])
        for value in (0, 1, "true", None, [], 1.0):
            self.assertRaises(ValueError, tuning.candidates, TARGET, 2, False, [dict(explicit, continuous=value)])
        for invalid in (dict(explicit, max_batch=1), dict(explicit, profile="eager"),
                        dict(explicit, profile="fused"), dict(explicit, flow_steps=8)):
            self.assertRaises(ValueError, tuning.candidates, TARGET, 2, False, [invalid])
        self.assertRaises(ValueError, tuning.candidates, TARGET, 2, False, [explicit, CONT])
        self.assertRaises(ValueError, tuning.candidates, CPU, 2, False, [explicit])

    def test_continuous_requires_both_full_replay_and_mid_run_admission(self):
        fast = record(CONT, signal_p95_ms=315., wall_s=1.)
        self.assertEqual(tuning.select(TARGET, POLICY, [record(), fast]), 1)
        self.assertEqual(tuning.select(TARGET, dict(POLICY, stream=False), [record(), fast]), 1)
        tied = record(PEER, signal_p95_ms=315., wall_s=1.)
        self.assertEqual(tuning.select(TARGET, POLICY, [record(), tied, fast]), 1)
        for hist, reason in (
                ({"prefill/2": 2, "replay/2": 10}, "unobserved_continuous_join"),
                ({"prefill/1": 4, "replay/1": 12, "join/1/1": 2}, "unobserved_decode_width")):
            peer = deepcopy(fast)
            stats = peer["evidence"]
            stats["routes"]["decode"] = hist
            self.assertEqual(tuning.rejections(stats, POLICY, CONT), [reason])
            self.assertEqual(tuning.select(TARGET, POLICY, [record(), peer]), 0)
        # Text segmentation can add admissions. One speech segment can feed
        # several acoustic chunks, independently of the number of graph replays.
        many = dict(decode={**MIXED, "prefill/1": 6}, flow={"fp32/0/1/1": 10}, hift={"1": 10})
        baseline = record(routes=dict(many, decode={"1": 6}))
        self.assertEqual(tuning.select(TARGET, POLICY, [baseline, record(CONT, routes=many, signal_p95_ms=315.)]), 1)
        for fault in (dict(voice_min=.7), dict(clip_fraction=.01), dict(mel_min=.8),
                      dict(stalled=1, stall_max_ms=1.), dict(duration_delta=.11)):
            bad = record(CONT, signal_p95_ms=315., **fault)
            self.assertEqual(tuning.select(TARGET, POLICY, [record(), bad]), 0)
        flow = dict(CONT, flow_graph_frames=[32], flow_batch_size=2, flow_graph_precision="fp16")
        policy = dict(POLICY, allow_approximate=True)
        self.assertEqual(tuning.select(TARGET, policy, [record(), record(flow, signal_p95_ms=310.)]), 0)
        actual = dict(decode=MIXED, flow={"fp16/32/1/1": 2, "fp16/32/2/2": 1}, hift={"1": 4})
        self.assertEqual(tuning.select(TARGET, policy,
                                       [record(), record(flow, signal_p95_ms=310., routes=actual)]), 1)

    def test_reject_impossible_or_mixed_decode_counts(self):
        def run(hist, peak=2, chunks=4):
            routes = dict(decode=hist, flow={"fp32/0/1/1": chunks}, hift={"1": chunks})
            return tuning.select(TARGET, POLICY, [record(), record(CONT, routes=routes, peak_in_flight=peak)])
        for hist in (
                {}, None, {"2": 2}, {"prefill/2": 2}, {"replay/2": 10},
                {"prefill/1": 4, "replay/2": 10},  # no path to two live lanes
                {"prefill/2": 2, "replay/1": 12},  # first replay cannot be narrower than the new rows
                {"prefill/2": 2, "replay/1": 12, "replay/2": 1},  # one wide replay cannot cover both starts
                {**MIXED, "prefill/1": 6},         # more admissions than acoustic chunks
                {**MIXED, "join/1/1": 3},          # no fresh start for the second measurement
                {**MIXED, "replay/1": 1},          # too few replay/1 events to pair with join/1/1
                {**MIXED, "replay/1": 2, "replay/2": 1},  # insufficient replay-only steps
                {**MIXED, "replay/2": 3200},        # too many token steps
                {**MIXED, "prefill/1": False}, {**MIXED, "replay/2": .5}, {**MIXED, "join/1/1": 0}):
            with self.subTest(hist=hist):
                self.assertRaises(ValueError, run, hist)
        for key in ("1", "prefill/0", "replay/01", "replay/3", "join/1", "join/0/1", "join/1/0",
                    "join/1/2", "prefill/1/1", "active/2", 1):
            self.assertRaises(ValueError, run, {**MIXED, key: 1})
        self.assertRaises(ValueError, run, MIXED, 1)
        self.assertRaises(ValueError, run, {**MIXED, "prefill/1": 5}, 2, 6)
        plain = record(PEER)
        plain["evidence"]["routes"]["decode"] = MIXED
        self.assertRaises(ValueError, tuning.select, TARGET, POLICY, [record(), plain])

    def test_asymmetric_joins_account_for_each_width(self):
        hist = {"prefill/1": 2, "prefill/2": 2, "replay/1": 3, "replay/2": 2,
                "replay/3": 6, "join/2/1": 2}
        self.assertEqual(tuning._continuous_rows(hist, 3, 3, 6, 2), 6)
        for bad in ({**hist, "join/1/1": 2}, {**hist, "join/1/2": 1, "join/1/1": 1},
                    {"prefill/1": 6, "replay/2": 3, "replay/3": 8, "join/1/2": 2}):
            self.assertRaises(ValueError, tuning._continuous_rows, bad, 3, 3, 6, 2)
        self.assertRaises(ValueError, tuning._continuous_rows, hist, 3, 2, 6, 2)

    def test_feasible_ragged_traces_across_widths(self):
        from collections import Counter
        rng = random.Random(26)
        for width in range(2, 33):
            for repeat in (2, 3, 5):
                segments = 2 * width + rng.randrange(9)
                # Replay lengths include the final EOS step. Vary admission
                # times each round, keeping the same ragged text workload.
                lengths = [rng.randint(2, 45) for _ in range(segments)]
                hist = Counter()
                for _ in range(repeat):
                    pending, live = lengths.copy(), []
                    while pending or live:
                        c = len(live)
                        n = rng.randint(0 if c else 1, min(width - c, len(pending)))
                        if c:
                            hist[f"replay/{c}"] += 1
                        if n:
                            hist[f"prefill/{n}"] += 1
                            if c:
                                hist[f"join/{n}/{c}"] += 1
                        live = [r-1 for r in live if r > 1] + [pending.pop() for _ in range(n)]
                self.assertEqual(tuning._continuous_rows(dict(hist), width, width, 2*width*repeat, repeat),
                                 segments * repeat)

    def test_online_targets_signal_offline_targets_useful_audio(self):
        fast_start = record(PEER, signal_p95_ms=320., wall_s=3.)
        self.assertEqual(tuning.select(TARGET, POLICY, [record(), fast_start]), 1)
        self.assertEqual(tuning.select(TARGET, dict(POLICY, stream=False), [record(), fast_start]), 0)
        # Faster first bytes lose to slower speech onset. Equal scores preserve baseline.
        for peer in [record(PEER, ttfa_p95_ms=100., signal_p95_ms=401.), record(PEER)]:
            self.assertEqual(tuning.select(TARGET, POLICY, [record(), peer]), 0)
        fast = record(PEER, wall_s=1., audio_s=9., effective_s=2.)
        self.assertEqual(tuning.select(TARGET, dict(POLICY, stream=False), [record(), fast]), 0)

    def test_quality_and_stall_gates(self):
        for fault in (dict(clip_fraction=.001), dict(pause_growth_ms=121.), dict(rms_delta_db=4.),
                      dict(voice_min=.92), dict(mel_min=.84), dict(duration_delta=.11),
                      dict(stall_max_ms=1., stalled=1)):
            with self.subTest(fault=fault):
                fast = record(PEER, signal_p95_ms=301., **fault)
                self.assertEqual(tuning.select(TARGET, POLICY, [record(), fast]), 0)
        stalled = record(stall_max_ms=20., stalled=1)
        self.assertIsNone(tuning.select(TARGET, POLICY, [stalled]))
        self.assertEqual(tuning.select(TARGET, POLICY, [stalled, record(PEER)]), 1)
        self.assertIsNone(tuning.select(TARGET, POLICY, [record(clip_fraction=.01), record(PEER)]))

    def test_partial_and_broken_results(self):
        failed = dict(options=BASE, failed="warmup", attempted=0, completed=0, evidence=None)
        self.assertIsNone(tuning.select(TARGET, POLICY, [failed, record(PEER)]))
        self.assertEqual(tuning.select(TARGET, POLICY, [record(), dict(failed, options=PEER)]), 0)
        for case in (dict(record(), completed=3), dict(record(), failed="unsupported"),
                     record(effective_s=7.), record(trimmed_s=8.2), record(stalled=1), record(wall_s=0.),
                     record(signal_p95_ms=20.), record(peak_in_flight=0), record(voice_min=True),
                     record(load_ms=float("nan")), record(PEER)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                tuning.select(TARGET, POLICY, [case])

    def test_encoder_graph_needs_approval_and_observed_buckets(self):
        change = dict(profile="graph", flow_graph_frames=[32], flow_encoder_graph=True)
        self.assertRaises(ValueError, tuning.candidates, TARGET, 2, False, [change])
        for bad in (dict(change, flow_encoder_graph=1), dict(change, flow_graph_frames=[])):
            self.assertRaises(ValueError, tuning.candidates, TARGET, 2, True, [bad])
        cfg = tuning.candidates(TARGET, 2, True, [change])[1]
        policy = dict(POLICY, allow_approximate=True)
        fast = record(cfg, signal_p95_ms=320.)
        self.assertIn("unobserved_encoder_graph", tuning.rejections(fast["evidence"], policy, cfg))
        fast["evidence"]["routes"]["flow"] = {"fp32+encoder/32/1/1": 4}
        self.assertEqual(tuning.select(TARGET, policy, [record(), fast]), 1)
        fast["evidence"]["routes"]["flow"] = {"fp32/32/1/1": 4}
        self.assertRaises(ValueError, tuning.select, TARGET, policy, [record(), fast])

    def test_plan_requires_observed_graph_paths(self):
        policy = dict(POLICY, allow_approximate=True)
        cfg = dict(PEER, flow_graph_frames=[32], flow_batch_size=2, flow_graph_precision="fp16")
        dynamic = record(cfg, signal_p95_ms=320.)
        self.assertEqual(tuning.select(TARGET, policy, [record(), dynamic]), 0)
        good = dict(decode={"2": 2}, flow={"fp16/32/1/1": 2, "fp16/32/2/2": 1}, hift={"1": 4})
        fast = record(cfg, routes=good, signal_p95_ms=320.)
        self.assertEqual(tuning.select(TARGET, policy, [record(), fast]), 1)
        for paths in (dict(good, decode={"1": 4}), dict(good, flow={"fp16/32/2/2": 2}),
                      dict(good, flow={"fp16/32/1/1": 4})):
            self.assertEqual(tuning.select(TARGET, policy, [record(), record(cfg, routes=paths, signal_p95_ms=320.)]), 0)
        for bad in (None, {}, dict(good, decode={"3": 2}), dict(good, flow={"fp16/128/1/1": 4}),
                    dict(good, hift={"1": 2}), dict(good, flow={"fp32/32/2/2": 2}),
                    dict(good, decode={"2": True})):
            self.assertRaises(ValueError, tuning.select, TARGET, policy, [record(), record(cfg, routes=bad)])
        self.assertRaises(ValueError, tuning.select, TARGET, policy,
                          [record(), record(cfg, routes=good, peak_in_flight=1)])

    def test_width_selection_uses_observed_lengths_and_batch_sizes(self):
        policy = dict(POLICY, rows=4, workers=4, allow_approximate=True)
        cfg = dict(PEER, max_batch=4, fast_decode=True, flow_graph_frames=[64, 128],
                   flow_batch_size=4, flow_graph_precision="fp16", flow_encoder_graph=True)
        flow = {"fp16+encoder/64/1/1": 2, "fp16+encoder/64/2/2": 1, "fp16+encoder/128/4/4": 1}
        routes = dict(decode={"4": 2}, flow=flow, hift={"1": 8})
        obs = record(cfg, routes=routes, peak_in_flight=4)["evidence"]
        tuning._routes(obs, cfg, 8, 2)
        self.assertEqual(tuning.rejections(obs, policy, cfg), [])
        for missing in ("fp16+encoder/64/2/2", "fp16+encoder/128/4/4"):
            incomplete = {k: v for k, v in flow.items() if k != missing}
            row = dict(obs, routes=dict(routes, flow=incomplete))
            self.assertIn("unobserved_encoder_graph", tuning.rejections(row, policy, cfg))
        incorrect = dict(flow)
        incorrect["fp16+encoder/64/4/2"] = incorrect.pop("fp16+encoder/64/2/2")
        self.assertRaises(ValueError, tuning._routes, dict(obs, routes=dict(routes, flow=incorrect)), cfg, 8, 2)

    def test_calibrated_candidates_are_opt_in_and_pinned(self):
        pin = "6"*64
        for workers in (1, 2, 3, 8, 32):
            opts = tuning.candidates(TARGET, workers, True, calibration_sha256=pin)
            self.assertLessEqual(len(opts), tuning.MAX_OPTIONS)
            self.assertFalse(opts[0]["w8a8"])
            self.assertEqual(sum(o["w8a8"] for o in opts), 2)
            self.assertTrue(all(o["calibration_sha256"] == pin for o in opts if o["w8a8"]))
            # Every default quantized candidate has a matching floating control.
            for cfg in opts[-2:]:
                self.assertIn(dict(cfg, w8a8=False, calibration_sha256=None), opts[:-2])
        self.assertRaises(ValueError, tuning.candidates, CPU, 1, True, calibration_sha256=pin)
        self.assertRaises(ValueError, tuning.candidates, TARGET, 1, False, calibration_sha256=pin)
        self.assertRaises(ValueError, tuning.candidates, TARGET, 1, True, [dict(w8a8=True)])
        self.assertRaises(ValueError, tuning.candidates, TARGET, 1, True, [], calibration_sha256=pin)
        for bad in (dict(w8a8=1), dict(calibration_sha256="f"*64), dict(skip_layers=[1,1]),
                    dict(skip_layers=[1,0]), dict(skip_layers=[True]), dict(skip_layers=[24]),
                    dict(skip_layers=list(range(24))), dict(skip_layers=None)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tuning.candidates(TARGET, 1, True, [dict({"w8a8": True}, **bad)], calibration_sha256=pin)
        for bad in (dict(calibration_sha256=pin), dict(skip_layers=[0])):
            self.assertRaises(ValueError, tuning.configuration, bad, TARGET, 2, True)

    def test_w8a8_routes_and_plan_replay(self):
        from sdk import cosyvoice2
        pin = "5"*64
        cfg = tuning.candidates(TARGET, 2, True, [dict(w8a8=True, skip_layers=[7, 8])],
                                calibration_sha256=pin)[1]
        policy = dict(POLICY, allow_approximate=True)
        fast = record(cfg, signal_p95_ms=310.)
        self.assertRaises(ValueError, tuning.select, TARGET, policy, [record(), fast])
        layers = [i for i in range(24) if i not in (7, 8)]
        witness = dict(layers=layers, projections=88, calibration_sha256=pin)
        fast["evidence"]["routes"]["w8a8"] = witness
        self.assertEqual(tuning.select(TARGET, policy, [record(), fast]), 1)
        for wrong in (dict(layers=layers[1:]), dict(layers=[False, *layers[1:]]), dict(projections=88.),
                      dict(projections=96), dict(calibration_sha256="1"*64), dict(path="x")):
            bad = deepcopy(fast)
            bad["evidence"]["routes"]["w8a8"].update(wrong)
            self.assertRaises(ValueError, tuning.select, TARGET, policy, [record(), bad])
        changed = deepcopy(fast)
        changed["options"]["calibration_sha256"] = changed["evidence"]["routes"]["w8a8"]["calibration_sha256"] = "2"*64
        self.assertRaises(ValueError, tuning.select, TARGET, policy, [record(), fast, changed])
        bad = deepcopy(fast)
        bad["evidence"]["voice_min"] = .4
        self.assertEqual(tuning.select(TARGET, policy, [record(), bad]), 0)
        plan = tuning.make_plan(INV, TARGET, policy, [record(), fast])
        class ReachedEngine(Exception):
            pass
        def engine(inv, **kw):
            self.assertEqual(kw["calibration"], "my-external-file")
            self.assertEqual({k: kw[k] for k in cfg}, cfg)
            raise ReachedEngine
        stubs = {"models.cosyvoice2.engine": SimpleNamespace(Engine=engine),
                 "models.cosyvoice2.frontend": SimpleNamespace(Prompt=None),
                 "models.cosyvoice2.weights": SimpleNamespace(load_speakers=lambda _: {})}
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, stubs), \
                patch.object(tuning, "target_for", return_value=TARGET), \
                patch.object(cosyvoice2, "inspect_model", return_value=INV):
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan))
            args = dict(tuning=path, device="npu:0", tuning_sha256=sha256(path.read_bytes()).hexdigest(),
                        calibration="my-external-file")
            self.assertRaises(ReachedEngine, cosyvoice2.CosyVoice2, tmp, **args)
            self.assertRaises(ReachedEngine, cosyvoice2.CosyVoice2, tmp, **dict(args, tuning_sha256=None,
                                                                                calibration_sha256=pin))
            for bad in (dict(calibration=None), dict(calibration_sha256="0"*64), dict(skip_layers=[7,8]),
                        dict(tuning_sha256=None), dict(w8a8=True)):
                self.assertRaises(ValueError, cosyvoice2.CosyVoice2, tmp, **dict(args, **bad))

    def test_integrity_and_binding(self):
        with TemporaryDirectory() as tmp, patch.object(tuning, "target_for", return_value=TARGET) as resolve:
            path = Path(tmp) / "plan.json"
            original = tuning.make_plan(INV, TARGET, POLICY, [record(), record(PEER, signal_p95_ms=310.)])
            def write(data):
                path.write_text(json.dumps(data))
            def load(**kw):
                return tuning.load_tuning(path, INV, device="npu:0", **kw)
            write(original)
            identity = sha256(path.read_bytes()).hexdigest()
            self.assertEqual(load(sha256=identity), PEER)
            self.assertEqual(set(load()), set(tuning.DEFAULTS) | {"profile"})
            self.assertRaises(ValueError, load, sha256="f"*64)
            write(dict(original, selected=0))
            self.assertRaises(ValueError, load)
            # Even with a recomputed checksum, do not load an unmeasured profile
            # or a plan whose winner no longer satisfies its own limits.
            for key in ("mismatch", "limits", "winner", "option", "report", "quality", "index"):
                data = deepcopy(original)
                if key == "mismatch":
                    data["model_id"] = "other"
                elif key == "limits":
                    data["policy"]["limits"]["max_ttfa_ms"] = 2.
                elif key == "winner":
                    data["selected"] = 0
                elif key == "option":
                    data["results"][1]["options"]["load_trt"] = True
                elif key == "report":
                    data["results"][1]["completed"] = 1
                elif key == "quality":
                    data["quality_approved"] = True
                else:
                    data["selected"] = True
                data.pop("digest")
                data["digest"] = fingerprint(data)
                write(data)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    load()
            write(original)
            for change in (dict(precision="fp16"), dict(device="npu:1"), dict(hardware="1"*64),
                           dict(runtime="2"*64)):
                resolve.return_value = dict(TARGET, **change)
                self.assertRaises(ValueError, load)
            path.write_text('{"selected":0,"selected":1}')
            self.assertRaises(ValueError, load)
            path.write_bytes(b"x" * (257 << 10))
            self.assertRaises(ValueError, load)
            link = path.with_name("link")
            link.symlink_to(path)
            self.assertRaises(ValueError, tuning.read_regular, link, 1 << 20)

    def test_request_preflight(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "requests.jsonl"
            for lines in ([], [dict(REQUEST, seed=None)], [dict(REQUEST, stream=None)],
                          [REQUEST, dict(REQUEST, stream=True)], [dict(REQUEST, arbitrary=1)],
                          [REQUEST] * 65):
                file.write_text("".join(json.dumps(row) + "\n" for row in lines))
                self.assertRaises(ValueError, tool._requests, file)
            file.write_text(json.dumps(REQUEST))
            self.assertEqual(tool._requests(file)[0]["text"], REQUEST["text"])

    def test_v10_revalidates_continuous_evidence_on_load(self):
        original = tuning.make_plan(INV, TARGET, POLICY, [record(), record(CONT, signal_p95_ms=310.)])
        self.assertEqual(original["schema"], "cv2-tuning-v10")
        with TemporaryDirectory() as tmp, patch.object(tuning, "target_for", return_value=TARGET):
            path = Path(tmp) / "plan.json"
            def load(data):
                data.pop("digest")
                data["digest"] = fingerprint(data)
                path.write_text(json.dumps(data))
                return tuning.load_tuning(path, INV, device=TARGET["device"],
                                          sha256=sha256(path.read_bytes()).hexdigest())
            self.assertEqual(load(deepcopy(original)), CONT)
            for mutate in (
                    lambda p: p.update(schema="cv2-tuning-v3"),
                    lambda p: p.update(schema="cv2-tuning-v4"),
                    lambda p: p.update(schema="cv2-tuning-v5"),
                    lambda p: p["results"][1]["options"].pop("continuous"),
                    lambda p: p["results"][1]["options"].update(continuous=1),
                    lambda p: p["results"][1]["options"].update(continuous=False),
                    lambda p: p["results"][1]["evidence"]["routes"]["decode"].pop("join/1/1"),
                    lambda p: p["results"][1]["evidence"]["routes"]["decode"].pop("replay/2"),
                    lambda p: p["results"][1]["evidence"].update(voice_min=.5)):
                changed = deepcopy(original)
                mutate(changed)
                self.assertRaises(ValueError, load, changed)

    def test_sdk_applies_the_checked_plan_before_allocating(self):
        from sdk import cosyvoice2, open_cosyvoice2

        class ReachedEngine(Exception):
            pass

        def engine(inv, **kwargs):
            self.assertIs(inv, INV)
            self.assertEqual({key: kwargs[key] for key in expected}, expected)
            raise ReachedEngine

        stubs = {"models.cosyvoice2.engine": SimpleNamespace(Engine=engine),
                 "models.cosyvoice2.frontend": SimpleNamespace(Prompt=None),
                 "models.cosyvoice2.weights": SimpleNamespace(load_speakers=lambda _: {})}
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, stubs), \
                patch.object(tuning, "target_for", return_value=TARGET), \
                patch.object(cosyvoice2, "inspect_model", return_value=INV):
            path = Path(tmp) / "plan.json"
            for expected in (PEER, CONT):
                plan = tuning.make_plan(INV, TARGET, POLICY, [record(), record(expected, signal_p95_ms=310.)])
                path.write_text(json.dumps(plan))
                args = dict(device=TARGET["device"], precision="bf16", tuning=path,
                            tuning_sha256=sha256(path.read_bytes()).hexdigest())
                self.assertRaises(ReachedEngine, open_cosyvoice2, tmp, **args)
            for change in (dict(max_batch=2), dict(first_hop=12), dict(profile="eager"),
                           dict(w8a8=True), dict(continuous=True), dict(tuning=None), dict(tuning_sha256="0"*64)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    open_cosyvoice2(tmp, **dict(args, **change))
            no_winner = tuning.make_plan(INV, TARGET, POLICY, [record(voice_min=.5)])
            self.assertIsNone(no_winner["selected"])
            path.write_text(json.dumps(no_winner))
            self.assertRaises(ValueError, open_cosyvoice2, tmp, **dict(args, tuning_sha256=None))


class Simulated:
    def __init__(self, *args, **kwargs):
        self.model = SimpleNamespace(frontend=SimpleNamespace(speaker=None))
        self.ref = SimpleNamespace(model_id=INV.model_id, device="cpu", precision="fp32")
        self.plan = SimpleNamespace(profile="eager")
        self.closed, self.calls = False, 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.closed = True

    def execution_counts(self, *, reset=False):
        if reset:
            self.warm = self.calls
            return {}
        n = self.calls - self.warm
        return {"decode": {"1": n}, "flow": {"fp32/0/1/1": n}, "hift": {"1": n}}

    def synthesize(self, **request):
        self.calls += 1
        yield pcm()


class Pipeline(unittest.TestCase):
    def test_playback_including_failures(self):
        trial, data = tool._synthesize(Simulated(), {}, POLICY)
        self.assertEqual((trial.metrics["audio_s"], len(data)), (.25, 12000))
        for bad in (b"", pcm(0), pcm()[:-1], pcm(n=500), b"x"):
            model = Simulated()
            def generate():
                yield bad
            model.synthesize = generate
            self.assertRaises(tool.InvalidAudio, tool._synthesize, model, {}, POLICY)

    def test_abort_and_close(self):
        engine = Simulated()
        def broken(**request):
            yield pcm()
            raise TimeoutError("private backend information")
        engine.synthesize = broken
        result = tool._run(lambda _: engine, [REQUEST, REQUEST], POLICY, BASE, [], None)
        self.assertEqual(result["failed"], "timeout")
        self.assertTrue(engine.closed)
        self.assertNotIn("private", json.dumps(result))
        def unsupported(_):
            raise Unsupported("not present")
        result = tool._run(unsupported, [REQUEST, REQUEST], POLICY, PEER, [], None)
        self.assertEqual(result["failed"], "unsupported")

    def test_count_attempted_for_failing_batch(self):
        engine = Simulated()
        def selective(**request):
            engine.calls += 1
            yield pcm()
            if request["seed"] == 10 and engine.calls > 2:
                raise RuntimeError("private model error")
        engine.synthesize = selective
        rows = [REQUEST, dict(REQUEST, seed=10)]
        result = tool._run(lambda _: engine, rows, dict(POLICY, workers=1), BASE, [], None)
        self.assertEqual(result["failed"], "inference")
        self.assertEqual((result["attempted"], result["completed"]), (2, 1))
        self.assertIsNone(result["evidence"])
        self.assertTrue(engine.closed)

    def test_no_selection_for_total_silence(self):
        engine = Simulated()
        def zero(**request):
            yield pcm(0)
        engine.synthesize = zero
        result = tool._run(lambda _: engine, [REQUEST, REQUEST], POLICY, BASE, [], None)
        self.assertEqual(result["failed"], "invalid_audio")
        plan = tuning.make_plan(INV, TARGET, POLICY, [result])
        self.assertIsNone(plan["selected"])
        self.assertFalse(plan["quality_approved"])
        self.assertTrue(engine.closed)

    def test_cli_privacy_roundtrip_and_no_overwrite(self):
        class Pattern:
            def __matmul__(self, other):
                return 1.
        metrics = dict(audio_s=.25, active_s=.25, trimmed_s=.25, voice=[1., .1], content=Pattern(),
                       rms=.1, clip_fraction=0., leading_ms=0., trailing_ms=0., pause_ms=0.)
        engine = Simulated()
        fake = [patch.object(tool, "inspect_model", return_value=INV),
                patch.object(tool, "target_for", return_value=CPU),
                patch.object(tuning, "target_for", return_value=CPU),
                patch.object(tool, "_voices", return_value="a"*64),
                patch.object(tool, "_features", return_value=metrics),
                patch.object(tool, "CosyVoice2", return_value=engine)]
        for patcher in fake:
            patcher.start()
            self.addCleanup(patcher.stop)
        stream = io.StringIO()
        with TemporaryDirectory() as tmp, redirect_stdout(stream), redirect_stderr(stream):
            src, dest = Path(tmp) / "in.jsonl", Path(tmp) / "plan"
            src.write_text(json.dumps(REQUEST))
            argv = ["--model-dir", str(Path(tmp)/"model"), "--requests", str(src), "--output", str(dest)]
            self.assertEqual(tool.main(argv), 0)
            self.assertEqual(engine.calls, 3)
            self.assertTrue(engine.closed)
            self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
            value = dest.read_text()
            self.assertEqual(tuning.load_tuning(dest, INV, device="cpu")["profile"], "eager")
            self.assertEqual(tool.main(argv), 2)
            self.assertEqual(dest.read_text(), value)
            for sensitive in (str(tmp), REQUEST["text"], REQUEST["voice"]):
                self.assertNotIn(sensitive, value + stream.getvalue())

    def test_order_sampling_is_bounded_repeatable_and_uses_only_offline_requests(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.jsonl"
            first = dict(REQUEST, text="Hi.", voice="a", seed=10)
            second = dict(REQUEST, text="Please bring the parcel to the driver outside Accra.", voice="b", seed=None)
            rows = [first]*12 + [dict(first, stream=True), second]
            raw = b"bad\n" + b"x"*65537 + b"\n" + b"".join(json.dumps(x).encode()+b"\n" for x in rows)
            path.write_bytes(raw)
            picked = tool.sample_orders(path, 4)
            self.assertEqual(len(picked), 4)
            self.assertEqual({x["voice"] for x in picked}, {"a", "b"})
            self.assertTrue(all(not x["stream"] and type(x["seed"]) is int for x in picked))
            self.assertEqual(picked, tool.sample_orders(path, 4))
            self.assertEqual(tool.sample_orders(path, 4, voice="a"), [first]*4)
            self.assertEqual(path.read_bytes(), raw)
            self.assertRaisesRegex(ValueError, "no eligible", tool.sample_orders, path, 8, voice="missing")

    def test_optional_cpu_features(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required")
        from models.cosyvoice2 import engine, llm
        self.assertEqual(tuning._MAX_REPLAYS_PER_SEGMENT, engine.SEGMENT_LIMIT * llm.SPEECH_LIMIT)
        inv = SimpleNamespace(path=lambda name: Path("local") / name)
        with patch("models.cosyvoice2.frontend.SpeakerEncoder") as ctor:
            encoder = tool._speaker(inv, "a" * 64)
            ctor.assert_not_called()
            encoder("first")
            encoder("second")
            ctor.assert_called_once_with(Path("local/campplus.onnx"), trusted_sha256="a" * 64)
            self.assertEqual(ctor.return_value.call_count, 2)
        ref = tool._features(pcm(), lambda buf: [1., 0.])
        same = tool._paired(ref, ref)
        self.assertGreater(same["mel"], .999)
        self.assertEqual(same["duration"], 0.)
        other = tool._features(pcm() + pcm(0) + pcm(), lambda buf: [0., 1.])
        pair = tool._paired(ref, other)
        self.assertEqual(pair["voice"], 0.)
        self.assertGreater(pair["pause"], 200.)
        self.assertLess(other["active_s"], other["trimmed_s"])
        self.assertRaises(tool.InvalidAudio, tool._features, pcm(0), lambda buf: [])
        self.assertEqual(tuning.target_for("cpu")["precision"], "fp32")
        self.assertRaises(tuning.TuningError, tuning.target_for, "cpu", graph_reference=True)

    def test_optional_against_file_inspection(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required")
        import wave
        from evaluation.tts_quality import waveform
        # Check an incomplete final window and a hard-clipped sample.
        signal = pcm(0, 960) + pcm(n=3840) + pcm(0, 2400) + pcm(n=4800) + b"\xff\x7f" + pcm(0, 731)
        stats = tool._features(signal, lambda buf: [1.])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                wav.writeframes(signal)
            expected = waveform(path)
        for key in ("audio_s", "clip_fraction", "rms", "leading_ms", "pause_ms", "trailing_ms"):
            self.assertAlmostEqual(stats[key], expected[key])
        self.assertGreater(stats["clip_fraction"], 0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
