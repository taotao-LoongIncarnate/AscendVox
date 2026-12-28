"""No device, weights or audio dependencies. Exercise the SDK measurement contract."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT / "tools"))
from measure_whisper_stream import audit, materialize
from models.whisper.shape import emit, identity
from models.whisper.search import TokenLimitError
from whisper_eval.sdk_stream import Observer, Settings, plan_for, replay, review

CFG = Settings("projected", "cpu", "float32", "wer", "acoustic", packet_ms=200,
               preview_ms=200, gap_ms=200)
REF = [["red", "box"], ["blue"]]
CLIPS = [[12800, 2, 6], [12800, 1, 4]]


def plan(cfg):
    return plan_for(cfg, CLIPS, "en", "wsp-" + "a"*64, "b"*64, "c"*64)


def segment(i, start, end, text):
    terms = text.split()
    starts = [start+(end-start)*j//len(terms) for j in range(len(terms)+1)]
    ws = [NS(start=a/16000, end=b/16000, word=" "+w)
          for a, b, w in zip(starts, starts[1:], terms)]
    return NS(id=i, start=start/16000, end=end/16000, text=" "+text, words=ws)


class Clock:
    def __init__(self):
        self.t = 900_000_000
        self.waits = 0

    def now(self):
        return self.t

    def wait(self, seconds):
        self.t += round(seconds * 1e9) + 100_000
        self.waits += 1


class Fixture:
    """The two displayed utterances share an adjacent repeated word."""
    pending_limit_samples = 32000
    pending_samples = 0
    preview_exhaustions = 0

    def __init__(self, clock, cost=10, failure=None):
        self.clock, self.cost, self.failure = clock, cost, failure
        self.samples = self.index = self.preview_rounds = 0
        self.previous = []

    def feed(self, chunk, *, start_sample, allow_preview=True):
        if start_sample != self.samples:
            raise ValueError("incorrect offset")
        self.samples += len(chunk) // 2
        self.index += 1
        self.clock.t += self.cost * 1_000_000
        n, i = self.samples, self.index
        pre, done = [], []
        if i < 5:
            text = ("red", "red box", "reed box", "red box")[i-1]
            if i == 3 and self.failure == "empty_preview":
                text = None
            if text:
                pre.append(segment(1, 0, n, text))
        elif i == 5:
            done.append(segment(1, 0, 12800, "red" if self.failure == "boundary" else "red box"))
        elif self.failure != "lost":
            text = "box" if i == 6 else "box bleu" if i == 7 else "box blue"
            pre.append(segment(2, 16000, n, text))
        if i == 3 and self.failure == "engine":
            raise RuntimeError("message containing the private text")
        if i == 3 and self.failure == "eos":
            raise TokenLimitError("no EOS")
        if i == 3 and self.failure == "budget":
            self.preview_exhaustions += 1
            pre = self.previous
        if i == 6 and self.failure == "clock":
            pre[0].start = .1
        if not allow_preview and not done:
            pre = self.previous
        elif allow_preview and not done:
            self.preview_rounds += 1
        self.previous = pre
        return NS(samples=n, preview=pre, committed=done, final=False)

    def flush(self, *, end_sample):
        self.clock.t += self.cost * 1_000_000
        rows = [] if self.failure == "lost" else [segment(2, 16000, end_sample, "box blue")]
        return NS(samples=self.samples, preview=[], committed=rows, final=True)


def capture(cfg=CFG, **kwargs):
    clock = Clock()
    events, scores = replay(cfg, CLIPS, Fixture(clock, **kwargs), bytes(28800*2), REF, lambda: None,
                            now=clock.now, wait=clock.wait)
    return events, scores, clock


class Trial(unittest.TestCase):
    def test_projected_arrivals_stability_revision_and_edits(self):
        events, scores, clock = capture()
        self.assertEqual(clock.waits, 0)
        result = review(plan(CFG), events, scores)
        self.assertTrue(result["within_requested_limits"])
        self.assertEqual(result["successful_calls"], 10)
        self.assertEqual(result["queue_ms"]["max"], 10.)
        self.assertEqual(result["per_clip_ms"],
                         dict(first_visible=[210., 210.], stable_word=[810., 210.],
                              stable_char=[210., 210.], first_commit=[1010., 820.],
                              last_commit_from_end=[210., 20.]))
        stats = result["quality"]["words"]
        self.assertEqual((stats["reference"], stats["hypothesis"], stats["insertions"]), (3, 4, 1))
        self.assertAlmostEqual(stats["error_percent"], 100/3)
        self.assertEqual(result["revisions"]["words"]["any_revision_turns"], 2)
        self.assertEqual(result["boundaries"]["repeat_candidates"]["words"]["boundaries"], 1)
        self.assertFalse(review(plan(replace(CFG, max_error_percent=5.)), events, scores)["within_requested_limits"])
        self.assertFalse(review(plan(replace(CFG, max_first_ms=209)), events, scores)["within_requested_limits"])
        for token in ("red", "blue", "box", "bleu", "reed"):
            self.assertNotIn('"' + token + '"', json.dumps([events, scores, result]))

    def test_revisions_after_an_initial_commit_only_count_replaceable_suffixes(self):
        clips = [[9600, 2, 7]]
        trial = plan_for(CFG, clips, "en", "wsp-" + "a"*64, "b"*64, "c"*64)
        observer = Observer([0], [9600])
        events = []
        steps = [
            ([segment(1, 0, 3200, "red")], []),
            ([], [segment(2, 3200, 6400, "lime")]),
            ([], [segment(2, 3200, 9600, "blue")]),
            ([segment(2, 3200, 9600, "blue")], []),
        ]
        for j, (rows, pre) in enumerate(steps):
            length = min((j+1)*3200, 9600)
            reply = NS(samples=length, committed=rows, preview=pre, final=j==3)
            commits, views = observer.record(reply, length, j==3)
            events.append(dict(samples=length, flush=j==3, start_ns=length*62500,
                               service_ns=0, commits=commits, views=views, pending=j*3200 if pre else 0,
                               fresh=bool(pre), exhausted=False, error=None))
        result = review(trial, events, observer.quality([["red", "blue"]]))
        self.assertEqual(result["revisions"]["words"]["preview_turns"], 0)
        for unit, size in (("words", 1), ("chars", 4)):
            self.assertEqual(result["revisions"][unit]["all_displays"],
                             dict(preview_turns=1, any_revision_turns=1,
                                  replaceable_units=2*size, erased_units=size, erased_percent=50.))
        self.assertEqual(result["per_clip_ms"]["stable_word"], [200.])
        self.assertEqual(result["boundaries"]["clips_across_segments"], 1)

    def test_prefix_statistics_match_complete_synthetic_display_history(self):
        # Keep actual synthetic screens here as an independent oracle. The
        # ordinary evidence path must reconstruct the result without them.
        from random import Random
        rng = Random(30)
        for n in range(3, 27):
            observer = Observer([0], [3200*n])
            text, screens, events = [], [], []
            index = cursor = 0
            for j in range(1, n+2):
                end = min(j, n) * 3200
                final = j == n+1
                commit = final or j < n and rng.random() < .25
                suffix = [rng.choice(("ab", "abc", "abb", "bb", "cb"))
                          for _ in range(rng.randint(int(commit), 4))]
                before = list(text)
                rows = [segment(index+1, cursor, end, " ".join(suffix))] if suffix else []
                if commit:
                    index += 1
                    text.extend(suffix)
                    cursor = end
                screens.append((before + suffix, before, commit, end / 16))
                update = NS(samples=end, final=final, committed=rows if commit else [],
                            preview=[] if commit else rows)
                commits, views = observer.record(update, end, final)
                events.append(dict(samples=end, flush=final, start_ns=end*62500, service_ns=0,
                                   commits=commits, views=views, pending=end-cursor, fresh=not commit,
                                   exhausted=False, error=None))
            clips = [[3200*n, len(text), len("".join(text))]]
            trial = plan_for(CFG, clips, "en", "wsp-" + "a"*64, "b"*64, "c"*64)
            result = review(trial, events, observer.quality([text]))
            for name, unit, encode in (("words", "stable_word", tuple), ("chars", "stable_char", "".join)):
                history = [(encode(s), encode(b), c, t) for s, b, c, t in screens]
                stable = next(t for i, (_, _, _, t) in enumerate(history)
                              if all(s[:1] == encode(text)[:1] for s, *_ in history[i:]))
                self.assertEqual(result["per_clip_ms"][unit], [stable])
                removed = exposed = 0
                for (old, *_), (new, prefix, commit, _) in zip(history, history[1:]):
                    if old != new or commit:
                        exposed += len(old)-len(prefix)
                        removed += min(k for k in range(len(old)+1) if old[:len(old)-k] == new[:len(old)-k])
                actual = result["revisions"][name]["all_displays"]
                self.assertEqual((actual["replaceable_units"], actual["erased_units"]), (exposed, removed))

    def test_timing_misattribution_is_separate_from_continuous_errors(self):
        events, scores, _ = capture(failure="boundary")
        result = review(plan(CFG), events, scores)["quality"]
        for name in ("words", "chars"):
            self.assertEqual(result[name]["continuous_errors"], 0)
            self.assertGreater(result[name]["boundary_excess_errors"], 0)
        self.assertEqual(result["words"]["errors"], 2)
        scores["continuous"][0] = 3
        with self.assertRaisesRegex(ValueError, "continuous"):
            review(plan(CFG), events, scores)

    def test_realtime_wait_and_retraction(self):
        cfg = replace(CFG, clock="realtime")
        events, scores, clock = capture(cfg, failure="empty_preview")
        self.assertEqual(clock.waits, 9)
        result = review(plan(cfg), events, scores)
        self.assertEqual(result["per_clip_ms"]["stable_char"][0], 810.1)
        self.assertEqual(result["latency_ms"]["first_visible"]["max"], 210.1)

    def test_preview_limit_is_admission_time_only_and_final_text_survives(self):
        cfg = replace(CFG, preview_queue_ms=100)
        events, scores, _ = capture(cfg, cost=240)
        result = review(plan(cfg), events, scores)
        self.assertEqual(result["packets_with_previews_disabled"], 6)
        self.assertEqual(result["preview_rounds"], 3)
        self.assertEqual(result["quality"], review(plan(CFG), *capture()[:2])["quality"])
        events[5]["fresh"] = True
        with self.assertRaisesRegex(ValueError, "impossible preview"):
            review(plan(cfg), events, scores)

    def test_unfinished_preview_count_requires_explicit_token_budget(self):
        cfg = replace(CFG, max_preview_tokens=40)
        events, scores, _ = capture(cfg, failure="budget")
        result = review(plan(cfg), events, scores)
        self.assertEqual(result["preview_exhaustions"], 1)
        self.assertEqual(result["successful_calls"], result["planned_calls"])
        self.assertEqual(result["per_clip_ms"]["stable_word"][0], 210.)
        with self.assertRaisesRegex(ValueError, "preview exhaustion"):
            review(plan(CFG), events, scores)

    def test_empty_turn_counts_as_complete_deletion(self):
        events, scores, _ = capture(failure="lost")
        result = review(plan(CFG), events, scores)
        self.assertEqual(result["clips_with_commits"], 1)
        self.assertEqual(result["quality"]["words"]["deletions"], 1)
        self.assertIsNone(result["per_clip_ms"]["stable_word"][1])
        self.assertFalse(result["within_requested_limits"])

    def test_overload_never_receives_success_only_credit(self):
        for mode in ("projected", "realtime"):
            cfg = replace(CFG, clock=mode, queue_limit_ms=250)
            events, scores, _ = capture(cfg, cost=400)
            result = review(plan(cfg), events, scores)
            self.assertEqual(result["error"], "queue_limit")
            self.assertEqual(result["successful_calls"], 2)
            self.assertEqual(result["planned_calls"], 10)
            self.assertEqual(result["accepted_samples"], 6400)
            self.assertEqual(result["max_waiting_packets"], 2)
            self.assertFalse(result["within_requested_limits"])
            self.assertIsNone(result["quality"])
            with self.assertRaises(ValueError):
                review(plan(cfg), events, [])

    def test_inference_failure_and_invalid_timeline_are_distinct(self):
        for key, msg in (("engine", "inference"), ("clock", "invalid_update"), ("eos", "token_limit")):
            events, scores, _ = capture(failure=key)
            result = review(plan(CFG), events, scores)
            self.assertEqual(result["error"], msg)
            self.assertNotIn("private", json.dumps(events))
            self.assertIsNone(result["quality"])

    def test_tampering_missing_tail_reordered_time_and_inconsistent_edits(self):
        original, counts, _ = capture()
        for error in ("clock", "samples", "missing", "retract", "views", "score", "quality", "id", "extra"):
            events, scores = deepcopy(original), deepcopy(counts)
            if error == "clock":
                events[4]["start_ns"] += 1
            if error == "samples":
                events[0]["samples"] += 1
            if error == "missing":
                events.pop()
            if error == "retract":
                events[6]["views"].append([0, [0, 0, 0], [0, 0, 0]])
            if error == "views":
                events[-1]["views"] = []
            if error == "score":
                scores["clips"][1][0][1] = 2
            if error == "quality":
                scores["clips"].pop()
            if error == "id":
                events[-1]["commits"][0][0] += 1
            if error == "extra":
                events[0]["hypothesis"] = "red"
            with self.subTest(error=error), self.assertRaises(ValueError):
                review(plan(CFG), events, scores)

    def test_local_manifest_and_strict_review(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            wav = folder / "local.wav"
            with wave.open(str(wav), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes(640))
            manifest, refs = folder / "order", folder / "refs"
            row = dict(request_id="item", language="en", path=wav.name)
            manifest.write_text(json.dumps(row))
            refs.write_text(json.dumps(dict(request_id="item", reference="red box")))
            pcm, clips, lang, _, _ = materialize(manifest, refs, CFG)
            self.assertEqual((len(pcm), clips, lang), (640, [[320, 2, 6]], "en"))
            manifest.write_text(json.dumps(dict(row, path="../missing.wav")))
            with self.assertRaises(ValueError):
                materialize(manifest, refs, CFG)
            manifest.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, request_id="two")))
            with self.assertRaises(ValueError):
                materialize(manifest, refs, CFG)

            p = plan(CFG)
            events, scores, _ = capture()
            binding = dict(model_id=p["model_id"], device="cpu", dtype="float32", vad=None,
                           cache_key="d"*64, probe_sha256="e"*64, tool_sha256="f"*64)
            emit(folder / "plan.json", p)
            emit(folder / "trace.json", dict(plan_sha256=identity(p), binding=binding, events=events, scores=scores))
            self.assertEqual(audit(folder, publish=True), audit(folder))
            (folder / "report.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "report changed"):
                audit(folder)

    def test_preserve_integer_nanoseconds_and_audit_old_python_sums(self):
        from whisper_eval.sdk_stream import LEGACY, legacy_totals
        p = plan(CFG)
        events, scores, _ = capture()
        end = 0
        for e, ns in zip(events, [100000, 100000, 100000, 300000] + [0]*(len(events)-4), strict=True):
            e["start_ns"] = max(e["samples"]*62500, end)
            e["service_ns"] = ns
            end = e["start_ns"] + ns
        self.assertEqual(legacy_totals(events), (.6000000000000001, .6))
        self.assertEqual(review(p, events, scores)["cumulative_service_ms"], .6)
        binding = dict(model_id=p["model_id"], device="cpu", dtype="float32", vad=None,
                       cache_key="d"*64, probe_sha256="e"*64, tool_sha256="f"*64)
        for old in (False, True):
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                if old:
                    p["schema"] = LEGACY
                trace = dict(plan_sha256=identity(p), binding=binding, events=events, scores=scores)
                report = dict(review(p, events, scores), plan_sha256=identity(p), trace_sha256=identity(trace))
                emit(folder / "plan.json", p)
                emit(folder / "trace.json", trace)
                for value in (.6, .6000000000000001, .6000000000000002):
                    report["cumulative_service_ms"] = value
                    (folder / "report.json").write_text(json.dumps(report))
                    if value == .6 or (old and value == .6000000000000001):
                        self.assertEqual(audit(folder), report)
                    else:
                        with self.assertRaisesRegex(ValueError, "report changed"):
                            audit(folder)

    def test_malformed_private_data_stays_out_of_cli_errors(self):
        import subprocess
        with tempfile.TemporaryDirectory(prefix="private-fixture-") as tmp:
            base = Path(tmp)
            (base / "model.json").write_text("{}")
            (base / "references").write_text('{"request_id":"private-id","reference":"private-transcript"}')
            (base / "order").write_text('{"request_id":"private-id","language":"en","path":"private.wav"}')
            (base / "plan.json").write_text('{"private-transcript":')
            tool = [sys.executable, "-B", "-S", str(ROOT / "tools/measure_whisper_stream.py")]
            trial = ["run", "--manifest", str(base / "order"), "--references", str(base / "references"),
                     "--registered", tmp, "--expect-id", "wsp-"+"f"*64, "--device", "cpu", "--metric", "wer",
                     "--clock", "projected", "--output", str(base / "results")]
            for args, phase in ((trial, "inputs"), (["review", "--output", tmp], "review")):
                run = subprocess.run(tool+args, capture_output=True, timeout=10, text=True)
                self.assertEqual((run.returncode, run.stdout), (2, ""))
                self.assertEqual(json.loads(run.stderr)["phase"], phase)
                self.assertNotIn("private", run.stderr.lower())
                self.assertFalse((base / "results").exists())

    def test_quality_size_limit_cannot_be_used_to_hide_a_small_trial(self):
        observer = Observer([0], [1000])
        observer.fixed = [["x" * 3000]]
        self.assertEqual(observer.quality([["y" * 3000]]), {"error": "alignment_limit"})
        events, _, _ = capture()
        with self.assertRaisesRegex(ValueError, "incomplete lexical counts"):
            review(plan(CFG), events, {"error": "alignment_limit"})

    def test_unsafe_settings_rejected_before_execution(self):
        for kwargs in (dict(device="910B3"), dict(device="auto"), dict(clock="live"),
                       dict(preview_ms=1), dict(window_ms=400), dict(packet_ms=0),
                       dict(beam_size=True), dict(preview_queue_ms=5001), dict(queue_limit_ms=None), dict(max_error_percent=float("nan"))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(CFG, **kwargs)
        with self.assertRaises(ValueError):
            replace(CFG, vad="silero").options("en", None)
        with self.assertRaises(ValueError):
            CFG.options("en", "unused")


if __name__ == "__main__":
    unittest.main(verbosity=2)
