"""CPU checks for the RC3 age36 option. Pass --app for full private-copy checks."""
import argparse
from collections import deque
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_latency as render
import native_short144_b3 as original
import test_native_short144_b3 as baseline_tests
import trace_age36 as trace

ORIGIN = None
EXPECTED = {
    render.HELPER: "f3b5dd074f6195b7c8a98f57cea4d56797a17728e559128086028fb8b27c92b3",
    render.SERVICE: "6cb224d3402d9db9567805deb3d2458f13db37fca507e1c1f8451d095ee6ff44",
}


def load(path, raw):
    spec = importlib.util.spec_from_file_location("_test_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


class Delivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = render.render()
        cls.lib = load(HERE / render.HELPER, cls.files[render.HELPER])

    def test_rc3_only_baseline_unchanged(self):
        lib = self.lib
        self.assertEqual({k: render.digest(v) for k,v in self.files.items()}, EXPECTED)
        self.assertEqual(set(lib.VARIANTS) - set(original.VARIANTS), {render.VARIANT})
        for variant in original.VARIANTS:
            self.assertEqual(lib.recipe(lib.RC21, variant), original.recipe(original.RC21, variant))
        for variant in original.BUILTIN_APPS:
            self.assertEqual(lib.recipe(lib.BUILTIN_PIPE, variant), original.recipe(original.BUILTIN_PIPE, variant))
        with self.assertRaisesRegex(lib.Invalid, "variant_unavailable"):
            lib.recipe(lib.RC21, render.VARIANT)
        with self.assertRaisesRegex(lib.Invalid, "wrong_direct_release"):
            lib.identify(lib.RC21.app, lib.BUILTIN_PIPE.validation, lib.BUILTIN_PIPE.direct)
        with self.assertRaisesRegex(ValueError, "unexpected source context"):
            render.once("abcabc","abc","123")

    def test_paired_service_and_no_implicit_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name, raw in self.files.items():
                (out / name).write_bytes(raw)
            srv = load(out / render.SERVICE, self.files[render.SERVICE])
            self.assertEqual(srv.helper().AGE36, render.VARIANT)
            args = ["--registered","dir","--expect-id","lv3-"+"0"*64,"--calibration","cal","--run","out"]
            self.assertEqual(srv.parse(args).variant, "pipe20-vec40")
            self.assertEqual(srv.parse(args + ["--variant",render.VARIANT]).variant, render.VARIANT)
            (out / render.HELPER).write_bytes((HERE / render.HELPER).read_bytes())
            with self.assertRaisesRegex(ValueError, "matching native"):
                srv.helper()

    def test_immutable_build_material(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / render.HELPER).write_bytes(self.files[render.HELPER])
            with patch.object(render, "HERE", p), self.assertRaisesRegex(ValueError, "unreviewed"):
                render.render()
            with self.assertRaisesRegex(ValueError, "unreviewed DirectKit"), redirect_stdout(io.StringIO()):
                render.main(p / render.HELPER, p / "dest")
            self.assertFalse((p / "dest").exists())

    def test_activity_proof(self):
        def check(**changes):
            meta = dict(age36=[1,2,1], primed=4, taken=4, rows=40)
            meta.update(changes)
            return self.lib.age36_record(dict(stats=dict(batches=6), over18=meta))
        self.assertEqual(check()["advanced"], 4)
        self.assertEqual(check(age36=[0,0,0],primed=0,taken=0,rows=0)["advanced"], 0)
        for bad in (dict(age36=None),dict(age36=[0,0]),dict(age36=[True,2,1]),
                    dict(age36=[1,-1,1]),dict(age36=[1,2,2]),dict(rows=39),
                    dict(rows=65),dict(taken=3),dict(taken=7,primed=7)):
            with self.subTest(bad=bad), self.assertRaisesRegex(self.lib.Invalid, "wrong_age36"):
                check(**bad)

    def test_preserves_wide_graph_checks(self):
        # Reuse the original synthetic 109-slot report and corruptions. Only
        # the new counter block and name differ from the wide recipe.
        verify = self.lib.verify_kernel
        def with_activity(report,variant,build):
            report["over18"].update(age36=[1,0,0],primed=1,taken=1,rows=9)
            return verify(report,variant,build)
        with patch.object(baseline_tests,"tool",self.lib), patch.object(baseline_tests,"WIDE",render.VARIANT), \
                patch.object(self.lib,"verify_kernel",with_activity):
            baseline_tests.Recipes("test_wide_replays").test_wide_replays()

    def test_private_copy(self):
        if ORIGIN is None:
            self.skipTest("pass --app PATH to check the RC3 source application")
        lib = self.lib
        base = lib.BUILTIN_PIPE
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp).resolve() / "app"
            lib.stage_app(ORIGIN, app, base)
            before = lib.verify_copy(ORIGIN, base.app, base.sources)
            report = lib.configure_variant(app, render.VARIANT, base)
            self.assertEqual(set(report["files"]), {"live812/settings812.json",render.QUEUE,lib.LIVE_MANIFEST,
                                                    "release.json","SHA256SUMS"})
            self.assertEqual(report["app_sha256"], render.APP)
            self.assertEqual(lib.sha(app / render.QUEUE), render.AFTER)
            self.assertEqual(lib.verify_copy(ORIGIN, base.app, base.sources), before)
            (app / render.QUEUE).write_bytes((ORIGIN / render.QUEUE).read_bytes())
            with self.assertRaisesRegex(lib.Invalid, "source_file_mismatch"):
                lib.verify_copy(app, render.APP, render.SOURCES)


class Scheduling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = HERE.parents[2] / "app" / render.QUEUE
        raw = path.read_bytes()
        if render.digest(raw) != render.BEFORE:
            raise ValueError("unexpected RC3 scheduling source")
        cls.old = load(path, raw)
        for before,after in render.EDITS:
            raw = render.once(raw, before.encode(), after.encode())
        if render.digest(raw) != render.AFTER:
            raise ValueError("scheduling edit mismatch")
        cls.new = load(path, raw)

    def trial(self, n=9, *, t=.036, source=12, live=4, arm="stage", old=False, ready=True,
              stop=False, expired=False, mixed=False, active=True, step=1):
        mod = self.old if old else self.new
        submitted = []
        jobs = [SimpleNamespace(start=0., deadline=1., over18="fast") for _ in range(n)]
        if expired:
            jobs[-1].deadline = t
        if mixed:
            jobs[-1].over18 = "plain"
        ctrl = SimpleNamespace(gate=Lock(), queue=deque(jobs), stop=Event(), batch_index=3,
                               dequeue_limit776=lambda:16)
        if stop:
            ctrl.stop.set()
        front = SimpleNamespace(ready=lambda items: ready, ctrl=SimpleNamespace(switch793="W"))
        def prime(items, full, root):
            self.assertFalse(ctrl.gate.locked())
            submitted.append((items, full, root))
            return "sent"
        front.prime = prime
        lead = SimpleNamespace(active={(source,n)} if active and source != n else set())
        engine = SimpleNamespace()
        with patch.object(mod,"Front18", return_value=front), patch.object(mod, "Lead801", return_value=lead), \
                patch.dict(mod.os.environ, {"ASR812_FALLBACK":"0"}, clear=True), patch.object(mod, "now", return_value=t):
            queue = mod.Queue18(ctrl, engine, list(range(1,17)))
            queue.mode,queue.arm783,queue.full,queue.allow_one = "fast",arm,True,True
            queue.offer(step,source,live)
            if submitted:
                # Reentering with a pending reservation cannot claim a second prefix.
                queue.offer(step,source,live)
                self.assertEqual(len(submitted), 1)
                claimed = submitted[0][0]
                self.assertEqual(len(claimed), min(16,n))
                self.assertTrue(all(a is b for a,b in zip(claimed,jobs)))
                self.assertEqual(list(ctrl.queue), jobs[len(claimed):])
                taken,stamp,detail = queue.take()
                self.assertIs(taken, claimed)
                self.assertEqual(stamp,t)
                self.assertTrue(detail["dual"])
                self.assertIsNone(queue.pending)
            else:
                self.assertEqual(len(ctrl.queue),len(jobs))
                self.assertTrue(all(a is b for a,b in zip(ctrl.queue,jobs)))
                self.assertIsNone(queue.pending)
        return len(submitted),queue.meta

    def test_only_disjoint_aged_prefix(self):
        for n in (9,10,11):
            for live in (2,3,4):
                with self.subTest(n=n,live=live):
                    self.assertEqual(self.trial(n,live=live,old=True)[0],0)
                    sent,meta = self.trial(n,live=live)
                    self.assertEqual(sent,1)
                    self.assertEqual(meta["age36"],[int(n==w) for w in (9,10,11)])
                    self.assertEqual((meta["primed"],meta["rows"]),(1,n))
                    for reject in (dict(t=.035999),dict(source=n),dict(active=False)):
                        self.assertEqual(self.trial(n,live=live,**reject)[0],0)

    def test_no_unrelated_policy_changes(self):
        for arm in ("stage","flow"):
            for n in (0,3,4,8,9,10,11,12,15,16,19):
                for live in (1,2,4):
                    if arm=="stage" and 9<=n<=11 and live>1:
                        continue
                    with self.subTest(arm=arm,n=n,live=live):
                        ref = self.trial(n,arm=arm,live=live,old=True)
                        sent,meta = self.trial(n,arm=arm,live=live)
                        self.assertEqual(meta.pop("age36"), [0,0,0])
                        self.assertEqual((sent,meta),ref)

    def test_rollbacks_and_nonready(self):
        for reject in (dict(ready=False),dict(mixed=True),dict(expired=True),
                       dict(stop=True),dict(step=0),dict(live=5)):
            with self.subTest(reject=reject):
                sent,meta = self.trial(**reject)
                self.assertEqual((sent,meta["age36"],meta["primed"]),(0,[0,0,0],0))


class Trace(unittest.TestCase):
    def setUp(self):
        events = trace.schedule([48000], 2, 30, 7)
        pin = render.digest(json.dumps(events,ensure_ascii=False,sort_keys=True).encode())
        self.plan = dict(plan_id="p", clips=[dict(samples=48000)],
                         workload=dict(lanes=2,seconds=30,seed=7,planned=len(events),schedule_sha256=pin,
                                       first_ms=120,final_ms=200))
        self.lines = []
        for i,(due,*_) in enumerate(events):
            row = dict(i=i,sent_s=due,end_s=due+.12,error=None,reused=True,queue_ms=40.,owner_ms=79.,
                       lead_ms=0.,send_lag_ms=0.,io_ms=1.,graph_width=1,encoder_rows=1,batch_id=i+1,
                       prefetched=False)
            self.lines.append(json.dumps(row).encode()+b"\n")
        self.result = dict(plan_id="p",schedule_sha256=pin,trace_sha256=hashlib.sha256(b"".join(self.lines)).hexdigest(),
                           requests=len(events),drained=True,kernel_verified=True,variant=render.VARIANT,
                           age36=dict(prefetched=0,prefetched_rows=0,widths=[9,10,11],counts=[0,0,0],advanced=0))

    def test_exact_threshold_and_partial_export(self):
        summary = trace.inspect(self.plan,self.lines,self.result)
        self.assertFalse(summary["redacted"])
        self.assertEqual(summary["worst_first_side_window_ms"],120.)
        self.assertEqual(summary["late_first"],{"n":0})
        self.assertEqual(summary["late_finals"],0)
        self.assertTrue(trace.inspect(self.plan,self.lines)["redacted"])

    def test_malformed_input_and_missing_activity_evidence(self):
        for fields in (dict(i=1),dict(error="failure"),dict(reused=False),dict(lead_ms=10.),
                       dict(graph_width=2),dict(owner_ms=78.)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                lines = self.lines.copy()
                lines[0] = json.dumps(dict(json.loads(lines[0]),**fields)).encode()
                trace.inspect(self.plan,lines)
        with self.assertRaises(ValueError):
            trace.inspect(self.plan,self.lines[:-1])
        with self.assertRaisesRegex(ValueError,"invalid short input"):
            trace.inspect(dict(self.plan,clips=[dict(samples=0)]),self.lines)
        with self.assertRaisesRegex(ValueError,"trace digest"):
            trace.inspect(self.plan,self.lines,dict(self.result,trace_sha256="changed"))
        with self.assertRaisesRegex(ValueError,"unsubstantiated"):
            self.result["age36"].update(counts=[1,0,0],advanced=1)
            trace.inspect(self.plan,self.lines,self.result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app",type=Path)
    args,extra = parser.parse_known_args()
    if args.app:
        ORIGIN = args.app.resolve(strict=True)
    unittest.main(argv=[sys.argv[0],*extra])
