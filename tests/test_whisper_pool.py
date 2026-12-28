"""Local TCP fixtures. No hardware claims and no launch of an actual model."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_online_replay_general as fixture
import test_online_quality as transcripts
import probe_whisper_pool as pool
from benchmarks import transport
from online_owner_fixture import make_manifest, make_owner


class TestOwners(unittest.TestCase):
    def prepare(self, count=2, change=False, routing="lane", width=4, *, close=False):
        cases = []
        for _ in range(count):
            owner=fixture.Replay()
            owner.setUp()
            self.addCleanup(owner.doCleanups)
            if width != 4:
                owner.ctx, owner.one, owner.sim = make_owner(owner.root / "batch", "online", width)
            owner.sim.transform=transcripts.transform(False)
            cases.append(owner)
        if change:
            cases[-1].sim.transform=transcripts.transform(True)
        root=cases[0].root
        data=root/"audio"
        data.mkdir()
        # Standard-library tests exercise the real clock but are not latency
        # benchmarks. Leave ~1 s per fixture reply on a contended build host.
        inputs=make_manifest(data,(15401,15700,15975))
        ctx,one,sim=make_owner(root/"ref","offline",1)
        sim.transform=transcripts.transform(False)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(fixture.offline(ctx,one,[inputs],time.monotonic_ns()),0)
        args=SimpleNamespace(routing=routing,manifest=inputs, reference=ctx.run, device="cpu", expect_id=ctx.key, clients=8,
                             owner=[case.ctx.run for case in cases], audio_seconds=1, window_seconds=1,
                             deadline_ms=1000, arrival_seed=29, stop=True, output=root/"trial",
                             recorded_stage=fixture.ROOT)
        with ExitStack() as stack:
            owners = [stack.enter_context(case.live()) for case in cases]
            if close:
                stack.enter_context(fixture.close_successful_replies(*(o["ports"][1] for o in owners)))
            result=pool.run(args)
        args.replay=args.output
        args.output=root/"review"
        return result,args

    def test_lost_reuse_is_still_a_failure_with_two_owners(self):
        for route in ("lane", "least-active"):
            with self.subTest(route=route):
                measured, args = self.prepare(routing=route, close=True)
                self.assertFalse(measured["matches_all_checks"])
                self.assertEqual(measured["total"]["errors"]["connection_lost"], 4)
                self.assertEqual(measured["total"]["failure_timing"]["server_verified"], 4)
                self.assertEqual(measured, pool.review(args))
                path = args.replay / "events.jsonl"
                events = [json.loads(line) for line in path.read_bytes().splitlines()]
                closed = [row for row in events if row["error"] == "connection_lost"]
                self.assertTrue(all(pool.client.closed_reply(e) and e["signature"] is None for e in closed))
                self.assertEqual(sum(pool.load(o / "exit.json")["calls"] for o in args.owner),
                                 measured["total"]["successful"] + len(closed))
                for i, change in enumerate((dict(reused=True), dict(failure_verified=False),
                                            dict(changed=False), dict(signature="1"*64), dict(status=422))):
                    original = closed[0].copy()
                    closed[0].update(change)
                    path.write_bytes(b"".join(pool.canonical(e)+b"\n" for e in events))
                    args.output = args.output.parent / f"bad-close-{i}"
                    with self.assertRaises(ValueError):
                        pool.review(args)
                    closed[0].clear()
                    closed[0].update(original)

    def test_two_real_listeners_per_owner(self):
        passed,a=self.prepare()
        self.assertTrue(passed["matches_all_checks"])
        self.assertEqual(passed,pool.review(a))
        self.assertFalse(passed["capacity_claim"])
        self.assertEqual(sum(part["counts"]["planned"] for part in passed["owners"]),passed["total"]["planned"])
        self.assertTrue(all(v["planned"]>0 for owner in passed["owners"] for v in owner["listeners"]))
        self.assertEqual(pool.load(a.replay/"plan.json")["owner_by_lane"],[0,0,1,1,0,0,1,1])
        raw=(a.replay/"events.jsonl").read_bytes()
        self.assertNotIn(b"replay-",raw)
        self.assertTrue(all(s.encode() not in raw for s in transcripts.SERIAL))
        for key,value in (("owner_index",1),("signature","f"*64),("due_ms",0),("changed",True),
                          ("ordinal",17),("on_time",False)):
            a.output=a.output.parent/("bad-"+key)
            items=[json.loads(line) for line in raw.splitlines()]
            if key=="owner_index":
                value=1-items[0][key]
            items[0][key]=value
            (a.replay/"events.jsonl").write_bytes(b"".join(pool.canonical(row)+b"\n" for row in items))
            with self.assertRaises(ValueError):
                pool.review(a)
        (a.replay/"events.jsonl").write_bytes(raw)
        for key,value in (("clients",4),("arrival_seed",18),("owner",a.owner[::-1]),("owner",a.owner*2)):
            with self.assertRaises(ValueError):
                pool.review(SimpleNamespace(**{**vars(a), key:value}))
        original = (a.replay/"summary.json").read_bytes()
        for key in ("free_text", "frontend"):
            wrong = json.loads(original)
            wrong["owners"][0]["execution"][key] = "refuse unknown fields"
            (a.replay/"summary.json").write_bytes(pool.canonical(wrong))
            with self.assertRaises(ValueError):
                pool.review(a)
            self.assertFalse(a.output.exists())
        (a.replay/"summary.json").write_bytes(original)
        wrong=pool.load(a.replay/"summary.json")
        wrong["owners"][0]["execution"]["physical_widths"]={"1":1}
        (a.replay/"summary.json").write_bytes(pool.canonical(wrong))
        with self.assertRaises(ValueError):
            pool.review(a)

    def test_two_preverified_connections_and_replay_all_decisions(self):
        schedules=[]
        verify=pool.client.health
        for policy in ("paired-lane","least-active"):
            checks={}
            def count(conn,*args):
                before=conn.sock
                verify(conn,*args)
                if not conn.auto_open:
                    self.assertIsNotNone(before)
                    self.assertIs(conn.sock,before)
                    checks[conn]=checks.get(conn,0)+1
            with self.subTest(policy=policy), patch.object(transport,"_PAIR_INTERVAL",.7), \
                    patch.object(pool.client,"health",count):
                measured,args=self.prepare(routing=policy)
                self.assertEqual(measured,pool.review(args))
                # Both sockets, including the unused standby, on every lane.
                self.assertEqual(len(checks),16)
                schedules.append(sorted(checks.values()))
                self.assertEqual(measured["total"]["successful"],16)  # eight complete lanes plus eight tails
                plan=pool.load(args.replay/"plan.json")
                self.assertEqual((plan["routing"],plan["connections_per_lane"]),(policy,2))
                args.routing="lane"
                args.output=args.output.parent/"bad-policy"
                with self.assertRaises(ValueError):
                    pool.review(args)
        self.assertEqual(schedules[0],schedules[1])

    def test_no_fallback_when_standby_socket_changes(self):
        seen=[]
        class Socket:
            def close(self):
                pass
        def check(conn):
            seen.append(conn.port)
            if conn.sock is None or conn.port==2:
                conn.sock=Socket()
        def unexpected(*args):
            self.fail("must not send or reroute after a failed recheck")
        with self.assertRaisesRegex(ValueError,"during health check"):
            transport.drive([((1,2),[(126,0)])],check,unexpected,
                            iter([0.,200.]).__next__,"threads",dispatch=unexpected)
        self.assertEqual(seen,[1,2,1,2])

    def test_live_load_is_causal_and_finishes_release_owners(self):
        plan=dict(owner_by_lane=[0,0,1,1],routing="least-active")
        items=[dict(lane=k)for k in range(4)]
        r=pool.Router(["a","b"],plan,items)
        for i in range(4):
            target,sent=r.start(i,0,lambda:i+1)
            items[i]["sent_ms"]=sent*1000
        self.assertEqual([e["owner_index"]for e in items],[0,1,1,0])
        for i in [0,2,3,1]:
            self.assertIn(r.finish(i,0,lambda:i+5)[0],("a","b"))
            items[i]["end_ms"]=(i+5)*1000
        self.assertEqual(r.active,[0,0])
        pool.check_routes(plan,items)
        for key,wrong in (("owner_index",False),("owner_index",0),("sent_ms",1000),
                          ("end_ms",0),("end_ms",None)):
            altered=[dict(row)for row in items]
            altered[1][key]=wrong
            with self.subTest(key=key,wrong=wrong),self.assertRaises(ValueError):
                pool.check_routes(plan,altered)

    def test_waiting_pcm_breaks_ties_from_prior_sends_only(self):
        # Index order differs from send order. At the first 2:2 tie the oldest
        # jobs have the opposite size ranking to the estimated waiting jobs.
        class Event(dict):
            def __getitem__(self, key):
                if key == "samples" and "sent_ms" not in self:
                    raise AssertionError("read current or future input length")
                return super().__getitem__(key)

        plan = dict(owner_by_lane=[0,0,1,1,0,0,1,1], routing=pool.WAITING_PCM)
        for other, expected in ((25,1), (50,0), (100,0)):
            items = [Event(lane=k, samples=n) for k,n in enumerate((50,2000,750,100,22,10,80,other))]
            router = pool.Router(["a","b"], plan, items)
            clock = iter(range(1,30)).__next__

            def send(i, target):
                selected, tick = router.start(i, 0, clock)
                self.assertEqual(selected, target)
                items[i]["sent_ms"] = tick

            def finish(i):
                _, items[i]["end_ms"] = router.finish(i, 0, clock)

            for i,target in ((3,1), (1,0), (2,1), (0,0), (6,0), (7,1)):
                send(i,target)
            # Two non-head replies return first. Remove the exact slots.
            finish(6)
            finish(2)
            send(4,expected)
            for i in (4,0,3,1,7):
                finish(i)
            items[5].update(sent_ms=None, end_ms=None)
            self.assertEqual((router.active, router.open), ([0,0], {}))
            pool.check_routes(plan,items)
            with self.assertRaises(ValueError):
                pool.check_routes(dict(plan, routing="least-active"),items)
            for i,key,value in ((6,"owner_index",1), (2,"samples",40), (1,"samples",True),
                                (0,"end_ms",1), (5,"owner_index",1)):
                altered=[dict(r)for r in items]
                altered[i][key]=value
                with self.subTest(i=i,key=key,value=value), self.assertRaises(ValueError):
                    pool.check_routes(plan,altered)

    def test_waiting_pcm_socket_replay_requires_width_one(self):
        with self.assertRaisesRegex(ValueError,"width-one"):
            self.prepare(routing=pool.WAITING_PCM)
        measured,args=self.prepare(routing=pool.WAITING_PCM,width=1)
        self.assertEqual(measured,pool.review(args))
        self.assertEqual(measured["total"]["successful"],16)
        self.assertFalse(measured["capacity_claim"])
        args.routing="least-active"
        args.output=args.output.parent/"wrong-routing"
        with self.assertRaises(ValueError):
            pool.review(args)

    def test_stop_remaining_dedicated_owner_after_bad_first_shutdown(self):
        actual = pool.client.drain
        stopped = []
        def fail_after_drain(*args, **kw):
            res = actual(*args, **kw)
            stopped.append(args[0])
            if len(stopped) == 1:
                raise ValueError("first failed")
            return res
        with patch.object(pool.client,"drain",side_effect=fail_after_drain):
            with self.assertRaisesRegex(ValueError,"lifecycle checks"):
                self.prepare()
        self.assertEqual(len(set(stopped)), 2)
        self.assertTrue(all((p/"exit.json").is_file() for p in stopped))

    def test_identical_output_does_not_permit_a_different_reference(self):
        _, a = self.prepare()
        for width, repeats in [(1,1), (2,1), (1,2)]:
            ctx,one,sim=make_owner(a.reference.parent/f"other-{width}-{repeats}","offline",width)
            sim.transform=transcripts.transform(False)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(fixture.offline(ctx,one,[a.manifest]*repeats,time.monotonic_ns()),0)
            with self.assertRaises(ValueError):
                pool.review(SimpleNamespace(**{**vars(a),"reference":ctx.run}))

    def test_independently_verified_changed_replies_do_not_pass(self):
        result,a=self.prepare(change=True)
        self.assertFalse(result["matches_all_checks"])
        self.assertEqual(result["changed"],result["owners"][1]["counts"]["successful"])
        self.assertEqual(result,pool.review(a))

    def test_single_owner_and_cli_recheck(self):
        result,a=self.prepare(count=1)
        self.assertTrue(result["matches_all_checks"])
        cmd=[sys.executable,"-IBS",fixture.ROOT/"tools/probe_whisper_pool.py","review"]
        for k in ("device","expect_id","manifest","reference","clients","audio_seconds",
                  "window_seconds","deadline_ms","arrival_seed","replay","output"):
            cmd.extend(("--"+k.replace("_","-"),str(getattr(a,k))))
        cmd+=["--owner",a.owner[0]]
        proc=subprocess.run(cmd,capture_output=True,timeout=30)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["passed"])
        self.assertNotEqual(subprocess.run(cmd,capture_output=True,timeout=30).returncode,0)


if __name__=="__main__":
    unittest.main(verbosity=2)
