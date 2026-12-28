"""CPU ordering test for the real wide16 -> one-row owner loop, with simulated streams."""
from collections import defaultdict
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_post803 as trial
from test_render_latency import load

base = trial.base
path = HERE.parents[2] / "app" / trial.DECODER
sys.path.insert(0, str(path.parent))


def decode(module):
    log, pending, delivered = [], [], []

    class Host:
        def copy_(self, ids, non_blocking=False):
            if non_blocking:
                log.append("post"+str(len(ids)))
                pending.append((self,list(ids)))
            else:
                log.append("blocking"+str(len(ids)))
                self.values = list(ids)

        def tolist(self):
            assert not pending
            return self.values

    def sync():
        log.append("sync")
        host,ids = pending.pop()
        host.values = ids

    class Step:
        def __init__(self,n):
            self.b,self.p,self.stats,self.tokens = n,4,defaultdict(int),[]
            self.host1,self.id1 = Host(),[1]*n
            self.graph = self.graph19 = NS(replay=self.replay)
        def replay(self):
            log.append("graph"+str(self.b))
            self.id1[:] = [0]*8+[2] if self.b==9 else [0]
        def run(self,*args): raise AssertionError("unexpected fallback")

    mod = NS(AdaptiveStep=Step,shrink=lambda flags,targets:(1,[8],[0]) if sum(flags)==8 else (9,[],[]))
    module.install(mod)
    root,child = Step(9),Step(1)
    root.child = lambda hs,n:child
    root.transition = lambda *args:[8]
    root.targets = (1,)
    root.prefill = root.prepare_graphs = lambda *args:None
    root.a = NS(placement="fifo",decoder_mode="graph",max_tokens=12)
    cube = dict(wide22=dict(eligible=[0]*17,replays=[0]*17),candidate=0,q21=dict(replays=[0]*9))
    meta = defaultdict(int)
    pipe = NS(arm783="stage",mode="fast",front=NS(lead801=NS(claim=lambda *args:None)),
              meta=meta,max_live=4,pending=None,offer=lambda *args:log.append("offer"))
    jobs = [NS(w10=True,cube19=True,wide22=True,fast9=True,state19=3,draft9=(),pcm=b"00",
               steps10=0,steps22=0) for _ in range(9)]
    prompts = [(1,2,3,4)]*9
    def final(i,text,n):
        log.append("reply")
        delivered.append((i,jobs[i].tokens9))
    root.engine = NS(eos=0,lengths=[2]*9,pipe18=pipe,_wide22=range(9,17),
                     _visible_callbacks=(lambda *args:None,final,prompts,jobs),
                     host=dict(cube19=cube,w8gemv10=dict(runtime_replays=0)),
                     tok=NS(decode=lambda ids,**kw:str(ids)),
                     acc=NS(current_stream=lambda:NS(synchronize=sync)))
    root.run(None,prompts)
    return delivered,log,meta


class Readback(unittest.TestCase):
    def test_order_and_compaction(self):
        old = path.read_bytes()
        new = base.once(old.decode(),*trial.EDITS[0]).encode()
        self.assertEqual((base.digest(old),base.digest(new)),(trial.BEFORE,trial.AFTER))
        reference,_,_ = decode(load(path,old))
        delivered,log,meta = decode(load(path,new))
        self.assertEqual(delivered,reference)
        self.assertEqual(delivered,[(i,(1,)) for i in range(8)]+[(8,(1,2))])
        self.assertEqual(log,["blocking9","graph9","post9","sync","graph1","post1"]+
                         ["reply"]*8+["offer","sync","reply"])
        self.assertEqual((meta["poll19"],meta["post803"],meta["post803_batches"]),(3,2,1))

    def test_receipt(self):
        pair = trial.render()
        lib = load(HERE / base.HELPER,pair[base.HELPER])
        self.assertEqual(lib.POST803,trial.VARIANT)
        self.assertIn(base.digest(pair[base.HELPER]).encode(),pair[base.SERVICE])
        self.assertNotIn(base.QUEUE.encode(),pair[base.HELPER])
        report = dict(over18=dict(poll19=3,post803=2,post803_batches=1),stats=dict(batches=1))
        self.assertEqual(lib.post803_record(report)["incremental"],2)
        report["over18"]["post803"] = 1
        with self.assertRaisesRegex(lib.Invalid,"incomplete_post803"):
            lib.post803_record(report)


if __name__ == "__main__":
    unittest.main()
