"""Host-side C288 callback lifecycle with synthetic tokens. No model or device."""
import gc
import json
from pathlib import Path
import sys
from time import process_time_ns
from types import SimpleNamespace as NS
import unittest
import weakref

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True)
    del sys.argv[index:index+2]
APP = ROOT / "app"
LIVE = APP / "live812"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP),
                str(LIVE), str(LIVE / "c288/engine/b2_serve")]
from first_visible import BatchTrace, Events
from local_http import Job
from ready import Completed


class Tokenizer:
    """An incomplete first byte is not visible until the following token."""
    calls = 0

    def decode(self, tokens, *, skip_special_tokens):
        self.calls += 1
        return bytes(tokens).decode("utf-8", errors="replace")

    def id_to_token(self, token):
        return "<|en|>"


class Engine:
    eos = 256
    original = False
    args = NS(decoder_mode="graph")
    vocab = {"<|startoftranscript|>":1, "<|en|>":2, "<|transcribe|>":3, "<|notimestamps|>":4}

    def __init__(self, arm="stage"):
        self.tok = Tokenizer()
        self.pipe18 = NS(arm783=arm)

    def infer(self, batch):
        c = Events(self, [0], self._visible_callbacks[:2])
        c.append([0],[[65],[self.eos]])
        if c.flow790:
            c.flush790()
        return [dict(auto_language=False, prompt=[1,2,3,4], language_token="<|en|>",
                     eos=True, text="A", tokens=[65])], {}


ADAPTIVE = NS(AdaptiveBackend=Engine, AdaptiveStep=NS(_visible_installed=True))


def lifecycle(engine, size):
    # A complete production trace creates two closures over this batch.
    job = Job("demo","en",bytes(size),0.,1.)
    trace = BatchTrace(ADAPTIVE,0.,1)
    trace.infer(engine,[job],None)
    return weakref.ref(job)


def retained(n):
    previous = gc.isenabled()
    gc.disable()
    try:
        engine = Engine()
        jobs = [lifecycle(engine,128000) for _ in range(n)]
        return sum(ref() is not None for ref in jobs)
    finally:
        if previous:
            gc.enable()
        gc.collect()


class Callbacks(unittest.TestCase):
    @unittest.skipUnless(sys.implementation.name=="cpython","checks immediate release under reference counting")
    def test_no_batch_cycle_retains_pcm_until_gc(self):
        self.assertEqual(retained(100), 0)

    def test_single_step_terminal_uses_one_decode(self):
        for arm in ("stage","flow","plain"):
            engine = Engine(arm)
            lifecycle(engine,2)
            self.assertFalse(hasattr(engine,"_visible_callbacks"))
            self.assertEqual(engine.tok.calls, 1)

    def test_compaction_and_split_utf8_keep_the_original_row(self):
        for arm in ("stage","flow","plain"):
            first,final = [],[]
            engine = Engine(arm)
            batch = [NS() for _ in range(3)]
            engine._visible_callbacks = (None,None,None,batch)
            c = Events(engine,[2,0,1],(lambda *v:first.append(v),lambda *v:final.append(v)))
            def step(owners, tokens):
                flags = c.append(owners,[tokens])
                if c.flow790:
                    c.flush790()
                return flags
            self.assertEqual(step([0,1,2],[65,195,67]), [False]*3)
            self.assertEqual(step([0,1,2],[256,169,68]), [True,False,False])
            self.assertEqual(step([2,1],[69,256]), [False,True])
            self.assertEqual(step([2],[256]), [True])
            self.assertEqual(first, [(2,"A",1),(1,"C",1),(0,"é",2)])
            self.assertEqual(final, [(2,"A",1),(0,"é",2),(1,"CDE",3)])
            self.assertEqual([item.tokens9 for item in batch],[(195,169),(67,68,69),(65,)])

    def test_earlier_callback_contract_preserved(self):
        events = []
        c = Completed(2,256,[1,0],lambda *v:events.append(v))
        self.assertEqual(c.append([0,1],[[3,4],[256,5]]), [True,False])
        self.assertEqual(c.append([0,1],[[256,256]]), [True,True])
        self.assertEqual(events,[(1,(3,)),(0,(4,5))])

    def test_no_first_event_for_incomplete_terminal_codepoint(self):
        engine = Engine()
        engine._visible_callbacks = (None,None,None,(NS(),))
        first, final = [], []
        c = Events(engine,[0],(lambda *v:first.append(v),lambda *v:final.append(v)))
        c.append([0], [[195],[256]])
        c.flush790()
        self.assertEqual(first,[])
        self.assertEqual(final,[(0,"�",1)])

    def test_exception_releases_engine_for_next_request(self):
        engine = Engine()
        def abort(*args):
            raise RuntimeError("intentional callback error")
        trace = BatchTrace(ADAPTIVE,0.,1)
        with self.assertRaisesRegex(RuntimeError, "intentional callback error"):
            trace.infer(engine,[Job("demo","en",b"\x00\x00",0.,1.)],abort)
        self.assertFalse(hasattr(engine,"_visible_callbacks"))
        lifecycle(engine,2)


def profile(n):
    if not 1<=n<=1_000_000:
        raise ValueError("choose 1..1000000 batches")
    held = retained(100)
    engine = Engine()
    for _ in range(500):
        lifecycle(engine,2)
    gc.collect()
    engine.tok.calls=0
    before = gc.get_stats()
    started = process_time_ns()
    for _ in range(n):
        lifecycle(engine,2)
    elapsed = (process_time_ns()-started)/1e9
    after = gc.get_stats()
    print(json.dumps(dict(simulated=True, batches=n, held_pcm_without_gc=held,
                          decode_calls=engine.tok.calls, cpu_seconds=elapsed,
                          collections=[a["collections"]-b["collections"]
                                       for a,b in zip(after,before,strict=True)])))


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--profile":
        profile(int(sys.argv[2]))
    else:
        unittest.main(verbosity=2)
