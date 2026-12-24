"""Prefix-shaped graphs with an explicit, preselected graph count budget.
No graph is shared between sequence lengths. Beyond the budget use the same LiveSlot operators eagerly.
"""
from time import perf_counter
from .shared32 import old
from .live32 import LiveSlot


class PositionSlot(LiveSlot):
    def __init__(self,engine,hs,prefix_len,budget):
        super().__init__(engine,hs,prefix_len)
        if type(budget) is not int or not 0<=budget<=engine.args.max_tokens-1:
            raise ValueError("invalid graph count budget")
        self.budget=budget
        self.bank={}
        self.stats.update(graph_budget=budget,direct_steps=0)

    def observe(self,x):
        if self.engine.scores is not None:self.engine.scores.append(x.detach().clone())

    def prefill(self,hs,prompts):
        x=super().prefill(hs,prompts)
        self.observe(x)
        return x

    def _record(self,body):
        acc=self.engine.acc
        name={"npu":"NPUGraph","cuda":"CUDAGraph"}.get(self.device.type)
        if not name or not hasattr(acc,name):raise RuntimeError("device graph API unavailable")
        graph=getattr(acc,name)()
        self.engine.sync()
        if self.stream is None:self.stream=acc.Stream()
        self.stream.wait_stream(acc.current_stream())
        with acc.stream(self.stream):
            for _ in range(3):
                self._restore()
                body()
            self._restore()
        acc.current_stream().wait_stream(self.stream)
        self.engine.sync()
        with acc.graph(graph,stream=self.stream):
            output=body()
        self.engine.sync()
        def replay():
            graph.replay()
            return output
        return replay

    def _restore(self):
        # Warmup can overwrite the current write slot, never the preceding live prefix.
        self.input.copy_(self._seed[0])
        self.done.copy_(self._seed[1])
        self.pos.copy_(self._seed[2])

    def compile_current(self):
        start=perf_counter()
        self._seed=(self.input.clone(),self.done.clone(),self.pos.clone())
        try:
            # Same pinned one-token code. The only variable shape is closed over at recording time.
            replay=self._record(lambda:old.FixedStep.step(self))
            self._restore()
            self.engine.sync()
            self.bank[self.live]=replay
            self.stats["captures"]+=1
            self.stats["capture_ms"]+=1000*(perf_counter()-start)
        finally:
            del self._seed

    def step(self):
        self.live+=1
        if not self.p<self.live<=self.length:raise RuntimeError("invalid self-attention length")
        self.seen.append(self.live)
        if self.live<=self.p+self.budget:
            if self.live not in self.bank:self.compile_current()
            scores=self.bank[self.live]()
            self.stats["replays"]+=1
        else:
            scores=old.FixedStep.step(self)
            self.stats["direct_steps"]+=1
        self.observe(scores)
        return scores
