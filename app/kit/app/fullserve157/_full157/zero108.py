from .engine33 import InspectSlot
class LaterZero(InspectSlot):
    def _record(self,body):
        acc=self.engine.acc
        name={"npu":"NPUGraph","cuda":"CUDAGraph"}.get(self.device.type)
        if not name or not hasattr(acc,name):raise RuntimeError("device graph API unavailable")
        graph=getattr(acc,name)()
        self.engine.sync()
        if self.stream is None:self.stream=acc.Stream()
        self.stream.wait_stream(acc.current_stream())
        with acc.stream(self.stream):
            for _ in range(3 if self.live==self.p+1 else 0):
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

