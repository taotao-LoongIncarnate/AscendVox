"""Bounded, owner-local Ascend graph capture and replay."""
from collections import OrderedDict
from threading import Lock

import torch

_CAPTURE = Lock()


class GraphPool:
    """The owning session serializes replay, use and eviction on one stream."""
    def __init__(self, owner, capacity):
        self.owner = owner
        self.capacity = capacity
        self.slots = OrderedDict()

    def run(self, owner, stage, key, fn, args, counts, *, skip_prefix=0):
        """Skip only inputs unchanged since the immediately preceding replay.

        The consuming decode loop holds the owner's lock. It resets this
        optimization before every recording batch and every streaming chunk.
        On a miss all buffers are always initialized, including on eviction.
        """
        if self.owner is not owner or self.owner is None:
            raise RuntimeError("graph belongs to another model or has been released")
        if skip_prefix and (stage != "decoder" or skip_prefix != 3 or len(args) <= 3):
            raise ValueError("only the transducer has immutable within-loop inputs")
        shape = tuple((tuple(v.shape), v.dtype, v.device) for v in args)
        signature = (stage, key, shape)
        if signature not in self.slots:
            skip_prefix = 0
            if len(self.slots) == self.capacity:
                _, old = self.slots.popitem(last=False)
                torch.npu.synchronize()
                old[0].reset()
                counts["graph_evictions"] += 1
            with _CAPTURE:
                static = tuple(v.contiguous().clone() for v in args)
                stream = torch.npu.Stream(device=args[0].device)
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream):
                    for _ in range(2):
                        reference = fn(*static)
                    stream.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        outputs = fn(*static)
                    graph.replay()
                    stream.synchronize()
                    if not all(torch.equal(x, y) for x, y in zip(reference, outputs, strict=True)):
                        graph.reset()
                        raise RuntimeError(f"{stage} graph output differs from warmup")
                self.slots[signature] = (graph, static, outputs, fn)
                counts[stage + "_captures"] += 1
                counts[stage + "_warmups"] += 2
        graph, static, outputs, _ = self.slots[signature]
        self.slots.move_to_end(signature)
        for slot, value in zip(static[skip_prefix:], args[skip_prefix:], strict=True):
            slot.copy_(value)
        counts[stage + "_input_copies"] += len(args) - skip_prefix
        counts[stage + "_input_bytes"] += sum(v.numel()*v.element_size() for v in args[skip_prefix:])
        graph.replay()
        counts[stage + "_replays"] += 1
        return outputs

    def close(self):
        if self.slots:
            torch.npu.synchronize()
        for graph, _, _, _ in self.slots.values():
            graph.reset()
        self.slots.clear()
        self.owner = None
