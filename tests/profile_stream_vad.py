"""CPU-only endpoint detection crossover. No model or audio file is loaded."""
import argparse
import json
from time import perf_counter_ns, thread_time_ns
import tracemalloc

import numpy as np

from test_stream_vad_cache import FullReanalysis, RATE, StreamSegmenter, varying_speech


def windows(mode, data, preview, durations=None):
    """Consume each chunk and every preview, retaining just its sample bounds."""
    stream = mode(30., True)
    step = RATE // 10
    result = []
    for start in range(0, len(data), step):
        packet = memoryview(data[start:start+step])
        if durations is not None:
            before = perf_counter_ns()
        for offset, pcm in stream.push(packet):
            result.append((offset, len(pcm)))
        if preview and start % (5 * step) == 0:
            result.append(tuple((offset, len(pcm)) for offset, pcm in stream.preview()))
        if durations is not None:
            durations.append((perf_counter_ns() - before) / 1e6)
    for offset, pcm in stream.push(b"", final=True):
        result.append((offset, len(pcm)))
    if stream.samples != len(data) or stream.pending:
        raise RuntimeError("incomplete VAD stream")
    return result


def experiment(data, preview, repeats):
    modes = {"A": FullReanalysis, "B": StreamSegmenter}
    expected = windows(modes["A"], data, preview)
    if windows(modes["B"], data, preview) != expected:
        raise RuntimeError("endpoint or preview drift")

    latency = {"A": [], "B": []}

    def block(method):
        start = perf_counter_ns()
        cpu_start = thread_time_ns()
        results = [windows(modes[method], data, preview, latency[method]) for _ in range(repeats)]
        cpu = thread_time_ns() - cpu_start
        elapsed = perf_counter_ns() - start
        if any(x != expected for x in results):
            raise RuntimeError("unstable endpoints")
        return elapsed / 1e9, cpu / 1e9

    report = dict(input_seconds=len(data)/RATE, preview=preview, measurements={}, thread_seconds={})
    for order in ("ABBA", "BAAB"):
        wall, cpu = zip(*(block(x) for x in order))
        report["measurements"][order] = wall
        report["thread_seconds"][order] = cpu
    report["feed_p95_ms"] = {name: float(np.percentile(times, 95)) for name, times in latency.items()}
    peaks = {}
    for name, method in modes.items():
        tracemalloc.start()
        try:
            if windows(method, data, preview) != expected:
                raise RuntimeError("inconsistent traced endpoints")
            peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    report["traced_peak_bytes"] = peaks
    return report


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repetitions required")
    tt = np.arange(RATE * 30) / RATE
    continuous = np.rint(10000 * np.sin(2 * np.pi * 440 * tt)).astype("<i2")
    variable = varying_speech()
    result = dict(platform="CPU", numpy=np.__version__, A="full reanalysis", B="frame statistics cache",
                  unit="seconds", passes_per_block=args.repeats, input_packet_ms=100)
    for name, samples, preview in [("continuous", continuous, False), ("variable", variable, False),
                                   ("variable_preview", variable, True)]:
        result[name] = experiment(samples, preview, args.repeats)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    run()
