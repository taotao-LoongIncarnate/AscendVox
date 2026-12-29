"""Paired Canary package screen. No reference implementation, provisioning or load generator."""
import argparse
from collections import Counter
import json
from math import ceil
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from time import perf_counter_ns
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from accept_installed import digest, fingerprint, match_installation, prepare_python, require, worker_command
from cpu_placement import pin, plan, thread_env

# Equal time and opposite order per placement. Never run two models concurrently.
ORDER = (("fixed", "standalone"), ("fixed", "bundle"), ("default", "bundle"), ("default", "standalone"),
         ("default", "standalone"), ("default", "bundle"), ("fixed", "bundle"), ("fixed", "standalone"))
LIMITS = {"p50_ms": 5, "p95_ms": 10, "audio_per_second": -5}


def check_threads(mask):
    require(os.sched_getaffinity(0) == mask, "process affinity changed")
    for thread in Path("/proc/self/task").glob("[0-9]*"):
        try:
            actual = os.sched_getaffinity(int(thread.name))
        except ProcessLookupError:
            continue
        require(actual <= mask, "worker thread left the selected CPU mask")


def memory(node):
    """Observe anonymous page placement. CPU affinity does not guarantee memory binding."""
    counts = Counter()
    try:
        for line in Path("/proc/self/numa_maps").read_text().splitlines():
            if "anon=" in line and "file=" not in line:
                for index, n in re.findall(r"\bN(\d+)=(\d+)", line):
                    counts[int(index)] += int(n)
    except OSError:
        return None
    return round(100 * counts[node] / counts.total(), 3) if counts else None


def duration(path):
    with wave.open(str(path), "rb") as wav:
        require(wav.getparams()[:3] == (1, 2, 16000) and wav.getnframes() > 0, "need 16 kHz mono PCM16")
        return wav.getnframes() / 16000


def worker(config):
    placement, form = config["arm"]
    allowed = set(config["allowed"])
    require(allowed == os.sched_getaffinity(0), "allowed CPUs changed between arms")
    mask = set(config["fixed"]["cpus"]) if placement == "fixed" else allowed
    pin(mask)
    check_threads(mask)
    identity = match_installation(Path(config["release"]), config["ledger"], "canary", form)
    import ascendvox as av
    import torch
    torch.set_num_threads(config["threads"])
    torch.manual_seed(402)
    device = config["device"]
    npu = device == "npu:0"
    versions = dict(torch=str(torch.__version__), python=platform.python_version(), threads=torch.get_num_threads())
    if npu:
        import torch_npu
        require(torch.npu.is_available() and torch.npu.device_count() == 1, "one visible NPU required")
        torch.npu.set_device(0)
        versions.update(torch_npu=str(torch_npu.__version__), card=str(torch.npu.get_device_name(0)))
        torch.npu.reset_peak_memory_stats()
    sync = torch.npu.synchronize if npu else lambda: None
    paths = list(map(Path, config["audio"]))
    require([digest(path) for path in paths] == config["inputs"], "audio changed")
    settings = dict(device=device, precision="float16" if npu else "float32",
                    profile="graph" if npu else "packed", max_batch=2, decoder="packed",
                    expected_id=config["model_id"])
    cases = {}
    with av.open_model("canary", Path(config["model"]), **settings) as engine:
        require(engine.ref.model_id == settings["expected_id"] and str(engine.ref.device) == device
                and engine.ref.precision == settings["precision"] and engine.profile == settings["profile"],
                "wrong checkpoint or execution path")
        for name, audio, target in (("single", paths[:1], "en"), ("batch", paths, "en"),
                                    ("en_es", paths[:1], "es")):
            def request():
                return engine.transcribe(audio, return_hypotheses=True, batch_size=2,
                                         order="duration" if len(audio) > 1 else "fifo",
                                         source_lang="en", target_lang=target, pnc=True)

            def signature(rows):
                require(len(rows) == len(audio) and all(r.text.strip() and r.stop == "eos" for r in rows),
                        "incomplete Canary result")
                return fingerprint([(r.text, r.y_sequence, r.timestamp, r.duration, r.prompt_ids, r.stop)
                                    for r in rows])

            baseline = signature(request())
            for _ in range(config["warmup"] - 1):
                require(signature(request()) == baseline, "warm output changed")
            sync()
            check_threads(mask)
            local = memory(config["fixed"]["node"])
            before = dict(engine.counts)
            trace = []
            window = config["seconds"] * 10**9
            start = perf_counter_ns()
            while True:
                begin = perf_counter_ns()
                if begin >= start + window:
                    break
                rows = request()
                sync()
                stop = perf_counter_ns()
                require(signature(rows) == baseline, "timed output changed")
                trace.append([begin - start, stop - start])
            check_threads(mask)
            completed = sum(b <= window for _, b in trace)
            require(completed and len(trace) - completed <= 1, "increase the timing window")
            counts = {k: v - before.get(k, 0) for k, v in engine.counts.items() if v != before.get(k, 0)}
            if npu:
                require(counts.get("encoder_replays") == len(trace) and counts.get("canary_packed_qkv", 0) > 0
                        and counts.get("canary_eager", 0) > 0
                        and counts.get("canary_eos") == len(trace) * len(audio), "wrong graph or decoder counters")
            cases[name] = dict(trace_ns=trace, completed=completed, audio_s=sum(map(duration, audio)),
                               output=baseline, counts=counts, local_pages_percent=local)
    return dict(arm=[placement, form], versions=versions, settings=settings, inputs=config["inputs"],
                wheel=identity["wheels"], sdk=identity["sdk"], cases=cases,
                peak_bytes=torch.npu.max_memory_allocated() if npu else None)


def reduce_results(rows, seconds):
    require([tuple(r["arm"]) for r in rows] == list(ORDER), "incomplete or reordered runs")
    for key in ("versions", "settings", "inputs", "sdk"):
        require(all(r[key] == rows[0][key] for r in rows), "incomparable " + key)
    report = {}
    for name in ("single", "batch", "en_es"):
        base = rows[0]["cases"][name]
        require(all((r["cases"][name]["output"], r["cases"][name]["audio_s"]) ==
                    (base["output"], base["audio_s"]) for r in rows), "outputs or durations differ")
        for placement in ("fixed", "default"):
            stats = {}
            for form in ("standalone", "bundle"):
                samples = [r["cases"][name] for r in rows if tuple(r["arm"]) == (placement, form)]
                latency = []
                for sample in samples:
                    end = 0
                    calls = []
                    for a, b in sample["trace_ns"]:
                        require(end <= a < b and a < seconds * 10**9, "invalid time series")
                        end = b
                        if b <= seconds * 10**9:
                            calls.append((b - a) / 1e6)
                    require(len(calls) == sample["completed"] > 0, "window count mismatch")
                    latency.extend(calls)
                latency.sort()
                stats[form] = dict(completed=len(latency), window_s=len(samples) * seconds,
                                   audio_per_second=len(latency) * base["audio_s"] / (len(samples) * seconds),
                                   p50_ms=latency[ceil(.50 * len(latency))-1],
                                   p95_ms=latency[ceil(.95 * len(latency))-1])
            delta = {k: 100 * (stats["bundle"][k] / stats["standalone"][k] - 1) for k in LIMITS}
            review = [
                k for k, v in delta.items() if (v < LIMITS[k] if LIMITS[k] < 0 else v > LIMITS[k])]
            report.setdefault(placement, {})[name] = dict(stats=stats, change_percent=delta, review=review)
    return report


def compare(args):
    require(sys.platform == "linux" and 1 <= args.seconds <= 60 and 1 <= args.warmup <= 10
            and 1 <= args.threads <= args.cores, "invalid settings")
    if args.device == "npu:0":
        require(re.fullmatch("[0-9]+", os.getenv("ASCEND_RT_VISIBLE_DEVICES", "")),
                "reserve an idle device and expose only that device")
    require(not args.output.exists() and not args.output.is_symlink(), "select a new JSON file")
    fixed = plan(args.cores, node=args.node)
    config = dict(device=args.device, seconds=args.seconds, warmup=args.warmup, threads=args.threads,
                  fixed=fixed, allowed=sorted(os.sched_getaffinity(0)), release=str(args.release.resolve(strict=True)),
                  ledger=args.ledger, model=str(args.model.resolve(strict=True)), model_id=args.model_id,
                  audio=[str(p.resolve(strict=True)) for p in args.audio], inputs=[digest(p) for p in args.audio])
    prepare_python(args.device)
    env = os.environ | thread_env(args.threads) | dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                                                     HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1")
    if args.device == "cpu":
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, arm in enumerate(ORDER, 1):
            print(f"{i}/{len(ORDER)}", *arm, file=sys.stderr, flush=True)
            path = Path(tmp) / (str(i) + ".json")
            python = getattr(args, arm[1]).absolute() / "bin/python"
            cmd = worker_command(python, HERE / "compare_canary.py", args.device)
            subprocess.run([*cmd, "--worker", path], cwd=tmp,
                           input=json.dumps(config | dict(arm=arm)).encode(), stdout=sys.stderr, env=env,
                           check=True, timeout=600)
            rows.append(json.loads(path.read_bytes()))
    summary = reduce_results(rows, args.seconds)
    # No local paths, hostnames, audio or transcripts in this report.
    report = dict(schema=1, ledger=args.ledger, seconds=args.seconds, warmup=args.warmup, limits=LIMITS,
                  fixed_cores=len(fixed["cpus"]), allowed=fixed["allowed_count"], rows=rows, summary=summary)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summary, sort_keys=True, indent=2))


def main():
    if sys.argv[1:2] == ["--worker"]:
        result = worker(json.load(sys.stdin))
        with Path(sys.argv[2]).open("x", encoding="utf-8") as stream:
            json.dump(result, stream, allow_nan=False)
        return
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", type=Path, nargs=2, help="two local mono 16 kHz PCM16 WAVs")
    parser.add_argument("--model-id", required=True)
    for arg in ("standalone", "bundle", "release", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--device", choices=("cpu", "npu:0"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument("--node", type=int)
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
