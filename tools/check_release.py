"""Offline checks for a clean checkout. Uses only the Python standard library."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

from build_release import ROOT, application, check, manifest, materialize, source_file


def inspect_sources():
    compiled = 0

    def visit(name, data):
        nonlocal compiled
        if name.endswith(".py"):
            compile(data, name, "exec")
            compiled += 1
        elif name.endswith(".pyz"):
            with zipfile.ZipFile(io.BytesIO(data)) as files:
                for member in files.namelist():
                    visit(member, files.read(member))
        elif name.endswith(".tgz"):
            with tarfile.open(fileobj=io.BytesIO(data)) as files:
                for member in files:
                    if member.isfile():
                        visit(member.name, files.extractfile(member).read())

    for name, pin in manifest().items():
        data = source_file(name).read_bytes()
        check(hashlib.sha256(data).hexdigest() == pin, "file changed: " + name)
        visit(name, data)
    for prefix in ("tools", "examples"):
        for p in (ROOT / prefix).rglob("*.py"):
            visit(p.name, p.read_bytes())
    inspect_kernel_plans()
    print(f"Verified runtime inventory and compiled {compiled} Python modules", flush=True)


def inspect_kernel_plans():
    jobs = json.loads(source_file("compile471.json").read_bytes())
    for directory in ("op207", "op249"):
        plan_file = source_file(directory + "/plan.json")
        pin = hashlib.sha256(plan_file.read_bytes()).hexdigest()
        check(any(directory + "/" in cmd and pin in cmd for cmd in jobs.values()),
              "kernel build plan mismatch")
        plan = json.loads(plan_file.read_bytes())
        check(plan["source"] in plan["inputs"], "missing kernel source")
        for name, pin in plan["inputs"].items():
            data = source_file(directory + '/' + name).read_bytes()
            check(hashlib.sha256(data).hexdigest() == pin, "kernel input mismatch: " + name)


def streaming(doc, online, windows):
    data = json.loads((doc / "streaming.json").read_bytes())
    run = data["ascendvox_910b3"]
    check(run["profile"] == "short144" and online["streams"] == 144, "stream configuration")
    total = sum(run[k + "_requests"] for k in ("first", "intermediate", "final"))
    check(total == run["requests_completed"] == online["requests"], "response count")
    check(sum(int(w["above120"]) for w in windows) == run["first_over_120_ms"], "late firsts")
    for phase in ("first", "final"):
        check(sum(int(w[phase]) for w in windows) == run[phase + "_requests"], "window totals")
        peak = max(float(w[phase + "_p95"]) for w in windows)
        check(peak == run[f"worst_window_{phase}_p95_ms"], "worst window")
    span = online["duration_with_drain_s"]
    finals = run["final_requests"] - online["timings"]["late_final"]
    seconds = run["on_time_final_audio_samples"] / 16000
    for field, numerator in (("sentence_rate", finals), ("audio_rate", seconds)):
        check(round(numerator / span, 5) == online["timings"][field], "on-time rate")
    loads = set()
    for row in data["faster_whisper_l20"]:
        key = (row["processes"], row["streams"], row["seconds"])
        check(key not in loads, "duplicate L20 measurement")
        loads.add(key)
        check(row["planned"] == row["unsent"] + row["completed"], "L20 response accounting")
        check(0 <= row["final_within_200_ms"] <= row["final_returned"] <= row["final_planned"],
              "L20 final response count")
        check(0 < row["first_returned"] <= row["first_planned"], "L20 first response count")
        check(row["first_returned"] + row["final_returned"] <= row["completed"], "L20 totals")
        check(0 < row["final_p95_ms"] <= row["final_p99_ms"], "L20 latency percentiles")
    check(loads == {(1, 1, 1800), (1, 2, 30), (1, 6, 30), (1, 30, 30), (1, 40, 30),
                    (2, 30, 60), (2, 40, 60)}, "missing L20 measurement")
    quality = data["recording_weighted_quality"]
    check(quality["all"]["clips"] == 74 and quality["all"]["words"] == 555, "speech corpus")
    for field, value in quality["all"].items():
        check(math.isclose(quality["en"][field] + quality["pcm"][field], value), "online scores")
    print(f"Verified {total:,} online responses, {finals:,} on-time finals and {len(loads)} L20 runs")


def measurements():
    doc = ROOT / "docs"
    release = json.loads((doc / "results.json").read_bytes())
    online = release["online"]
    with (doc / "online-windows.csv").open(encoding="utf8", newline="") as f:
        windows = list(csv.DictReader(f))
    span = online["window_s"]
    starts = list(range(0, online["seconds"], span))
    pairs = [(int(w["begin_s"]), int(w["port_index"])) for w in windows]
    check(sorted(pairs) == [(t, i) for t in starts for i in (0, 1)], "missing or duplicate window")
    check(all(int(w["end_s"]) == int(w["begin_s"]) + span for w in windows), "bad window duration")
    check(sum(int(r["first"]) for r in windows) == 90069, "first request count")
    check(sum(int(r["final"]) for r in windows) == 90065, "final request count")
    check(sum(int(r["above200"]) for r in windows) == online["timings"]["late_final"], "late finals")
    for target in (120, 170):
        passed = set()
        for key, row in zip(pairs, windows, strict=True):
            ok = float(row["first_p95"]) <= target and float(row["final_p95"]) <= 200
            check(str(ok) == row[f"pass{target}"], f"window classification {key}")
            if ok:
                passed.add(key)
        both = sum((t, 0) in passed and (t, 1) in passed for t in starts)
        check(online[f"pass{target}"] == {"both": both, "entrances": len(passed)}, "pass count")
        print(f"{target}/200 ms: {both}/{len(starts)} paired windows")
    streaming(doc, online, windows)
    for mode in ("auto", "fast"):
        batch = release["offline"][mode]
        check(batch["drained"] and [r["count"] for r in batch["orders"]] == [1000, 48, 1000], "orders")
        for order in batch["orders"]:
            check(math.isclose(order["audio_s"] / order["elapsed_s"], order["rtx"]), "hot throughput")
        check(math.isclose(batch["orders"][0]["audio_s"] / batch["cold_first_s"],
                           batch["cold_first_x"]), "cold throughput")
    parts = release["errors"]
    for field, total in parts["all"].items():
        check(sum(parts[k][field] for k in ("en", "ha", "ig", "pcm", "yo")) == total, "language totals")
    print("Offline throughput and word-error totals agree with the published tables")


def check_cli(runtime):
    for command in ("up", "register", "inspect", "verify-model", "select", "offline",
                    "transcribe", "prepare-calibration", "replay-registered", "compare-registered",
                    "online --profile short144"):
        help_text = subprocess.run([sys.executable, "-B", "launcher.py", *command.split(), "--help"],
                                   cwd=runtime, stdout=subprocess.PIPE, check=True, timeout=60)
        check(b"usage:" in help_text.stdout.lower(), "missing help output for " + command)
    print("CLI entry points verified")


def main():
    if not __debug__ or sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11+ with assertions enabled")
    if not (ROOT / "app/addon752.tgz").is_file():
        raise SystemExit("Source checkout: run tools/check_research.py. "
                         "For the full release check, first use tools/stage_runtime.py.")
    inspect_sources()
    measurements()
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "app.tgz"
        application(archive)
        runtime = Path(folder) / "app"
        materialize(archive, runtime)
        for command in (["asr.py", "doctor"], ["checks/tests705.py", "--app", "."]):
            subprocess.run([sys.executable, "-B", *command], cwd=runtime, check=True)
        check_cli(runtime)
    print("PASS offline checks")


if __name__ == "__main__":
    main()
