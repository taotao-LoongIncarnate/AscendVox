"""Freeze paired CosyVoice 2 benchmark slots, seal all observations and audit them offline."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import tts
from core.graph import fingerprint
from evaluation.tts import Trial, scores
from models.cosyvoice2.inventory import _REFERENCE_ID
from models.cosyvoice2.requests import decode_request, validate_request
from tools import cv2_accept as accept, cv2_capacity as capacity, cv2_listen as files
from tools import cv2_reference as native, cv2_triton as triton

SCHEMA = "cv2-bench-compare-v1"
ORDER = "tts-offline-v1"
SIDES = ("baseline", "candidate")
LIMIT = 16 << 20
LATENCIES = ("first_pcm_ms", "ttfa_ms", "first_signal_play_ms", "stall_ms", "complete_ms")
METRICS = ("audio_s", "trimmed_audio_s", "wall_s", "completed", "scheduled", "low_energy_streams",
           "stalled_streams", "stalls", "qualified", "peak_in_flight", "mean_in_flight", "drain_s",
           "audio_s_per_s", "trimmed_audio_s_per_s", "requests_per_s", "cost_per_audio_hour")


class Invalid(ValueError):
    pass


def require(ok, code="invalid_evidence"):
    if not ok:
        raise Invalid(code)


def fields(obj, names):
    require(isinstance(obj, dict) and obj.keys() == set(names), "unexpected_fields")


def finite(value, low=0, high=1e12):
    require(type(value) in (int, float) and low <= value <= high, "invalid_number")
    return value


def equal(left, right):
    require(bool(left) == bool(right) and math.isclose(finite(left), finite(right), rel_tol=1e-9, abs_tol=1e-12),
            "inconsistent_result")


def local(root, name):
    require(type(name) is str and name and not Path(name).is_absolute()
            and all(part not in ("", ".", "..") for part in name.split("/")), "relative_path_required")
    return files.external(root / name)


def workload(path):
    lines = files.read(path, 4 << 20).splitlines()
    require(1 <= len(lines) <= 2048, "workload_size")
    requests, bodies = [], []
    for line in lines:
        require(len(line) <= 65536)
        raw = decode_request(line)
        require(type(raw.get("stream")) is bool and type(raw.get("seed")) is int, "explicit_stream_seed_required")
        requests.append(validate_request(raw, (raw.get("voice"),)))
        bodies.append(json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode())
    require(len({r["stream"] for r in requests}) == 1, "mixed_streaming_modes")
    return requests, dict(workload_sha256=files.digest(b"\n".join(bodies)), inputs=len(bodies),
                          unique_inputs=len(set(bodies)), stream=requests[0]["stream"])


@dataclass
class Reading:
    pin: dict
    measurement: str | None
    row: dict
    hops: str | None = None


def native_identity(d, c):
    """Bind the actual collector fields. Never accept an externally chosen device label."""
    engine, device, precision = d["engine"], d["device"], d["precision"]
    require(c["concurrency"] == 1 and c["model_id"] == _REFERENCE_ID and c["text_frontend"] is False
            and c["flow_steps"] == 10 and d["hift_precision"] == "fp32"
            and capacity.integer(d["threads"], 1, 256), "wrong_native_contract")
    require(device in ("cpu", "cuda", "npu:0") and precision in ("fp32", "fp16", "bf16")
            and isinstance(d["hardware"], str) and d["hardware"].strip(), "invalid_device")
    common = {"engine", "device", "precision", "hardware", "torch", "cuda", "threads", "hift_precision",
              "python", "onnxruntime", "init_s", "fixtures_s", "profile", "sampling_device", "flow_precision",
              "tokenizer_providers", "hop_policy", "fp16_autocast"}
    if device == "npu:0":
        common.add("torch_npu")
    if device == "cpu":
        require(precision == "fp32" and "torch_npu" not in d
                and d["hardware"].lower() in ("x86_64", "amd64", "aarch64", "arm64", "ppc64le", "riscv64"),
                "invalid_cpu_identity")
    elif device == "cuda":
        require(d["cuda"] and "torch_npu" not in d and d["tf32"] is False
                and re.search(r"nvidia|tesla|quadro|geforce", d["hardware"], re.I), "missing_cuda_runtime")
    else:
        require(d["torch_npu"] and d["cuda"] is None and "ascend" in d["hardware"].lower(), "missing_npu_runtime")
    if engine == "upstream":
        from tools.cv2_parity import REVISIONS
        fields(d, common | {"revisions", "transformers", "tf32"})
        require(d["fp16_autocast"] is (precision == "fp16"))
        require(device != "npu:0" and precision != "bf16" and d["profile"] == "upstream-pytorch"
                and d["revisions"] == REVISIONS and d["hop_policy"] in ("persistent", "reset")
                and d["sampling_device"] == device and d["flow_precision"] == precision, "invalid_upstream")
    else:
        fields(d, common | {"execution_id", "flow_graph_frames", "dynamic_flow_precision"})
        require(d["dynamic_flow_precision"] == "fp32" and d["fp16_autocast"] is False
                and (not d["flow_graph_frames"] or d["profile"] == "graph")
                and (d["flow_precision"] == "fp32" or d["flow_graph_frames"]))
        require(engine == "ascendvox" and device != "cuda" and d["hop_policy"] == "per_request"
                and d["sampling_device"] == "cpu" and d["flow_precision"] in ("fp32", "fp16")
                and d["profile"] in ("eager", "graph", "fused")
                and (d["profile"] == "eager" or (device == "npu:0" and precision != "fp32")),
                "invalid_ascendvox")
    stable = {k: v for k, v in d.items() if k not in ("init_s", "fixtures_s")}
    return dict(engine=engine, device=device, precision=precision, flow_precision=d["flow_precision"],
                profile=d["profile"], threads=d["threads"], hop_policy=d["hop_policy"],
                sampling_device=d["sampling_device"], deployment_sha256=fingerprint(stable))


def native_trials(raw, s, planned):
    items, c = raw["items"], raw["conditions"]
    require(raw["planned"] == planned and raw["attempted"] == len(items) <= planned
            and raw["unsubmitted"] == planned - len(items), "native_counts")
    trials, hops = [], []
    for item in items:
        fields(item, ("metrics", "error", "seams", "initial_hop"))
        m, hop = item["metrics"], item["initial_hop"]
        require(capacity.integer(hop, 1, 10000) if c["stream"] else hop is None, "invalid_hop")
        hops.append(hop)
        if item["error"] is not None:
            require(m is None and not item["seams"] and len(trials) + 1 == len(items))
            trials.append(Trial(0, 0, 0, error=item["error"]))
            continue
        frames = round(finite(m["audio_s"], 1 / tts.RATE, 300) * tts.RATE)
        require(m["audio_s"] == frames / tts.RATE and 0 <= m["trimmed_audio_s"] <= m["audio_s"]
                and 0 <= m["first_pcm_ms"] <= m["ttfa_ms"] <= m["complete_ms"]
                and (m["first_signal_play_ms"] is None) == (m["trimmed_audio_s"] == 0), "bad_pcm_timing")
        equal(m["rtf"], m["complete_ms"] / 1000 / m["audio_s"])
        seams = item["seams"]
        require(seams == sorted(set(seams)) and all(capacity.integer(i, 1, frames - 1) for i in seams))
        trials.append(Trial(0, 0, 0, metrics=m))
    require(raw["failed"] == sum(bool(t.error) for t in trials), "native_failures")
    if trials:
        for key, value in scores(trials).items():
            require(value == s[key], "native_summary_mismatch")
        if not raw["failed"]:
            equal(s["mean_in_flight"], sum(t.metrics["complete_ms"] for t in trials) / 1000 / s["wall_s"])
    if raw["complete"]:
        require(raw["stage"] == "complete" and not raw.get("error"))
    return fingerprint(hops)


def triton_trials(raw, s, planned):
    c = raw["conditions"]
    require(raw["origin"] == "loopback_grpc" and raw["server_artifacts_verified"] is False
            and raw["hardware_verified"] is False and raw["eos_observed"] is False, "unsupported_origin")
    if raw["complete"]:
        triton._validate(raw)
        return
    require(raw["planned"] == planned)
    if not s:
        require(raw["error"] == "warmup_failed" and not raw["items"] and raw["unsubmitted"] == planned)
        return
    require(len(raw["items"]) == planned)
    trials = []
    for item in raw["items"]:
        begin, end = item["begin_ns"], item["end_ns"]
        require(type(begin) is type(end) is int and 0 <= begin <= end)
        if not item["error"]:
            triton._replay(item, c)
        trials.append(Trial(begin, begin, end, item["metrics"], item["error"] or ""))
    require(fingerprint(s) == fingerprint(triton.aggregate(trials, c, raw["hourly_cost"])),
            "triton_summary_mismatch")


def identity(raw, schema, c):
    common = {"workload_sha256", "inputs", "unique_inputs", "stream", "rate", "fixture_id", "capture",
              "concurrency", "repeat", "timeout", "buffer_ms", "signal_dbfs", "signal_window_ms", "warmup"}
    base = {"schema", "conditions", "quality_approved"}
    if schema == native.SCHEMA:
        fields(c, common | {"voices", "model_id", "text_frontend", "flow_steps"})
        require(capacity.integer(c["voices"], 1, 100000))
        fields(raw, base | {"deployment", "complete", "stage", "items", "planned", "attempted", "failed",
                           "unsubmitted"} | (raw.keys() & {"comparison", "hourly_cost", "results", "warmup", "error"}))
        return native_identity(raw["deployment"], c)
    if schema == triton.SCHEMA:
        require("deployment" not in raw and raw["origin"] == "loopback_grpc", "unsupported_origin")
        fields(c, common | {"prompts", "declared_weights_sha256", "source", "boundary", "sampling", "first_hop",
                            "chunk_strategy", "max_ttfa_ms", "max_stall_ms"})
        fields(raw, base | {"origin", "server_artifacts_verified", "hardware_verified", "eos_observed", "complete",
                           "declared", "observed", "hourly_cost", "planned", "items"}
               | (raw.keys() & {"warmup", "error", "unsubmitted", "results"}))
        fields(raw["declared"], ("gpu", "cards", "build_sha256"))
        return dict(declared_cards=raw["declared"]["cards"], prompts=c["prompts"],
                    deployment_sha256=fingerprint([raw["declared"], raw["observed"]]))
    require(schema == tts.SCHEMA and "origin" not in raw and "items" not in raw and "declared" not in raw
            and "observed" not in raw and isinstance(raw["deployment"], str) and raw["deployment"].strip()
            and isinstance(c["fixture_id"], str) and c["fixture_id"].strip(), "undeclared_http_fixture")
    fields(c, common | {"rps", "max_audio_s", "window_s", "max_ttfa_ms", "max_stall_ms"})
    return dict(deployment_sha256=fingerprint(raw["deployment"]))


def check_summary(s, c, price):
    sent, done, low = s["scheduled"], s["completed"], s["low_energy_streams"]
    require(capacity.integer(sent, 1, 1000000) and capacity.integer(done, 0, sent)
            and capacity.integer(low, 0, done) and s["low_energy_rate"] == (low / done if done else None))
    require(sum(s["errors"].values()) == sent - done
            and all(capacity.integer(n, 1, sent) for n in s["errors"].values()), "missing_failures")
    require(capacity.integer(s["qualified"], 0, done) and capacity.integer(s["stalled_streams"], 0, done)
            and capacity.integer(s["stalls"], s["stalled_streams"], 10**12)
            and bool(s["stalled_streams"]) == bool(s["stalls"])
            and capacity.integer(s["peak_in_flight"], 1, c["concurrency"]))
    finite(s["mean_in_flight"])
    wall = finite(s["wall_s"], 1e-9)
    for count, speed in (("audio_s", "audio_s_per_s"), ("trimmed_audio_s", "trimmed_audio_s_per_s"),
                         ("qualified_audio_s", "qualified_audio_s_per_s"), ("completed", "requests_per_s")):
        equal(s[speed], s[count] / wall)
    require(bool(s["audio_s"]) == bool(done) and bool(s["trimmed_audio_s"]) == bool(done - low)
            and 0 <= s["trimmed_audio_s"] <= s["audio_s"] and 0 <= s["qualified"] <= done
            and 0 <= s["qualified_audio_s"] <= s["audio_s"]
            and 0 <= s["mean_in_flight"] <= s["peak_in_flight"] + 1e-9
            and 0 <= s["peak_in_flight"] <= c["concurrency"])
    if price is None or not done:
        require(s["cost_per_audio_hour"] is None)
    else:
        equal(s["cost_per_audio_hour"], price / s["audio_s_per_s"])
    if c.get("rps") is None:
        require(s["drain_s"] is None)
    else:
        equal(wall, int(sent * 1e9 / finite(c["rps"], 1e-9)) / 1e9 + finite(s["drain_s"]))
    for k in LATENCIES:
        present = done - low if k == "first_signal_play_ms" else done
        previous = 0
        for p in ("p50", "p95", "p99", "p100"):
            x = s[k][p]
            if present:
                previous = finite(x, previous)
            else:
                require(x is None)
    if done:
        require(bool(s["stall_ms"]["p100"]) == bool(s["stalls"])
                and s["complete_ms"]["p100"] <= wall * 1000 + 1e-6)
        for rank in ("p50", "p95", "p99", "p100"):
            require(s["first_pcm_ms"][rank] <= s["ttfa_ms"][rank] <= s["complete_ms"][rank]
                    and (low or s["first_signal_play_ms"][rank] + 1e-6 >= s["ttfa_ms"][rank]))
        for key in ("ttfa_ms", "stall_ms"):
            threshold = c.get("max_" + key)
            if threshold is not None and s["qualified"] == done:
                require(s[key]["p100"] <= finite(threshold), "contradictory_sla")
    for k in ("scheduled", "completed", "qualified", "low_energy_streams"):
        require(sum(w[k] for w in s["windows"]) == s[k], "window_counts")


def timed(raw, data, price):
    schema, c = raw["schema"], raw["conditions"]
    require(schema in (native.SCHEMA, triton.SCHEMA, tts.SCHEMA)
            and fingerprint({k: c[k] for k in data}) == fingerprint(data), "workload_mismatch")
    require(c["capture"] is False and c["rate"] == tts.RATE and c["signal_window_ms"] == tts.WINDOW_MS
            and capacity.integer(c["repeat"], 1, 100000) and capacity.integer(c["warmup"], 0, 100000)
            and capacity.integer(c["concurrency"], 1, 100000) and capacity.integer(c["buffer_ms"], 0, 300000),
            "invalid_performance_conditions")
    finite(c["signal_dbfs"], -120, 0)
    finite(c["timeout"], 1e-9)
    target = identity(raw, schema, c)
    if schema != tts.SCHEMA:
        require(c.get("rps") is None and type(raw["complete"]) is bool)
        triton.digest(c["fixture_id"])
    planned = c["inputs"] * c["repeat"]
    require(planned <= 1000000)
    s = raw.get("results", {})
    hops = None
    if schema == native.SCHEMA:
        hops = native_trials(raw, s, planned)
    elif schema == triton.SCHEMA:
        triton_trials(raw, s, planned)
    else:
        fields(raw, {"schema", "conditions", "deployment", "hourly_cost", "results", "quality_approved"}
               | ({"comparison"} if "comparison" in raw else set()))
        require(s and s["scheduled"] == planned)
    require(not s or "hourly_cost" in raw)
    mode = "open_rps" if c.get("rps") is not None else "closed_loop"
    pin = dict(schema=schema, target=target, conditions_sha256=fingerprint(c), planned=planned,
               mode=mode, hourly_cost=price, concurrency=c["concurrency"], rps=c.get("rps"),
               repeat=c["repeat"], warmup=c["warmup"], buffer_ms=c["buffer_ms"], signal_dbfs=c["signal_dbfs"])
    if not s:
        require(raw["complete"] is False)
        return Reading(pin, None, dict(status="no_measurement", attempted=0, completed=0, failed=0,
                                       unsubmitted=planned))
    check_summary(s, c, price)
    if schema != tts.SCHEMA and raw["complete"]:
        require(s["completed"] == planned and not raw.get("error"))
        if c["warmup"]:
            w = raw["warmup"]
            require(w["completed"] == w["scheduled"] == c["warmup"] and not w["errors"])
    if schema == tts.SCHEMA and s["completed"] == planned:
        tts.comparable(c, raw)
    valid = (raw.get("complete", True) and s["completed"] == s["qualified"] == planned
             and not s["low_energy_streams"])
    row = {key: s[key] for key in METRICS}
    row.update(status="ok" if valid else "rejected", attempted=s["scheduled"],
               failed=s["scheduled"] - s["completed"], unsubmitted=planned - s["scheduled"])
    for name in LATENCIES:
        rank = "p99" if name == "stall_ms" else "p95"
        row[name + "_" + rank] = s[name][rank]
    # Ignore labels, prices, gate changes and cached conclusions when detecting a copied run.
    observation = fingerprint([s[key] for key in ("audio_s", "completed", *LATENCIES)]
                              if s["completed"] else [s["scheduled"], s["wall_s"]])
    return Reading(pin, observation, row, hops)


def order(raw, data):
    """File orders carry neither workload digests nor deployment identity. Show counts only."""
    extra = {}
    if "speech_tokens" in raw:
        stats = raw["speech_tokens"]
        fields(stats, ("decodes", "reused", "reused_tokens"))
        require(all(type(v) is int and v >= 0 for v in stats.values()))
        extra["speech_tokens"] = stats
    fields(raw, ("schema", "rows", "scheduled", "completed", "failed", "errors", "eos_retries", "attempts",
                 "eos_failures", "recovered", "workers", "sample_rate", "preflight_s", "wall_s", "audio_s",
                 "audio_s_per_s", "requests_per_s", "price_per_hour", "cost_per_audio_hour", "quality_approved", *extra))
    n, retries = data["inputs"], raw["eos_retries"]
    require(not data["stream"] and raw["sample_rate"] == tts.RATE and raw["scheduled"] == len(raw["rows"]) == n
            and capacity.integer(raw["workers"], 1, 100000) and capacity.integer(retries, 0, 3))
    errors, counts = Counter(), Counter(completed=0, failed=0, attempts=0, eos_failures=0, recovered=0)
    for i, item in enumerate(raw["rows"]):
        attempts, failures = item["attempts"], item["eos_failures"]
        require(item["index"] == i and type(item["ok"]) is bool and capacity.integer(attempts, 0, retries + 1)
                and capacity.integer(failures, 0, attempts))
        counts.update(attempts=attempts, eos_failures=failures)
        if item["ok"]:
            require(item["file"] == f"{i:06d}.wav" and item["error"] is None and attempts == failures + 1
                    and capacity.integer(item["frames"], 1, 1 << 31))
            counts.update(completed=1, recovered=int(failures > 0))
        else:
            require(item["file"] is None and item["frames"] == 0 and isinstance(item["error"], str))
            errors[item["error"]] += 1
            counts.update(failed=1)
    require(dict(errors) == raw["errors"] and all(raw[k] == v for k, v in counts.items()), "order_counts")
    wall = finite(raw["wall_s"], 1e-9)
    finite(raw["preflight_s"], 0, wall)
    equal(raw["audio_s"], sum(x["frames"] for x in raw["rows"]) / tts.RATE)
    equal(raw["audio_s_per_s"], raw["audio_s"] / wall)
    equal(raw["requests_per_s"], raw["completed"] / wall)
    if raw["price_per_hour"] is not None and raw["audio_s"]:
        equal(raw["cost_per_audio_hour"], raw["price_per_hour"] / raw["audio_s_per_s"])
    else:
        require(raw["cost_per_audio_hour"] is None)
    return Reading(dict(schema=ORDER, target=None, planned=n, mode="file_order_unbound",
                        retries=retries, workers=raw["workers"], hourly_cost=raw["price_per_hour"], **extra),
                   fingerprint([raw["rows"], wall]), dict(counts, status="unbound", attempted=n, unsubmitted=0))


def ladder(raw, data, path):
    payload = capacity.read_report(path)
    require(fingerprint(payload) == raw["digest"])
    c, policy, measurements = payload["conditions"], payload["policy"], payload["measurements"]
    require(data["stream"] and all(c[k] == v for k, v in data.items() if k != "stream"), "workload_mismatch")
    audit = capacity.assess(c, measurements, policy, payload["hourly_cost"])
    planned = c["inputs"] * c["repeat"] * c["rounds"] * len(c["levels"])
    attempted = sum(r["scheduled"] for r in measurements)
    done = sum(r["completed"] for r in measurements)
    levels = [dict(level=r["level"], status=r["status"], failed=r["failed"], insufficient=r["insufficient"])
              for r in audit["levels"]]
    return Reading(dict(schema=capacity.SCHEMA, target=None, mode=audit["mode"], planned=planned,
                        conditions_sha256=fingerprint([c, policy]), hourly_cost=payload["hourly_cost"]),
                   fingerprint(measurements), dict(status="unbound", attempted=attempted,
                       completed=done, failed=attempted - done, unsubmitted=planned - attempted, levels=levels))


def read_run(path, data):
    body = files.read(path, LIMIT)
    raw = decode_request(body)
    require(raw["quality_approved"] is False, "unsupported_approval")
    schema = raw["schema"]
    price = raw["price_per_hour"] if schema == ORDER else raw.get("hourly_cost")
    if price is not None:
        finite(price)
    if schema == ORDER:
        result = order(raw, data)
    elif schema == capacity.SCHEMA:
        result = ladder(raw, data, path)
    else:
        result = timed(raw, data, price)
    return files.digest(body), result


def interval(values):
    """Two-sided sign-test interval for a population median, with no normality assumption."""
    values = sorted(values)
    n, tail, k = len(values), 0, 0
    require(1 <= n <= 32)
    for j in range(n // 2):
        tail += math.comb(n, j)
        if 40 * tail > 2 ** n:
            break
        k = j + 1
    return dict(n=n, minimum=values[0], median=median(values), maximum=values[-1],
                median_ci95=[values[k-1], values[-k]] if k else None)


def pooled(rows, price):
    def total(key):
        return math.fsum(row[key] for row in rows)
    wall, audio, trimmed = total("wall_s"), total("audio_s"), total("trimmed_audio_s")
    return dict(wall_s=wall, audio_s=audio, trimmed_audio_s=trimmed, audio_s_per_s=audio / wall,
                trimmed_audio_s_per_s=trimmed / wall, requests_per_s=total("completed") / wall,
                cost_per_audio_hour=price * wall / audio if price is not None else None,
                cost_per_quality_hour=None)


def contrast(pairs, pilots):
    prices = [pilot.pin["hourly_cost"] for pilot in pilots]
    deltas = []
    for pair in pairs:
        a, b = (r.row for r in pair)
        diff = {}
        for key in LATENCIES:
            name = key + ("_p99" if key == "stall_ms" else "_p95")
            diff[name + "_delta"] = b[name] - a[name]
        for key in ("audio_s_per_s", "trimmed_audio_s_per_s", "requests_per_s"):
            diff[key + "_ratio"] = b[key] / a[key]
        diff["audio_duration_ratio"] = b["audio_s"] / a["audio_s"]
        if prices[0] and prices[1] is not None:
            diff["cost_per_audio_hour_ratio"] = prices[1] / prices[0] / diff["audio_s_per_s_ratio"]
        deltas.append(diff)
    return dict(paired_rounds=deltas, variation={k: interval([row[k] for row in deltas]) for k in deltas[0]},
                unit="independent_pair_of_runs", multiple_testing_adjusted=False,
                totals={side: pooled([pair[i].row for pair in pairs], prices[i]) for i, side in enumerate(SIDES)})


class Study:
    def __init__(self, path):
        plan_bytes = files.read(path, 1 << 20)
        self.root = files.external(path).parent
        plan = decode_request(plan_bytes)
        fields(plan, ("schema", "workload", "rounds", "scope", "currency", "quality", *SIDES))
        require(plan["schema"] == SCHEMA and plan["scope"] in ("paired", "diagnostic")
                and capacity.integer(plan["rounds"], 2, 32) and plan["rounds"] % 2 == 0, "invalid_plan")
        self.plan = plan
        requests, self.data = workload(local(self.root, plan["workload"]))
        self.quality = None
        if plan["quality"] is not None:
            q = plan["quality"]
            fields(q, ("manifest", "policy"))
            study = self.quality = accept.Study(local(self.root, q["manifest"]), local(self.root, q["policy"]))
            require(not study.rules["orders"] and study.rules["capacity"] is None, "separate_quality_only")
            raw = files.read(study.path, 8 << 20)
            require(files.digest(raw) == study.manifest_sha256 and len(study.rows) == len(requests))
            voices = {}
            for job, item, line in zip(requests, study.rows, raw.splitlines(), strict=True):
                row = decode_request(line)
                labels = row["listen"]
                require(row["reference"] == job["text"] and labels["voice"] == job["voice"]
                        and labels["mode"] == job["mode"] and labels.get("instruction", "") == job["instruct_text"]
                        and voices.setdefault(job["voice"], item["prompt"]["file"]) == item["prompt"]["file"],
                        "unmatched_quality_corpus")
        self.pilots, pins = [], []
        for side in SIDES:
            digest, pilot = read_run(local(self.root, plan[side]), self.data)
            require(pilot.row["status"] in ("ok", "unbound"), "invalid_pilot")
            if pilot.pin["schema"] == native.SCHEMA:
                require(all(job["mode"] in ("zero_shot", "cross_lingual") for job in requests))
            if pilot.pin["schema"] == triton.SCHEMA:
                cached = pilot.pin["target"]["prompts"] == "cached_001"
                require(all(job["mode"] == "zero_shot" and job["speed"] == 1.0 and job["seed"] == 42
                            and (not cached or job["voice"] == "001") for job in requests))
            self.pilots.append(pilot)
            pins.append(digest)
        a, b = self.pilots
        require(a.measurement != b.measurement, "reused_pilot")
        priced = any(r.pin["hourly_cost"] is not None for r in self.pilots)
        require(re.fullmatch("[A-Z]{3}", plan["currency"]) if priced else plan["currency"] is None,
                "declare_common_currency")
        if plan["scope"] == "paired":
            require(a.pin["schema"] == b.pin["schema"] and a.pin["target"] and b.pin["target"]
                    and a.pin["target"] != b.pin["target"], "distinct_targets_same_protocol_required")
            require(a.pin["conditions_sha256"] == b.pin["conditions_sha256"], "unequal_conditions")
            if a.pin["schema"] == native.SCHEMA:
                require(a.hops == b.hops and all(a.pin["target"][k] == b.pin["target"][k]
                        for k in ("precision", "flow_precision", "threads")), "unequal_native_settings")
        self.tool = fingerprint([files.digest(Path(src).read_bytes()) for src in
                                 (__file__, native.__file__, triton.__file__, tts.__file__, capacity.__file__,
                                  accept.__file__, files.__file__, ROOT/"evaluation/tts.py",
                                  ROOT/"models/cosyvoice2/requests.py")])
        self.digest = fingerprint([SCHEMA, self.tool, files.digest(plan_bytes), self.data, pins,
                                   self.quality.plan if self.quality else None])

    def slots(self):
        for i in range(1, self.plan["rounds"] + 1):
            for side in SIDES if i % 2 else reversed(SIDES):
                yield i, side, self.root / f"round-{i:02d}-{side}.json"

    def quality_slots(self):
        if self.quality:
            for kind in accept.KINDS:
                yield kind, self.root / f"quality-{kind}.json"

    def freeze(self):
        reserved = [p for _, _, p in self.slots()] + [p for _, p in self.quality_slots()]
        require(all(not p.exists() and not p.is_symlink() for p in reserved), "already_measured")
        if self.quality:
            self.quality.inspect()
            require(sum(self.quality.missing.values()) == 2 * len(self.quality.rows), "quality_already_measured")
        return dict(schema=SCHEMA, code_sha256=self.tool, plan_sha256=self.digest,
                    rounds=self.plan["rounds"], workload=self.data, scope=self.plan["scope"],
                    currency=self.plan["currency"],
                    roles={side: pilot.pin for side, pilot in zip(SIDES, self.pilots)},
                    quality_plan_sha256=self.quality.plan if self.quality else None)

    def review_quality(self):
        if self.quality is None:
            return None
        study = self.quality.inspect()
        evidence = {}
        for kind, path in self.quality_slots():
            try:
                evidence[kind] = (path, files.digest(files.read(path, 8 << 20)))
            except FileNotFoundError:
                pass
        q = accept.review(study, evidence=evidence)
        require(all(x in ("missing", "bound") for x in q["evidence"].values()), "wrong_quality_evidence")
        # No credentials, evaluation models, listening keys or individual ballots are handled here.
        blocked = any(row["failed"] or set(row["insufficient"]) - {"listening"} for row in q["groups"].values())
        coverage = fingerprint([[r[side].get("file") for side in SIDES] for r in study.rows])
        return dict(scope="independent_machine_checks", tied_to_timed_pcm=False, blocked=blocked,
                    coverage_sha256=coverage, plan_sha256=q["plan_sha256"], inputs_sha256=q["inputs_sha256"],
                    pairs=q["pairs"],
                    evidence_sha256=q["evidence_sha256"], evidence=q["evidence"], groups=q["groups"])

    def audit(self, expected, sealed=None):
        require(self.digest == expected, "plan_changed")
        seen = {r.measurement for r in self.pilots}
        pairs = [[None, None] for _ in range(self.plan["rounds"])]
        inventory = []
        for i, side, path in self.slots():
            index = SIDES.index(side)
            pilot = self.pilots[index]
            try:
                digest, run = read_run(path, self.data)
            except FileNotFoundError:
                inventory.append([i, side, None])
                continue
            if run.measurement is not None:
                require(run.measurement not in seen, "duplicate_observation")
                seen.add(run.measurement)
            elif run.pin["hourly_cost"] is None:
                # Native preflight errors have no timed samples or price field.
                run.pin["hourly_cost"] = pilot.pin["hourly_cost"]
            require(fingerprint(run.pin) == fingerprint(pilot.pin), "target_or_settings_changed")
            if run.row["status"] == "ok":
                require(run.hops == pilot.hops, "hop_changed")
            pairs[i-1][index] = run
            inventory.append([i, side, digest])
        quality = self.review_quality()
        seal = fingerprint([self.digest, inventory, quality])
        if sealed is None:
            return dict(schema=SCHEMA, code_sha256=self.tool, plan_sha256=self.digest, observations_sha256=seal,
                        reports=[dict(round=i, role=side, sha256=h) for i, side, h in inventory],
                        present=sum(row[2] is not None for row in inventory), planned=len(inventory))
        require(seal == sealed, "observations_changed")
        rows = []
        counts = {side: Counter(attempted=0, completed=0, failed=0, missing=0, unsubmitted=0) for side in SIDES}
        missing = rejected = False
        for i, pair in enumerate(pairs, 1):
            row = dict(round=i, planned_order=list(SIDES if i % 2 else reversed(SIDES)))
            for side, pilot, run in zip(SIDES, self.pilots, pair):
                planned = pilot.pin["planned"]
                if run is None:
                    missing = True
                    row[side] = dict(status="missing", planned=planned)
                    counts[side].update(planned=planned, missing=planned)
                else:
                    rejected |= run.row["status"] not in ("ok", "unbound")
                    row[side] = dict(run.row, planned=planned)
                    counts[side].update(planned=planned, missing=0,
                                        **{k: run.row[k] for k in ("completed", "attempted", "unsubmitted", "failed")})
            rows.append(row)
        for n in counts.values():
            require(n["planned"] == n["attempted"] + n["missing"] + n["unsubmitted"]
                    and n["attempted"] == n["completed"] + n["failed"])
        scope = self.plan["scope"]
        status = ("incomplete" if missing else "rejected" if rejected else "quality_blocked" if quality
                  and quality["blocked"] else scope)
        return dict(schema=SCHEMA, code_sha256=self.tool, plan_sha256=self.digest, observations_sha256=seal,
                    status=status, scope=scope, currency=self.plan["currency"], workload=self.data, rounds=rows,
                    roles={side: pilot.pin for side, pilot in zip(SIDES, self.pilots)}, counts=counts,
                    comparison=contrast(pairs, self.pilots) if status == "paired" else None,
                    quality=quality, quality_approved=False, production_approved=False,
                    hardware_verified=False, stable_capacity_claimed=False, actual_order_verified=False)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "invalid arguments, see --help\n")


def main(argv=None):
    p = Parser(description=__doc__, allow_abbrev=False)
    actions = p.add_subparsers(dest="action", required=True)
    for mode in ("freeze", "seal", "review"):
        cmd = actions.add_parser(mode, allow_abbrev=False)
        cmd.add_argument("plan", type=Path)
        cmd.add_argument("--output", type=Path)
        if mode != "freeze":
            cmd.add_argument("--expect", required=True)
        if mode == "review":
            cmd.add_argument("--observations", required=True)
    opts = p.parse_args(argv)
    try:
        study = Study(opts.plan)
        report = (study.freeze() if opts.action == "freeze" else
                  study.audit(opts.expect, getattr(opts, "observations", None)))
        payload = json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
        if opts.output:
            reserved = {p for _, _, p in study.slots()} | {p for _, p in study.quality_slots()}
            require(files.external(opts.output) not in reserved, "reserved_slot")
            with files.publish(opts.output) as stage:
                files.write(stage, "result", payload.encode())
        else:
            print(payload, end="")
        return int(report.get("status", "paired") not in ("paired", "diagnostic"))
    except Exception as exc:
        print(str(exc) if isinstance(exc, Invalid) else "invalid_input_or_output", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
