"""Single-window language diagnostics. No timing or capacity claims."""
from array import array
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    app = Path(sys.argv[1]).resolve(strict=True)
    packages = app if (app / "core").is_dir() else app.parent
    sys.path[:0] = [str(root / "tools"), str(packages)]

from whisper_eval.language import verify
from whisper_eval.plan import (
    RATE, digest, emit, identity, inputs, load, new_dir, read_clip, read_plan, records, require,
)
from whisper_eval.review import read_arm
from whisper_eval.worker import canonical, ct_stamps, drain, load_backend

WINDOWS = (1, 2, 4)
FRAME = RATE // 100
THRESHOLD_DBFS = -45
SIDES = {"baseline": "faster-whisper", "candidate": "ascendvox"}


def onset(pcm):
    """Report audibility proxies. No voice activity inference or time shifting."""
    data = array("h", pcm)
    if sys.byteorder != "little":
        data.byteswap()
    first = next((i for i, sample in enumerate(data) if sample), None)
    threshold = 32768**2 * 10**(THRESHOLD_DBFS/10)
    for i in range(0, len(data), FRAME):
        block = data[i:i+FRAME]
        if sum(x*x for x in block) >= threshold * len(block):
            return dict(first_nonzero_sample=first, first_active_frame_ms=1000*i//RATE)
    return dict(first_nonzero_sample=first, first_active_frame_ms=None)


def dataset(plan, manifest):
    for k, (clip, item) in enumerate(zip(plan["clips"], inputs(manifest), strict=True)):
        row, pcm = read_clip(item)
        require(row == clip, "manifest or audio differs from the original language trial")
        yield k, pcm


def segments(k, pcm):
    for seconds in WINDOWS:
        n = seconds * RATE * 2
        if n < len(pcm):
            yield k, str(seconds), pcm[:n]
    yield k, "whole", pcm


def cases(plan, manifest):
    for k, pcm in dataset(plan, manifest):
        yield from segments(k, pcm)
    for seconds in WINDOWS:
        yield None, str(seconds), bytes(2 * seconds * RATE)


def entry(k, key, pcm):
    return dict(index=k, window=key, samples=len(pcm)//2, pcm_sha256=hashlib.sha256(pcm).hexdigest())


def source(plan, side, folder):
    require("language_detection" in plan and "cpu_fp32" in plan and side in SIDES,
            "need a completed CPU FP32 automatic language comparison")
    arm, _ = read_arm(plan, folder, None)
    require(arm["source"] == "isolated_sdk" and arm["binding"]["provider"] == SIDES[side],
            "use the original CPU baseline and AscendVox CPU candidate")
    return arm


def detect(model, plan, pcm, candidate):
    import numpy as np

    data = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    cfg = plan["language_detection"]
    options = dict(language_detection_segments=cfg["segments"], language_detection_threshold=cfg["threshold"],
                   vad_filter=False)
    if candidate:
        options["feature_padding"] = plan["ascend_padding"]
    code, probability, rank = model.detect_language(audio=data, **options)
    prediction = dict(code=code, probability=probability, rank=rank)
    verify(prediction, plan["origin"]["prompts"])
    return prediction


def fingerprint():
    return identity({p.name: digest(p) for p in Path(__file__).parent.glob("*.py")})


def execute(app, side, plan_dir, manifest, original, model_dir, output):
    """Isolated interpreter. Recheck loaded values, linkage, handler and complete input."""
    require(__debug__ and sys.flags.isolated, "use isolated Python for the language diagnostic")
    version = fingerprint()
    plan = read_plan(plan_dir)
    arm = source(plan, side, original)
    request = arm["invocation"]
    candidate = side == "candidate"
    before = None if candidate else ct_stamps(model_dir, plan)
    output.mkdir()
    model, loaded = load_backend(plan, request, model_dir, output, app if candidate else None)
    trace = output / "predictions.jsonl"
    with ExitStack() as stack:
        if candidate:
            stack.callback(model.close)
        require(canonical(loaded) == canonical(arm["binding"]),
                "loaded model or SDK differs from the automatic language trial")
        with trace.open("xb") as f:
            for k, key, pcm in cases(plan, manifest):
                row = entry(k, key, pcm)
                try:
                    row.update(prediction=detect(model, plan, pcm, candidate), error=None)
                except Exception as exc:
                    row.update(error=type(exc).__name__)
                f.write(canonical(row) + b"\n")
                f.flush()
        if candidate:
            model._ctx.same(model._ctx.snap)
        else:
            drain(model.model)
            require(ct_stamps(model_dir, plan) == before, "converted model changed during prefix check")
    require(fingerprint() == version, "diagnostic code changed")
    emit(output / "receipt.json", dict(tool_sha256=version, plan_id=plan["plan_id"], run_id=arm["run_id"],
                                      binding=loaded, trace_sha256=digest(trace)))


def read_trace(plan, arm, folder):
    path = folder / "predictions.jsonl"
    receipt = load(folder / "receipt.json")
    require(receipt == dict(tool_sha256=fingerprint(), plan_id=plan["plan_id"], run_id=arm["run_id"],
                            binding=arm["binding"], trace_sha256=digest(path)), "language trace or owner changed")
    yield from records(path)
    require(digest(path) == receipt["trace_sha256"] and load(folder / "receipt.json") == receipt,
            "language trace changed during review")


def prediction(row, candidates):
    if "prediction" not in row:
        return None
    verify(row["prediction"], candidates)
    return {k: row["prediction"][k] for k in ("code", "probability")}


def observe(plan, traces, k, key, pcm):
    expected = entry(k, key, pcm)
    values = {}
    for side, stream in traces.items():
        row = next(stream, None)
        require(row and canonical({name: row[name] for name in expected}) == canonical(expected),
                "missing, reordered or changed language prefix")
        value = prediction(row, plan["origin"]["prompts"])
        error = row["error"]
        require((value is not None and error is None) or (value is None and isinstance(error, str) and error),
                "conflicting prediction and failure")
        values[side] = value if error is None else dict(error=error)
    return values


class Window:
    def __init__(self):
        self.counts = Counter()
        self.outcomes = {side: Counter() for side in SIDES}

    def add(self, clip, key, values, onset_info, previous):
        cell = self.counts
        cell["inputs"] += 1
        if key not in values:
            cell["not_longer"] += 1
            return
        cell["attempted"] += 1
        size = clip["samples"] if key == "whole" else int(key) * RATE
        a, b = onset_info["first_nonzero_sample"], onset_info["first_active_frame_ms"]
        cell["digital_silence"] += int(a is None or a >= size)
        active = b is not None and b * RATE < size * 1000
        cell["no_active_frame"] += int(not active)
        expected = clip["language"]
        observed = []
        for side, counts in self.outcomes.items():
            result = values[key][side]
            code = result.get("code")
            result_type = "unavailable" if code is None else "correct" if code == expected else "wrong"
            counts[result_type] += 1
            if active:
                counts["active_" + result_type] += 1
            if not code:
                continue
            observed.append(code)
            counts["wrong_at_90pct"] += int(code != expected and result["probability"] >= .9)
            if key == "whole":
                other = previous[side]
                counts["paired_with_transcription"] += int(other is not None)
                counts["transcription_changed"] += int(other is not None and code != other)
            else:
                other = values["whole"][side].get("code")
                if other:
                    counts["paired_with_whole"] += 1
                    counts["changed_on_whole"] += int(other != code)
                    counts["corrected_on_whole"] += int(code != expected and other == expected)
                    counts["lost_on_whole"] += int(code == expected and other != expected)
        if len(observed) == len(SIDES):
            cell["both_predicted"] += 1
            cell["disagree"] += int(observed[0] != observed[1])

    def summary(self):
        n = self.counts["attempted"]
        active = n - self.counts["no_active_frame"]
        sides = {}
        for side, values in self.outcomes.items():
            keys = ("unavailable", "correct", "wrong", "wrong_at_90pct",
                    "active_unavailable", "active_correct", "active_wrong",
                    "paired_with_whole", "changed_on_whole", "corrected_on_whole", "lost_on_whole",
                    "paired_with_transcription", "transcription_changed")
            counts = {key: values[key] for key in keys}
            sides[side] = dict(counts, correct_percent=100*values["correct"]/n if n else None,
                               active_correct_percent=100*values["active_correct"]/active if active else None)
        return dict(inputs=self.counts["inputs"], not_longer=self.counts["not_longer"], attempted=n,
                    with_active_frame=active,
                    digital_silence=self.counts["digital_silence"], no_active_frame=self.counts["no_active_frame"],
                    both_predicted=self.counts["both_predicted"], disagree=self.counts["disagree"], **sides)


def summarize(plan, manifest, traces, originals, path):
    groups = defaultdict(lambda: defaultdict(Window))
    windows = [str(w) for w in WINDOWS] + ["whole"]
    failures = 0
    with path.open("xb") as stream:
        for k, pcm in dataset(plan, manifest):
            clip = plan["clips"][k]
            offset = onset(pcm)
            previous = {}
            for side, source_rows in originals.items():
                old = next(source_rows, None)
                require(old and old["index"] == k, "missing or reordered original row")
                previous[side] = old.get("prediction", {}).get("code")
            variants = {}
            for _, key, data in segments(k, pcm):
                variants[key] = observe(plan, traces, k, key, data)
                failures += sum("error" in trial for trial in variants[key].values())
            for lang in ("overall", clip["language"]):
                for key in windows:
                    groups[lang][key].add(clip, key, variants, offset, previous)
            row = dict(index=k, language=clip["language"], samples=clip["samples"], **offset,
                       original=previous, windows=variants)
            stream.write(canonical(row) + b"\n")
    silence = {}
    for seconds in WINDOWS:
        key = str(seconds)
        silence[key] = observe(plan, traces, None, key, bytes(2 * seconds * RATE))
        failures += sum("error" in trial for trial in silence[key].values())
    require(all(next(rows, None) is None for rows in (*traces.values(), *originals.values())), "extra language rows")
    return dict(inputs=len(plan["clips"]), failures=failures, silence_controls=silence, evidence_sha256=digest(path),
                groups={lang: {key: cell.summary() for key, cell in cells.items()} for lang, cells in groups.items()})


def diagnose(args):
    plan = read_plan(args.plan)
    require(args.timeout_s > 0 and 0 <= args.order < plan["workload"].get("orders", 0), "invalid timeout or order")
    inputs_by_side = dict(baseline=args.baseline, candidate=args.candidate)
    previous = {side: source(plan, side, folder) for side, folder in inputs_by_side.items()}
    require(previous["baseline"]["invocation"]["tool_sha256"] == previous["candidate"]["invocation"]["tool_sha256"],
            "different original comparison tools")
    version = fingerprint()
    out = new_dir(args.output, args.plan, args.app, args.registered, args.converted, *inputs_by_side.values())
    threads = str(plan["cpu_fp32"]["threads"])
    traces, originals = {}, {}
    for side, folder in inputs_by_side.items():
        baseline = side == "baseline"
        exe = args.fw_python if baseline else sys.executable
        model = args.converted if baseline else args.registered
        work = out / side
        cmd = [exe, "-IB", Path(__file__), args.app, side, args.plan, args.manifest, folder, model, work]
        result = subprocess.run(cmd, env=dict(os.environ, OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                                               MKL_NUM_THREADS=threads, HF_HUB_OFFLINE="1"),
                                timeout=args.timeout_s)
        require(result.returncode == 0, "language diagnostic process failed on " + side)
        traces[side] = read_trace(plan, previous[side], work)
        originals[side] = iter(records(folder / f"order-{args.order:03}.jsonl"))
    stats = summarize(plan, args.manifest, traces, originals, out / "windows.jsonl")
    require(all(previous[side] == source(plan, side, folder) for side, folder in inputs_by_side.items())
            and read_plan(args.plan) == plan and fingerprint() == version, "language evidence or code changed")
    result = dict(plan_id=plan["plan_id"], order=args.order, scope="cpu_language_diagnostic",
                  owners={side: row["run_id"] for side, row in previous.items()}, failed=bool(stats["failures"]))
    emit(out / "prefixes.json", dict(**result, **stats, vad=False, frame_ms=10, frame_dbfs=THRESHOLD_DBFS,
                                     approval_effect=False, tool_sha256=version,
                                     original_tool_sha256=previous["baseline"]["invocation"]["tool_sha256"]))
    return result


if __name__ == "__main__":
    side = sys.argv[2]
    if side == "baseline":
        sys.path.remove(str(packages))
    execute(app, side, *(Path(v) for v in sys.argv[3:]))
