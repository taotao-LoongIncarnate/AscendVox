"""Replay token disagreements with and without intermediate FP16 rounding on CPU."""
from __future__ import annotations

import hashlib
from itertools import zip_longest
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

if __name__ == "__main__":
    app = Path(sys.argv[2]).resolve(strict=True)
    packages = app if (app / "core").is_dir() else app.parent
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(packages), str(app)]

from evaluation.wer import words
from whisper_eval.plan import HASH, digest, emit, identity, inputs, load, new_dir, read_clip, records, require
from whisper_eval.probe import check_upstream, cpu_pair


CPU_MODE = "fp16_storage_float32_compute"


def require_cpu_plan(plan, threads):
    require(plan["workload"]["kind"] == "offline" and plan.get("ascend_padding") == "faster_whisper"
            and plan["conversion"] and plan["conversion"]["storage"] == "float16"
            and type(threads) is int and 1 <= threads <= 256,
            "FP32 verification requires an offline plan, --converted, --ascend-padding faster_whisper and 1..256 threads")


def validate_cpu(plan):
    frozen = plan["cpu_fp32"]
    require_cpu_plan(plan, frozen["threads"])
    proof = frozen["expanded"]
    require(frozen["arithmetic"] == CPU_MODE and type(frozen["probes"]) is int and frozen["probes"] in (5, 6)
            and HASH.fullmatch(frozen["probe_sha256"]) and HASH.fullmatch(proof["sha256"])
            and type(proof["tensors"]) is int and proof["tensors"] == plan["conversion"]["tensors_checked"]
            and proof["tensors"] > 0 and type(proof["elements"]) is int and proof["elements"] > 0
            and proof["tied"] is (frozen["probes"] == 5), "inconsistent FP32 parameter evidence")


def freeze_cpu(plan, card, snapshot, threads):
    """Expand canonical little-endian halves in bounded blocks, independently of PyTorch."""
    require_cpu_plan(plan, threads)
    import numpy as np
    from models.whisper.registry import tensor_header
    from .eager import fingerprint

    weights = snapshot / "model.safetensors"
    header, offset = tensor_header(weights)
    spec = card["spec"]
    count, probe = fingerprint(weights, header, offset, spec)
    layers, elements = {}, 0
    with weights.open("rb") as stream:
        for name, row in header.items():
            begin, end = row["data_offsets"]
            require(row["dtype"] == "F16", "expected canonical registered FP16")
            stream.seek(offset + begin)
            h = hashlib.sha256()
            for base in range(begin, end, 1 << 20):
                n = min(end - base, 1 << 20)
                data = stream.read(n)
                require(len(data) == n, "incomplete FP16 input")
                h.update(np.frombuffer(data, dtype="<f2").astype("<f4"))
            layers[name] = (row["shape"], h.hexdigest())
            elements += (end - begin) // 2
    require(digest(weights) == plan["origin"]["files"]["model.safetensors"], "changed registered weights")
    proof = dict(sha256=identity(layers), elements=elements, tensors=len(layers), tied=spec["tied"])
    profile = dict(arithmetic=CPU_MODE, threads=threads, expanded=proof, probes=count, probe_sha256=probe)
    validate_cpu(dict(plan, cpu_fp32=profile))
    return profile


def check_loaded(frozen, model):
    """Hash each live FP32 tensor directly, without rounding it back to half precision."""
    owner = model._owner
    t = owner.torch
    require(model.compute_type == "float32" and owner.dtype == t.float32 and owner.device == "cpu"
            and owner.cpu_cache_bytes == 0 and t.get_num_threads() == frozen["threads"],
            "unexpected arithmetic, thread count or device")
    state = owner.model.state_dict()
    tied = state["proj_out.weight"].data_ptr() == state["model.decoder.embed_tokens.weight"].data_ptr()
    layers, elements = {}, 0
    for name, tensor in state.items():
        require(tensor.device.type == "cpu" and tensor.dtype == t.float32 and tensor.is_contiguous(),
                "expected contiguous FP32 CPU parameters")
        if tied and name == "proj_out.weight":
            continue
        array = tensor.detach().numpy()
        h = hashlib.sha256(array.astype("<f4", copy=False))
        layers[name] = (list(tensor.shape), h.hexdigest())
        elements += tensor.numel()
    proof = dict(sha256=identity(layers), elements=elements, tensors=len(layers), tied=tied)
    require(identity(proof) == identity(frozen["expanded"]), "loaded FP32 values differ from expanded registration")
    return proof


def check_receipt(frozen, evidence, binding, loaded):
    proof = frozen["expanded"]
    require(identity(evidence["expanded"]) == identity(proof)
            and binding["cpu_reference"] == evidence["arithmetic"] == frozen["arithmetic"] == CPU_MODE
            and binding["dtype"] == loaded["dtype"] == "float32" and binding["device"] == loaded["device"] == "cpu"
            and type(binding["threads"]) is int and binding["threads"] == frozen["threads"]
            and type(binding["cpu_cache_limit_bytes"]) is int and binding["cpu_cache_limit_bytes"] == 0
            and binding["graph_key"] == identity({k: v for k, v in binding.items() if k != "graph_key"})
            and type(loaded["parameters_checked"]) is type(loaded["probes"]) is int
            and loaded["parameters_checked"] == proof["tensors"] + int(proof["tied"])
            and loaded["probes"] == frozen["probes"] and loaded["probe_sha256"] == frozen["probe_sha256"],
            "different FP32 graph, loaded parameters, sample or arithmetic policy")


def fork(a, b):
    """Trailing deletions diverge at the first EOS on the shorter side."""
    return next((i for i, (x, y) in enumerate(zip_longest(a, b)) if x != y), None)


def disagree(args, plan):
    name = f"order-{args.order:03}.jsonl"
    left, right = records(args.baseline / name), records(args.candidate / name)
    for i, (x, y, raw, clip) in enumerate(zip(left, right, inputs(args.manifest), plan["clips"], strict=True)):
        if args.indices is not None and i not in args.indices:
            continue
        first = fork(x["tokens"], y["tokens"])
        if first is None:
            continue
        observed, pcm = read_clip(raw)
        require(observed == clip and x["index"] == y["index"] == i, "changed input or result position")
        yield i, first, x, y, pcm, clip["language"]


def inspect_call(owner, infer, event, eos, expected):
    """Observe real SDK execution. Hooks read activations but do not change the outputs."""
    i, first, a, b, pcm, language = event
    alternatives = [(r["tokens"] + [eos])[first] for r in (a, b)]
    evidence = {}
    count = 0

    def features(module, args):
        x = args[0]
        require("features_equal" not in evidence and x.shape[0] == 1 and x.dtype == owner.dtype,
                "expected exactly one encoder call on the selected arithmetic path")
        evidence["features_equal"] = hashlib.sha256(x.detach().numpy().tobytes()).hexdigest() == expected

    def projection(module, args, y):
        nonlocal count
        count += 1
        # The SDK projects SOT for silence once, then each lexical step and EOS.
        if count == first + 2:
            t = owner.torch
            bias = None if module.bias is None else module.bias.float()
            raw = t.nn.functional.linear(args[0].float(), module.weight.float(), bias)
            native = y[0, alternatives].float()
            unrounded = raw[0, alternatives]
            require(t.equal(raw.to(y.dtype), y), "output projection or arithmetic differs from the CPU contract")
            evidence["logit_gap"] = float(native[0] - native[1])
            evidence["before_projection_rounding_gap"] = float(unrounded[0] - unrounded[1])

    with owner.enc.register_forward_pre_hook(features), owner.model.proj_out.register_forward_hook(projection):
        result = infer(pcm, language)
    if result["error"]:
        return dict(error=result["error"], features_equal=evidence.get("features_equal"))
    tokens = result["tokens"]
    require("features_equal" in evidence and count == len(tokens) + 2, "unexpected greedy decoder call sequence")
    common = tokens[:first] == a["tokens"][:first]
    if not common:
        # Gaps under a different prefix cannot explain the original choice.
        evidence.pop("logit_gap", None)
        evidence.pop("before_projection_rounding_gap", None)
    else:
        require("logit_gap" in evidence, "missing the selected projection")
        chosen = (tokens + [eos])[first]
        evidence["choice"] = ("baseline" if chosen == alternatives[0] else
                              "candidate" if chosen == alternatives[1] else "other")
    return dict(error=None, prefix_equal=common, **evidence,
                baseline_tokens_equal=tokens == a["tokens"], candidate_tokens_equal=tokens == b["tokens"],
                candidate_text_equal=result["text"] == b["text"],
                baseline_words_equal=words(result["text"]) == words(a["text"]),
                candidate_words_equal=words(result["text"]) == words(b["text"]),
                first_difference_from_baseline=fork(tokens, a["tokens"]))


def worker(path, mode, app):
    from whisper_eval.worker import Inference, load_backend

    require(sys.flags.isolated and __debug__ and mode in ("float16", "float32"), "use isolated diagnostic mode")
    job = load(path)
    args = SimpleNamespace(**{k: Path(v) for k, v in job["paths"].items()},
                           indices=set(job["indices"]), order=job["order"])
    plan, _, test = cpu_pair(args, "faster_whisper")
    require(plan["plan_id"] == job["plan_id"] and test["run_id"] == job["run_id"], "changed measurement")
    folder = path.parent / mode
    folder.mkdir()
    model, binding = load_backend(plan, test["invocation"], args.registered, folder, app)
    output = {}
    with model:
        keys = ("module_sha256", "runtime", "loaded", "graph_key", "feature_padding")
        require(all(binding[k] == test["binding"][k] for k in keys), "different registered model, code or runtime")
        owner = model._owner
        t = owner.torch
        require(owner.device == "cpu" and owner.dtype == t.float16, "expected FP16 storage on CPU")
        if mode == "float32":
            # This private process exits after the diagnostic. The stored FP16
            # values are only widened, never replaced or written to the registry.
            owner.model.float()
            owner.dtype = t.float32
        require(all(p.device.type == "cpu" and p.dtype == owner.dtype for p in owner.model.parameters()),
                "unexpected arithmetic or device in diagnostic")
        infer = Inference(model, plan, "ascendvox")
        for event, expected in zip(disagree(args, plan), job["features"], strict=True):
            output[str(event[0])] = inspect_call(owner, infer, event, plan["origin"]["eos"], expected[mode])
        model._ctx.same(model._ctx.snap)
    emit(path.parent / (mode + ".json"), output)


def summarize(rows):
    half = [row["float16"] for row in rows]
    wide = [row["float32"] for row in rows]
    return dict(disagreements=len(rows),
                reproduced=sum(not r["error"] and r["candidate_tokens_equal"] and r["candidate_text_equal"]
                               for r in half),
                identical_features=sum(bool(a.get("features_equal") and b.get("features_equal"))
                                       for a, b in zip(half, wide, strict=True)),
                rounded_ties=sum(r.get("logit_gap") == 0 for r in half),
                float32_failed=sum(bool(r["error"]) for r in wide),
                float32_matches_baseline_choice=sum(r.get("choice") == "baseline" for r in wide),
                float32_matches_baseline_tokens=sum(bool(r.get("baseline_tokens_equal")) for r in wide),
                float32_matches_baseline_words=sum(bool(r.get("baseline_words_equal")) for r in wide))


def diagnose(args):
    require(args.timeout_s > 0, "timeout must be positive")
    plan, base, test = cpu_pair(args, "faster_whisper")
    require(base["binding"]["compute_type"] == "float32" and base["binding"].get("feature_sha256"),
            "need original float32 CT2 and a pinned feature extractor")
    out = new_dir(args.output, args.plan, args.registered, args.baseline, args.candidate)
    with tempfile.TemporaryDirectory(dir=out) as work:
        folder = Path(work)
        selected, rows = [], []
        with tempfile.TemporaryFile(dir=folder) as audio:
            for i, first, a, b, pcm, _ in disagree(args, plan):
                selected.append(i)
                rows.append(dict(index=i, first_token_index=first,
                                 normalized_words_changed=words(a["text"]) != words(b["text"])))
                audio.write(len(pcm).to_bytes(4, "little"))
                audio.write(pcm)
            require(selected and (args.indices is None or selected == sorted(args.indices)),
                    "select distinct rows with a token disagreement")
            audio.seek(0)
            cmd = [args.fw_python, "-IB", Path(__file__).with_name("probe.py"), str(plan["origin"]["mels"]),
                   "--digests"]
            producer = subprocess.run(cmd, stdin=audio, stdout=subprocess.PIPE, timeout=args.timeout_s)
            require(producer.returncode == 0, "upstream feature extraction failed")
            upstream = json.loads(producer.stdout)
            require(check_upstream(upstream, base["binding"]), "missing feature fingerprint")
        paths = {k: str(getattr(args, k).absolute()) for k in
                 ("plan", "baseline", "candidate", "registered", "manifest")}
        emit(folder / "job.json", dict(plan_id=plan["plan_id"], run_id=test["run_id"], paths=paths,
                                        indices=selected, order=args.order, features=upstream.pop("inputs")))
        threads = str(test["invocation"]["cpu_threads"])
        for mode in ("float16", "float32"):
            cmd = [sys.executable, "-IB", __file__, mode, args.app, folder / "job.json"]
            child = subprocess.run(cmd, env=dict(os.environ, OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                                                  MKL_NUM_THREADS=threads), timeout=args.timeout_s)
            require(child.returncode == 0, "arithmetic probe failed for " + mode)
            values = load(folder / (mode + ".json"))
            for row in rows:
                row[mode] = values[str(row["index"])]
    summary = summarize(rows)
    report = dict(plan_id=plan["plan_id"], scope="cpu_precision_diagnostic", order=args.order,
                  baseline_run=base["run_id"], candidate_run=test["run_id"], upstream=upstream,
                  only_disagreements=True, summary=summary, rows=rows)
    emit(out / "precision.json", report)
    return dict(plan_id=plan["plan_id"], **summary, failed=bool(summary["float32_failed"]) or
                summary["reproduced"] != len(rows) or summary["identical_features"] != len(rows))


if __name__ == "__main__":
    worker(Path(sys.argv[3]), sys.argv[1], app)
