"""Cross the real input frames and the padded tail for a single CPU disagreement."""
from __future__ import annotations

import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def feature_digest(package):
    """Bind the feature implementation separately from upstream transcribe.py."""
    digest = hashlib.sha256()
    for name in ("audio", "feature_extractor"):
        data = package.locate_file(f"faster_whisper/{name}.py").read_bytes()
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


def upstream():
    """Only the upstream interpreter enters here. No AscendVox paths, labels or hypotheses."""
    import numpy as np
    import faster_whisper as fw
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.feature_extractor import FeatureExtractor

    package = distribution("faster-whisper")
    if not sys.flags.isolated or Path(fw.__file__).resolve() != package.locate_file("faster_whisper/__init__.py").resolve():
        raise ValueError("the upstream distribution must run in isolation")
    fe = FeatureExtractor(feature_size=int(sys.argv[1]))
    module = Path(sys.modules[fw.WhisperModel.__module__].__file__)
    report = dict(version=package.version, module_sha256=hashlib.sha256(module.read_bytes()).hexdigest(),
                  feature_sha256=feature_digest(package), numpy=np.__version__)

    def extract(raw):
        if not raw or len(raw) > 960000 or len(raw) % 2:
            raise ValueError("expected one 30 s window at most")
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        # Mirror the ordinary non-batched generate_segments content_frames cut.
        mel = fe(samples)
        return pad_or_trim(mel[:, :mel.shape[-1] - 1]), mel.shape[-1]-1

    source = sys.stdin.buffer
    if sys.argv[2] == "--digests":
        report["inputs"] = []
        while header := source.read(4):
            n = int.from_bytes(header, "little")
            if len(header) != 4 or not 0 < n <= 960000:
                raise ValueError("invalid probe frame")
            raw = source.read(n)
            if len(raw) != n:
                raise ValueError("short probe frame")
            data, _ = extract(raw)
            report["inputs"].append({name: hashlib.sha256(data.astype(name).tobytes()).hexdigest()
                                     for name in ("float16", "float32")})
    else:
        data, report["frames"] = extract(source.read(960001))
        np.save(sys.argv[2], data, allow_pickle=False)
    print(json.dumps(report))


def before():
    return time.perf_counter(), time.process_time()


def elapsed(stamp):
    return dict(wall_s=time.perf_counter() - stamp[0], process_s=time.process_time() - stamp[1])


def trace(owner, features, prompt, tokens, other, first):
    """Teacher-force only the common prefix. Inspect both choices at the first different token."""
    t = owner.torch
    x = t.from_numpy(features).unsqueeze(0).to(dtype=owner.dtype)
    start = before()
    hidden = owner.run_encoder(x)
    encoder = elapsed(start)
    start = before()
    cache, score = None, 0.
    prefix_equal = True
    for j in range(first+1):
        ids = prompt if j == 0 else [tokens[j-1]]
        result = owner.model.model.decoder(input_ids=t.tensor([ids], dtype=t.long), encoder_hidden_states=hidden,
                                           past_key_values=cache, use_cache=True, return_dict=True)
        cache = result.past_key_values
        logits = owner.model.proj_out(result.last_hidden_state[:, -1]).float()
        logits[0, owner.suppress] = -t.inf
        if j == 0:
            logits[0, owner.first] = -t.inf
        scores = logits.log_softmax(-1) + score
        winner = int(scores.argmax())
        if j < first:
            prefix_equal &= winner == tokens[j]
            score = float(scores[0, tokens[j]])
    x, y = logits[0, [tokens[first], other[first]]].tolist()
    choice = "baseline" if winner == tokens[first] else "candidate" if winner == other[first] else "other"
    return dict(prefix_equal=prefix_equal, choice=choice, baseline_minus_candidate_logit=x-y,
                encoder=encoder, decoder=elapsed(start))


def cpu_pair(args, padding):
    from .plan import read_plan, require
    from .review import read_arm

    plan = read_plan(args.plan)
    require("long_form" not in plan, "this operation needs a single-window plan")
    require("no_repeat_ngram_size" not in plan["decoding"], "repetition blocking requires isolated SDK trials")
    require("language_detection" not in plan, "this operation needs a fixed-language plan")
    require("cpu_fp32" not in plan, "the diagnostic needs a standard FP16 AscendVox candidate")
    require(plan["workload"]["kind"] == "offline" and plan["decoding"]["beam_size"] == 1
            and plan.get("ascend_padding", "waveform") == padding, f"use a greedy {padding}-padding trial")
    require(0 <= args.order < plan["workload"]["orders"], "choose a valid zero-based order")
    base, _ = read_arm(plan, args.baseline, None)
    test, _ = read_arm(plan, args.candidate, None)
    require(base["source"] == test["source"] == "isolated_sdk" and base["binding"]["device"] == "cpu"
            and test["binding"]["device"] == "cpu" and base["binding"]["provider"] == "faster-whisper"
            and test["binding"]["provider"] == "ascendvox" and not base["failures"] and not test["failures"]
            and base["invocation"]["tool_sha256"] == test["invocation"]["tool_sha256"],
            "need a complete upstream CPU trial and an AscendVox CPU trial under the same plan")
    return plan, base, test


def check_upstream(origin, binding):
    from .plan import require
    feature_pin = binding.get("feature_sha256")
    require(origin["version"] == binding["runtime"]["faster-whisper"]
            and origin["module_sha256"] == binding["module_sha256"]
            and origin["numpy"] == binding["numpy"]
            and (feature_pin is None or origin["feature_sha256"] == feature_pin),
            "different upstream front end")
    return feature_pin is not None


def diagnose(args):
    from .plan import emit, inputs, new_dir, read_clip, records, require
    from .worker import load_backend

    plan, base, test = cpu_pair(args, "waveform")
    require(0 <= args.index < len(plan["clips"]), "choose a valid zero-based input index")

    def tokens(folder):
        path = folder / f"order-{args.order:03}.jsonl"
        return next(row["tokens"] for row in records(path) if row["index"] == args.index)
    a, b = tokens(args.baseline), tokens(args.candidate)
    first = next((j for j, (u, v) in enumerate(zip(a, b)) if u != v), None)
    require(first is not None, "choose a lexical disagreement before either sequence ends")
    item = next((row for i, row in enumerate(inputs(args.manifest)) if i == args.index), None)
    require(item, "missing selected input")
    clip, pcm = read_clip(item)
    require(clip == plan["clips"][args.index], "recording differs from plan")
    frames = clip["samples"] // 160
    require(0 < frames < 3000, "need both observed frames and a padded tail")
    import numpy as np
    dest = new_dir(args.output, args.registered, args.plan, args.baseline, args.candidate)
    with tempfile.TemporaryDirectory(dir=dest) as work:
        cache = Path(work) / "mel.npy"
        cmd = [args.fw_python, "-IB", __file__, str(plan["origin"]["mels"]), cache]
        try:
            result = subprocess.run(cmd, input=pcm, stdout=subprocess.PIPE, timeout=120)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("upstream feature extraction timed out") from exc
        require(result.returncode == 0, "upstream feature extractor failed")
        origin = json.loads(result.stdout)
        pinned = check_upstream(origin, base["binding"])
        require(origin["frames"] == frames, "different frame count")
        fw = np.load(cache, allow_pickle=False)
    require(fw.dtype == np.float32 and fw.shape == (plan["origin"]["mels"], 3000)
            and np.isfinite(fw).all() and not np.any(fw[:, frames:]), "unexpected upstream tail")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(test["invocation"]["cpu_threads"])
    start = before()
    model, current = load_backend(plan, test["invocation"], args.registered, dest, args.app)
    ready = elapsed(start)
    with model:
        owner = model._owner
        require(current["loaded"]["probe_sha256"] == test["binding"]["loaded"]["probe_sha256"],
                "parameter readback differs from original trial")
        prompt = plan["origin"]["prompts"][clip["language"]]
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32)/32768
        with owner.torch.inference_mode():
            hf = owner.fe([audio], sampling_rate=16000, return_tensors="pt", padding="max_length",
                          truncation=False).input_features[0].numpy()
            diff = np.abs(hf[:, :frames] - fw[:, :frames])
            cells = {}
            for name, active in (("hf", hf), ("fw", fw)):
                for kind, padding in (("waveform", hf), ("zero", fw)):
                    features = np.concatenate((active[:, :frames], padding[:, frames:]), axis=-1)
                    cells[name + "_" + kind] = trace(owner, features, prompt, a, b, first)
        model._ctx.same(model._ctx.snap)
    repeated = cells["hf_waveform"]["prefix_equal"] and cells["hf_waveform"]["choice"] == "candidate"
    evidence = dict(plan_id=plan["plan_id"], index=args.index, order=args.order, first_token_index=first,
                    upstream=origin, upstream_features_pinned=pinned,
                    frames=frames, tail_frames=3000-frames, median_active_abs=float(np.median(diff)),
                    max_active_abs=float(diff.max()), waveform_tail_range=[float(hf[:, frames:].min()),
                                                                          float(hf[:, frames:].max())],
                    reproduced_choice=repeated, matching_runtime=current["runtime"] == test["binding"]["runtime"],
                    model_ready=ready, cells=cells, scope="cpu_reference")
    emit(dest / "probe.json", evidence)
    return dict(plan_id=plan["plan_id"], first_token_index=first, reproduced_choice=repeated,
                choices={k: v["choice"] for k, v in cells.items()}, failed=not repeated)


if __name__ == "__main__":
    upstream()
