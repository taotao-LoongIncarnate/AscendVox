"""Freeze a measurement before inference. No audio paths or labels in the plan."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import shutil
import tempfile
from importlib.metadata import version

from benchmarks.replay import RATE, schedule
from evaluation.wer import words
from models.whisper.shape import canonical, decode, digest, emit, identity, load, require
from offline.ingest import header

ROOT = Path(__file__).resolve().parents[2]
CT_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json")
SCHEMA = "whisper-pair-v1"
HASH = re.compile("[0-9a-f]{64}")
LANG = re.compile("[a-z]{2,3}")


def new_dir(path, *exclude):
    path = path.absolute()
    require(not path.exists() and not path.is_symlink(), "use a new output directory")
    path = path.resolve()
    require(not any(path.is_relative_to(p.resolve()) for p in (ROOT, *exclude)),
            "write private reports outside the checkout and model directories")
    path.mkdir(mode=0o700, parents=True)
    return path


def records(path):
    """Strict JSONL. Never skip malformed or blank rows."""
    require(path.is_file() and not path.is_symlink(), "expected a regular JSONL file")
    with path.open("rb") as stream:
        for i, line in enumerate(stream):
            row = decode(line)
            require(isinstance(row, dict), f"expected object at row {i}")
            yield row


def inputs(manifest):
    for row in records(manifest):
        require(set(row) == {"request_id", "language", "path"} and
                all(isinstance(value, str) and value.strip() for value in row.values())
                and LANG.fullmatch(row["language"]), "expected request_id, language and path")
        path = manifest.parent / row["path"]
        require(path.suffix.lower() == ".wav" and path.is_file(), "use local PCM16 mono 16 kHz WAV")
        yield row["request_id"], row["language"], path


def read_clip(item, *, continuous=False):
    rid, lang, path = item
    if continuous:
        from .long_form import read_wave
        size, pcm = read_wave(path)
    else:
        size, pcm = header(path, fetch=True)
    return dict(request_id=rid, language=lang, samples=size, pcm_sha256=hashlib.sha256(pcm).hexdigest()), pcm


def check_clips(clips, prompts, online, *, continuous=False):
    ids, pcm = set(), set()
    require(clips, "empty workload")
    require(not (continuous and online), "--long-form is offline only")
    for i, row in enumerate(clips):
        rid, lang, size, h = (row[k] for k in ("request_id", "language", "samples", "pcm_sha256"))
        require(isinstance(rid, str) and rid.strip(), f"invalid request ID at row {i}")
        require(isinstance(lang, str) and LANG.fullmatch(lang), f"invalid language code at row {i}")
        require(lang in prompts, f"unsupported language {lang} at row {i} for the registered model")
        require(isinstance(h, str) and HASH.fullmatch(h), f"invalid PCM digest at row {i}")
        require(rid not in ids, f"duplicate request ID at row {i}")
        require(h not in pcm, f"duplicate PCM at row {i}")
        require(type(size) is int and size >= 1 and (continuous or size <= 30 * RATE), f"outside a 30 s single window at row {i}")
        if online:
            require(2 * RATE <= size <= 4 * RATE, f"online trials need 2 to 4 s recordings at row {i}")
        ids.add(rid)
        pcm.add(h)


def annotation_rows(path, clips):
    # Keep labels in the review process only. Use the same file digest as replay-registered.
    if not path:
        return None, None, None
    pin = digest(path)
    values, group = {}, {}
    languages = {row["request_id"]: row["language"] for row in clips}
    for row in records(path):
        rid = row["request_id"]
        require(isinstance(rid, str) and rid not in values and isinstance(row["reference"], str)
                and words(row["reference"]), "duplicate label or empty reference")
        require("language" not in row or row["language"] == languages.get(rid),
                "reference language differs from the manifest")
        values[rid] = words(row["reference"])
        if "cluster" in row:
            require(isinstance(row["cluster"], str) and row["cluster"].strip(), "invalid cluster")
            group[rid] = row["cluster"]
    require(set(values) == {r["request_id"] for r in clips} and digest(path) == pin,
            "labels must match all evaluation IDs and stay unchanged")
    require(not group or group.keys() == values.keys(), "supply a cluster for every label or none")
    keys = [row["request_id"] for row in clips]
    return pin, [values[rid] for rid in keys], [group[rid] for rid in keys] if group else None


def annotations(path, clips):
    pin, values, group = annotation_rows(path, clips)
    # Replace any speaker/session names with local sequence numbers before export.
    codes, clusters = {}, []
    if group:
        for name in group:
            clusters.append(codes.setdefault(name, len(codes)))
    return pin, values, clusters or None


def labels(path, clips):
    return annotations(path, clips)[:2]


def source(card):
    spec = card["spec"]
    return dict(model_id=card["model_id"], files=card["files"], prompts=spec["prompts"],
                suppress=spec["suppress"], first=spec["first"], eos=spec["eos"],
                vocab=spec["vocab"], mels=spec["geometry"]["num_mel_bins"])


def ct_pins(folder, *, published=False, mels=None):
    """The local converter and a third-party FP16 export have separate file contracts."""
    require(folder.is_dir() and not folder.is_symlink(), "expected a local CT2 directory")
    names = {x.name for x in folder.iterdir()}
    if published:
        vocab = names & {"vocabulary.json", "vocabulary.txt"}
        required = {"model.bin", "config.json", "tokenizer.json"} | vocab
        require(len(vocab) == 1 and names in (required, required | {"preprocessor_config.json"}),
                "use only CT2 model, config, tokenizer, one vocabulary and optional preprocessor")
        require("preprocessor_config.json" in names or mels == 80,
                "upstream faster-whisper assumes 80 mel bins when the preprocessor is absent")
    else:
        require(names == set(CT_FILES), "expected only the five local-conversion files")
    pins = {}
    for name in sorted(names):
        path = folder / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0, "missing CT2 input")
        pins[name] = digest(path)
    return pins


def check_ct(folder, origin, expected=None):
    lineage = load(folder / "lineage.json")
    mode = lineage.get("mode", "local_conversion")
    require(mode in ("local_conversion", "registered_ct2"), "unknown conversion origin")
    copied = mode == "registered_ct2"
    pins = ct_pins(folder / "model", published=copied, mels=origin["mels"])
    require(lineage["schema"] == SCHEMA and lineage["model_id"] == origin["model_id"]
            and lineage["source"] == origin["files"] and lineage["storage"] == "float16"
            and lineage["converted"] == pins, "CTranslate2 files or source lineage changed")
    if copied:
        require(lineage["source_export"] == pins, "CT2 export changed during import")
    else:
        require(all(lineage["source"][k] == pins[k] for k in ("tokenizer.json", "preprocessor_config.json")),
                "converted tokenizer or preprocessor differs from the registration")
    require(expected is None or lineage == expected, "not the converted model frozen for this trial")
    return lineage


def check_metadata(card, metadata, *, converted=False):
    """Verify all four metadata files including fields outside the tensor schema."""
    expected = {k: v for k, v in card["files"].items() if k != "model.safetensors"}

    def pins(values):
        return {name: hashlib.sha256(canonical(value) + b"\n").hexdigest() for name, value in values.items()}

    if pins(metadata) == expected:
        return None
    spec = card["spec"]
    # CT2's format has no BOS field. The official English HF exports use
    # SOT as BOS, while importing the CT2 file alone implies EOT as BOS.
    # Only a conversion from this exact registration may recover that field.
    if converted and spec.get("multilingual") is False and spec["eos"] == 50256:
        names = ("config.json", "generation_config.json")
        require(set(spec["prompts"]) == {"en"} and spec["prompts"]["en"][0] == 50257
                and all(metadata[k]["bos_token_id"] == metadata[k]["eos_token_id"] == 50256
                        and metadata[k]["decoder_start_token_id"] == 50257 for k in names),
                "invalid English CT2 decoder boundary")
        restored = dict(metadata)
        for key in names:
            restored[key] = dict(metadata[key], bos_token_id=50257)
        if pins(restored) == expected:
            return dict(registered_bos=50257, ct2_implicit_bos=50256, prompt_start=50257)
    raise ValueError("CT2 decoding, tokenizer or feature metadata differs from the registration")


def check_tensors(card, snapshot, converted, *, local=False):
    """Undo CT2 QKV packing and compare every FP16 byte against the source."""
    from models.whisper.registry import plan_import, tensor_header

    imported = plan_import(converted, sorted(card["spec"]["prompts"]))
    require(imported.format == "ctranslate2-v6" and set(imported.dtypes) == {"F16"},
            "need an FP16 CT2 export, use convert on the canonical registration for other formats")
    bos = check_metadata(card, imported.metadata, converted=local)
    weights = snapshot / "model.safetensors"
    header, base = tensor_header(weights)
    require(imported.spec == card["spec"]
            and header.keys() == imported.parts.keys(), "CT2 geometry, masks or token semantics differ")
    with weights.open("rb") as stream:
        for name, info in header.items():
            begin, end = info["data_offsets"]
            stream.seek(base + begin)
            for block in imported.read(imported.parts[name]):
                require(stream.read(len(block)) == block, "CT2 parameter differs from registration: " + name)
            require(stream.tell() == base + end, "CT2 tensor size mismatch")
    return len(header), bos


def pin_ct2(args):
    """Preserve an original local release byte-for-byte after validating its own registration."""
    from models.whisper.registry import verify

    card, snapshot = verify(args.registered, args.expect_id)
    require(not card["spec"]["lexical_extensions"], "upstream decoder discards tokens above EOT")
    origin = source(card)
    pins = ct_pins(args.ct2, published=True, mels=origin["mels"])
    verified, _ = check_tensors(card, snapshot, args.ct2)
    dst = new_dir(args.output, args.ct2, snapshot.parent)
    model = dst / "model"
    model.mkdir()
    for name in pins:
        shutil.copyfile(args.ct2 / name, model / name)
    require(ct_pins(args.ct2, published=True, mels=origin["mels"]) == pins
            and ct_pins(model, published=True, mels=origin["mels"]) == pins
            and verify(args.registered, args.expect_id)[0] == card, "model changed during copy")
    lineage = dict(schema=SCHEMA, mode="registered_ct2", model_id=card["model_id"], source=card["files"],
                   storage="float16", source_export=pins, converted=pins, tensors_checked=verified)
    emit(dst / "lineage.json", lineage)
    check_ct(dst, origin, lineage)
    return dict(model_id=card["model_id"], conversion_sha256=identity(lineage), tensors_checked=verified)


def convert(args):
    """Only a locally verified, canonical registration can be a conversion source."""
    from models.whisper.registry import verify
    from ctranslate2.converters import TransformersConverter

    card, snapshot = verify(args.registered, args.expect_id)
    require(not card["spec"]["lexical_extensions"], "upstream decoder discards tokens above EOT")
    dst = new_dir(args.output, snapshot.parent)
    files = ["tokenizer.json", "preprocessor_config.json"]
    converter = TransformersConverter(str(snapshot), copy_files=files, load_as_float16=True,
                                      trust_remote_code=False)
    # CT2 creates its own destination. Never offer it an existing tree to replace.
    with tempfile.TemporaryDirectory(dir=dst) as work:
        model = Path(work) / "model"
        converter.convert(str(model), quantization="float16")
        verified, bos = check_tensors(card, snapshot, model, local=True)
        require(verify(args.registered, args.expect_id)[0] == card, "model changed during conversion")
        model.rename(dst / "model")
    lineage = dict(schema=SCHEMA, model_id=card["model_id"], source=card["files"],
                   storage="float16", converted=ct_pins(dst / "model"), tensors_checked=verified,
                   converter={k: version(k) for k in ("ctranslate2", "transformers", "torch", "tokenizers")})
    if bos:
        lineage["implicit_bos"] = bos
    emit(dst / "lineage.json", lineage)
    check_ct(dst, source(card), lineage)
    return dict(model_id=card["model_id"], conversion_sha256=identity(lineage))


def options(origin, beam, ngram=0):
    require(type(beam) is int and 1 <= beam <= 16, "beam must be in 1..16")
    require(type(ngram) is int and 0 <= ngram <= 256, "repetition window must be 0..256")
    extra = {"no_repeat_ngram_size": ngram} if ngram else {}
    return dict(**extra, task="transcribe", beam_size=beam, temperature=0.0, word_timestamps=False,
                condition_on_previous_text=False, vad_filter=False, without_timestamps=True,
                max_new_tokens=256, no_speech_threshold=None, log_prob_threshold=None,
                compression_ratio_threshold=None,
                length_penalty=1.0, suppress_blank=True, suppress_tokens=origin["suppress"])


def generation_budget(origin, steps):
    """The SDKs count length differently. This profile has no history or lexical prefix."""
    require(type(steps) is int and 4 <= steps <= 224, "use 4..224 greedy decode steps")
    prompts = origin["prompts"].values()
    widths = {len(p) for p in prompts}
    require(widths in ({2}, {4}), "need uniform two- or four-token Whisper prompts")
    width, = widths
    # CT2 v4.6.2 whisper.cc: min(max_length/2, max_length-start_step).
    # For these short prompts the first term binds. FW adds the prompt width.
    # AscendVox search.py allows exactly one further decision for EOS.
    return dict(policy="greedy-steps-v1", steps=steps, prompt_tokens=width,
                max_new_tokens={"ascendvox": steps - 1, "faster-whisper": 2*steps - width},
                upstream={"faster-whisper": "1.2.1", "ctranslate2": "4.6.2"})


def sdk_budget(plan, provider, runtime):
    """Return the actual API argument and exclusive successful transcript length."""
    cap = plan["decoding"]["max_new_tokens"]
    if "generation_budget" in plan:
        profile = plan["generation_budget"]
        if provider == "faster-whisper":
            require(all(runtime.get(k) == v for k, v in profile["upstream"].items()),
                    "matched steps require faster-whisper 1.2.1 and CTranslate2 4.6.2")
        return profile["max_new_tokens"][provider], profile["steps"]
    # Keep legacy API settings, but do not accept a full un-terminated CT2 sequence
    # as a success just because the requested cap is larger than the search limit.
    if (provider == "faster-whisper" and runtime.get("faster-whisper") == "1.2.1"
            and runtime.get("ctranslate2") == "4.6.2" and plan["decoding"]["beam_size"] == 1):
        widths = {len(p) for p in plan["origin"]["prompts"].values()}
        if widths in ({2}, {4}):
            return cap, min(cap, (cap + next(iter(widths))) // 2)
    return cap, cap


def check_decoding(plan):
    decode = plan["decoding"]
    size = decode.get("no_repeat_ngram_size", 0)
    expected = options(plan["origin"], decode["beam_size"], size)
    if "generation_budget" in plan:
        profile = plan["generation_budget"]
        require(isinstance(profile, dict) and decode["beam_size"] == 1
                and canonical(profile) == canonical(generation_budget(plan["origin"], profile.get("steps"))),
                "matched steps require the frozen greedy generation budget")
        expected["max_new_tokens"] = profile["steps"]
    require(canonical(decode) == canonical(expected),
            "unexpected or conflicting decoding options")
    require(not size or (plan["workload"]["kind"] == "offline" and "long_form" not in plan),
            "repetition blocking requires single-window offline SDK trials")


def arrivals(clips, lanes, seconds, seed):
    require(all(type(x) is int for x in (lanes, seconds, seed)) and 2 <= lanes <= 256 and
            lanes % 2 == 0 and 30 <= seconds <= 3600 and seconds % 30 == 0,
            "use even 2..256 lanes and complete 30 s windows up to one hour")
    return schedule([row["samples"] for row in clips], lanes, seconds, seed)


def schedule_pin(events):
    # replay-registered uses json.dumps with its default separators.
    import json
    return hashlib.sha256(json.dumps(events, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def workload(clips, args):
    if args.lanes is None:
        require(args.seconds is args.seed is args.driver is None, "use --lanes for online replay")
        n = 2 if args.orders is None else args.orders
        require(1 <= n <= 100, "use 1..100 identical offline orders")
        return dict(kind="offline", orders=n, planned=len(clips) * n)
    require(args.orders is None, "online and offline are separate workloads")
    seconds = 1800 if args.seconds is None else args.seconds
    seed = 1217 if args.seed is None else args.seed
    events = arrivals(clips, args.lanes, seconds, seed)
    return dict(kind="online", lanes=args.lanes, driver=args.driver or "threads", seconds=seconds, seed=seed, planned=len(events),
                schedule_sha256=schedule_pin(events), first_ms=120, final_ms=200)


def check_limits(policy, labeled, clips):
    require(policy["metric"] in ("wer", "cer", "mixed"), "metric must be wer, cer or mixed")
    if policy["metric"] == "mixed":
        languages = {c["language"] for c in clips}
        chars = policy.get("cer_languages")
        require(labeled and isinstance(chars, list) and chars and all(isinstance(s, str) for s in chars)
                and chars == sorted(set(chars)) and set(chars) < languages,
                "mixed scoring needs labels and a nonempty distinct subset of languages scored by CER")
    else:
        require("cer_languages" not in policy, "--cer-languages needs --metric mixed")
    for key in ("max_delta_pp", "max_error_percent", "max_clip_percent"):
        v = policy[key]
        require(v is None or (labeled and type(v) in (int, float) and math.isfinite(v) and v >= 0),
                f"need references and a finite nonnegative {key}")


def freeze(args):
    from models.whisper.registry import verify

    card, snapshot = verify(args.registered, args.expect_id)
    origin = source(card)
    ct = check_ct(args.converted, origin) if args.converted else None
    if ct:
        verified, bos = check_tensors(card, snapshot, args.converted / "model", local=ct.get("mode") != "registered_ct2")
        require(verified == ct["tensors_checked"] and bos == ct.get("implicit_bos"),
                "CT2 parameter count or implicit metadata changed")
    continuous = getattr(args, "long_form", False)
    clips = [read_clip(row, continuous=continuous)[0] for row in inputs(args.manifest)]
    check_clips(clips, origin["prompts"], args.lanes is not None, continuous=continuous)
    label_pin, _, groups = annotation_rows(args.references, clips)
    policy = dict(metric=args.metric, max_delta_pp=args.max_delta_pp, max_error_percent=args.max_error_percent,
                  max_clip_percent=args.max_clip_percent)
    if getattr(args, "cer_languages", None) is not None:
        policy["cer_languages"] = sorted(args.cer_languages)
    check_limits(policy, label_pin is not None, clips)
    body = dict(schema=SCHEMA, origin=origin, conversion=ct, clips=clips, corpus=args.corpus,
                decoding=options(origin, args.beam_size, getattr(args, "no_repeat_ngram_size", 0)), labels_sha256=label_pin,
                ascend_padding=args.ascend_padding,
                workload=workload(clips, args), policy=policy)
    if getattr(args, "decode_steps", None) is not None:
        body["generation_budget"] = generation_budget(origin, args.decode_steps)
        # Replay and scoring use an exclusive length including the decision for EOS.
        body["decoding"]["max_new_tokens"] = args.decode_steps
    from . import language, splits
    language.freeze(args, body)
    if continuous:
        from .long_form import profile
        body["long_form"] = profile(body)
    if getattr(args, "segment_times", False):
        from .long_form import SEGMENT_TIMES
        require(continuous, "--segment-times requires --long-form")
        body["segment_times"] = SEGMENT_TIMES
    if getattr(args, "require_text_verification", False):
        from . import verify_text
        body["text_verification"] = verify_text.PROFILE
        verify_text.validate(body)
    check_decoding(body)
    prior = splits.freeze(args, body, groups)
    threads = getattr(args, "cpu_threads", None)
    if getattr(args, "cpu_fp32", False):
        from .precision import freeze_cpu
        body["cpu_fp32"] = freeze_cpu(body, card, snapshot, 1 if threads is None else threads)
    else:
        require(threads is None, "freeze --cpu-threads requires --cpu-fp32")
    out = new_dir(args.output, args.registered, *prior, *([args.converted] if args.converted else []))
    emit(out / "plan.json", dict(plan_id=identity(body), **body))
    return dict(plan_id=identity(body), inputs=len(clips), model_id=card["model_id"], **body["workload"])


def read_plan(folder):
    plan = load(folder / "plan.json", limit=128 << 20)
    pin = plan.pop("plan_id")
    require(plan["schema"] == SCHEMA and identity(plan) == pin, "bad or changed benchmark plan")
    plan["plan_id"] = pin
    require(plan.get("ascend_padding", "waveform") in ("waveform", "faster_whisper"),
            "unsupported feature policy")
    if "cpu_fp32" in plan:
        from .precision import validate_cpu
        validate_cpu(plan)
    origin, workload = plan["origin"], plan["workload"]
    check_clips(plan["clips"], origin["prompts"], workload["kind"] == "online", continuous="long_form" in plan)
    if "long_form" in plan:
        from .long_form import profile
        require(canonical(plan["long_form"]) == canonical(profile(plan)), "changed continuous window evidence")
    if "segment_times" in plan:
        from .long_form import SEGMENT_TIMES
        require("long_form" in plan and canonical(plan["segment_times"]) == canonical(SEGMENT_TIMES),
                "unexpected SDK segment clock")
    from . import language, splits
    if "text_verification" in plan:
        from . import verify_text
        verify_text.validate(plan)
    language.validate(plan)
    splits.validate(plan)
    check_limits(plan["policy"], bool(plan["labels_sha256"]), plan["clips"])
    check_decoding(plan)
    if workload["kind"] == "offline":
        n = workload["orders"]
        require(type(n) is int and 1 <= n <= 100 and workload["planned"] == n * len(plan["clips"]),
                "bad offline plan")
    else:
        require(workload["kind"] == "online" and workload["driver"] in ("threads", "asyncio")
                and workload["first_ms"] == 120 and workload["final_ms"] == 200,
                "bad replay plan")
    return plan


def resolve_events(plan):
    w = plan["workload"]
    events = arrivals(plan["clips"], w["lanes"], w["seconds"], w["seed"])
    require(len(events) == w["planned"] and schedule_pin(events) == w["schedule_sha256"],
            "replay schedule changed")
    return events
