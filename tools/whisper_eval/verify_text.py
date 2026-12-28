"""Decode SDK or registered eager receipts in a separate interpreter, outside both timing spans."""
from __future__ import annotations

from collections import Counter
import hashlib
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    # Load the installed decoder before making the application's bookkeeping
    # packages visible. No code from model, input or recorded-tool directories.
    if not (sys.flags.isolated and __debug__):
        sys.exit("need isolated Python")
    try:
        import tokenizers
        import tokenizers.tokenizers as binary
    except ImportError:
        sys.exit("install the pinned tokenizers release in the review interpreter")
    root = Path(__file__).resolve().parents[2]
    app = Path(sys.argv[1]).resolve(strict=True)
    sys.path[:0] = [str(root / "tools"), str(app if (app / "core").is_dir() else app.parent)]

from whisper_eval import long_form
from whisper_eval.plan import HASH, canonical, check_ct, check_tensors, decode, digest, identity, read_plan, records, require, source
from whisper_eval.run import tool_fingerprint

PROFILE = dict(version="0.22.2", decoder="tokenizers.ByteLevel", join="verbatim", scope="offline_sdk")


def validate(plan):
    require(plan["workload"]["kind"] == "offline", "text verification needs offline SDK receipts")
    if "text_verification" in plan:
        require(canonical(plan["text_verification"]) == canonical(PROFILE), "different text verification policy")


def requested(args, plan):
    enabled = getattr(args, "verify_text", None) is not None
    require(enabled or "text_verification" not in plan, "this plan requires --verify-text REGISTERED")
    if enabled:
        validate(plan)
    else:
        require(not (getattr(args, "recorded_tools", None) or getattr(args, "verify_ct2", None)),
                "recorded tools and CT2 readback require --verify-text REGISTERED")
    return enabled


def snapshot(plan, registered, converted, upstream):
    from models.whisper.registry import verify

    package = distribution("tokenizers")
    require(tokenizers.__version__ == package.version == PROFILE["version"], "different tokenizers version")
    module = Path(binary.__file__).resolve(strict=True)
    for actual in (module, Path(tokenizers.__file__).resolve(strict=True)):
        require(package.locate_file("tokenizers/" + actual.name).resolve() == actual, "shadowed tokenizers installation")
    origin = plan["origin"]
    card, folder = verify(registered, origin["model_id"])
    require(canonical(source(card)) == canonical(origin), "registration differs from frozen origin")
    name = "tokenizer.json"
    raw = (folder / name).read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    require(origin["files"][name] == pin, "changed registered tokenizer")
    decoder = tokenizers.Tokenizer.from_buffer(raw)
    require(decoder.get_vocab_size() == origin["vocab"]
            and decoder.token_to_id("<|endoftext|>") == origin["eos"], "different decoder token boundary")
    meta = dict(version=package.version, module_sha256=digest(module), tokenizer_sha256=pin)
    decoders = {"ascendvox": decoder}
    require(upstream or not converted, "CT2 readback needs an upstream receipt")
    if upstream:
        ct = plan["conversion"]
        require(not card["spec"]["lexical_extensions"] and ct["source"] == origin["files"]
                and ct["model_id"] == origin["model_id"], "upstream vocabulary mismatch")
        published = ct.get("mode") == "registered_ct2"
        require(not published or converted, "published export requires --verify-ct2 CONVERTED")
        if converted:
            check_ct(converted, origin, ct)
            n, bos = check_tensors(card, folder, converted / "model", local=not published)
            require(n == ct["tensors_checked"] and bos == ct.get("implicit_bos"), "changed CT2 metadata")
            # Published exports may lack the timestamp tail restored during
            # registration. Decode the actual upstream bytes on that arm.
            raw = (converted / "model" / name).read_bytes()
        meta["upstream_tokenizer_sha256"] = hashlib.sha256(raw).hexdigest()
        require(meta["upstream_tokenizer_sha256"] == ct["converted"][name], "changed upstream tokenizer")
        decoders["faster-whisper"] = tokenizers.Tokenizer.from_buffer(raw)
    return decoders, meta


def check_route(plan, source, evidence, invocation, run_id, app):
    """SDKs keep whitespace. The offline CLI strips the decoded sentence once."""
    if source == "isolated_sdk":
        return dict(source=source, join="verbatim", tool_sha256=invocation["tool_sha256"])
    require(source == "registered_records" and evidence["route"] == "registered_eager"
            and evidence["provider"] == "ascendvox" and "text_verification" not in plan
            and "long_form" not in plan and plan["workload"]["kind"] == "offline"
            and plan["decoding"]["beam_size"] == 1 and plan.get("ascend_padding", "waveform") == "waveform",
            "registered text readback requires a single-window greedy waveform audit, SDK-only plans excluded")
    code = evidence["runtime"]["code_sha256"]
    require(code == digest(app / "SHA256SUMS"), "different application inventory for eager text readback")
    pins = invocation["source_hashes"]
    expected = {"metadata.json", "loaded.json", "summary.json"}
    expected.update(f"{j:03}.{suffix}" for j in range(plan["workload"]["orders"])
                    for suffix in ("jsonl", "trace.json"))
    require(run_id == identity(pins) and set(pins) == expected and all(HASH.fullmatch(x) for x in pins.values()),
            "missing eager source identities")
    return dict(source=source, join="strip", app_sha256=code, tool_sha256=None,
                binding_sha256=identity([evidence, invocation]))


def token_check(plan, decoder, provider, strip):
    origin = plan["origin"]
    denied = set(origin["suppress"]) | {origin["eos"]}
    denied.update(k for k, token in decoder.get_added_tokens_decoder().items() if token.special)
    cap = plan["decoding"]["max_new_tokens"]

    def reason(text, ids):
        if not (0 < len(ids) < cap and all(type(k) is int and 0 <= k < origin["vocab"] and k not in denied for k in ids)):
            return "invalid_lexical_tokens"
        if ids[0] in origin["first"]:
            return "blocked_initial_token"
        if provider == "faster-whisper" and any(k >= origin["eos"] for k in ids):
            return "upstream_would_drop_token"
        decoded = decoder.decode(ids, skip_special_tokens=False)
        if not text.strip() or (decoded.strip() if strip else decoded) != text:
            return "different_text"
        return None

    return reason


def inspect_rows(plan, decoder, provider, folder, orders, *, strip=False):
    """Keep failure denominators and report positions only, without raw text or IDs."""
    check = token_check(plan, decoder, provider, strip)
    counts = Counter()
    hashes, examples = [], []
    cap = plan["decoding"]["max_new_tokens"]
    require(len(orders) == plan["workload"]["orders"], "incomplete set of orders")
    for j, order in enumerate(orders):
        path = folder / f"order-{j:03}.jsonl"
        require(digest(path) == order["sha256"], "evidence changed before text readback")
        failures = 0
        for i, (clip, row) in enumerate(zip(plan["clips"], records(path), strict=True)):
            require(type(row["index"]) is int and row["index"] == i, "changed transcript order")
            counts["planned"] += 1
            if row["error"] is not None:
                hashes.append(None)
                failures += 1
                counts["failed"] += 1
                continue
            require(row["input_sha256"] == identity(clip), "changed transcript input")
            hashes.append([identity(row["text"]), identity(row["tokens"])])
            windows = (long_form.parts(row, clip["samples"], provider, cap)
                       if "long_form" in plan else [(row["text"], row["tokens"])])
            good = True
            for w, (text, ids) in enumerate(windows):
                counts["windows"] += 1
                reason = check(text, ids)
                if reason:
                    counts["mismatched_windows"] += 1
                    good = False
                    if len(examples) < 8:
                        examples.append(dict(order=j, index=i, window=w, reason=reason))
            counts["matched" if good else "mismatched"] += 1
        require(failures == order["failed"] and digest(path) == order["sha256"],
                "inconsistent failures or changed transcript evidence")
    require(counts["planned"] == plan["workload"]["planned"], "incomplete raw transcript plan")
    return dict(planned=counts["planned"], delivery_failures=counts["failed"], matched=counts["matched"],
                mismatched=counts["mismatched"], windows=counts["windows"],
                mismatched_windows=counts["mismatched_windows"], examples=examples, transcript_sha256=identity(hashes))


def inspect_tuning(plan, decoder, root, choice):
    """Read every raw tuning output, including rejected candidates and first orders."""
    from whisper_eval.eager import source_pins

    proof = choice["raw_tuning"]
    owners, hashes = proof["owners"], proof["source_hashes"]
    require(root.is_dir() and not root.is_symlink() and owners == len(hashes) > 0
            and {p.name for p in root.iterdir() if p.is_dir() or p.is_symlink()} == set(hashes),
            "changed tuning trials")
    count, remainder = divmod(proof["orders"], owners)
    require(not remainder and 2 <= count <= 11 and proof["calls"] == choice["tuning_clips"] * proof["orders"],
            "invalid tuning counts")
    check = token_check(plan, decoder, "ascendvox", True)
    examples, mismatched, seen = [], 0, 0
    for trial, (name, pin) in enumerate(sorted(hashes.items())):
        # Names matched actual direct subdirectories above. Never execute their contents.
        path = root / name
        require(identity(source_pins(path, count)) == pin, "tuning receipt changed before text review")
        for j in range(count):
            signed = []
            for i, row in enumerate(records(path / "outputs" / f"{j:03}.jsonl")):
                require(row["index"] == i and row["ok"] is True and row["error"] is None and row["eos"] is True,
                        "missing tuning response")
                signed.append([i, row["request_id"], row["language"], row["samples"], row["pcm_sha256"]])
                seen += 1
                reason = check(row["text"], row["tokens"])
                if reason:
                    mismatched += 1
                    if len(examples) < 8:
                        examples.append(dict(trial=trial, order=j, index=i, reason=reason))
            require(len(signed) == choice["tuning_clips"] and identity(signed) == choice["tuning_sha256"],
                    "tuning text belongs to a different order")
        require(identity(source_pins(path, count)) == pin, "tuning receipt changed during text review")
    require(seen == proof["calls"], "incomplete tuning text verification")
    return dict(owners=owners, planned=seen, matched=seen-mismatched, mismatched=mismatched,
                examples=examples, proof_sha256=identity(proof))


def execute(plan_dir, registered, converted, base, test=None, *, tuning=None):
    from whisper_eval.review import arm_record

    plan = read_plan(plan_dir)
    validate(plan)
    arms = {"baseline": base}
    if test is not None:
        arms["candidate"] = test
    data = {k: arm_record(plan, v) for k, v in arms.items()}
    upstream = any(d["evidence"]["provider"] == "faster-whisper" for d in data.values())
    decoders, meta = snapshot(plan, registered, converted, upstream)
    result = dict(plan_id=plan["plan_id"], decoder=meta)
    for side, folder in arms.items():
        arm = data[side]
        evidence = arm["evidence"]
        provider = evidence["provider"]
        require(evidence["runtime"]["tokenizers"] == meta["version"], "decoder version differs from measurement")
        route = check_route(plan, arm["source"], evidence, arm["invocation"], arm["run_id"], app)
        rows = inspect_rows(plan, decoders[provider], provider, folder, arm["orders"], strip=route["join"] == "strip")
        require(arm == arm_record(plan, folder), "receipt changed during text readback")
        result[side] = dict(rows, run_id=arm["run_id"], provider=provider, **route)
    if tuning is not None:
        require(test is None and result["baseline"]["join"] == "strip", "unexpected eager tuning request")
        selection = data["baseline"]["invocation"]["selection"]
        result["tuning"] = inspect_tuning(plan, decoders["ascendvox"], tuning, selection)
    sys.stdout.buffer.write(canonical(result))


def review(args, plan, base, test, a, b):
    return _review(args, plan, [("baseline", base, a), ("candidate", test, b)])


def review_arm(args, plan, arm, finals):
    """Check one registration independently when different models produced the two arms."""
    return _review(args, plan, [("baseline", arm, finals)])


def _review(args, plan, arms):
    """Only the installed verifier runs. Archived packages are read as bytes."""
    archive = getattr(args, "recorded_tools", None)
    ct2 = getattr(args, "verify_ct2", None)
    current = tool_fingerprint()
    measured = tool_fingerprint(archive) if archive else current
    require(not archive or any(arm["source"] == "isolated_sdk" for _, arm, _ in arms),
            "recorded tools need at least one SDK arm")
    routes = {}
    for key, arm, _ in arms:
        if arm["source"] == "isolated_sdk":
            require(arm["invocation"]["tool_sha256"] == measured,
                    "verify SDK receipts against matching measured tools, use --recorded-tools for a prior build")
        routes[key] = check_route(plan, arm["source"], arm["binding"], arm["invocation"], arm["run_id"], args.app)
        require(arm["binding"]["runtime"].get("tokenizers") == PROFILE["version"],
                "measurement interpreters must use tokenizers " + PROFILE["version"])
    if any(arm["binding"]["provider"] == "faster-whisper" for _, arm, _ in arms):
        require(plan["conversion"].get("mode") != "registered_ct2" or ct2,
                "published export requires --verify-ct2 CONVERTED")
    else:
        require(not ct2, "use --verify-ct2 only with a faster-whisper receipt")
    cmd = [sys.executable, "-IB", __file__, str(args.app), str(args.plan), str(args.verify_text),
           str(ct2) if ct2 else "", *(str(getattr(args, key)) for key, _, _ in arms)]
    tuning = getattr(args, "eager_tuning", None)
    if tuning is not None:
        require(len(arms) == 1 and routes["baseline"]["join"] == "strip", "unexpected tuning text request")
        cmd.extend(["--eager-tuning", str(tuning)])
    result = subprocess.run(cmd, capture_output=True, timeout=1800)
    require(result.returncode == 0,
            "isolated text verification failed, check registration, tokenizers "
            + PROFILE["version"] + " in this interpreter and the CT2 export")
    check = decode(result.stdout)
    require(plan == read_plan(args.plan) and check["plan_id"] == plan["plan_id"]
            and current == tool_fingerprint() and (not archive or measured == tool_fingerprint(archive)),
            "tool or plan changed during text verification")
    mismatched = failed = 0
    for key, arm, finals in arms:
        proof = check[key]
        expected = identity([list(items[:2]) if items else None for items in finals.hashes])
        route = check_route(plan, arm["source"], arm["binding"], arm["invocation"], arm["run_id"], args.app)
        require(routes[key] == route and all(k in proof and proof[k] == v for k, v in route.items())
                and proof["transcript_sha256"] == expected
                and proof["run_id"] == arm["run_id"] and proof["provider"] == arm["binding"]["provider"]
                and proof["delivery_failures"] == sum(arm["failures"].values())
                and proof["matched"] + proof["mismatched"] + proof["delivery_failures"]
                == proof["planned"] == plan["workload"]["planned"], "independent text counts or receipts disagree")
        mismatched += proof["mismatched"]
        failed += proof["delivery_failures"]
    if tuning is not None:
        evidence = arms[0][1]["invocation"]["selection"]["raw_tuning"]
        decoded = check["tuning"]
        require(decoded["proof_sha256"] == identity(evidence) and decoded["owners"] == evidence["owners"]
                and decoded["matched"] + decoded["mismatched"] == decoded["planned"] == evidence["calls"],
                "raw tuning text review differs from measured owners")
        mismatched += decoded["mismatched"]
    return dict(check, status="mismatch" if mismatched else "incomplete" if failed else "verified",
                reviewer_sha256=current, required="text_verification" in plan, ct2_checked=ct2 is not None)


if __name__ == "__main__":
    extra = len(sys.argv) == 8 and sys.argv[6] == "--eager-tuning"
    if len(sys.argv) not in (6, 7) and not extra:
        sys.exit("expected one or two offline runs")
    execute(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]) if sys.argv[4] else None,
            Path(sys.argv[5]), Path(sys.argv[6]) if len(sys.argv) == 7 else None,
            tuning=Path(sys.argv[7]) if extra else None)
