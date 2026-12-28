"""Check completed registered eager jobs, including one-order and auto-width jobs."""
from collections import Counter
import hashlib
from math import ceil, prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from core.graph import runtime_key
from .plan import (
    check_clips, digest, emit, identity, inputs, labels, load, new_dir, read_clip, read_plan, records, require, source,
)
from .review import summarize


FRONTENDS = ("full", "compact", "prefetch", "compact-prefetch", "compact-stft", "npu-dft")
INTERVALS = (1, 2, 4, 8, 16)


def fingerprint(weights, header, offset, spec):
    """Reconstruct the owner's byte probes independently from the registered safetensors."""
    enc, dec = (spec["geometry"][name + "_layers"] - 1 for name in ("encoder", "decoder"))
    names = ["model.encoder.conv1.weight", f"model.encoder.layers.{enc}.fc2.bias",
             "model.decoder.embed_tokens.weight", f"model.decoder.layers.{dec}.fc1.bias", "model.decoder.layer_norm.bias"]
    if not spec["tied"]:
        names.append("proj_out.weight")
    pin = hashlib.sha256()
    with weights.open("rb") as stream:
        for name in names:
            tensor = header[name]
            size = prod(tensor["shape"])
            left, right = tensor["data_offsets"]
            require(tensor["dtype"] == "F16" and right-left == 2*size and size > 0, "unexpected probe storage")
            length = min(128, size)
            for first in sorted({0, (size-length)//2, size-length}):
                stream.seek(offset + left + first*2)
                data = stream.read(length*2)
                require(len(data) == length*2, "incomplete weight probe")
                pin.update(data)
    return len(names), pin.hexdigest()


def reconstruct(card, meta, requested, device, *, frontend="full", interval=None, encoder=None, decoder=None, short_profile=None):
    from models.whisper.shape import Shape, execution_plan
    from models.whisper.batches import choose_width, bind_width, batch_request

    actual = meta["execution_plan"]
    cpu = device == "cpu"
    expected = execution_plan(card, "cpu" if cpu else "910B3", "eager")
    geom = Shape.parse(dict(card["spec"]["geometry"], model_type="whisper"))
    if encoder == "short-graph":
        from models.whisper import short_window
        if short_profile is None:
            short_window.bind(expected)
        else:
            short_window.bind(expected,short_profile)
    if encoder:
        from models.whisper.encoder_attention import bind
        bind(expected,geom,encoder)
    cache = actual.get("cpu_cache_limit_bytes", 0)
    threads = actual["threads"]
    require(type(threads) is int and 1 <= threads <= 256 and type(cache) is int and 0 <= cache <= (1024 << 20),
            "invalid CPU budget or thread count")
    width = 1
    request = batch_request("offline", requested)
    if "batch_size" in actual:
        available = meta["batch_decision"].get("available_bytes")
        width, decision = choose_width(geom, card["elements"], expected, "offline", request, available, cache)
        require(identity(decision) == identity(meta["batch_decision"]), "different batch decision")
        bind_width(expected, request, width)
    else:
        require(request == 1 and "batch_decision" not in meta, "missing batch selection evidence")
    if cpu and "cpu_cache_limit_bytes" in actual:
        expected.update(cpu_cache_limit_bytes=cache)
    require(frontend in FRONTENDS and (frontend != "npu-dft" or not cpu)
            and ("eager_frontend" in actual or frontend == "full"),
            "unsupported registered offline feature mode")
    if "eager_frontend" in actual:
        expected["eager_frontend"] = frontend
    if interval is not None:
        require(type(interval) is int and interval in INTERVALS and "batch_size" in expected
                and interval <= expected["max_tokens"], "invalid greedy check interval")
        expected["eos_interval"] = interval
    attention = "sdpa" if cpu else "eager"
    if decoder:
        from models.whisper.fixed_decoder import bind as fixed
        fixed(expected,decoder)
    selected=expected["encoder_trial"]["kernel"] if encoder else attention
    expected.update(encoder_attention=selected, decoder_attention=attention, threads=threads)
    expected["graph_key"] = identity({k: v for k, v in expected.items() if k != "graph_key"})
    require(identity(expected) == identity(actual), "mismatched eager graph, decoder, placement or width")
    return width


def check_selection(args, plan):
    path, pin, manifest = (getattr(args, k, None) for k in ("selection", "selection_sha256", "tuning_manifest"))
    raw = getattr(args, "tuning_run", None)
    if path is None and pin is None and manifest is None and raw is None:
        return None
    require(path and pin and manifest and path.is_file() and not path.is_symlink() and digest(path) == pin,
            "provide the tuning manifest and batch selection with a trusted matching digest")
    report = load(path)
    tuning = [read_clip(item)[0] for item in inputs(manifest)]
    check_clips(tuning, plan["origin"]["prompts"], False)
    signed = [(i, c["request_id"], c["language"], c["samples"], c["pcm_sha256"]) for i, c in enumerate(tuning)]
    require({c["pcm_sha256"] for c in plan["clips"]}.isdisjoint(row[-1] for row in signed),
            "tuning and evaluation PCM overlap")
    from offline.selection import choose_batch
    require(type(report["schema"]) is int and report["schema"] in (2, 3, 4, 5, 6)
            and report["scope"] == "offline_eager_batch"
            and report["device"] == ("cpu" if args.device == "cpu" else "910B3")
            and report["app"] == digest(args.app / "SHA256SUMS") and report["model_id"] == plan["origin"]["model_id"]
            and report["requests"] == len(signed) and report["samples"] == sum(row[3] for row in signed)
            and report["validation_digest"] == identity(signed) and report["selected"] == choose_batch(report)
            and digest(path) == pin, "inconsistent batch selection or tuning manifest")
    chosen = report["selected"]
    trial = report["trials"][chosen]
    width, interval = chosen, None
    if report["schema"] in (3, 4, 5, 6):
        grid = {f"{w}x{k}": (str(w), k) for w in report["widths"] for k in report["eos_intervals"]}
        require(set(grid) == set(report["trials"]) and chosen in grid, "incomplete joint selection")
        width, interval = grid[chosen]
        work = trial["decoder_work"]
        require(type(interval) is int and interval in INTERVALS and interval == work["interval"]
                and work["limit"] == plan["decoding"]["max_new_tokens"], "selected decoder workload differs")
    require(args.batch_size is None or args.batch_size == width, "conflicting batch selection and requested width")
    requested = getattr(args, "eos_interval", None)
    require(requested is None or requested == interval, "conflicting selection and requested EOS interval")
    result = dict(sha256=pin, batch_size=width, eos_interval=interval, cache_key=trial["cache_key"],
                  tuning_sha256=report["validation_digest"], tuning_clips=len(signed), pcm_overlap=False)
    if report["schema"] in (4, 5, 6):
        from offline.accelerate import resolve
        (encoder, decoder), selected = resolve(report)
        result.update(encoder_attention=encoder, decoder_mode=decoder, cache_key=selected["cache_key"])
    if raw is not None:
        from .tuning import confirm
        result["raw_tuning"] = confirm(args, plan, report, tuning)
        require(digest(path) == pin, "selection changed during trial audit")
    return result


def registered_probe(args, plan):
    from models.whisper.registry import verify, tensor_header

    card, snapshot = verify(args.registered, plan["origin"]["model_id"])
    require(source(card) == plan["origin"], "different registered weights or decoding contract")
    weights = snapshot / "model.safetensors"
    header, offset = tensor_header(weights)
    count, probe = fingerprint(weights, header, offset, card["spec"])
    return card, len(header), count, probe


def plain_receipt(meta, summary, loaded, expected):
    """The plain owner starts unbound and installs only the measured weight receipt."""
    require(meta["bound_model"] is None
            and not any(k in record for record in (meta, summary) for k in ("calibration", "warmup"))
            and identity(loaded) == identity(expected) == identity(summary["bound_model"]),
            "unexpected model binding, calibration or weight receipt")


def check_owner(args, plan, summary, choice, *, checked=None):
    import eager_backend

    meta, loaded = (load(args.run / name) for name in ("metadata.json", "loaded.json"))
    card, parameters, count, probe = checked or registered_probe(args, plan)
    request = choice["batch_size"] if choice else args.batch_size or "1"
    interval = choice["eos_interval"] if choice else getattr(args, "eos_interval", None)
    mode = getattr(args, "eager_frontend", "full")
    encoder=getattr(args,"encoder_attention",None)
    decoder=getattr(args,"decoder_mode",None)
    require(not (choice and (encoder or decoder)), "cannot override a selected profile with a trial")
    if choice:
        encoder, decoder = choice.get("encoder_attention"), choice.get("decoder_mode")
    if decoder and interval is None:
        interval=1
    positions = None
    if any(getattr(args,k,None) is not None for k in ("short_profile","short_profile_sha256","short_positions")):
        from models.whisper import short_window
        positions = short_window.selection(args,card["model_id"])
    width = reconstruct(card, meta, request, args.device, frontend=mode, interval=interval,
                        encoder=encoder,decoder=decoder,short_profile=positions)
    require(not choice or choice["cache_key"] == loaded["cache_key"], "different runtime from selected trial")
    graph, runtime = meta["execution_plan"], meta["runtime"]
    require(hasattr(eager_backend, "FRONTENDS") == ("eager_frontend" in graph) == ("frontend" in summary),
            "missing or unexpected feature counters for this application")
    require(("eos_interval" in graph) == ("decoder_work" in summary), "missing or unexpected decoding counters")
    extra = {}
    require(("encoder_work" in summary)==bool(encoder) and ("fixed_decoder" in summary)==bool(decoder),
            "missing or extra trial counters")
    if encoder or decoder:
        from .operators import expected
        geom=card["spec"]["geometry"]
        frames = graph["short_window"]["rows"] if encoder == "short-graph" else 288
        if frames == 256:
            extra["short_profile_sha256"] = graph["short_window"]["profile_sha256"]
        extra["operator_shape"]=expected(plan,encoder,decoder,hidden=geom["d_model"],short_frames=frames,
                                         layers=geom["encoder_layers"],depth=geom["decoder_layers"])
        if encoder:
            extra["encoder_work"]=summary["encoder_work"]
        if decoder:
            extra["fixed_decoder"]=summary["fixed_decoder"]
    if "eager_frontend" in graph:
        extra.update(eager_frontend=mode, frontend=summary["frontend"])
        # reconstruct() verified the exact graph for this app. Older short
        # encoders kept the entire DFT window and have no such descriptor.
        if encoder == "short-graph" and mode == "npu-dft" and "npu_dft_frames" in graph["short_window"]:
            extra["short_dft_frames"] = graph["short_window"]["npu_dft_frames"]
    if interval is not None:
        extra.update(eos_interval=interval, decoder_work=summary["decoder_work"])
    key, spec = card["model_id"], card["spec"]
    plain_receipt(meta, summary, loaded, dict(
        model_id=key, cache_key=runtime_key("whisper", graph, runtime), device=args.device, dtype=graph["dtype"],
        projection=spec["vocab"], probes=count, probe_sha256=probe,
        parameters_checked=parameters + int(spec["tied"]),
        encoder_layers=spec["geometry"]["encoder_layers"], decoder_layers=spec["geometry"]["decoder_layers"]))
    require(summary["plain_eager"] is True and summary["engine"] == "eager" and summary["stopped_cleanly"] is True
            and identity(summary["execution_plan"]) == identity(graph)
            and identity(summary.get("batch_decision")) == identity(meta.get("batch_decision"))
            and graph["max_tokens"] == plan["decoding"]["max_new_tokens"]
            and summary["model"] == meta["model"] == key
            and runtime["code_sha256"] == digest(args.app / "SHA256SUMS")
            and meta["cache_key"] == loaded["cache_key"], "inconsistent eager model, code or owner receipt")
    return dict(provider="ascendvox", route="registered_eager", model_id=key, weights_sha256=graph["weights_sha256"],
                device=args.device, device_verified=False, feature_padding="waveform", graph_key=graph["graph_key"],
                batch_size=width, batch_decision=meta.get("batch_decision"), runtime=runtime, loaded=loaded,
                arithmetic=graph.get("cpu_reference", "fp16"), physical_widths=summary["physical_widths"], **extra)


def order_work(clips, rows, width, frontend, interval, limit, *, by_width=None, short_dft=False):
    """Replay physical groups from the frozen clips, independent of the owner's counters."""
    require(type(width) is int and 1 <= width <= 32 and frontend in FRONTENDS and len(rows) == len(clips)
            and type(limit) is int and 1 <= limit <= 448,
            "unexpected greedy physical shape")
    require(interval is None or (type(interval) is int and interval in INTERVALS and interval <= limit),
            "invalid greedy check interval")
    if short_dft:
        require(frontend == "npu-dft" and all(16000 <= c["samples"] <= 64000 for c in clips),
                "invalid short DFT inputs")
    audio = dict(mode=frontend, rows=0, computed_frames=0, compact_rows=0, prepared_rows=0)
    work = dict(interval=interval, limit=limit, rows=0, batches=0, decoder_steps=0, host_eos_checks=0,
                tail_steps=0, row_steps=0, valid_row_steps=0, tail_row_steps=0)
    order = list(range(len(rows)))
    if width > 1:
        order.sort(key=lambda k: -clips[k]["samples"])
    for i in range(0, len(order), width):
        group = order[i:i+width]
        size = len(group)
        if by_width is not None:
            by_width[0][str(size)]+=1
        frames = 448 if short_dft else 3000
        if frontend.startswith("compact"):
            longest = max(clips[k]["samples"] for k in group)
            # Keep the 3000 % 64 projection remainder and cover all centered FFT windows.
            frames = min(frames, 56 + 64 * ceil((longest + 360) / (64 * 160)))
        audio["rows"] += size
        audio["computed_frames"] += size * frames
        audio["compact_rows"] += size * (frames < 3000)
        if interval is None:
            continue
        useful = []
        for k in group:
            row = rows[k]
            ids, eos = row["tokens"], row["error"] != "no_eos"
            require(isinstance(ids, list) and (len(ids) < limit if eos else len(ids) == limit)
                    and row["error"] in (None, "no_eos", "empty"), "invalid greedy token or EOS count")
            useful.append(len(ids) + int(eos))
        end = max(useful)
        steps = min(end + (-end % interval), limit)
        if by_width is not None:
            by_width[1][str(size)]+=steps-1
        tail = steps - end
        work["rows"] += size
        work["batches"] += 1
        work["decoder_steps"] += steps
        work["host_eos_checks"] += steps // interval
        work["tail_steps"] += tail
        work["row_steps"] += size * steps
        work["valid_row_steps"] += sum(useful)
        work["tail_row_steps"] += tail * size
    return dict(frontend=audio, **({"decoder_work": work} if interval is not None else {}))


def accumulate(counters, values, owner):
    for name, counts in values.items():
        if name not in owner:
            continue
        counter = counters.setdefault(name, Counter())
        for k, v in counts.items():
            if k in ("mode", "interval", "limit"):
                counter[k] = v
            else:
                counter[k] += v
    return {k: v for k, v in values.items() if k in owner}


def check_work(owner, counters):
    for name in ("frontend", "decoder_work"):
        require(identity(owner.get(name)) == identity(counters.get(name)),
                f"{name} differs from reconstructed work")


def replay_work(plan, folder, data, output):
    """Also check each audit bundle when another process consumes it later."""
    owner = data["evidence"]
    require(("eager_frontend" in owner) == ("frontend" in owner)
            and ("eos_interval" in owner) == ("decoder_work" in owner), "missing or unexpected work evidence")
    from .operators import check
    by_width=(Counter(),Counter())
    if "frontend" not in owner and "decoder_work" not in owner:
        check(plan,data,*by_width)
        return
    mode, interval = owner.get("eager_frontend", "full"), owner.get("eos_interval")
    require(mode != "npu-dft" or owner["device"] == "npu", "unexpected DFT feature placement")
    require("eos_interval" not in owner or interval is not None, "missing EOS polling interval")
    short_dft = "short_dft_frames" in owner
    if short_dft:
        require(data["invocation"].get("encoder_attention") == "short-graph"
                and type(owner["short_dft_frames"]) is int and owner["short_dft_frames"] == 448,
                "unexpected short DFT geometry")
    counters = {}
    for j, (entry, metrics) in enumerate(zip(data["orders"], output, strict=True)):
        path = folder / f"order-{j:03}.jsonl"
        rows = list(records(path))
        require(entry["sha256"] == digest(path), "changed order during work replay")
        values = order_work(plan["clips"], rows, owner["batch_size"], mode,
                            interval, plan["decoding"]["max_new_tokens"], by_width=by_width, short_dft=short_dft)
        metrics.update(accumulate(counters, values, owner))
    check_work(owner, counters)
    check(plan,data,*by_width)


def verify_order(index, order, trace, clips, rows, width, start, prior):
    fields = ["index", "submit", "accepted", "start", "end", "collect", "code"]
    require(trace["fields"] == fields and identity(trace["summary"]) == identity(order),
            "trace and order summary differ")
    begin, scheduled, last, finish = (order[k] for k in ("begin", "scheduled", "last_received", "finish"))
    require(all(type(n) is int for n in (begin, scheduled, last, finish))
            and prior <= begin <= scheduled <= last <= finish and begin < finish, "order clocks conflict")
    n = len(clips)
    require(len(rows) == len(trace["rows"]) == n and width >= 1, "partial order")
    for i, (row, clip) in enumerate(zip(rows, clips, strict=True)):
        require(type(row["index"]) is int and row["index"] == i
                and all(row[k] == v for k, v in clip.items()) and type(row["samples"]) is int
                and type(row["ok"]) is bool and row["eos"] is row["ok"]
                and row["error"] == (None if row["ok"] else "no_eos")
                and isinstance(row["text"], str) and isinstance(row["tokens"], list),
                "incomplete identity, missing PCM digest or invalid response")
    sequence = list(range(n)) if width == 1 else sorted(range(n), key=lambda i: -clips[i]["samples"])
    previous = scheduled
    for pos in range(0, n, width):
        batch = trace["rows"][pos:pos+width]
        for item, expected in zip(batch, sequence[pos:pos+width], strict=True):
            require(isinstance(item, list) and len(item) == len(fields) and all(type(x) is int for x in item),
                    "malformed eager trace")
            i, sent, accepted, dispatched, end, collected, status = item
            require(i == expected and status == (200 if rows[i]["ok"] else 422)
                    and previous <= sent <= accepted <= dispatched <= end <= collected <= last
                    and batch[0][2:5] == item[2:5], "batch order, response code or physical trace mismatch")
        previous = max(item[5] for item in batch)
    duration = (finish-begin) / 1e9
    good = [r for r in rows if r["ok"]]
    audio = sum(r["samples"] for r in good)
    complete = len(good) == n
    rate = audio/16000/duration
    values = dict(number=index, policy="serial" if width == 1 else "duration", count=n, failed=n-len(good),
                  depth=width, sample_count=sum(c["samples"] for c in clips), success_samples=audio,
                  tokens=sum(len(r["tokens"]) for r in good), empty=sum(not r["text"].strip() for r in good),
                  no_eos=n-len(good), elapsed_s=duration, prepared_ahead=0, all_complete=complete,
                  valid_audio_s=audio/16000, effective_x=rate, complete_x=rate if complete else None)
    if index == 0:
        cold = (finish-start)/1e9
        values.update(cold_s=cold, cold_x=audio/16000/cold if complete else None)
    require(all(type(order[k]) is type(v) and order[k] == v for k, v in values.items()),
            "order totals, elapsed time or reported rate disagree")
    return finish


def source_pins(folder, count):
    raw = folder / "outputs"
    require(folder.is_dir() and not folder.is_symlink() and raw.is_dir() and not raw.is_symlink(),
            "missing or linked source directory")
    for filename in ("applied.json", "calibration-final.json"):
        path = folder / filename
        require(not path.is_symlink() and not path.exists(), "unexpected calibration evidence on a plain owner")
    names = {f"{i:03}.{suffix}" for i in range(count) for suffix in ("jsonl", "trace.json")}
    require({p.name for p in raw.iterdir()} == names, "missing or extra output files")
    files = [folder / name for name in ("metadata.json", "loaded.json", "summary.json")]
    files += [raw / name for name in sorted(names)]
    require(all(p.is_file() and not p.is_symlink() for p in files), "missing or linked source files")
    return {p.name: digest(p) for p in files}


def lifetime(summary, width, size, count):
    widths = Counter(str(min(width, size-i)) for i in range(0, size, width))
    physical = {k: v*count for k, v in widths.items()}
    start, ready, stop = (summary[k] for k in ("start_ns", "ready_ns", "exit_ns"))
    require(all(type(t) is int for t in (start, ready, stop)) and 0 < start <= ready < stop
            and type(summary["calls"]) is int and summary["calls"] == size*count
            and identity(physical) == identity(summary["physical_widths"])
            and len(summary["orders"]) == count, "wrong owner lifetime, calls or physical batch widths")
    return start, ready, stop, physical


def collect(args, plan, dest, pins):
    from models.whisper.shape import canonical

    count, clips = plan["workload"]["orders"], plan["clips"]
    raw = args.run / "outputs"
    summary = load(args.run / "summary.json")
    choice = check_selection(args, plan)
    owner = check_owner(args, plan, summary, choice)
    width = owner["batch_size"]
    start, ready, stop, physical = lifetime(summary, width, len(clips), count)
    previous, orders = ready, []
    for j, original in enumerate(summary["orders"]):
        trace = load(raw / f"{j:03}.trace.json", limit=128 << 20)
        rows = list(records(raw / f"{j:03}.jsonl"))
        previous = verify_order(j, original, trace, clips, rows, width, start, previous)
        failed = 0
        output = dest / f"order-{j:03}.jsonl"
        with output.open("xb") as stream:
            for i, row in enumerate(rows):
                error = row["error"]
                require(not row["tokens"] or row["tokens"][0] not in plan["origin"]["first"],
                        "blocked initial token in eager output")
                if not error and not (row["text"].strip() and row["tokens"]):
                    error = "empty"
                if not error and len(row["tokens"]) >= plan["decoding"]["max_new_tokens"]:
                    error = "possible_truncation"
                failed += int(error is not None)
                stream.write(canonical(dict(index=i, input_sha256=identity(clips[i]), error=error,
                                            tokens=row["tokens"], text=row["text"])) + b"\n")
        orders.append(dict(begin_ns=original["begin"], finish_ns=previous, failed=failed, sha256=digest(output)))
    require(previous <= stop and pins == source_pins(args.run, count), "run ended early or evidence changed")
    data = dict(plan_id=plan["plan_id"], run_id=identity(pins), source="registered_records",
                invocation=dict(batch_size=args.batch_size, selection=choice, source_hashes=pins,
                                encoder_attention=choice.get("encoder_attention") if choice else getattr(args,"encoder_attention",None),
                                decoder_mode=choice.get("decoder_mode") if choice else getattr(args,"decoder_mode",None),
                                eos_interval=getattr(args, "eos_interval", None),
                                eager_frontend=getattr(args, "eager_frontend", "full")), evidence=owner,
                orders=orders, failed=sum(o["failed"] for o in orders), start_ns=start,
                ready_ns=ready, stop_ns=stop, exit_ns=stop)
    if "short_profile_sha256" in owner:
        data["invocation"].update(short_frames=256, short_profile_sha256=args.short_profile_sha256)
    return data, physical


def absolute_quality(plan, report, text_status):
    """A single arm can check a ceiling. A delta still needs an independent baseline."""
    metric, ceiling = (plan["policy"][k] for k in ("metric", "max_error_percent"))
    scores = {name: values.get(metric, {}).get("percent") for name, values in report["quality"].items()}
    violations = []
    if text_status == "mismatch":
        status, scores = "withheld", {}
    elif ceiling is None or not plan["labels_sha256"]:
        status = "not_configured"
    else:
        violations = [k for k, value in scores.items() if value is not None and value > ceiling + 1e-10]
        status = "failed" if violations else "incomplete" if None in scores.values() else "met"
    return dict(status=status, metric=metric, max_error_percent=ceiling, percent=scores,
                violations=violations, text_verified=text_status == "verified", delta_assessed=False)


def audit(args):
    from . import verify_text

    plan = read_plan(args.plan)
    require("text_verification" not in plan, "this plan needs raw SDK output")
    require("cpu_fp32" not in plan, "FP32 verification requires isolated SDK arms")
    require("generation_budget" not in plan, "matched steps require isolated SDK arms")
    require("long_form" not in plan, "this operation needs a single-window plan")
    require("no_repeat_ngram_size" not in plan["decoding"], "repetition blocking requires isolated SDK trials")
    require("language_detection" not in plan, "this operation needs a fixed-language plan")
    count, clips = plan["workload"].get("orders"), plan["clips"]
    require(count and plan["decoding"]["beam_size"] == 1 and plan.get("ascend_padding", "waveform") == "waveform",
            "eager orders require an offline greedy waveform plan")
    require([read_clip(item)[0] for item in inputs(args.manifest)] == clips, "manifest changed")
    pin, refs = labels(args.references, clips)
    require(pin == plan["labels_sha256"], "different references")
    strict = getattr(args, "require_absolute_quality", False)
    registered = getattr(args, "verify_text", None)
    require(not registered or registered.resolve(strict=True) == args.registered.resolve(strict=True),
            "use the measured registration for text verification")
    tuning = getattr(args, "tuning_run", None)
    pins = source_pins(args.run, count)
    dest = new_dir(args.output, args.registered, args.plan, args.run, args.app, *([tuning] if tuning else []))
    # Never publish a consumable audit or unverified transcripts when an
    # explicitly requested decoder check fails.
    with TemporaryDirectory(dir=dest) as work:
        pending = Path(work)
        data, physical = collect(args, plan, pending, pins)
        owner, failed = data["evidence"], data["failed"]
        planned = count * len(clips)
        delivery = dict(planned=planned, delivered=planned-failed, failed=failed, complete=not failed)
        report, finals = summarize(plan, pending, data, refs)
        emit(pending / "audit.json", dict(record=data, digest=identity(data)))
        text_status = "not_requested"
        if registered or strict:
            review = SimpleNamespace(app=args.app, plan=args.plan, verify_text=args.registered,
                                     baseline=pending, eager_tuning=tuning)
            proof = verify_text.review_arm(review, plan, report, finals)
            text_status = proof["status"]
            emit(dest / "text-verification.json", proof)
        quality = absolute_quality(plan, report, text_status)
        strict_failure = strict and (not quality["text_verified"] or quality["status"] != "met")
        reject = bool(failed) or text_status == "mismatch" or strict_failure
        result = dict(plan_id=plan["plan_id"], scope="cpu_reference" if owner["device"] == "cpu" else "recorded",
                      device=owner["device"], device_verified=False, orders=count, physical_widths=physical,
                      delivery=delivery, text_verification=text_status, absolute_quality=quality,
                      require_absolute_quality=strict, failed=reject)
        choice = data["invocation"]["selection"]
        if choice:
            raw = choice.get("raw_tuning")
            result["selection_review"] = dict(sha256=choice["sha256"], raw_orders=raw["orders"] if raw else None,
                                              raw_calls=raw["calls"] if raw else None)
            if raw and text_status != "not_requested":
                result["selection_review"]["matched_text"] = proof["tuning"]["matched"]
        if text_status != "mismatch":
            require(source_pins(args.run, count) == data["invocation"]["source_hashes"],
                    "raw order evidence changed during review")
            report.update(delivery=delivery, text_verification=text_status, absolute_quality=quality)
            emit(pending / "review.json", report)
            for file in sorted(pending.iterdir(), key=lambda p: p.name == "audit.json"):
                file.rename(dest / file.name)
        return result
