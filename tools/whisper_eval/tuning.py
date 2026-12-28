"""Read back complete paired batch trials without executing any command from their records."""
from collections import Counter
from math import fsum
from statistics import median
from types import SimpleNamespace

from . import eager, operators
from .plan import digest, identity, load, records, require


def promoted(trial, control):
    """Check individual orders, pooled hot time, median, and each direction separately."""
    if not trial["eligible"] or not control["eligible"]:
        return False
    a, b = trial["hot_s"], control["hot_s"]
    n = len(a)
    require(n and n % 2 == 0 and n == len(b), "unpaired order times")
    half = n // 2
    return (2 * sum(x < y for x, y in zip(a, b, strict=True)) > n
            and median(a) < median(b) and fsum(a) < fsum(b)
            and fsum(a[:half]) < .98 * fsum(b[:half]) and fsum(a[half:]) < .98 * fsum(b[half:]))


def decision(trials, grid):
    """Rank by hot seconds in grid order. A tie keeps the earlier qualifying cell."""
    first = grid[0][0]
    require(trials[first]["eligible"], "reference trial outputs differ")
    controls = [first]
    for key, _, step in grid[1:]:
        if step in (None, 1) and promoted(trials[key], trials[first]):
            controls.append(key)
    total = lambda k: fsum(trials[k]["hot_s"])
    best = min(controls, key=total)
    choices = [best]
    for key, width, step in grid:
        if step in (None, 1):
            continue
        challenger, same_width = trials[key], trials[f"{width}x1"]
        if (promoted(challenger, same_width) and promoted(challenger, trials[best])
                and challenger["decoder_work"]["host_eos_checks"] < same_width["decoder_work"]["host_eos_checks"]):
            choices.append(key)
    return min(choices, key=total)


def pair(a, b, expected):
    require(a["cache_key"] == b["cache_key"], "inconsistent forward and reverse runtime")
    if any(h != expected for trial in (a, b) for h in trial["outputs"]):
        return dict(eligible=False, reason="text_or_token_mismatch")
    require(identity(a["work"]) == identity(b["work"]), "different work between matching trials")
    hot = a["elapsed"][1:] + b["elapsed"][1:]
    return dict(eligible=True, equal=True, model_id=a["model_id"], cache_key=a["cache_key"],
                output_sha256=expected, warmup_s=[a["elapsed"][0], b["elapsed"][0]],
                hot_s=hot, total_s=fsum(hot), median_s=median(hot), **a["work"])


def trial(args, plan, checked, clips, width, step, count):
    pins = eager.source_pins(args.run, count)
    receipt = load(args.run / "summary.json")
    owner = eager.check_owner(args, plan, receipt, None, checked=checked)
    start, ready, stop, _ = eager.lifetime(receipt, width, len(clips), count)
    require(owner["batch_size"] == width, "unexpected raw tuning width")
    graph = receipt["execution_plan"]
    binding = identity([owner["runtime"], graph["threads"], graph.get("cpu_cache_limit_bytes"),
                        owner.get("eager_frontend")])
    limit = plan["decoding"]["max_new_tokens"]
    denied = set(plan["origin"]["suppress"]) | {plan["origin"]["eos"]}
    vocab = plan["origin"]["vocab"]
    elapsed, outputs, work = [], [], {}
    sizes = (Counter(), Counter())
    prior = ready
    for i, order in enumerate(receipt["orders"]):
        raw = args.run / "outputs"
        trace = load(raw / f"{i:03}.trace.json", limit=128 << 20)
        rows = list(records(raw / f"{i:03}.jsonl"))
        prior = eager.verify_order(i, order, trace, clips, rows, width, start, prior)
        tokens = []
        for j, (clip, row) in enumerate(zip(clips, rows, strict=True)):
            ids = row["tokens"]
            require(row["ok"] and row["text"].strip() and 0 < len(ids) < limit and ids[0] not in plan["origin"]["first"]
                    and all(type(t) is int and 0 <= t < vocab and t not in denied for t in ids),
                    "incomplete or invalid tuning output")
            key = [j, clip["request_id"], clip["language"], clip["samples"], clip["pcm_sha256"]]
            tokens.append([key, ids, row["text"]])
        outputs.append(identity(tokens))
        elapsed.append((order["finish"] - order["begin"]) / 1e9)
        actual = eager.order_work(clips, rows, width, owner.get("eager_frontend", "full"), step, limit, by_width=sizes)
        eager.accumulate(work, actual, owner)
    eager.check_work(owner, work)
    operators.check(plan, dict(evidence=owner, invocation=vars(args)), *sizes)
    require(prior <= stop and eager.source_pins(args.run, count) == pins, "tuning evidence changed or ends early")
    return dict(start=start, stop=stop, binding=binding, cache_key=owner["loaded"]["cache_key"],
                model_id=owner["model_id"], elapsed=elapsed, outputs=outputs,
                work={k: dict(v) for k, v in work.items() if k == "decoder_work"}, sources=identity(pins))


def operator_grid(device, schema=4):
    """Rebuild the allowed experiments independently of the runtime's selector."""
    require(device in ("cpu", "910B3"), "unsupported operator trial device")
    step = "static" if device == "cpu" else "graph"
    choices = {"control": (None, None), step: (None, step)}
    for mode in ("fused", "packed"):
        if device == "cpu" and mode == "fused":
            continue
        choices[mode] = (mode, None)
        choices[mode + "-" + step] = (mode, step)
    if schema in (5, 6) and device == "910B3":
        choices.update({"prefill-graph": (None, "prefill-graph"),
                        "fused-prefill-graph": ("fused", "prefill-graph"),
                        "packed-prefill-graph": ("packed", "prefill-graph")})
    else:
        require(schema == 4, "unsupported operator grid version or device")
    if schema == 6:
        for kernel in ("fused-nd", "packed-nd"):
            choices.update({kernel: (kernel, None), kernel + "-graph": (kernel, "graph"),
                            kernel + "-prefill-graph": (kernel, "prefill-graph")})
        for kernel in (None, "fused", "packed", "fused-nd", "packed-nd"):
            name = (kernel + "-" if kernel else "") + "cross-graph"
            choices[name] = (kernel, "cross-graph")
    return choices


def operator_decision(trials, modes, control):
    ref = trials["control"]
    require(ref["eligible"] and control["cache_key"] == ref["cache_key"]
            and control["output_sha256"] == ref["output_sha256"], "different second-stage control")
    eligible = ["control"]
    for name, (encoder, decoder) in modes.items():
        candidate = trials[name]
        if candidate["eligible"]:
            require(identity(candidate["decoder_work"]) == identity(control["decoder_work"]),
                    "different operator workload")
        # Reconstruct required counterfactual trials by the actual pair, not the runtime name.
        comparisons = []
        if decoder in ("prefill-graph", "cross-graph"):
            comparisons.append((encoder, "graph"))
        if decoder == "cross-graph":
            comparisons.append((encoder, "prefill-graph"))
        if encoder in ("packed-nd", "fused-nd"):
            comparisons.append((encoder.split("-")[0], decoder))
        index = {pair: key for key, pair in modes.items()}
        if any(not promoted(candidate, trials[index[pair]]) for pair in comparisons):
            continue
        if name != "control" and promoted(candidate, ref) and (
                not encoder or not decoder or all(promoted(candidate, trials[k]) for k in (encoder, decoder))):
            eligible.append(name)
    return min(eligible, key=lambda k: fsum(trials[k]["hot_s"]))


def confirm(args, plan, report, clips):
    """Caller has pinned the selection, checked the grid and rejected overlapping PCM."""
    root = args.tuning_run
    require(root.is_dir() and not root.is_symlink(), "expected an original tuning directory")
    setup = {k: v for k, v in report.items() if k not in ("trials", "selected", "operators")}
    count = report["repeats"] + 1
    widths, steps = report["widths"], report.get("eos_intervals", [None])
    require(type(count) is int and 2 <= count <= 11 and 1 <= len(widths) <= 9
            and all(type(w) is int and 1 <= w <= min(32, len(clips)) for w in widths)
            and (steps == [None] or all(type(k) is int and k in eager.INTERVALS for k in steps)),
            "invalid tuning grid")
    grid = [(str(w) if k is None else f"{w}x{k}", w, k) for w in widths for k in steps]
    phases = [("", grid, {})]
    if report["schema"] in (4, 5, 6):
        modes = operator_grid(report["device"], report["schema"])
        require(list(modes) == report["operator_candidates"], "unexpected operator profile order")
        w, k = {key: (w, k) for key, w, k in grid}[report["selected"]]
        phases.append(("operators-", [(name, w, k) for name in modes], modes))
    expected = {f"{prefix}{name}-{key}" for prefix, group, _ in phases
                for name in ("forward", "reverse") for key, _, _ in group}

    def files():
        require(identity(load(root / "plan.json")) == identity(setup)
                and digest(root / "selection.json") == args.selection_sha256
                and {d.name for d in root.iterdir() if d.is_dir() or d.is_symlink()} == expected,
                "raw tuning plan, selection or trial set differs")
    files()
    checked = eager.registered_probe(args, plan)
    sources, bindings, last, baseline = {}, set(), 0, None
    for prefix, group, modes in phases:
        history = {key: [] for key, _, _ in group}
        for name, order in (("forward", group), ("reverse", group[::-1])):
            for key, width, step in order:
                label = f"{prefix}{name}-{key}"
                encoder, decoder = modes.get(key, (None, None))
                call = SimpleNamespace(**dict(vars(args), run=root / label, batch_size=str(width), eos_interval=step,
                                              encoder_attention=encoder, decoder_mode=decoder))
                result = trial(call, plan, checked, clips, width, step, count)
                require(last <= result["start"], "overlapping or reordered tuning owners")
                last = result["stop"]
                bindings.add(result["binding"])
                history[key].append(result)
                sources[label] = result["sources"]
        require(len(bindings) == 1, "different host, CPU budget or feature mode during tuning")
        if baseline is None:
            baseline = history[grid[0][0]][0]["outputs"][0]
        trials = {key: pair(a, b, baseline) for key, (a, b) in history.items()}
        claim = report["operators"] if prefix else report
        require(identity(trials) == identity(claim["trials"]), "tuning result differs from raw paired orders")
        if prefix:
            selected = operator_decision(trials, modes, report["trials"][report["selected"]])
        else:
            selected = decision(trials, grid)
        require(selected == claim["selected"], "selection differs from independent decision")
    files()
    proof = dict(selected=report["selected"], owners=len(sources), orders=count * len(sources),
                 calls=count * len(sources) * len(clips), source_hashes=sources)
    if report["schema"] in (4, 5, 6):
        proof.update(selected_operators=report["operators"]["selected"])
    return proof
