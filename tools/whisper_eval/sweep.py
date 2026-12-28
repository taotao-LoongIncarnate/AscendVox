"""Freeze, execute and audit a complete paired load-by-seed matrix."""
from __future__ import annotations

from collections import Counter, defaultdict
from types import SimpleNamespace

from . import competition
from .plan import digest, emit, identity, load, new_dir, read_plan, require, workload
from .placement import stable_binding
from .review import compare
from .run import run


def slots(lanes, seeds):
    """Reverse the order every other seed. Both arms follow the identical order."""
    require(len(lanes) >= 2 and lanes == sorted(set(lanes))
            and all(type(n) is int and 2 <= n <= 256 and n % 2 == 0 for n in lanes),
            "use at least two strictly increasing, even lane counts from 2 through 256")
    require(len(seeds) == len(set(seeds)) >= 2 and all(type(s) is int and s >= 0 for s in seeds),
            "use at least two different nonnegative schedule seeds")
    for i, seed in enumerate(seeds):
        for n in (lanes if i % 2 == 0 else reversed(lanes)):
            yield dict(key=f"n{n:03}-s{seed}", lanes=n, seed=seed)


def common(plan):
    return {k: v for k, v in plan.items() if k not in ("plan_id", "workload")}


def build(args):
    original = read_plan(args.plan)
    w = original["workload"]
    require(w["kind"] == "online", "use a frozen online trial as the first cell")
    order = list(slots(args.lanes, args.seeds))
    require(args.lanes[0] == w["lanes"] and args.seeds[0] == w["seed"],
            "first lane count and seed must match the template")
    shared = common(original)
    out = new_dir(args.output, args.plan)
    seen = set()
    for cell in order:
        params = SimpleNamespace(**cell, seconds=w["seconds"], driver=w["driver"], orders=None)
        work = workload(original["clips"], params)
        pin = work["schedule_sha256"]
        require(pin not in seen, "two schedules are identical, choose a more varied pool or other seeds")
        seen.add(pin)
        body = dict(shared, workload=work)
        cell.update(plan_id=identity(body), schedule_sha256=pin, planned=work["planned"])
        here = out / cell["key"]
        here.mkdir()
        emit(here / "plan.json", dict(plan_id=cell["plan_id"], **body))
    require(order[0]["plan_id"] == original["plan_id"], "original schedule changed")
    matrix = dict(lanes=args.lanes, seeds=args.seeds, driver=w["driver"], seconds=w["seconds"],
                  shared_sha256=identity(shared), cells=order)
    emit(out / "sweep.json", dict(sweep_id=identity(matrix), **matrix))
    return dict(sweep_id=identity(matrix), cells=len(order), seconds_per_arm=len(order)*w["seconds"],
                requests_per_arm=sum(c["planned"] for c in order))


def matrix(folder):
    package = load(folder / "sweep.json")
    pin = package.pop("sweep_id")
    require(identity(package) == pin, "changed sweep")
    expected = slots(package["lanes"], package["seeds"])
    seen = set()
    for cell, ref in zip(package["cells"], expected, strict=True):
        require(all(cell[k] == v for k, v in ref.items()), "changed run order")
        plan = read_plan(folder / cell["key"])
        w = plan["workload"]
        require(w["kind"] == "online" and all(w[k] == package[k] for k in ("driver", "seconds"))
                and identity(common(plan)) == package["shared_sha256"] and cell["plan_id"] == plan["plan_id"]
                and all(cell[k] == w[k] for k in ("lanes", "seed", "planned", "schedule_sha256"))
                and w["schedule_sha256"] not in seen, "mixed workload, policy, driver or schedule")
        seen.add(w["schedule_sha256"])
    return dict(sweep_id=pin, **package)


def execute(args):
    sweep = matrix(args.sweep)
    out = new_dir(args.output, args.sweep, args.model, args.app)
    series = []
    for cell in sweep["cells"]:
        key = cell["key"]
        trial = SimpleNamespace(**dict(vars(args), plan=args.sweep / key, output=out / key))
        try:
            result = run(trial)
            require(result["plan_id"] == cell["plan_id"], "changed plan during sweep")
        except BaseException as exc:
            emit(out / "interrupted.json", dict(key=key, reason=type(exc).__name__, completed=series))
            raise
        series.append(record(trial.output, key, result["failed"]))
    return seal(sweep, out, series)


def record(folder, key, failed):
    file = "audit.json" if (folder / "audit.json").is_file() else "receipt.json"
    return dict(key=key, file=file, sha256=digest(folder / file), failed=failed)


def seal(sweep, folder, series, *, client=None):
    if client is None:
        client = load(folder / series[0]["key"] / "request.json")["client_sha256"]
    ledger = dict(sweep_id=sweep["sweep_id"], runs=series, client_sha256=client)
    emit(folder / "series.json", dict(digest=identity(ledger), **ledger))
    misses = [row["key"] for row in series if row["failed"]]
    return dict(sweep_id=sweep["sweep_id"], completed=len(series), missed=misses, failed=bool(misses))


def entries(sweep, folder):
    data = load(folder / "series.json")
    pin = data.pop("digest")
    require(identity(data) == pin and data["sweep_id"] == sweep["sweep_id"], "series belongs to another sweep")
    for cell, row in zip(sweep["cells"], data["runs"], strict=True):
        key = cell["key"]
        require(record(folder / key, key, row["failed"]) == row, "incomplete, reordered or changed series")
    return data


def grade(report, name):
    """Preserve the reason for every rejected cell. Null means no approved quality budget."""
    arm, policy = report[name], report["policy"]
    metric = policy["metric"]
    losses = {k: group.get(metric, {}).get("percent") for k, group in arm["quality"].items()}
    limit = policy["max_error_percent"]
    absolute = None if limit is None or None in losses.values() else all(
        v <= limit + 1e-10 for v in losses.values())
    relative = None
    if name == "candidate" and policy["max_delta_pp"] is not None:
        deltas = report["quality"]["delta_pp"].values()
        if None not in deltas:
            relative = all(v <= policy["max_delta_pp"] + 1e-10 for v in deltas)
    tests = [arm["timing_pass"], arm["visible_pass"], arm["completion_evidence"], absolute]
    if name == "candidate":
        tests.append(relative)
    passed = False if False in tests else None if None in tests else True
    return dict(delivery_pass=arm["timing_pass"], absolute_pass=absolute,
                visible_pass=arm["visible_pass"], visible_first_ms=arm["visible_first"]["p95_ms"],
                missed_visible_windows=len(arm["visible_missed_windows"]),
                completion_evidence=arm["completion_evidence"],
                relative_pass=relative, passes_joint_limits=passed, error_percent=losses,
                missed_windows=len(arm["missed_windows"]), failed_requests=sum(arm["failures"].values()),
                first_ms=arm["first"]["p95_ms"], final_ms=arm["final"]["p95_ms"],
                first_nonempty_ms=arm["first_nonempty"]["p95_ms"],
                first_without_text=arm["first_without_observed_text"], valid_eligible_x=arm["valid_eligible_x"])


def bracket(lanes, rows, name):
    by_load = defaultdict(list)
    for row in rows:
        by_load[row["lanes"]].append(row[name]["passes_joint_limits"])
    good = [n for n in lanes if all(by_load[n])]
    rejected = [n for n in lanes if False in by_load[n]]
    missing = [n for n in lanes if None in by_load[n]]
    best = max(good, default=None)
    return dict(all_seeds_pass=good, at_least_one_miss=rejected, incomplete_quality=missing,
                highest_passing_tested_load=best,
                next_higher_tested_load=min((n for n in lanes if best and n > best), default=None),
                lower_load_misses=[n for n in rejected if best and n < best])


def evaluate(args):
    mode = competition.selection(args)
    sweep = matrix(args.sweep)
    a, b = entries(sweep, args.baseline), entries(sweep, args.candidate)
    require(a["client_sha256"] == b["client_sha256"], "different replay clients")
    out = new_dir(args.output, args.sweep, args.baseline, args.candidate)
    rows, methods, runs = [], {}, set()
    names = ("baseline", "candidate")
    for cell, base, candidate in zip(sweep["cells"], a["runs"], b["runs"], strict=True):
        key = cell["key"]
        trial = SimpleNamespace(plan=args.sweep / key, baseline=args.baseline / key, candidate=args.candidate / key,
                                references=args.references, hourly_rates=args.hourly_rates, currency=args.currency,
                                billing_quantum_s=getattr(args, "billing_quantum_s", None),
                                minimum_billing_s=getattr(args, "minimum_billing_s", None),
                                nvidia_comparison=mode == competition.STRICT,
                                nvidia_host_economics=mode == competition.HOST,
                                quality_draws=getattr(args, "quality_draws", None),
                                quality_seed=getattr(args, "quality_seed", None),
                                output=out / key)
        compare(trial, sweep_cell=True)
        report = load(trial.output / "comparison.json")
        require(report["plan_id"] == cell["plan_id"], "different plan during comparison")
        row = dict(cell, scope=report["scope"], issues=report["issues"],
                   comparison_sha256=identity(report), delta_pp=report["quality"]["delta_pp"])
        if mode:
            row[mode] = report[mode]
        if "paired_audit" in report:
            audit = report["paired_audit"]
            row["paired_audit"] = dict(status=audit["status"], sampling_unit=audit["sampling_unit"],
                                        clusters=report["clusters"], seed=audit["seed"], draws=audit["draws"],
                                        quality_confidence=audit["confidence"]["status"],
                                        stratified_paired95_pp=audit.get("stratified", {}).get("paired95_pp"),
                                        overall_paired95_pp=audit.get("overall", {}).get("paired95_pp"))
        for name, record in zip(names, (base, candidate)):
            side = report[name]
            invocation = {k: v for k, v in side["invocation"].items() if k not in ("run_id", "plan_id")}
            method = identity([side["source"], stable_binding(side["binding"]), invocation])
            require(methods.setdefault(name, method) == method, "changed model, device, runtime or settings in series")
            if side["source"] == "isolated_sdk":
                require(invocation["client_sha256"] == a["client_sha256"], "changed SDK client")
                require(side["run_id"] not in runs, "SDK process reused across cells")
                runs.add(side["run_id"])
            require(record["failed"] is (not side["timing_pass"]), "series decision conflicts with raw replay")
            row[name] = grade(report, name)
            if "cost" in side:
                row[name]["cost"] = side["cost"]
        rows.append(row)
    brackets = {name: bracket(sweep["lanes"], rows, name) for name in names}
    complete = all(r[name]["passes_joint_limits"] is True for r in rows for name in names)
    summary = dict(sweep_id=sweep["sweep_id"], corpus=report["corpus"], scope=report["scope"],
                   driver=sweep["driver"], seconds=sweep["seconds"], policy=report["policy"],
                   sampling=report["sampling"],
                   lanes=sweep["lanes"], seeds=sweep["seeds"], methods=methods, cells=rows, tested=brackets,
                   all_cells_pass=complete, stable_capacity_verified=False, production_approved=False)
    result = dict(sweep_id=sweep["sweep_id"], scope=report["scope"], tested=brackets, failed=not complete)
    if "paired_audit" in rows[0]:
        counts = Counter(r["paired_audit"]["quality_confidence"] for r in rows)
        result["quality_confidence_cells"] = summary["quality_confidence_cells"] = dict(counts)
    if mode:
        screen = competition.series_screen(sweep, rows, mode=mode)
        summary[mode] = result[mode] = screen
        if screen["exclusions"] or not all(row[mode]["passed"] for row in rows):
            result["failed"] = True
    emit(out / "sweep-review.json", summary)
    return result
