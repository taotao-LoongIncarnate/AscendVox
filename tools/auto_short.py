"""Choose a Direct short-window service using measured capacity on the customer's own input."""
from argparse import Namespace
from copy import copy
from pathlib import Path
import json
import runpy

TRIAL = runpy.run_path(str(Path(__file__).with_name("voice_trial.py")))
SWEEP = TRIAL["sweep"]
TABLE = TRIAL["table"]
need = TRIAL["need"]
save = SWEEP["save"]
SCORE = TABLE["SCORE"]


def recipe(geometry):
    """Starting points only. Capacity, timing and score decisions use measured runs."""
    width = geometry["d_model"]
    depth = geometry["decoder_layers"]
    if width <= 384 and depth <= 4:
        return dict(batch=20, wait=1, queue=64, start=1024, fit=288, guard=False)
    if width >= 1024 and depth <= 6:
        return dict(batch=8, wait=0, queue=48, start=160, fit=256, guard=True)
    if width <= 768 and depth <= 6:
        return dict(batch=8, wait=1, queue=48, start=384, fit=288, guard=False)
    if depth <= 12:
        return dict(batch=8, wait=1, queue=48, start=128, fit=288, guard=False)
    return dict(batch=8, wait=0, queue=48, start=48, fit=288, guard=False)


def grid(start):
    """Bound early exploratory replays and retain a low-load fallback."""
    top = min(1024, max(160, start * 2))
    options = (4, 16, 32, 48, 64, 80, 96, 112, 128, 144, 152, 160, 168, 176, 184, 188,
               192, 208, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576,
               640, 704, 768, 832, 896, 960, 1024)
    return [n for n in options if n <= top]


def graph_shape(geometry):
    return tuple(geometry.get(k) for k in ("num_mel_bins","d_model","encoder_layers","decoder_layers",
                                           "encoder_attention_heads","decoder_attention_heads"))


def select_matches(geometry, multilingual, prompts, vocab):
    return (graph_shape(geometry) == (80,384,4,4,6,6) and multilingual is False
            and prompts == ["en"] and vocab == 51864)


def distil_matches(geometry, multilingual, prompts, vocab):
    return (graph_shape(geometry) == (80,768,12,4,12,12) and multilingual is False
            and prompts == ["en"] and vocab == 51864)


def family_mode(geometry, multilingual, prompts, *, vocab=None, plan=None):
    """Preview by registration metadata. On device require the inspected projection and prompt."""
    shape = graph_shape(geometry)
    if not prompts or type(multilingual) is not bool or (not multilingual and prompts != ["en"]):
        return None
    width, prompt = (51865, 4) if multilingual else (51864, 2)
    if plan is None:
        if vocab != width:
            return None
    elif (plan.get("max_tokens") != 256 or plan.get("context", {}).get("prompt") != prompt
          or plan.get("operators", {}).get("logits") != [geometry.get("d_model"), width]):
        return None
    for tag, (family, heads, enc, dec) in SWEEP["FAMILY_METADATA"]["FAMILY_LAYOUTS"].items():
        if shape == (80, 64 * heads, enc, dec, heads, heads) and family.endswith(".en") == (not multilingual):
            return "direct-" + tag + "-pcm"


# Initial experiments only. A launch requires a measured quality and capacity decision.
FAMILY_START = {
    "direct-tiny-multi-pcm": 768, "direct-base-pcm": 512, "direct-base-multi-pcm": 384,
    "direct-small-en-pcm": 192, "direct-small-pcm": 224, "direct-medium-en-pcm": 96,
    "direct-medium-pcm": 96, "direct-distil-medium-pcm": 192,
}


def turbo_matches(geometry, multilingual):
    return graph_shape(geometry) == (128,1280,32,4,20,20) and multilingual is True


def turbo_pcm_eligible(a):
    """The in-graph front end requires the fitted Turbo profile."""
    return (a.turbo_ready and bool(a.calibration_manifest) and a.lanes[-1] <= 1024
            and "turbo" in a.graph_kits)


def graph_extensions(a):
    """An automatic resume must keep using the original Direct build."""
    if a.mode == "batch" or a.docker_kit or a.route == "native":
        return set()
    builds = runpy.run_path(str(Path(__file__).with_name("wide_direct.py")))["KITS"]
    kits = {name for name in builds
            if (a.launcher.parent/"Optimize"/(name+".pyz")).is_file()}
    if a.resume_from and a.live_graph == "auto" and kits:
        try:
            release = json.loads((a.resume_from/"short/baseline.json").read_bytes())["release_id"]
        except (OSError, ValueError, KeyError, TypeError):
            return kits  # Interrupted before the full-window reference was written.
        return {k for k in kits if builds[k][0] == release}
    return kits


def live_graph(a, cfg, *, automatic=False):
    """Use the extension only for shapes covered by its actual runtime contract."""
    requested = getattr(a, "live_graph", "standard")
    family = getattr(a,"family_mode",None)
    if requested == "family-pcm" or (requested == "auto" and family and "family" in a.graph_kits):
        need(family and "family" in a.graph_kits, "family-pcm needs a supported 80-bin shape and family.pyz")
        # This runtime has no repetition guard. Retain its audited EOS policy.
        # A fitted 256-position Small profile also avoids the known 2 s C288 loop.
        width = 12 if family == "direct-base-pcm" and (automatic or a.lanes[-1] >= 512) else cfg["batch"]
        fit = 256 if family == "direct-small-pcm" else cfg["fit"]
        return dict(cfg, start=FAMILY_START[family], direct_mode=family, guard=False, batch=width, fit=fit)
    auto_distil = (requested == "auto" and getattr(a,"distil_ready",False)
                   and "distil" in a.graph_kits and 448 <= a.lanes[-1] <= 1024)
    if requested == "distil-pcm" or auto_distil:
        need(a.distil_ready and "distil" in a.graph_kits and a.lanes[-1] <= 1024,
             "distil-pcm needs the matching Distil-small.en extension and registered shape")
        top = a.lanes[-1]
        batch, start = (12,640) if top >= 640 else (10,576) if top >= 576 else (8,512)
        return dict(cfg, batch=batch, start=start, direct_mode="direct-distil-pcm")
    # A capped grid through 192 keeps the existing long-run Turbo path.
    auto_turbo = requested == "auto" and a.lanes[-1] >= 200 and turbo_pcm_eligible(a)
    if requested == "turbo-pcm" or auto_turbo:
        if not a.calibration_manifest:
            return cfg  # Graded windows use the ordinary 288-position graph.
        need(turbo_pcm_eligible(a), "turbo-pcm requires the matching Turbo extension, model and fitted window")
        return dict(cfg, batch=10, start=200, preview_boost_ms=24, direct_mode="direct-turbo-pcm")
    auto_select = (requested == "auto" and getattr(a,"select_ready",False)
                   and (automatic or a.lanes[-1] > 1920))
    # Keep existing low-capacity PCM16 measurements reproducible when both kits are present.
    auto_pin = (auto_select and "pinned" in a.graph_kits
                and (automatic or a.lanes[-1] >= 2304 or "pcm16" not in a.graph_kits))
    if requested == "pinned" and getattr(a,"live_queue",None):
        queue = 128 if a.live_queue == "auto" else int(a.live_queue)
        return dict(cfg, batch=32, queue=queue, start=2432, direct_mode="direct-queue")
    if requested == "pinned" or auto_pin:
        return dict(cfg, batch=32, queue=128, start=2432, direct_mode="direct-pinned")
    if requested == "pcm16" or (auto_select and "pcm16" in a.graph_kits):
        return dict(cfg, batch=32, queue=128, start=2176, direct_mode="direct-pcm16")
    if getattr(a, "select_capacity", False):
        # Probe the first explicitly requested high load, even in one-seed quick runs.
        start = next(n for n in a.lanes if n > 2048)
        return dict(cfg, batch=32, queue=128, start=start, direct_mode="direct-capacity")
    if requested == "select" or (auto_select and "select" in a.graph_kits):
        return dict(cfg, batch=32, queue=96, start=2048, direct_mode="direct-select")
    if requested != "auto" or "wide" not in a.graph_kits:
        return cfg
    shape = graph_shape(a.geometry)
    if shape == (80,384,4,4,6,6) and a.multilingual is False and (automatic or a.lanes[-1] > 1024):
        if automatic or a.lanes[-1] > 1792:
            return dict(cfg, batch=32, queue=80, start=1920, direct_mode="direct-tiny")
        return dict(cfg, batch=26, start=1536, direct_mode="direct-tiny")
    if (turbo_matches(a.geometry,a.multilingual) and a.calibration_manifest
            and 176 <= a.lanes[-1] <= 1024):
        return dict(cfg, batch=10, start=192, preview_boost_ms=24, direct_mode="direct-turbo")
    return cfg


def challenger_lanes(lanes, incumbent):
    """Spend same-load replays only if the confirmed incumbent is close to a limit."""
    floor = incumbent["lanes"]
    return [n for n in lanes if n > floor or n == floor and incumbent["p95_headroom_pct"] < 5]


def adaptive(a, measure, steps):
    """Bracket a passing load, reducing it if the confirmation replay fails."""
    lo, hi = -1, len(a.lanes)
    pos = min(range(hi), key=lambda i: abs(a.lanes[i]-a.start))
    batch, wait = a.batch_sizes[0], a.wait_ms[0]
    start = len(steps)
    first = pos
    mode = getattr(a, "direct_mode", "direct")
    while True:
        n = a.lanes[pos]
        result = measure(batch, wait, n, a.seed)
        if not steps[-1]["accepted"] and not steps[-1].get("awaiting_confirmation"):
            hi = pos
        else:
            lo = pos
        while lo + 1 == hi and lo >= 0 and a.confirm_seed:
            pending = result["groups"][0]["pending"]
            wanted = next((p for p in pending if p["lanes"] == a.lanes[lo]
                           and any(i > start for i in p["inputs"])), None)
            if not wanted:
                break
            for seed in wanted["missing_seeds"]:
                result = measure(batch, wait, a.lanes[lo], seed)
                if not steps[-1]["accepted"] and not steps[-1].get("awaiting_confirmation"):
                    break
            if steps[-1]["accepted"]:
                break
            hi = lo
            prior = {s["lanes"] for s in steps[start:] if s.get("awaiting_confirmation") or s["accepted"]}
            lo = max((i for i in range(hi) if a.lanes[i] in prior), default=-1)
        if hi <= lo + 1 or (a.quick and lo >= 0):
            return result
        # For the extended profiles, the initial load is close to a
        # measured knee. Probe its neighbours before halving a large range.
        if mode.startswith("direct-") and lo < 0 and first-1 <= hi <= first:
            pos = hi - 1
        elif mode in ("direct-turbo", "direct-turbo-pcm", "direct-tiny", "direct-distil-pcm",
                      *FAMILY_START) and lo == first and hi == len(a.lanes):
            pos = lo + 1
        else:
            pos = (hi + lo) // 2


def next_width(group, width, headroom=0):
    """Probe only a queue-limited miss above the best confirmed load."""
    floor = (group["suggestion"] or {}).get("lanes", 0)
    candidates = []
    for row in group["runs"]:
        if row["config"]["batch_size"] != width or row["lanes"] <= floor:
            continue
        reasons = set(row["excluded"]) - {"missing_seeds"}
        if reasons not in ({"stream_miss"}, {"insufficient_p95_headroom"}):
            continue
        worst = row["worst_lane_p95_ms"]
        first = max(worst.get(k) or 0 for k in ("first", "first_nonempty"))
        if (120*(1-headroom/100) < first <= 132 and (worst.get("final") or 201) <= 200
                and row.get("queue_peak", 0) > width and row.get("full_batch_pct", 0) >= 2):
            candidates.append(row)
    if candidates:
        r = min(candidates, key=lambda x:x["lanes"])
        return dict(batch_size=width+2, start=r["lanes"], previous_width=width, floor=floor,
                    queue_peak=r["queue_peak"], full_batch_pct=r["full_batch_pct"], input=r["input"])


def queue_probe(group, headroom):
    """A short spill may justify a new replay. A failed row cannot confirm it."""
    floor = (group["suggestion"] or {}).get("lanes", 0)
    margin = 1-max(5,headroom)/100
    for row in sorted(group["runs"], key=lambda r:r["lanes"]):
        if row["lanes"] <= floor or row["config"]["queue_capacity"] != 128:
            continue
        # A rejected final may leave incomplete scores. Keep the exclusion and
        # remeasure the same load on Q144, including quality and all seeds.
        if set(row["excluded"]) - {"request_failures","window_miss","missing_finals","incomplete_coverage","missing_seeds"}:
            continue
        if not (row["queue_peak"] == 128 and 0 < row["failed"] == row["rejected_429"]
                and row["failed"]*10000 <= row["events"] and 1 <= row["paired_total"]-row["paired_pass"] <= 2):
            continue
        if all(ms is not None and ms <= margin*(200 if name == "final" else 120)
               for key in ("worst_lane_p95_ms","worst_window_p95_ms") for name,ms in row[key].items()):
            return dict(lanes=row["lanes"], input=row["input"], rejected_429=row["rejected_429"], queue_capacity=144)


def search_widths(a, measure, steps, arm, full, invoke):
    """Share the acoustic fit, but independently screen and confirm each batch setting."""
    reviewed = adaptive(a, measure, steps)
    if getattr(a,"live_queue",None) == "auto" and not a.quick:
        probe = queue_probe(reviewed["groups"][0], a.min_p95_headroom_pct)
        if probe:
            arm["queue_trial"] = probe
            # This is the private argument copy captured by sweep_short.measure.
            a.queue_capacity, a.lanes = probe["queue_capacity"], [probe["lanes"]]
            return adaptive(a, measure, steps)
        return reviewed
    family_retry = getattr(a, "direct_mode", None) == "direct-small-pcm"
    if a.quick or a.batch_sizes != [8] or (a.early_eos != "dispatch" and not family_retry):
        return reviewed
    probe = next_width(reviewed["groups"][0], 8, a.min_p95_headroom_pct)
    if probe:
        arm["wider_trial"] = probe
        wider = copy(a)
        wider.batch_sizes = [probe["batch_size"]]
        wider.lanes = [n for n in a.lanes if n > probe["floor"]]
        wider.start = probe["start"]
        reasons = screen(wider, probe, full, invoke, label="check-b10")
        if reasons:
            probe["excluded"] = reasons
        else:
            reviewed = adaptive(wider, measure, steps)
    return reviewed


def prompt_budgets(a, output):
    """An aggregate WER can conceal losses on a less frequent prompt."""
    if len({r.get("language") for _, r in SCORE["rows"](a.references)}) <= 1:
        return {}
    groups = SCORE["score"](a.references, output, by_language=True)["groups"]
    budgets = {}
    for language, counts in groups.items():
        cap = counts["wer_percent"] + a.max_wer_rise_pp
        budgets[language] = dict(clips=counts["clips"], words=counts["words"],
                                 full_wer=counts["wer_percent"],
                                 limit=min(cap,a.max_wer) if a.max_wer is not None else cap)
    return budgets


def full_reference(a, invoke):
    """Measure one ordinary order. Generated text is only a stability comparator."""
    rc, run = invoke(a, "baseline", ["batch", "--registered", a.registered, "--expect-id",
                                      a.expect_id, "--manifest", a.manifest])
    need(not rc and run["ok"] and run["model_id"] == a.expect_id, "full-window batch failed")
    output = Path(run["output"])
    if not a.references:
        need(a.max_wer is None, "an absolute WER limit requires test references")
        by_id = {r["request_id"]:r for _,r in SCORE["rows"](a.manifest)}
        mapping = a.manifest.with_name("comparison-groups.json")
        groups = json.loads(mapping.read_bytes()) if mapping.is_file() else {}
        refs = a.out / "full-window-comparison.jsonl"
        with refs.open("x", encoding="utf-8") as dest:
            for _, row in SCORE["rows"](output):
                uid = row["request_id"]
                item = by_id.pop(uid, None)
                need(item and row.get("pcm_sha256") == item["pcm_sha256"] and row.get("eos",True)
                     and row.get("ok",True) and not row.get("error") and SCORE["words"](row.get("text") or ""),
                     "full-window comparison unavailable for at least one clip. Supply labelled speech")
                TABLE["emit"](dest, dict(request_id=uid, pcm_sha256=item["pcm_sha256"],
                                        reference=row["text"], language=item["language"],
                                        group=groups.get(uid, item["language"])))
        need(not by_id, "incomplete reference order")
        a.references = refs
        return dict(source="full_window_agreement_only", wer_percent=None, records=run["count"],
                    prompt_budgets=prompt_budgets(a, output))
    report = SCORE["score"](a.references, output)
    groups = list(report["groups"].values())
    need(report["records"] == run["count"] and not report["missing"]
         and all(not g["failed"] and g["verified_audio"] == g["clips"] for g in groups),
         "incomplete full-window baseline")
    wer = 100*sum(g["word_errors"] for g in groups)/sum(g["words"] for g in groups)
    return dict(source="user_references", wer_percent=wer, records=run["count"], groups=report["groups"],
                prompt_budgets=prompt_budgets(a, output))


def screen(a, run, full, invoke, *, label="check"):
    """Check per-group quality and requested phrases before sustained load."""
    cmd = ["batch", "--registered", a.registered, "--expect-id", a.expect_id,
           "--manifest", a.manifest, "--short-window", "--short-batch-size", str(a.batch_sizes[0])]
    if a.short_profile:
        cmd.extend(["--short-profile", a.short_profile, "--short-profile-sha256", a.short_profile_sha256])
    if a.short_repeat_guard:
        cmd.append("--short-repeat-guard")
    rc, rec = invoke(a, label, cmd)
    if rc or not rec["ok"]:
        return ["short_batch_incomplete"]
    need(rec["model_id"] == a.expect_id and rec["count"] == full["records"] and rec["short_window"],
         "unexpected short batch receipt")
    result = SCORE["score"](a.references, Path(rec["output"]))
    run["by_group"] = result["groups"]
    reasons = set()
    if full.get("prompt_budgets"):
        langs = SCORE["score"](a.references, Path(rec["output"]), by_language=True)["groups"]
        run["by_language"] = langs
        if any(item["wer_percent"] > full["prompt_budgets"][k]["limit"] + 1e-9 for k,item in langs.items()):
            reasons.add("language_wer")
    for key, item in result["groups"].items():
        ordinary = full.get("groups", {}).get(key, {}).get("wer_percent", 0)
        if item["failed"] or item["empty"] or item["critical_missed"] or item["verified_audio"] != item["clips"]:
            reasons.add("missing_response_or_critical_phrase")
        if item["wer_percent"] > ordinary + a.max_wer_rise_pp:
            reasons.add("group_error_increase")
        if a.absolute is not None and item["wer_percent"] > a.absolute:
            reasons.add("group_error_limit")
    return sorted(reasons)


def settings(a, cfg, tag, full):
    fitting = tag == "fitted"
    cap = (full["wer_percent"] or 0) + a.max_wer_rise_pp
    values = dict(vars(a))
    values.update(out=a.out/tag, batch_sizes=[cfg["batch"]], wait_ms=[cfg["wait"]],
                  prompt_budgets=full.get("prompt_budgets",{}),
                  queue_capacity=cfg["queue"], start=cfg["start"], workers=2,
                  calibration_manifest=a.calibration_manifest if fitting else None,
                  calibration_selection="representative" if fitting else None,
                  short_frames=cfg["fit"] if fitting else None,
                  short_profile=None, short_profile_sha256=None, baseline_run=None,
                  preview_boost_ms=cfg.get("preview_boost_ms"), short_repeat_guard=cfg["guard"],
                  early_eos="dispatch" if cfg["guard"] else None,
                  absolute=a.max_wer, max_wer=min(a.max_wer,cap) if a.max_wer is not None else cap,
                  min_p95_headroom_pct=getattr(a,"min_p95_headroom_pct",0), all_on_time=False, include=[])
    args = Namespace(**values)
    SWEEP["validate_grid"](Namespace(error=static_error), args)
    if getattr(args, "direct_mode", None) in ("direct-capacity","direct-pcm16","direct-pinned","direct-queue",*FAMILY_START):
        cfg["connections_per_port"] = args.connections
    return args


def static_error(reason):
    raise ValueError(reason)


def selection(a, review):
    best = review["suggestion"]
    group = review["comparison"]["groups"][0]
    chosen = [row for row in group["runs"] if row["input"] in best["inputs"]]
    profiles = [json.loads((a.out/f"run-{row['input']:03}.json").read_bytes()) for row in chosen]
    pick = dict(lanes=best["lanes"], config=chosen[0]["config"], variant=a.out.name,
                wer_percent=max(r["wer_percent"] for r in chosen),
                seeds=[p["seed"] for p in profiles],
                first_p95_ms=max(p["first"]["p95_ms"] for p in profiles),
                final_p95_ms=max(p["final"]["p95_ms"] for p in profiles),
                worst_first_p95_ms=max(r["worst_lane_p95_ms"]["first"] for r in chosen),
                worst_final_p95_ms=max(r["worst_lane_p95_ms"]["final"] for r in chosen),
                p95_headroom_pct=100-best["peak_p95_pct_of_limit"],
                peak_p95_pct_of_limit=best["peak_p95_pct_of_limit"])
    # Retain counts only for the exact winning graph, batch width, queue and seeds.
    # A passing P95 does not imply that every request met the deadline.
    if all("events" in row and "late_first" in row and "late_final" in row for row in chosen):
        pick["replay_counts"] = [
            dict(seed=p["seed"], requests=r["events"], failed=r["failed"],
                 late_first=r["late_first"], late_final=r["late_final"],
                 paired_pass=r["paired_pass"], paired_total=r["paired_total"])
            for r,p in zip(chosen,profiles,strict=True)]
    if getattr(a,"prompt_budgets",None):
        pick["prompt_scores"] = {
            lang: dict(worst_percent=max(r["by_language"][lang]["wer_percent"] for r in chosen),
                       limit_percent=limit["limit"]) for lang,limit in a.prompt_budgets.items()}
    return pick


def execute(a, invoke=SWEEP["invoke"], *, save_launch=TRIAL["save_launch"]):
    standard = recipe(a.geometry)
    automatic = not a.lanes
    if automatic:
        a.lanes = grid(standard["start"])
    cfg = live_graph(a, standard, automatic=automatic)
    if automatic and cfg.get("direct_mode") in FAMILY_START:
        a.lanes = grid(cfg["start"])
    if automatic and cfg.get("direct_mode") == "direct-turbo-pcm":
        a.lanes = sorted(set(a.lanes) | {cfg["start"]})
    if automatic and cfg.get("direct_mode") in ("direct-tiny","direct-select","direct-pcm16","direct-pinned","direct-queue"):
        a.lanes.extend([1152,1216,1280,1344,1408,1472,1536,1600,1664,1728,1792,1856,1920])
        if cfg["direct_mode"] in ("direct-select","direct-pcm16","direct-pinned","direct-queue"):
            a.lanes.extend([1984,2048])
        if cfg["direct_mode"] in ("direct-pcm16","direct-pinned","direct-queue"):
            a.lanes.extend([2112,2176,2240,2304])
        if cfg["direct_mode"] in ("direct-pinned","direct-queue"):
            a.lanes.extend([2368,2432,2496,2560])
    a.direct_mode = cfg.get("direct_mode", "direct-wide" if a.lanes[-1] > 1024 else "direct")
    methods = (["fitted"] if a.calibration_manifest else []) + ["graded"]
    result = dict(schema="ascendvox-auto-short-v1", status="planned", reason="no_device_run",
                  model_id=a.expect_id, lanes=a.lanes, first_trial=min(a.lanes,key=lambda n:abs(n-cfg["start"])),
                  variants=methods, direct_mode=a.direct_mode, seconds=a.seconds, seed=a.seed, confirm_seeds=a.confirm_seed,
                  defaults=cfg, trials=[], selection=None, launch_file=None)
    if (cfg["guard"] or a.direct_mode == "direct-small-pcm") and cfg["batch"] == 8 and not a.quick:
        cfg["queue_limited_batch"] = 10
    if getattr(a,"live_queue",None) == "auto" and not a.quick:
        cfg["queue_probe"] = 144
    if getattr(a, "resume_from", None):
        module = runpy.run_path(str(Path(__file__).with_name("resume_short.py")))
        invoke = module["Resume"](a, invoke)
        result["resume"] = invoke.report
    if a.plan:
        settings(a, cfg, methods[0], dict(wer_percent=0))
        return result
    a.out.mkdir(mode=0o700)
    full = result["baseline"] = full_reference(a, invoke)
    choices = []
    for method in methods:
        if method == "graded" and a.direct_mode in ("direct-turbo","direct-turbo-pcm"):
            # The Turbo graph requires the fitted 256 positions.
            cfg, a.direct_mode = standard, "direct"
        arm = dict(variant=method, direct_mode=a.direct_mode)
        result["trials"].append(arm)
        sub = settings(a, cfg, method, full)
        if choices:
            sub.lanes = challenger_lanes(sub.lanes, choices[0][0])
            arm["candidate_lanes"] = sub.lanes
        sub.out.mkdir(mode=0o700)
        if sub.calibration_manifest:
            SWEEP["prepare"](sub, invoke)
            sub.calibration_manifest = None
        reasons = screen(sub, arm, full, invoke)
        if reasons:
            arm.update(excluded=reasons)
            continue
        def strategy(opt, measure, steps):
            return search_widths(opt, measure, steps, arm, full, invoke)
        review = SWEEP["search"](sub, invoke, strategy=strategy)
        save(sub.out / "search.json", review)
        arm.update(tests=review["tested"])
        if review["suggestion"]:
            winner = selection(sub, review)
            arm["selection"] = winner
            choices.append((winner, sub, review))
            if a.quick or winner["lanes"] == max(a.lanes):
                break
    if choices:
        chosen, sub, review = min(choices, key=lambda c:(-c[0]["lanes"], c[0]["peak_p95_pct_of_limit"],
                                                        c[0]["wer_percent"]))
        save_launch(sub, review)
        result.update(status="selected", reason="highest_measured_eligible_load", selection=chosen,
                      direct_mode=sub.direct_mode, launch_file=str(sub.out / "start-selected.sh"))
    else:
        result.update(status="review", reason="no_eligible_short_setting")
    save(a.out / "report.json", result)
    return result
