"""Adaptive short144 measurements with one verified 910B3 service per variant.

The first full-window control is measured once. Only the benchmark clients see
the evaluation recordings and labels. Select after clean shutdown and independent
audit of every point, never from the provisional screening observations.
"""
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import signal
import sys
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
LIVE = NS(**runpy.run_path(str(HERE/"auto_live.py")))


def screen(plan, measure, floor=0, *, variant=None):
    """Keep the original screen through its anchor. Only confirmed C256 can go higher."""
    top = plan.get("expand_after",plan["lanes"][-1])
    loads = [n for n in plan["lanes"] if floor < n <= top]
    seed, extra = plan["seed"], plan["confirm_seed"]
    passed = []
    lo, hi = -1, len(loads)
    pos = hi-1
    while hi-lo > 1:
        if measure(loads[pos],seed):
            lo = pos
            passed.append(pos)
        else:
            hi = pos
        # For m unknowns and b = m.bit_length() probes, the highest safe
        # pivot leaves at most 2**(b-1)-1 unknowns on either side.
        remaining = hi-lo-1
        if floor:  # A confirmed incumbent already narrows the next owner's grid.
            pos = (lo+hi)//2
        elif remaining:
            pos = lo + (1 << (remaining.bit_length()-1))
    if not passed:
        return
    if all(measure(loads[lo],s) for s in extra):
        if "expand_after" in plan and loads[lo] == top and variant == plan["expand_variant"]:
            # The anchor stays eligible even on a noisy upper probe. A new
            # level is a lower bound only after every seed passed at that level.
            high = [n for n in plan["lanes"] if n > top]
            lo, hi = -1, len(high)
            while hi-lo > 1:
                pos = (lo+hi)//2
                if all(measure(high[pos],s) for s in [seed,*extra]):
                    lo = pos
                else:
                    hi = pos
        return
    if lo > 0:
        if len(passed)>1:
            lo = passed[-2]
        elif not measure(loads[lo-1],seed):
            return
        else:
            lo -= 1
        for s in extra:
            if not measure(loads[lo],s):
                return


def best(trials, plan):
    seeds = [plan["seed"],*plan["confirm_seed"]]
    for n in reversed(plan["lanes"]):
        for variant in plan["variants"]:
            found = {r["seed"]:r for r in trials if r["passed"] and r["lanes"]==n and r["variant"]==variant}
            if set(seeds) <= found.keys():
                return [found[s] for s in seeds]
    return []


def c256_counts(health):
    """Only these counters are needed to bind a replay to its encoder graphs."""
    over = health["over18"]
    return (health["stats"].get("batches",0), over["plain256"], over["fold802"]["uses"])


def c256_interval(before,after):
    """A replay owns an uninterrupted interval of the shared owner's batch IDs."""
    n, plain, mixed = before
    end, now, uses = after
    ordinary = [b-a for a,b in zip(plain,now,strict=True)]
    folded = {k:uses.get(k,0)-mixed.get(k,0) for k in mixed.keys() | uses.keys()}
    if (len(ordinary)!=17 or min([*ordinary,*folded.values()])<0
            or sum(ordinary)+sum(folded.values())!=end-n):
        raise ValueError("inconsistent C256 replay counters")
    return dict(batch_offset=n,stats=dict(batches=end-n),over18=dict(
        plain256=ordinary,fold802=dict(uses={k:v for k,v in folded.items() if v})))


def launch(a, plan, lib, binding, inputs):
    """Outer host. Reuse the ordinary RC3 score and launch contract."""
    order, _, refs = inputs
    lib.check(not any(a.out.iterdir()),"use_an_empty_series_directory")
    manifest = a.out/"replay-order.jsonl"
    manifest.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in order))
    config = a.out/"search.json"
    binding = dict(binding,client=lib.sha(Path(__file__)))
    lib.save(config,dict(plan=plan,binding=binding,model=str(a.registered),order=str(a.manifest),
                         calibration=str(a.calibration_manifest),labels=str(a.references)))
    trials = []
    starts = 0
    for i,variant in enumerate(plan["variants"],1):
        winners = best(trials,plan)
        floor = winners[0]["lanes"] if winners else 0
        if floor >= plan.get("expand_after", plan["lanes"][-1]):
            break
        folder = a.out/f"owner-{i:02d}"
        argv = ["bash",a.launcher,"direct","python","--",Path(__file__).resolve(),config,variant,str(floor),folder]
        rc = LIVE._invoke(argv,folder.with_suffix(".log"))
        starts += 1
        if rc or not (folder/"result.json").is_file():
            raise RuntimeError(f"native session did not finish, inspect {folder.name}.log")
        receipt = lib.read(folder/"result.json")
        lib.check(receipt["drained"] and receipt["variant"]==variant and receipt["stage"]=="completed"
                  and receipt["model_id"]==a.expect_id and receipt["kernel_verified"],"incomplete_series")
        origin = binding.get("origins",{}).get(variant)
        point_binding = dict(binding,client=origin[1]) if origin else binding
        for index,item in enumerate(receipt["points"],1):
            cell = folder/f"point-{index:02d}"
            key = item["lanes"],variant,item["seed"]
            lib.check(lib.sha(cell/"result.json")==item["sha256"],"changed_series_evidence")
            r = LIVE._verify(lib,cell,item["code"],key,point_binding)
            grouped = None
            if not r["failed_requests"] and r["quality"].get("clips_without_success")==0:
                grouped = LIVE._group_counts(lib,cell,a.out/"native",inputs,r,app=folder/"app")
            score = LIVE.assess(r,max_wer=a.max_wer,max_wer_rise_pp=a.max_wer_rise_pp,grouped=grouped,
                                headroom=plan["min_p95_headroom_pct"])
            trials.append(dict(score,directory=folder.name,evidence=cell.name))
        lib.save(a.out/"trials.json",dict(launches=starts,trials=trials))
    winners = best(trials,plan)
    phrases = sum(requested for _,_,requested in refs)
    reason = ("confirmed" if len(winners)>1 else "single_trial") if winners else "no_passing_trial"
    report = LIVE._response("selected" if winners else "review",reason,plan=plan,model_id=a.expect_id,
                           launches=starts,total_attempts=len(trials),trials=trials,
                           critical_phrases=dict(requested_clips=phrases,online_verified=False,
                             reason="online_transcripts_not_retained" if phrases else "not_requested"))
    if winners:
        choice = report["selection"] = LIVE.recommendation(winners)
        choice.update(shared_owner=True,critical_phrases_requested=bool(phrases),critical_phrases_online_verified=False)
        report["launch_file"] = LIVE._launch_file(a,choice,a.out/winners[0]["directory"])
    lib.save(a.out/"report.json",report)
    return report


def worker(config, variant, floor, folder):
    """Inside the Direct lock. Build, start and drain using the deployment service itself."""
    os.umask(0o077)
    scripts = HERE.parent/"native"
    lib = LIVE._field(scripts)
    server = NS(**runpy.run_path(str(scripts/LIVE.SERVER)))
    root,py,base = lib.direct()
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,lib.interrupted)
    params = lib.read(config)
    binding, plan = params["binding"], params["plan"]
    model, weights = binding["model_id"],binding["weights"]
    work = config.parent
    manifest, reference = work/"replay-order.jsonl",work/"native"
    a = NS(registered=Path(params["model"]),expect_id=model,variant=variant,run=folder,
           calibration_manifest=Path(params["calibration"]),calibration=None,ports=None,
           check=False,try_wav=None,language=None,manifest=Path(params["order"]),references=Path(params["labels"]))
    out = server.inputs(a,root,lib)
    card = lib.read(a.registered/"model.json")
    order,pins,_,refs = LIVE._orders(a,card["spec"]["prompts"])
    lib.check(lib.identity(pins)==binding["inputs"] and lib.identity(order)==binding["order"]
              and list(LIVE._lines(manifest))==order and lib.sha(a.references)==binding["references"],
              "changed_recordings")
    ident = ["--registered",a.registered,"--expect-id",model]
    clips = ["--manifest",manifest,"--references",a.references]
    if not reference.exists():
        lib.command([py,"-Bu",root/"app/asr.py","offline",*ident,"--device","910B3","--engine","eager",
                     "--batch-size","1","--manifest",manifest,"--run",reference],
                    lib.environment(py,root/"app"),work/"native.log",limit=7200)
    probe, pin = lib.native_summary(reference,model,weights,len(order),base)
    lib.check(lib.read(reference/"loaded.json")["device"]=="npu","missing_npu_control")
    app,cal,live = out/"app",out/"calibration",out/"service"
    bench = [py,"-IBu",root/"validation/tools/whisper_bench.py","--app",app]
    env = lib.environment(py,app)
    state,cells,total = {},[],Counter()
    uses_c256 = variant==LIVE.C256
    previous = (0,[0]*17,{})

    def run_points(owner, ports):
        files = lib.output(out/"files_only.log")
        lib.check(lib.read(live/"loaded.json")["probe_sha256"]==probe,"different_weights_in_memory")

        def measure(n, seed):
            nonlocal previous
            cell = out/f"point-{len(cells)+1:02d}"
            cell.mkdir(mode=0o700)
            workload = ["--lanes",str(n),"--seconds",str(plan["seconds"]),"--seed",str(seed),"--driver","threads"]
            def call(step,args,allowed=(0,)):
                lib.save(out/"progress.json",dict(point=cell.name,lanes=n,seed=seed,stage=step))
                return lib.command(args,env,cell/(step+".log"),allowed=allowed,limit=plan["seconds"]+1200)
            call("freeze",[*bench,"freeze",*ident,*clips,*workload,"--corpus","development","--output",cell/"plan"])
            frozen = lib.read(cell/"plan/plan.json")
            client = [py,"-Bu",app/"asr.py","replay-registered",*ident,"--calibration",cal,"--ports",*map(str,ports),
                      *clips,*workload,"--native-run",reference]
            call("plan",[*client,"--plan-only","--run",cell/"plan-check"])
            checked = lib.output(cell/"plan.log")
            lib.match(checked,files,frozen,pin)
            code = call("replay",[*client,"--run",cell/"replay"],(0,2))
            health = lib.health(ports[0])
            stats = health["stats"]
            delta = {k:v-total[k] for k,v in stats.items() if isinstance(v,int)}
            raw = lib.review(cell/"replay",owner,checked,code,delta)
            total.update(raw["server_counts"])
            trace = {}
            if uses_c256:
                current = c256_counts(health)
                window = c256_interval(previous,current)
                lanes = lib.lane_summary(frozen,cell/"replay",raw,(trace,window))
                previous = current
            else:
                lanes = lib.lane_summary(frozen,cell/"replay",raw)
            cells.append((cell,code,lanes,trace))
            if code or lanes["p95_pass"]!=n or lanes["under_20"] or raw["first_without_observed_text"]:
                return False
            if LIVE.p95_headroom(lanes, raw["windows"])+1e-9 < plan["min_p95_headroom_pct"]:
                return False
            # Only for choosing the next load. Final eligibility uses the full independent audit.
            evidence = dict(raw,quality_by_language=raw["by_language"],app_sha256=state["app_sha256"])
            groups = LIVE._group_counts(lib,cell,reference,(order,pins,refs),evidence,app=app)
            return all(v["passed"] for scope in (groups,raw["by_language"])
                       for v in LIVE._slices(scope,plan["max_wer"],plan["max_wer_rise_pp"]).values())
        screen(plan,measure,floor,variant=variant)

    server.run(a,root,py,base,out,state,lib,session=run_points)
    end = lib.read(live/"state/session/summary.json")["final_health"]
    compiled = lib.build_record(app,variant,base)
    if uses_c256:
        lib.check(previous==c256_counts(end),"changed_c256_counts_after_drain")
    lib.check(cells and state["drained"] and all(end["stats"].get(k,0)==v for k,v in total.items())
              and lib.read(live/"metadata.json")["runtime"]["libraries"]==compiled["outputs"],"unclean_series")
    summary = dict(state,points=[],kernel_verified=True,direct_sha256=base.direct,
                   build_sha256=lib.sha(app/"live812/built812.json"))
    for cell,code,lanes,trace in cells:
        replay,audit = cell/"replay",cell/"audit"
        audit_code = lib.command([*bench,"audit","--plan",cell/"plan","--registered",a.registered,
                  "--calibration",cal,*clips,"--native-run",reference,"--run",replay,"--service-run",live,
                  "--output",audit],env,cell/"audit.log",allowed=(0,2),limit=3600)
        raw,review = lib.read(replay/"replay.json"),lib.read(audit/"review.json")
        lib.check(audit_code==code and raw==lib.read(audit/"replay.json")
                  and lib.sha(audit/"events.jsonl")==raw["trace_sha256"]
                  and review["binding"]["probe_sha256"]==probe and review["timing_pass"] is (not code),
                  "series_audit_mismatch")
        data = {k:raw[k] for k in ("lanes","seed","seconds","schedule_sha256","trace_sha256","planned","unique_inputs",
               "requests","first","first_nonempty","first_without_observed_text","final","paired_pass","paired_total",
               "reused","timing_pass","owner_check","accounting_check","backend_drain_checked")}
        data.update({k:summary[k] for k in ("stage","variant","app_sha256","direct_sha256","release","model_id",
                    "route","drained","service_exit","calibration_sha256","weights_sha256","kernel_verified","run_id")})
        data.update(base_app_sha256=base.app,validation_sha256=base.validation,sources_sha256=compiled["sources"],
                    script_sha256=lib.sha(Path(__file__)),reference_device="npu",native_sha256=pin,
                    accelerated_replays_observed=summary["graph_replays"]>0,check_only=False,simulation=raw["simulation"],
                    replay_exit=code,audit_exit=audit_code,replay_sha256=lib.sha(replay/"replay.json"),
                    audit_sha256=lib.sha(audit/"review.json"),quality=review["quality"]["overall"],
                    quality_by_language=raw["by_language"],visible_first=review["visible_first"],
                    visible_windows_pass=review["visible_pass"],failed_requests=sum(raw["failures"].values()),
                    shared_owner=True,lane_summary=lanes)
        if uses_c256:
            owner_proof = summary["c256"]
            data["c256"] = {k:owner_proof[k] for k in ("frames","layers","projection","guarded_at_exit",
                              "observed","position_sha256","mass_sha256")}
            data["c256"].update(trace)
        lib.save(cell/"result.json",data)
        summary["points"].append(dict(lanes=data["lanes"],seed=data["seed"],code=code,sha256=lib.sha(cell/"result.json")))
    lib.save(out/"result.json",summary)


if __name__=="__main__":
    worker(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),Path(sys.argv[4]))
