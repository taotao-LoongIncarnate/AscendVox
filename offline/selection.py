"""Measure eager offline batch widths in both orders, using one owner per process."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

from model_registry import registration_path, verify
from model_runtime import Binding, ROOT
from model_shape import digest, emit, identity, load, require
from models.whisper.batches import MAX_OFFLINE, batch_request
from models.whisper.greedy import INTERVALS, check_work
from select_backend import fastest, inputs, score
from . import accelerate


def candidates(requested, count, limit, *, joint=False):
    require(type(count) is int and count >= 2, "need at least two validation requests")
    if requested is None:
        top = min(limit, count)
        sizes = [w for w in (2,4,8,16,32) if w <= top]
        if top > 1 and top not in sizes:
            sizes.append(top)
    else:
        sizes = [batch_request("offline", value) for value in requested]
        if joint and 1 in sizes:
            sizes.remove(1)
            if not sizes:
                return [1]
        require(sizes and len(sizes) <= 8 and len(sizes) == len(set(sizes))
                and all(type(w) is int and 1 < w <= count for w in sizes),
                "specify up to eight distinct candidate widths between 2 and the order size")
    return [1, *sorted(sizes)]


def check_trial(root, model_id, width, rows, repeats, reference, device, interval=None, mode=(None,None)):
    trial, reference = score(root,rows,repeats+1,reference,key=model_id,device=device)
    obj = load(root/"summary.json")
    plan = load(root/"metadata.json")["execution_plan"]
    require(obj["model"] == model_id and obj["plain_eager"] is True and obj["engine"] == "eager"
            and obj["execution_plan"] == plan and plan["engine"] == "eager"
            and type(plan["batch_size"]) is int and plan["batch_size"] == width
            and type(plan["batch_request"]) is int and plan["batch_request"] == width,
            "batch trial was routed to a different owner")
    require((plan.get("encoder_trial",{}).get("mode"), plan.get("decoder_trial",{}).get("mode")) == mode,
            "different encoder or decoder from requested trial")
    full, tail = divmod(len(rows),width)
    physical = {str(width):full*(repeats+1)}
    if tail:
        physical[str(tail)] = repeats+1
    require(all(type(n) is int and n > 0 for n in obj["physical_widths"].values())
            and obj["physical_widths"] == physical and type(obj["calls"]) is int
            and obj["calls"] == len(rows)*(repeats+1),
            "physical batch receipt mismatch")
    prior = obj["ready_ns"]
    for order in obj["orders"]:
        require(type(prior) is int and type(order["begin"]) is int and type(order["finish"]) is int
                and prior <= order["begin"] < order["finish"]
                and order["policy"] == ("serial" if width == 1 else "duration")
                and order["success_samples"] == sum(row[3] for row in rows),
                "inconsistent order or time evidence")
        prior = order["finish"]
    require(obj["exit_ns"] >= prior, "owner ended before the final order")
    if interval is not None:
        require(plan.get("eos_interval")==interval,"worker used another EOS interval")
        trial["decoder_work"]=obj["decoder_work"]
        check_work(trial["decoder_work"],width=width,interval=interval,requests=len(rows),orders=repeats+1)
    else:
        require("eos_interval" not in plan,"unexpected EOS interval")
    return trial, reference


def combine(trials):
    require(len(trials)==2, "need a forward and reverse trial")
    if any("failure" in trial for trial in trials):
        return dict(eligible=False, reason="worker_failure",
                    failures=[t["failure"] for t in trials if "failure" in t])
    a, b = trials
    require(a["model_id"] == b["model_id"] and a["cache_key"] == b["cache_key"],
            "different model or runtime between runs")
    if not (a["equal"] is True and b["equal"] is True and a["output_sha256"] == b["output_sha256"]):
        return dict(eligible=False, reason="text_or_token_mismatch")
    times = a["hot_s"]+b["hot_s"]
    require(identity(a.get("decoder_work"))==identity(b.get("decoder_work")),
            "decoder work differs between passes")
    extra = {"decoder_work": a["decoder_work"]} if "decoder_work" in a else {}
    return dict(**extra, model_id=a["model_id"],cache_key=a["cache_key"],output_sha256=a["output_sha256"],
                eligible=True,equal=True,warmup_s=[a["warmup_s"],b["warmup_s"]],
                hot_s=times,median_s=statistics.median(times),total_s=math.fsum(times))


def experiments(widths,intervals):
    if intervals is None:
        return [(str(w),w,None) for w in widths]
    require(isinstance(intervals,list) and intervals and intervals[0]==1
            and all(type(i) is int and i in INTERVALS for i in intervals)
            and sorted(set(intervals))==intervals,"invalid EOS interval candidates")
    return [(f"{w}x{k}",w,k) for w in widths for k in intervals]


def choose_batch(report):
    trials, widths, repeats = report["trials"], report["widths"], report["repeats"]
    require(type(repeats) is int and 1 <= repeats <= 10 and type(widths) is list
            and 1 <= len(widths) <= 9 and all(type(b) is int and 1 <= b <= MAX_OFFLINE for b in widths)
            and sorted(set(widths)) == widths and widths[0] == 1
            and type(report["requests"]) is int and report["requests"] >= max(2,widths[-1]),
            "invalid batch trial set")
    intervals = report.get("eos_intervals")
    require((report["schema"]==2 and "eos_intervals" not in report)
            or (report["schema"] in (3,4,5,6) and intervals is not None),"inconsistent batch selection schema")
    operators = report["schema"] in (4,5,6)
    require(operators == ("operator_candidates" in report)
            and (operators or "operators" not in report), "unexpected operator tuning fields")
    if operators:
        require(report["operator_candidates"] == list(accelerate.profiles(report["device"], report["schema"])),
                "operator sweep differs from the requested version")
    grid = experiments(widths,intervals)
    baseline = grid[0][0]
    require(set(trials)=={key for key,_,_ in grid}
            and trials[baseline]["eligible"] is True,"incomplete sweep or failed reference")
    seen = set()
    for key,width,interval in grid:
        data = trials[key]
        if data["eligible"] is not True:
            continue
        require(data["model_id"] == report["model_id"]
                and all(re.fullmatch(r"[a-f0-9]{64}",data[k]) for k in ("cache_key","output_sha256"))
                and len(data["hot_s"]) == 2*repeats and len(data["warmup_s"]) == 2
                and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in data["warmup_s"]),
                "invalid paired trial receipt")
        if intervals is not None:
            require(data["cache_key"] not in seen and "decoder_work" in data,
                    "reused runtime identity or missing EOS checks")
            seen.add(data["cache_key"])
            check_work(data["decoder_work"],width=width,interval=interval,
                       requests=report["requests"],orders=repeats+1)
            original = trials[baseline]["decoder_work"]
            for field in ("limit","valid_row_steps"):
                require(original[field]==data["decoder_work"][field],"different greedy workload")
        else:
            require("decoder_work" not in data,"unexpected decoder tuning evidence")
    # Revalidate all recorded durations even for candidates later excluded by the noise guard.
    fastest(trials,baseline,set(trials))
    # Require improvement in both passes. A transient change in host load should not
    # be enough for one unusually fast second pass to promote a candidate.
    def improves(key,against):
        challenger,control = trials[key],trials[against]
        if not (challenger["eligible"] and control["eligible"]):
            return False
        a,b = challenger["hot_s"],control["hot_s"]
        return all(math.fsum(a[i:i+repeats]) < .98*math.fsum(b[i:i+repeats]) for i in (0,repeats))

    def best(against,keys):
        qualified = {against:trials[against]}
        for key in keys:
            if improves(key,against):
                qualified[key] = trials[key]
        return fastest(qualified,against,set(qualified))

    control = best(baseline,(key for key,_,k in grid if k in (None,1)))
    if intervals is None:
        return control
    # Attribute any improvement to fewer checks, separately from batching.
    choices = []
    for key,width,k in grid:
        same = f"{width}x1"
        if k==1 or not trials[key]["eligible"] or not trials[same]["eligible"]:
            continue
        work,original = trials[key]["decoder_work"],trials[same]["decoder_work"]
        require(work["decoder_steps"]-work["tail_steps"]==original["decoder_steps"]
                and work["row_steps"]-work["tail_row_steps"]==original["row_steps"],
                "the grouped decoder did not execute the same useful steps")
        if (work["host_eos_checks"]<original["host_eos_checks"] and improves(key,same)
                and best(same,[key])==key):
            choices.append(key)
    return best(control,choices)


def resolve_batch(a, report):
    require(type(report["schema"]) is int and report["schema"] in (2,3,4,5,6) and a.task=="offline"
            and report["scope"]=="offline_eager_batch"
            and report["device"]==a.device and report["app"]==digest(ROOT/"SHA256SUMS")
            and report["model_id"]==a.registered.name and report["selected"]==choose_batch(report),
            "incompatible offline batch selection")
    a.engine = "eager"
    options = {key:(w,k) for key,w,k in experiments(report["widths"],report.get("eos_intervals"))}
    a.selected_width,a.eos_interval = options[report["selected"]]
    if report["schema"] in (4,5,6):
        (a.encoder_attention,a.decoder_mode),trial=accelerate.resolve(report)
        return trial["cache_key"]
    return report["trials"][report["selected"]]["cache_key"]


def main(argv):
    p=argparse.ArgumentParser(prog="asr.py tune-batch",description=__doc__,allow_abbrev=False)
    p.add_argument("--registered",type=Path,required=True)
    p.add_argument("--expect-id")
    p.add_argument("--device",choices=("cpu","910B3","auto"),default="910B3")
    p.add_argument("--validation-manifest",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--batch-sizes",type=int,nargs="+",help="explicit candidate widths, in addition to 1")
    p.add_argument("--eos-intervals",type=int,nargs="*",choices=INTERVALS,
                   help="measure eager EOS checks every K steps, add K=1 control (default set 1,2,4,8)")
    grid_options=p.add_mutually_exclusive_group()
    grid_options.add_argument("--operators",action="store_true",
                              help="test encoder and decoder kernels after width and EOS, including 910B3 prefill replay")
    grid_options.add_argument("--extended-operators",action="store_true",
                              help="910B3 only: include ND layout and incremental cross attention, 20 profiles")
    p.add_argument("--repeats",type=int,default=2,help="hot repeats per direction (1..10)")
    p.add_argument("--timeout",type=int,default=3600,help="wall seconds allowed per worker")
    a=p.parse_args(argv)
    if a.device=="auto":
        from device_runtime import resolve_cli
        resolve_cli(a)
    require(not a.extended_operators or a.device=="910B3", "extended operators require a 910B3")
    a.operators = a.operators or a.extended_operators
    require(1<=a.repeats<=10 and 1<=a.timeout<=86400,"invalid repeats or timeout")
    os.umask(0o077)
    reg=registration_path(a.registered,a.expect_id)
    card,snap=verify(reg,reg.name)
    root=a.run.resolve()
    require(not root.exists() and not root.is_relative_to(ROOT) and not root.is_relative_to(reg),
            "choose a fresh directory outside the runtime and registration")
    ctx=Binding(card,snap,root,a.device,"eager")
    manifest=a.validation_manifest.resolve(strict=True)
    rows=inputs(manifest,ctx.plan["languages"])
    require(len({r[-1] for r in rows})>=2 and len({r[1] for r in rows})==len(rows),
            "use distinct request IDs and at least two distinct recordings")
    limit=ctx.configure_batch("offline","auto") if a.batch_sizes is None else MAX_OFFLINE
    if a.operators and a.eos_intervals is None:
        a.eos_intervals=[1]
    tune_eos = a.eos_intervals is not None
    widths=candidates(a.batch_sizes,len(rows),limit,joint=tune_eos)
    intervals = None
    if tune_eos:
        requested = a.eos_intervals or [2,4,8]
        require(len(set(requested))==len(requested),"duplicate EOS interval")
        intervals = sorted({1,*requested})
        require(intervals[-1]<=ctx.plan["max_tokens"],"EOS interval exceeds token budget")
    grid=experiments(widths,intervals)
    root.mkdir(parents=True,exist_ok=False,mode=0o700)
    setup=dict(schema=2,scope="offline_eager_batch",device=a.device,model_id=reg.name,app=digest(ROOT/"SHA256SUMS"),
               validation_digest=identity(rows),requests=len(rows),samples=sum(r[3] for r in rows),
               widths=widths,repeats=a.repeats,sizing=getattr(ctx,"batch_decision",dict(reason="explicit")))
    if tune_eos:
        setup.update(schema=3,eos_intervals=intervals)
    if a.operators:
        version=6 if a.extended_operators else (5 if a.device=="910B3" else 4)
        setup.update(schema=version,operator_candidates=list(accelerate.profiles(a.device, version)))
    emit(root/"plan.json",setup)
    common=[sys.executable,"-Bu",str(ROOT/"asr.py"),"offline","--device",a.device,"--registered",str(reg),
            "--expect-id",reg.name,"--engine","eager"]+["--manifest",str(manifest)]*(a.repeats+1)
    bindings=set()

    def sweep(grid,reference=None,*,prefix="",modes=None):
        history={key:[] for key,_,_ in grid}
        for direction,ordering in (("forward",grid),("reverse",reversed(grid))):
            for key,width,interval in ordering:
                name=f"{prefix}{direction}-{key}"
                trial=root/name
                print("MEASURING",name,flush=True)
                cmd=common+["--batch-size",str(width),"--run",str(trial)]
                if interval is not None:
                    cmd+=["--eos-interval",str(interval)]
                mode=modes[key] if modes else (None,None)
                cmd+=accelerate.flags(mode)
                with (root/(name+".log")).open("xb") as log:
                    try:
                        rc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                          timeout=a.timeout,cwd=root).returncode
                    except subprocess.TimeoutExpired:
                        rc="timeout"
                require(inputs(manifest,ctx.plan["languages"])==rows,"validation inputs changed while tuning")
                if rc!=0:
                    require(key!=grid[0][0], "tuning reference failed, inspect "+name+".log")
                    history[key].append(dict(failure=rc))
                    continue
                stats,reference=check_trial(trial,reg.name,width,rows,a.repeats,reference,a.device,interval,mode)
                require(key!=grid[0][0] or stats["equal"],"tuning reference varied")
                meta=load(trial/"metadata.json")
                plan=meta["execution_plan"]
                bindings.add(identity([meta["runtime"],plan["threads"],plan.get("cpu_cache_limit_bytes"),
                                       plan["eager_frontend"]]))
                require(len(bindings)==1,"host, software, threads or feature mode changed during tuning")
                history[key].append(stats)
                print(name,dict(equal=stats["equal"],median_s=stats["median_s"]),flush=True)
        trials={key:combine(history[key]) for key in history}
        return trials,reference

    trials,reference=sweep(grid)
    report=dict(**setup,trials=trials)
    selected=report["selected"]=choose_batch(report)
    width,interval=next((w,k) for key,w,k in grid if key==selected)
    chosen=trials[selected]
    extra={} if interval is None else {"eos_interval":interval}
    if a.operators:
        modes=accelerate.profiles(a.device,report["schema"])
        tests=[(name,width,interval) for name in modes]
        measured,_=sweep(tests,reference,prefix="operators-",modes=modes)
        report["operators"]=dict(selected=accelerate.choose(report,measured),trials=measured)
        (encoder,decoder),chosen=accelerate.resolve(report)
        extra.update(encoder_attention=encoder,decoder_mode=decoder)
    target=root/"selection.json"
    emit(target,report)
    print(json.dumps(dict(**extra,batch_size=width,selection=str(target),sha256=digest(target),
                          median_hot_x=report["samples"]/16000/chosen["median_s"])),flush=True)
    return 0
