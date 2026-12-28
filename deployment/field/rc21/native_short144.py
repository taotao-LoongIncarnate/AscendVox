#!/usr/bin/env python3
"""Run and audit one registered Large-v3 short144 workload with the RC2.1 Direct kit.

Use through 'bash ascendvox.sh direct python -- ./native_short144.py ...'.
Local inputs only. Preserve the private run directory, including failed trials.
"""
from __future__ import annotations
import argparse
from contextlib import closing, contextmanager, nullcontext
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import time

RELEASE = "2026.12.26-rc2.1"
APP_PIN = "ee5a06221b86c1ad5958473de37f17712c769d4de3680a13f8bf8ef344438fb6"
VALIDATION_PIN = "a4888ea85e2f219954d2d815a40ae73d7d0d2e5b1b9b6b76f6ee7cf1a9788f16"
ROUTE = "W_stage,D"
stop_requested = False


class Invalid(Exception):
    pass


def check(condition, code):
    if not condition:
        raise Invalid(code)


def running():
    check(not stop_requested, "interrupted")


def interrupted(*_):
    global stop_requested
    stop_requested = True


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True)+"\n")
    tmp.replace(path)


def output(log):
    for line in reversed(log.read_bytes().splitlines()):
        if line.lstrip().startswith(b"{"):
            return json.loads(line)
    raise Invalid("missing_cli_json")


@contextmanager
def ports():
    # Reserve two distinct local ports during preflight. No scan or client connection.
    with socket.socket() as a, socket.socket() as b:
        for s in (a,b):
            s.bind(("127.0.0.1",0))
        yield [a.getsockname()[1],b.getsockname()[1]]


def health(port):
    with closing(http.client.HTTPConnection("127.0.0.1",port,timeout=10)) as conn:
        conn.request("GET","/readyz")
        r = conn.getresponse()
        check(r.status == 200, "listener_not_ready")
        return json.loads(r.read(4 << 20))


def finish(child, grace=240):
    # SIGTERM is the 812 controller's request_drain. Never signal a PID from disk.
    if child.poll() is None:
        child.terminate()
    try:
        return child.wait(timeout=grace)
    except sp.TimeoutExpired:
        if child.poll() is None:
            child.kill()  # last resort for this unreaped Popen child only
        child.wait()
        raise Invalid("own_child_drain_timeout")


def command(argv, env, log, *, allowed=(0,), limit=1200):
    running()
    with log.open("xb") as dest:
        p = sp.Popen(argv, cwd=log.parent, env=env, stdin=sp.DEVNULL,
                     stdout=dest, stderr=sp.STDOUT, start_new_session=True)
        try:
            until = time.monotonic()+limit
            while p.poll() is None:
                running()
                check(time.monotonic()<until,"command_timeout")
                time.sleep(.25)
        finally:
            if p.poll() is None:
                finish(p)
    check(p.returncode in allowed, "exit_"+str(p.returncode))
    running()
    return p.returncode


def ready(live, child, plan, pair, inventory):
    start, local, reg = (read(live/name) for name in ("start.json","ready.json","performance-ready.json"))
    loaded, meta, fit = (read(live/name) for name in ("loaded.json","metadata.json","performance-calibration.json"))
    check(start["pid"] == child.pid and child.poll() is None and start["ports"] == pair
          and start["model_id"] == plan["model_id"] and start["route"] == ROUTE
          and start["model"] == plan["weights_sha256"] and start["calibration"] == plan["calibration_inputs"],
          "wrong_child")
    check(reg["native_ready"] is True and reg["profile"] == "short144"
          and all(reg[k]==plan[k] for k in ("model_id","weights_sha256","route","graph_key","calibration_inputs"))
          and fit["calibration_key"] == reg["calibration_key"] and fit["graph_key"] == plan["graph_key"]
          and fit["inputs"] == plan["calibration_inputs"] and loaded["model_id"] == plan["model_id"]
          and loaded["device"]=="npu" and loaded["dtype"]=="float16"
          and meta["runtime"]["code_sha256"]==inventory and meta["runtime"]["libraries"], "wrong_registration")
    for port in (None,*pair):
        check(child.poll() is None, "service_exited")
        r = local if port is None else health(port)
        check(r["state"]=="ready" and r["run_id"]==local["run_id"] and r["ports812"]==pair
              and r["registration"]==reg and r["card"]=="910B3" and not r.get("simulation")
              and r["model"]==plan["model_id"] and r["route812"]==ROUTE
              and r["batch_limit"]==16 and r["exact8"]["decoder_graphs"]==109
              and r["queue"]==r["outstanding"]==r["stats"].get("admitted",0)==0
              and r["backend_active"] is False, "wrong_live_listener")
    return [local["run_id"],reg["cache_key"],reg["calibration_key"]]


def drained(live, owner):
    exit_info = read(live/"exit.json")
    summary = read(live/"state/session/summary.json")
    end = summary["final_health"]
    check(exit_info["drained"] is exit_info["ready"] is True and exit_info["route"]==ROUTE
          and summary["state"]=="service_stopped" and end["state"]=="stopping"
          and end["run_id"]==summary["run_id"]==owner[0] and end["backend_active"] is False
          and end["queue"]==end["outstanding"]==0 and end["shapes"]["roots"]==[]
          and end["shapes"]["graph_slots"]==end["shapes"]["bank_graphs"]==0
          and end["registration"]==read(live/"performance-ready.json"),"unclean_drain")
    return end["stats"]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--registered",type=Path,required=True,help="directory returned by Direct register")
    p.add_argument("--expect-id",required=True,help="full registered model ID")
    p.add_argument("--calibration-manifest",type=Path,required=True,help="label-free calibration order, at least 44 distinct clips")
    p.add_argument("--manifest",type=Path,required=True,help="separate 2–4 s WAV order with explicit languages")
    p.add_argument("--references",type=Path,required=True,help="matching JSONL references")
    p.add_argument("--native-run",type=Path,help="same-build full-window plain eager B1 order, otherwise collect it automatically")
    p.add_argument("--run",type=Path,required=True,help="new private directory outside the installation and models")
    p.add_argument("--lanes",type=int,default=144,help="even active stream count, 2–256")
    p.add_argument("--seconds",type=int,default=300,help="30–3600 seconds in multiples of 30")
    p.add_argument("--seed",type=int,default=1217)
    p.add_argument("--check",action="store_true",help="files and schedule only, no native build, inference or replay")
    a=p.parse_args(argv)
    check(2<=a.lanes<=256 and not a.lanes%2 and 30<=a.seconds<=3600 and not a.seconds%30,"invalid_workload")
    check(re.fullmatch(r"lv3-[0-9a-f]{64}",a.expect_id),"need_full_large_v3_model_id")
    return a


def direct():
    # Direct has already verified the distribution and installed payload, checked
    # the idle card and retained its command lock across exec into this venv.
    py=Path(sys.executable)
    root=Path(sys.prefix).resolve().parent
    check(sys.version_info[:2]==(3,11) and __debug__ and sys.flags.safe_path and sys.dont_write_bytecode
          and py==root/"python/bin/python" and sys.prefix!=sys.base_prefix
          and os.environ.get("PYTHONPATH")==str(root/"app"),"use_direct_python")
    check(sha(root/"app/SHA256SUMS")==APP_PIN and sha(root/"validation/SHA256SUMS")==VALIDATION_PIN,
          "wrong_direct_release")
    return root,py


def stage_app(source,work):
    # Copy only listed sources. The installation is content-checked on every
    # invocation. A native build there would change it and invalidate reuse.
    check(sha(source/"SHA256SUMS")==APP_PIN,"wrong_application")
    work.mkdir(mode=0o700)
    shutil.copyfile(source/"SHA256SUMS",work/"SHA256SUMS")
    for line in (work/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        pin, name=line.split("  ",1)
        target=work/name
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        shutil.copyfile(source/name,target)
        check(sha(target)==pin,"private_copy_mismatch")


def inputs(a,root):
    for key in ("registered","manifest","calibration_manifest","references","native_run"):
        path=getattr(a,key)
        if path is not None:
            check(not path.expanduser().is_symlink(),"linked_input")
            setattr(a,key,path.expanduser().resolve(strict=True))
    check(a.registered.is_dir() and a.registered.name==a.expect_id,"registration_id_mismatch")
    check(all(p.is_file() for p in (a.manifest,a.calibration_manifest,a.references))
          and a.manifest!=a.calibration_manifest,"need_distinct_orders")
    out=a.run.expanduser().absolute()
    check(out==out.resolve() and not out.is_symlink() and ":" not in str(out)
          and not any(out.is_relative_to(p) for p in (root,a.registered,a.native_run) if p),
          "unsafe_output")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    return out


def environment(py,app):
    # prepare812.sh invokes 'python'. Use the same venv, including the kit's
    # dependencies and supplied CANN paths. All imports resolve to this copy.
    env=os.environ.copy()
    for k in ("PYTHONOPTIMIZE","PYTHONHOME","PYTHONSAFEPATH","PYTHONPYCACHEPREFIX",
              "ASCENDVOX_EAGER_FRONTEND","ASCENDVOX_DUAL_SHORT_CONNECTIONS","W5_WAIT_MS",
              "LABELS","JOBS","MANIFEST","REFERENCES","CAL","NATIVE_RUN"):
        env.pop(k,None)
    env.update(PYTHONPATH=str(app),PATH=str(py.parent)+os.pathsep+env["PATH"],
               PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1",HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",HF_DATASETS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    return env


def native_summary(folder,model,weights,count):
    summary=read(folder/"summary.json")
    meta=read(folder/"metadata.json")
    live=read(folder/"loaded.json")
    plan=summary["execution_plan"]
    check(summary["stopped_cleanly"] is True and summary["plain_eager"] is True
          and summary["engine"]=="eager" and summary["model"]==live["model_id"]==model
          and meta["runtime"]["code_sha256"]==APP_PIN and summary["bound_model"]==live
          and plan["weights_sha256"]==weights and plan.get("batch_size",1)==1
          and plan["eager_frontend"]=="full" and not any(k in plan for k in ("encoder_trial","decoder_trial","short_window"))
          and len(summary["orders"])==1 and summary["orders"][0]["count"]==count
          and summary["orders"][0]["policy"]=="serial" and not summary["orders"][0]["failed"],
          "need_matched_plain_eager_B1")
    return live["probe_sha256"],sha(folder/"outputs/000.jsonl")


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()


def match(plan,files,frozen,native_pin):
    clip_id=identity([(x["language"],x["samples"],x["pcm_sha256"]) for x in frozen["clips"]])
    check(plan.pop("check")=="plan_only" and all(plan[k]==files[k] for k in
          ("model_id","weights_sha256","graph_key","route")) and plan["calibration_inputs"]==files["calibration"]
          and plan["native"] is (native_pin is not None) and plan["native_sha256"]==native_pin
          and plan["unique_inputs"]==len(frozen["clips"]) and plan["inputs_sha256"]==clip_id
          and plan["labels"] is True and plan["labels_sha256"]==frozen["labels_sha256"]
          and all(plan[k]==frozen["workload"][k] for k in
                  ("seed","seconds","driver","lanes","planned","schedule_sha256")),"wrong_plan")


def idle():
    # Driver process counters can outlive the automatic reference briefly.
    # Never stop a foreign process or skip the engine's own exclusive check.
    until=time.monotonic()+120
    seen=0
    while time.monotonic()<until:
        running()
        info=sp.check_output(["npu-smi","info"],text=True,timeout=25,stderr=sp.DEVNULL)
        check(info.count("910B3")==1 and re.search(r"910B3.*OK",info),"single_healthy_910B3_required")
        seen=seen+1 if "No running processes found" in info else 0
        if seen>=3:
            return
        time.sleep(2)
    raise Invalid("device_busy")


def review(folder,owner,plan,rc,stats):
    r=read(folder/"replay.json")
    check(read(folder/"plan.json")==plan and all(r[k]==v for k,v in plan.items())
          and r["requests"]==plan["planned"] and r["owner"]==owner
          and r["simulation"] is False and r["reported_card"]=="910B3" and r["owner_check"]=="ok"
          and r["backend_drain_checked"] is True and r["trace_sha256"]==sha(folder/"events.jsonl")
          and r["timing_pass"] is (rc==0) and r["quality_approved"] is False,"incomplete_replay")
    check(r["server_counts"] and all(v==stats.get(k,0) for k,v in r["server_counts"].items()),
          "server_counters_changed")
    if not rc:
        check(r["accounting_check"]=="ok" and not r["failures"]
              and r["reused"]==stats["admitted"]==stats["http_200"]==r["requests"]
              and r["paired_pass"]==r["paired_total"]==plan["seconds"]//30,"unconfirmed_pass")
    return r


def execute(a,root,py,out,state):
    app=out/"app"
    cal=out/"calibration"
    native=a.native_run or out/"native"
    replay=out/"replay"
    live=out/"service"
    env=environment(py,app)
    cli=[py,"-Bu",app/"asr.py"]
    bench=[py,"-IBu",root/"validation/tools/whisper_bench.py","--app",app]
    ident=["--registered",a.registered,"--expect-id",a.expect_id]
    recordings=["--manifest",a.manifest,"--references",a.references]
    settings=["--lanes",str(a.lanes),"--seconds",str(a.seconds),"--seed",str(a.seed),"--driver","threads"]
    state.update(release=RELEASE,app_sha256=APP_PIN,validation_sha256=VALIDATION_PIN,
                 script_sha256=sha(Path(__file__)),route=ROUTE,lanes=a.lanes,seconds=a.seconds,seed=a.seed,
                 check_only=a.check,quality_approved=False)
    def mark(step):
        running()
        state["stage"]=step
        save(out/"status.json",state)
        print(step,file=sys.stderr,flush=True)
    def invoke(step,argv,*,allowed=(0,),limit=1200):
        mark(step)
        return command(argv,env,out/(step+".log"),allowed=allowed,limit=limit)
    mark("private_copy")
    stage_app(root/"app",app)
    invoke("freeze",[*bench,"freeze",*ident,*recordings,*settings,
                     "--corpus","development","--output",out/"plan"])
    frozen=read(out/"plan/plan.json")
    check(frozen["origin"]["model_id"]==a.expect_id and frozen["labels_sha256"]==sha(a.references),
          "wrong_reference_plan")
    pcm={c["request_id"]:c["pcm_sha256"] for c in frozen["clips"]}
    with a.references.open("rb") as rows:
        for line in rows:
            label=json.loads(line)
            check("pcm_sha256" not in label or label["pcm_sha256"]==pcm[label["request_id"]],
                  "reference_pcm_mismatch")
    state.update(plan_id=frozen["plan_id"],weights_sha256=frozen["origin"]["files"]["model.safetensors"])
    invoke("calibration",[*cli,"prepare-calibration",*ident,"--manifest",a.calibration_manifest,"--run",cal])
    data=read(cal/"calibration_data.json")
    check(data["prepared_for"]==a.expect_id and data["roles"]=={"warm":16,"parity":8,"fc1":20},
          "wrong_calibration")
    # Offline checks only parse the pair. They never bind or contact either port.
    with (nullcontext([18080,18081]) if a.check else ports()) as pair:
        common=[*ident,"--calibration",cal,"--ports",*map(str,pair)]
        server=[*cli,"online","--profile","short144",*common]
        client=[*cli,"replay-registered",*common,*recordings,*settings]
        invoke("files_only",[*server,"--check","--run",out/"files"])
        files=output(out/"files_only.log")
        check(files["check"]=="files_only" and files["device_verified"] is files["calibrated"] is False
              and files["weights_sha256"]==state["weights_sha256"] and files["model_id"]==a.expect_id
              and files["profile"]=="short144" and files["route"]==ROUTE
              and files["calibration"]==data["sha256"] and (files["parity"],files["warm"],files["fc1"])==(8,16,20),
              "wrong_short144_profile")
        native_pin=probe=None
        if not a.check:
            check(all(shutil.which(tool,path=env["PATH"]) for tool in ("bash","bisheng","nm")),
                  "CANN_compiler_or_nm_missing")
        if not a.check and not a.native_run:
            invoke("native",[*cli,"offline",*ident,"--device","910B3","--engine","eager","--batch-size","1",
                             "--manifest",a.manifest,"--run",native],limit=7200)
        if a.native_run or not a.check:
            probe,native_pin=native_summary(native,a.expect_id,files["weights_sha256"],len(frozen["clips"]))
            state["reference_device"]=read(native/"loaded.json")["device"]
            check(state["reference_device"] in ("npu","cpu"),"unknown_reference_device")
            client+=["--native-run",native]
        invoke("plan_only",[*client,"--plan-only","--run",out/"plan-check"])
        plan=output(out/"plan_only.log")
        match(plan,files,frozen,native_pin)
        state.update(planned=plan["planned"],unique_inputs=plan["unique_inputs"],
                     schedule_sha256=plan["schedule_sha256"],calibration_sha256=data["sha256"],
                     native_sha256=native_pin)
        if a.check:
            mark("preflight_only")
            return 0
        invoke("prepare_812",[py,"-Bu",app/"launcher.py","prepare","short144"],limit=1800)
        build=app/"live812/built812.json"
        check(read(build)["sources"]==files["sources"],"wrong_native_build")
        state.update(build_sha256=sha(build))
    mark("waiting_for_idle")
    idle()
    mark("startup")
    owner=None
    with (out/"service.log").open("xb") as log:
        child=sp.Popen([*server,"--run",live],cwd=out,env=env,stdin=sp.DEVNULL,
                       stdout=log,stderr=sp.STDOUT,start_new_session=True)
        try:
            until=time.monotonic()+1800
            while not (live/"ready.json").is_file():
                running()
                check(child.poll() is None and time.monotonic()<until,"no_service_ready")
                time.sleep(.5)
            running()
            owner=ready(live,child,plan,pair,APP_PIN)
            check(read(live/"loaded.json")["probe_sha256"]==probe,"different_weights_in_memory")
            rc=invoke("replay",[*client,"--run",replay],allowed=(0,2),limit=a.seconds+1200)
            state["replay_exit"]=rc
            check(child.poll() is None,"owner_lost")
        finally:
            state["service_exit"]=finish(child)
            if owner is not None and state["service_exit"]==0:
                stats=drained(live,owner)
                state["drained"]=True
    mark("verify_replay")
    check(state["service_exit"]==0 and state.get("drained"),"unclean_shutdown")
    raw=review(replay,owner,plan,rc,stats)
    audit=out/"audit"
    code=invoke("audit",[*bench,"audit","--plan",out/"plan","--registered",a.registered,
                "--calibration",cal,*recordings,"--native-run",native,"--run",replay,
                "--service-run",live,"--output",audit],allowed=(0,2),limit=3600)
    record=output(out/"audit.log")
    observed=read(audit/"review.json")
    check(code==rc and record["failed"] is bool(rc) and record["plan_id"]==state["plan_id"]
          and record["recorded_route"]==ROUTE and observed["timing_pass"] is (not rc)
          and observed["invocation"]["native_sha256"]==native_pin and observed["binding"]["probe_sha256"]==probe
          and raw==read(audit/"replay.json") and sha(audit/"events.jsonl")==raw["trace_sha256"],
          "audit_mismatch")
    state.update(audit_exit=code,timing_pass=not rc,audit_sha256=sha(audit/"review.json"),
                 replay_sha256=sha(replay/"replay.json"),exit_sha256=sha(live/"exit.json"),
                 **{k:raw[k] for k in ("requests","reused","first","first_nonempty","first_without_observed_text",
                    "final","paired_pass","paired_total","on_time_finals","backend_drain_checked","trace_sha256",
                    "accounting_check","owner_check")},failed_requests=sum(raw["failures"].values()),
                 quality=observed["quality"]["overall"],visible_windows_pass=observed["visible_pass"])
    revisions=(observed.get("stability") or {}).get("groups",{}).get("overall",{}).get("words")
    if revisions:
        state["word_stability"]={k:revisions[k] for k in ("complete_turns","stable_turns",
                                "first_stable_p95_ms","preview_turns","first_preview_changed_turns")}
    mark("completed")
    save(out/"result.json",state)
    return rc


def main():
    os.umask(0o077)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupted)
    state={}
    out=None
    try:
        args=parse()
        root,py=direct()
        out=inputs(args,root)
        rc=execute(args,root,py,out,state)
    except Exception as problem:
        rc=1
        state.update(failure=str(problem) if isinstance(problem,Invalid) else type(problem).__name__)
        if out is not None:
            try:
                save(out/"status.json",state)
            except OSError:
                pass
    print(json.dumps(state,sort_keys=True,allow_nan=False),flush=True)
    return rc


if __name__=="__main__":
    raise SystemExit(main())
