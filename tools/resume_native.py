"""Reuse whole drained native Large-v3 owners in a separate Direct tuning run."""
from collections import Counter
import filecmp
import json
import os
from pathlib import Path
import runpy
import shutil
import sys


# Reviewed (launcher, series worker, service) triples before the grid change.
H25 = ("79c7b386dbf985836a650095ba49ad03e0f8cba72a5d4d7456a5ac9afe057d26",
       "c5a0ac3e36cc629d70617783edaa99db4e34f747f0baef0b3184b21be8965ab1",
       "0634c8ecc4b01e5a05e996b49dde7c88e8108c3c6c6f8d069ef65a118e4a22ed")
H33 = ("89e5fec2b2856e17b39972a6d65ca3e560a0a89292fa6dd6068f4953194960b4", *H25[1:])
H45A = ("a685b4495475d263e5dc25f43dc84688aa30ae97c8e550bb06bf6f3df99f7e91", *H25[1:])
# Reviewed owners from before the pre-admission idle retry.
H73A = ("28251d3f44dbcdae17fb5361d0b4949594adb4dd0cbf136a0276bcdef38f6d1f",
        "e7e459db4ee297056c3d5305f9b1d93648cefda9acfaa9a0d7427ef66ac1e823", H25[2])
H74B = ("495b5b4cf17388efc7cdb0d431151319848e061848f24f3d92d74e4e63775a38", *H73A[1:])
PRE_R1 = (H25,H33,H45A,H73A,H74B)
# Exact launcher, worker and server identities for the independently rebuilt
# transfer and follow-up kits. All three used the same pre-expansion worker.
R1 = ("3294f3ef3bbbc8e867e819864a46a018fe70085c168f8eeac10b3d1846409f68",
      H73A[1], "269e158f62e295d3f4732ba4dbe13b5eb2ed6d001219adbdcb79ebbf6a7dfeef")
NEXT1 = ("524ef4e96c615324f3ad2f7395669cc777590a1471aacc8a08cea2347b2613c8", *R1[1:])
NEXT2 = ("3ebda4b248ad0871ed5dc62314e1cfe2d3ea068e230092f99b8bbec406ae0e39", *R1[1:])
BEFORE_EXPANSION = (R1,NEXT1,NEXT2)
LEGACY = (*PRE_R1,*BEFORE_EXPANSION)
WORKLOAD = ("lanes", "seconds", "seed", "confirm_seed")


def configure(a):
    previous = json.loads((a.resume_from/"native/search.json").read_bytes())
    plan = previous["plan"]
    if not a.shared_owner or plan["strategy"] != "shared_owner" or not plan["variants"]:
        raise ValueError("use a native shared-owner search")
    for key in WORKLOAD:
        value = [] if key == "confirm_seed" and a.quick else getattr(a,key)
        if value is not None and value != plan[key]:
            raise ValueError("keep the same lanes, seconds and seeds or start a new search")
        if key != "confirm_seed" or not a.quick:
            setattr(a,key,plan[key])
    a.quick = not plan["confirm_seed"]
    a.expand_after = plan.get("expand_after")
    if a.native_positions is None:
        variants = plan["variants"]
        if len(variants) < 3:
            a.native_positions = 256 if variants[0].endswith("-c256") else 288
    if Path(previous["calibration"]).parent.name == "fit-derived":
        a.join_short_fit = True
    if Path(previous["calibration"]).name == "fit-native.jsonl":
        a.native_representatives = True


def link_inputs(a, staged):
    """Keep fresh tables. The already normalized WAVs must match byte for byte."""
    if a.resume_from.stat().st_dev != a.out.stat().st_dev:
        raise ValueError("choose a new output folder on the previous tuning filesystem")
    def transfer(path, target):
        path = Path(path)
        if path.suffix != ".wav":
            return shutil.copyfile(path,target)
        old = a.resume_from/"inputs"/path.relative_to(staged)
        if not filecmp.cmp(old,path,shallow=False):
            raise ValueError("changed native recordings or calibration audio")
        os.link(old,target)
    return Path(shutil.copytree(staged,a.out/"inputs",copy_function=transfer))


def link_evidence(source, target):
    # A second interruption during linking must not publish a partial owner.
    pending = target.with_suffix(".pending")
    shutil.copytree(source,pending,symlinks=True,copy_function=os.link)
    os.link(source.with_suffix(".log"),target.with_suffix(".log"))
    pending.rename(target)


def verify_owner(lib, folder, variant, binding, helper, probe, pin):
    """Recheck the original Direct evidence before the ordinary per-point grader."""
    session = lib.read(folder/"result.json")
    service = folder/"service"
    app = folder/"app"
    data = folder/"calibration"
    base = lib.BUILTIN_PIPE
    compiled = lib.build_record(app,variant,base)
    reg = lib.read(service/"performance-ready.json")
    owner = [session["run_id"],reg["cache_key"],reg["calibration_key"]]
    end = lib.drained(service,owner)
    loaded = lib.read(service/"loaded.json")
    lib.check(session["points"] and session["service_exit"] == 0 and session["variant"] == variant
              and session["stage"] == "completed" and session["drained"] is session["kernel_verified"] is True
              and session["direct_sha256"] == base.direct and session["helper_sha256"] == helper
              and session["script_sha256"] == binding["server"]
              and session["build_sha256"] == lib.sha(app/"live812/built812.json")
              and lib.read(service/"metadata.json")["runtime"]["libraries"] == compiled["outputs"]
              and loaded["probe_sha256"] == probe
              and sum(lib.verify_kernel(end,variant,compiled)) == session["graph_replays"] > 0,
              "changed_native_owner")
    # build_record verified the app inventory, including the original fit loader.
    load = runpy.run_path(str(app/"live812/calibration812.py"))["load"]
    fit = lib.read(data/"calibration_data.json")
    measured = lib.read(service/"performance-calibration.json")
    lib.check(fit["prepared_for"] == measured["model_id"] == binding["model_id"]
              and measured["calibration_key"] == reg["calibration_key"]
              and measured["graph_key"] == reg["graph_key"] == session["graph_key"]
              and load(data/"manifest.jsonl",tuple(session["languages"])).digest == fit["sha256"]
              == measured["inputs"] == session["calibration_sha256"] == reg["calibration_inputs"], "changed_native_fit")
    if variant == getattr(lib,"C256",None):
        lib.c256_fit(reg,measured,loaded,end["c256"])
    files = lib.output(folder/"files_only.log")
    total = Counter()
    for i,item in enumerate(session["points"],1):
        cell = folder/f"point-{i:02d}"
        plan = lib.output(cell/"plan.log")
        lib.match(plan,files,lib.read(cell/"plan/plan.json"),pin)
        part = lib.read(cell/"result.json")
        audit = cell/"audit"
        raw = lib.read(audit/"replay.json")
        replay = lib.review(cell/"replay",owner,plan,item["code"],raw["server_counts"])
        lib.check(raw == replay and raw["trace_sha256"] == lib.sha(audit/"events.jsonl")
                  and lib.read(audit/"review.json")["binding"]["probe_sha256"] == probe
                  and part["run_id"] == session["run_id"] and part["shared_owner"]
                  and part["calibration_sha256"] == fit["sha256"], "changed_native_audit")
        total.update(raw["server_counts"])
    lib.check(all(end["stats"].get(k,0) == v for k,v in total.items()), "incomplete_native_owner")
    return session


def launch(a, plan, lib, binding, inputs, series):
    """Recheck each complete owner against the worker that measured it."""
    live = series["LIVE"]
    invoke = live._invoke
    slot = runpy.run_path(str(Path(__file__).with_name("resume_short.py")))["slot"]
    card = slot(a.out.parent/"inspect.log")
    source = a.resume_from/"native"
    prior = lib.read(source/"search.json")
    old, before = prior["binding"], prior["plan"]
    previous = dict(order=a.manifest,calibration=a.calibration_manifest,labels=a.references)
    order = [dict(row,path=str(a.resume_from/Path(row["path"]).relative_to(a.out.parent)))
             for row in inputs[0]]
    worker = lib.sha(Path(series["__file__"]))
    current = (binding["launcher"],worker,binding["server"])
    recorded = (old["launcher"],old["client"],old["server"])
    origins = old.pop("origins",{})
    # Prior launchers could only inherit the builds they originally supported.
    permitted = LEGACY if recorded == current else PRE_R1 if recorded in BEFORE_EXPANSION else ()
    expected = dict(binding,client=old["client"],order=lib.identity(order),launcher=old["launcher"],server=old["server"])
    lib.check(card == slot(a.resume_from/"inspect.log") and old == expected
              and (recorded == current or (binding['server']==live.C256_SERVER_PIN and recorded in LEGACY))
              and isinstance(origins,dict)
              and all(v in before["variants"] and tuple(tag) in permitted and binding["server"]==live.C256_SERVER_PIN
                      for v,tag in origins.items())
              and lib.sha(Path(prior["model"])/"model.json") == binding["registration"]
              and before["strategy"] == "shared_owner" and before["schema"] == plan["schema"]
              and all(before[k] == plan[k] for k in WORKLOAD)
              and before.get("expand_after") == plan.get("expand_after")
              and ("expand_after" not in before or recorded == current)
              and list(live._lines(source/"replay-order.jsonl")) == order
              and all(Path(prior[k]) == a.resume_from/p.relative_to(a.out.parent)
                      and lib.sha(Path(prior[k])) == lib.sha(p) for k,p in previous.items()),
              "different_native_search_inputs_build_or_card")
    # Keep the exact prior pins on linked owners, including across a mixed
    # continuation. Missing variants always use the installed worker.
    available, inherited = {}, {}
    for i,variant in enumerate(before["variants"],1):
        folder = source/f"owner-{i:02d}"
        if variant in plan["variants"] and (folder/"result.json").is_file():
            available[variant] = folder
            tag = tuple(origins.get(variant,recorded))
            if tag != current:
                inherited[variant] = tag
    if inherited:
        binding = dict(binding,origins=inherited)
    resume = dict(source=str(a.resume_from),source_launcher_sha256=old["launcher"],
                  reused=[],measured=[],baseline_reused=False)
    controls = None
    calibration = None

    def start(argv, log):
        nonlocal controls, calibration
        variant, _, folder = argv[-3:]
        prior = available.get(variant)
        reference = a.out/"native"
        if prior:
            lib.check(slot(prior.with_suffix(".log")) == card, "different_native_owner_card")
            if controls is None:
                controls = lib.native_summary(source/"native",a.expect_id,binding["weights"],
                                              binding["count"],lib.BUILTIN_PIPE)
                lib.check(lib.read(source/"native/loaded.json")["device"] == "npu", "missing_npu_control")
            # Compare the retained receipt to its own reviewed service, never the current launcher.
            owner_pin = inherited.get(variant,current)[2]
            session = verify_owner(lib,prior,variant,dict(binding,server=owner_pin),binding["client"],*controls)
            if not reference.exists():
                link_evidence(source/"native",reference)
                resume["baseline_reused"] = True
            lib.check(lib.sha(reference/"outputs/000.jsonl") == controls[1], "changed_native_baseline")
            # Only sealed, read-only evidence is linked. Journals, launchers and new
            # owner directories are always created independently by native_series.
            link_evidence(prior,folder)
            resume["reused"].append(dict(owner=folder.name,previous=prior.name,variant=variant,
                                         points=len(session["points"]),sha256=lib.sha(folder/"result.json")))
            print("Resumed verified owner / 复用已排空会话",prior.name,file=sys.stderr,flush=True)
        else:
            resume["measured"].append(folder.name)
            code = invoke(argv,log)
            if code:
                return code
            session = lib.read(folder/"result.json")
            lib.check(slot(log) == card, "different_native_owner_card")
        if calibration is None:
            calibration = session["calibration_sha256"]
        lib.check(calibration == session["calibration_sha256"], "different_native_calibration")
        return 0

    live._invoke = start
    try:
        report = series["launch"](a,plan,lib,binding,inputs)
    finally:
        live._invoke = invoke
    report.update(launches=len(resume["measured"]),resume=resume)
    for row in report["trials"]:
        row["resumed"] = row["directory"] not in resume["measured"]
    lib.save(a.out/"trials.json",dict(launches=report["launches"],trials=report["trials"],resume=resume))
    lib.save(a.out/"report.json",report)
    return report
