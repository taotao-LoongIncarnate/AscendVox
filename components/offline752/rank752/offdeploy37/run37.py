"""Standalone offline native transcription, planning, and embedding entry for a ready P34 runtime."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse,json
from contextlib import closing,nullcontext
from dataclasses import asdict
from ingest37 import Capability,Options,PROFILES,MODEL,plan,read_inputs,require
from native37 import native_engine,recognize

def run(rows,options=Options(),*,native=None,resident=None):
    cap=Capability() if resident is None or options.profile=="native" else resident.capability()
    jobs=plan(rows,options,cap)
    if any(not j.encoder for j in jobs):
        require(native is not None and (resident is None or native is not resident.eng),"independent native engine required")
    counter=i=0
    while i<len(jobs):
        end=i+1
        while jobs[end-1].lead:
            end+=1
        block=jobs[i:end]
        if jobs[i].encoder:
            packets=closing(resident.process(rows,block,options))
        else:
            item=rows[jobs[i].start]
            out=recognize(item,native,options.allow_split)
            out["reason"]=jobs[i].reason
            packets=nullcontext([[out]])
        with packets as batches:
            for job,payload in zip(block,batches,strict=True):
                require(len(payload)==job.end-job.start and counter==job.start,"missing results")
                for x in payload:
                    require(x["index"]==counter and x["lang"]==rows[counter].lang,"ownership or output order changed")
                    x.update(requested=options.profile,model=MODEL,samples=rows[counter].samples)
                    counter+=1
                    yield x
        i=end
    require(counter==len(rows),"incomplete job")

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("plan","transcribe"))
    p.add_argument("manifest",type=Path)
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--card",choices=("CPU","910B2"),default="CPU")
    p.add_argument("--out",type=Path)
    p.add_argument("--profile",choices=PROFILES,default="native")
    p.add_argument("--window",choices=("full","guarded"),default="full")
    p.add_argument("--max-inflight",type=int,default=200)
    p.add_argument("--native-fallback",action="store_true")
    p.add_argument("--reject-split",action="store_true")
    p.add_argument("--scenario",type=Path,help="planning only, hypothetical capability JSON")
    v=p.parse_args()
    config=Options(v.profile,v.max_inflight,v.native_fallback,v.window,not v.reject_split)
    rows=read_inputs(v.manifest)
    if v.mode=="plan":
        require(v.out is None,"plan prints JSON to stdout only")
        cap=Capability()
        if v.scenario:
            z=json.loads(v.scenario.read_bytes())
            require(set(z)=={"roots","pairs","private_budget"},"only resource and shape fields allowed")
            cap=Capability(frozenset(z["roots"]),frozenset(tuple(x) for x in z["pairs"]),z["private_budget"])
        print(json.dumps(dict(planning_only=True,hypothetical=v.scenario is not None,request=asdict(config),
              jobs=[dict(**asdict(j),path=j.path,requires_segmentation=not j.encoder and rows[j.start].samples>30*16000)
                    for j in plan(rows,config,cap)])))
        return
    require(v.scenario is None,"hypothetical capabilities cannot enable inference")
    require(v.out is not None and not v.out.exists() and v.model_dir is not None,"new output and model directory required")
    # Standalone CLI never guesses a B200 runtime from a manifest or file. Missing capability
    # is either a pre-execution rejection or a visible caller-authorized native fallback.
    plan(rows,config,Capability())
    with native_engine(v.model_dir,v.card) as engine,v.out.open("x",encoding="utf8") as f:
        for result in run(rows,config,native=engine):
            print(json.dumps(result,ensure_ascii=False,allow_nan=False),file=f,flush=True)
    print(json.dumps(dict(state="complete",count=len(rows),card=v.card,path="native_fp16")))
if __name__=="__main__":cli()
