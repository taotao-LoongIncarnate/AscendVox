"""Check an ordered 157 replay or report a single candidate with no comparison claim."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
import client147
ACCEL = ("DEXQ",)
DYNAMIC = ("D", *ACCEL)
PREFILL = ("FG", "FG-fft", "FG-lean", *DYNAMIC)
BACKENDS = {"FG-fft":"backend167.py","FG-lean":"backend171.py","D":"backend174.py", **dict.fromkeys(ACCEL,"backend183.py")}

def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return client147.object_from_json(path.read_bytes())


def lines(path):
    return [client147.object_from_json(b) for b in path.read_bytes().splitlines()]


def first_difference(a,b):
    for i,(u,v) in enumerate(zip(a,b),1):
        if u!=v:
            return i
    return None if len(a)==len(b) else 1+min(len(a),len(b))


def check_round(root, manifest, candidate, model, candidate_only=False):
    require(candidate in ("B0","F0",*PREFILL) and (candidate not in PREFILL or model=="naijavox"),"unsupported model or mode")
    modes=(candidate,) if candidate_only else ("reference",candidate,"reference")
    expected = [row for _,row in client147.inputs(manifest)]
    n=len(expected)
    require(n>0,"empty request set")
    runs=read(root/"rounds.json")
    pins=[sha(root.parent/"configs"/(mode+".json")) for mode in modes]
    require(runs["valid"] is True and len(runs["rounds"])==len(modes)
            and runs["config_sha256"]==pins and len(set(pins))==len(set(modes)) and
            runs["repeat_checks"]==([] if candidate_only else [dict(first=1,repeat=3,different=0)]),
            "incomplete run, wrong scope or failed rollback")
    require(runs["manifest_sha256"]==sha(manifest) and
            runs["service_sha256"]==sha(HERE/"serve142.py") and
            runs["client_sha256"]==sha(Path(client147.__file__)), "manifest or runtime differs")
    plan=read(HERE/"fullserve157"/"_full157"/"plan.json")
    hashes={mode:sha(HERE/"fullserve157"/BACKENDS.get(mode,"backend157.py")) for mode in set(modes)}
    signatures=[]
    observed=[]
    stats=[]
    for i,mode in enumerate(modes,1):
        base=root/f"run{i:02d}"
        out=base/"responses.jsonl"
        summary=read(base/"summary.json")
        ready=read(base/"owner"/"ready.json")
        done=read(base/"owner"/"exit.json")
        m=ready["metadata"]
        cfg=read(root.parent/"configs"/(mode+".json"))
        backend_sha=hashes[mode]
        if mode in BACKENDS:
            require(m.get("frontend")=="fft4_full_mel" and m.get("base_mode")=="FG","missing feature mode")
        if mode in DYNAMIC:
            opts=cfg["options"]
            require(opts.get("frontend")==m["frontend"] and m.get("warm")==[3,3] and
                    Path(opts["library"]).name=="libself174.so","wrong D frontend, warmup or kernel")
        if mode in ACCEL:
            require(m.get("encoder_fia") is ("E" in mode) and m.get("cross_ifa") is ("X" in mode)
                    and m.get("x_capture_calls")==[4 if "X" in mode else 0]*32
                    and m.get("dynamic_position") is True and m.get("check_every")==1,
                    "wrong attention implementation")
        if mode=="FG-lean":
            require(m.get("startup_probe")=="lean" and m.get("probe_counts")==
                    dict(levels=128,checkpoints=23,live=23,graph=115),"unexpected probe schedule")
        fused=mode in ("F0",*PREFILL)
        require(cfg["mode"]==cfg["options"]["mode"]==mode and cfg["options"]["model"]==model
                and ("library" in cfg["options"])==fused and cfg["backend_sha256"]==backend_sha
                and sorted(m["languages"])==cfg["languages"]==sorted(plan[model]["prompts"]),"configuration mismatch")
        require(runs["rounds"][i-1]==summary and summary["valid"] is True and
                summary["mode"]==ready["mode"]==done["mode"]==m["mode"]==mode and
                summary["server_pid"]==ready["pid"]==done["pid"] and
                ready["backend_sha256"]==done["backend_sha256"]==backend_sha and
                ready["config_sha256"]==summary["config_sha256"]==done["config_sha256"]==runs["config_sha256"][i-1] and
                summary["requests"]==summary["delivered"]==n and done["failure"] is None and
                done["counts"]==summary["counts"]=={"accepted":n,"200":n} and
                summary["client_rc"]==summary["server_rc"]==0 and
                summary["responses_sha256"]==sha(out),"invalid owner or result")
        require(m["version"]==("183" if mode in ACCEL else "174" if mode=="D" else "157") and m["production"] is False and m["research_only"] is True
                and m["card"]=="Ascend910B2" and m["default_change"] is False
                and m["model"]==model and m["revision"]==plan[model]["revision"]
                and m["precision"]=="float16" and m["full_frames"]==1500 and
                m["weights_sha256"]==plan[model]["weights_sha256"] and
                m["graphs"]==(0 if mode=="reference" else 1 if mode in DYNAMIC else 128) and
                m["p4"]==("graph" if mode in PREFILL else "eager") and m["prefill_graphs"]==int(mode in PREFILL)
                and m["total_graphs"]==m["graphs"]+m["prefill_graphs"] and
                (m["kernel_sha256"] is not None)==fused,"unmatched registration")
        signatures.append([m[k] for k in ("model","revision","weights_sha256","card","stack","languages")])
        require(lines(Path(str(out)+".manifest.jsonl"))==expected,"different ordered requests")
        rows=lines(out)
        require(len(rows)==n,"partial delivery")
        for row,e in zip(rows,expected,strict=True):
            require(all(row[k]==v for k,v in e.items()) and row["mode"]==mode and
                    row["ok"] is True and row["http_status"]==200 and row["error"] is None and
                    row["eos"] is True and type(row["text"]) is str and type(row["tokens"]) is list and
                    len(row["tokens"])<256 and all(type(x) is int and 0<=x<plan[m["model"]]["vocab"]
                        and x!=plan[m["model"]]["eos"] for x in row["tokens"]) and
                    client147.timing_value(row["client_ms"]),"response mismatch")
        observed.append(rows)
        latency=[r["client_ms"] for r in rows]
        require(0<summary["process_ready_ms"]<=summary["launch_to_client_end_ms"]<=summary["launch_to_exit_ms"],
                "invalid run clock")
        stats.append(dict(mode=mode,backend_sha256=backend_sha,process_ready_ms=summary["process_ready_ms"],first_http_ms=latency[0],
                    serial_http_sum_ms=sum(latency),serial_http_p95_ms=sorted(latency)[math.ceil(n*.95)-1],
                    launch_to_client_end_ms=summary["launch_to_client_end_ms"],
                    launch_to_exit_ms=summary["launch_to_exit_ms"],blank=sum(not r["text"].strip() for r in rows),
                    kernel_sha256=m["kernel_sha256"],setup_growth_mib=m["setup_growth_mib"],prepare_s=m["prepare_s"],
                    p4=m["p4"],total_graphs=m["total_graphs"],p4_setup_s=m["p4_setup_s"]))
        if mode in DYNAMIC:
            stats[-1].update(bank_setup_s=m["bank_setup_s"],validation_s=m["validation_s"])
    common=dict(model=model,candidate=candidate,requests_per_owner=n,stages=stats,production=False,
                card=m["card"],stack=m["stack"],revision=m["revision"],
                languages=dict(Counter(x["language"] for x in expected)),weights_sha256=plan[model]["weights_sha256"],
                manifest_sha256=runs["manifest_sha256"],backend_sha256=hashes[candidate])
    if candidate_only:
        return dict(common,scope="candidate_receipt_only",exact=None,rollback_exact=None,differences=None)
    require(signatures[0]==signatures[1]==signatures[2],"incompatible owners")
    differences=[]
    for ref,new,rollback in zip(*observed,strict=True):
        require(all(ref[k]==rollback[k] for k in ("text","tokens","eos")), "rollback mismatch")
        first=first_difference(ref["tokens"],new["tokens"])
        if first is not None or ref["text"]!=new["text"]:
            differences.append(dict(request_id=ref["request_id"],language=ref["language"],
                                    first_token_or_end=first,text_changed=ref["text"]!=new["text"]))
    return dict(common,exact=not differences,rollback_exact=True,differences=differences,scope="ordered_replay_only")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--candidate",required=True,choices=("B0","F0",*PREFILL))
    p.add_argument("--model",required=True,choices=("naijavox","turbo"))
    p.add_argument("--candidate-only",action="store_true")
    report=check_round(**vars(p.parse_args()))
    print(json.dumps(report,ensure_ascii=False,allow_nan=False,sort_keys=True))
    raise SystemExit(1 if report["exact"] is False else 0)

