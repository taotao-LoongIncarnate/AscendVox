"""Offline FIFO timing diagnostics for a completed short144 replay. No acceptance verdict."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.replay import schedule


def require(ok, message):
    if not ok:
        raise ValueError(message)


def p95(values):
    return sorted(values)[len(values)-len(values)//20-1]


def profile(records):
    if not records:
        return dict(n=0)
    return dict(n=len(records), p95_ms=p95([row["ms"] for row in records]),
                prefetched=sum(row["prefetched"] for row in records),
                width_12_to_16=sum(row["graph_width"]>=12 for row in records),
                mean={k:round(statistics.mean(row[k] for row in records),3)
                      for k in ("queue_ms","owner_ms","lead_ms","graph_width","encoder_rows")})


def inspect(plan, lines, result=None):
    w = plan["workload"]
    require((w["first_ms"],w["final_ms"])==(120,200) and
            all(type(w[k]) is int for k in ("lanes","seconds","seed","planned")) and
            2<=w["lanes"]<=256 and w["lanes"]%2==0 and
            30<=w["seconds"]<=3600 and w["seconds"]%30==0, "unexpected timing rules")
    lengths = [c["samples"] for c in plan["clips"]]
    require(lengths and all(type(n) is int and 32000<=n<=64000 for n in lengths), "invalid short input")
    events = schedule(lengths,w["lanes"],w["seconds"],w["seed"])
    require(w["planned"]==len(events), "workload mismatch")
    if result is not None:
        pin = hashlib.sha256(json.dumps(events,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        require(result["schedule_sha256"]==w["schedule_sha256"]==pin and
                result["plan_id"]==plan["plan_id"] and result["requests"]==len(events) and
                result["drained"] is True and result["kernel_verified"] is True, "wrong run")
    rows = Counter()
    batches = {}
    windows = defaultdict(list)
    first,final = [],[]
    digest = hashlib.sha256()
    for i,(event,line) in enumerate(zip(events,lines,strict=True)):
        digest.update(line)
        due,side,_,_,_,_,initial,last = event
        row = json.loads(line)
        require(row["i"]==i and not row["error"] and row["reused"] is True, "incomplete replay")
        stages = ("send_lag_ms","queue_ms","owner_ms","io_ms")
        require(all(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>=0
                    for k in (*stages,"lead_ms","sent_s","end_s")), "invalid timing")
        ns = round(row["end_s"]*1e9)-round(due*1e9)
        require(ns==sum(round(row[k]*1e6) for k in stages) and
                round(row["sent_s"]*1e9)-round(due*1e9)==round(row["send_lag_ms"]*1e6) and
                row["lead_ms"]<=row["owner_ms"]+.000001, "inconsistent timing")
        bid,width,enc = row["batch_id"],row["graph_width"],row["encoder_rows"]
        pre,lead = row["prefetched"],row["lead_ms"]
        require(all(type(n) is int for n in (bid,width,enc)) and bid>=1 and 1<=enc<=width<=16
                and type(pre) is bool and (pre or not lead), "invalid batch")
        signature = (width,enc,pre,lead)
        require(batches.setdefault(bid,signature)==signature, "batch identity mismatch")
        rows[bid] += 1
        if initial or last:
            sample = {k:row[k] for k in ("queue_ms","owner_ms","lead_ms","prefetched","graph_width","encoder_rows")}
            sample["ms"] = ns/1e6
            (first if initial else final).append(sample)
            if initial:
                windows[int(due//30),side].append(sample["ms"])
    require(sorted(batches)==list(range(1,len(batches)+1)) and
            all(rows[i]==v[0] for i,v in batches.items()), "missing batch rows")
    require(len(windows)==2*w["seconds"]//30, "incomplete windows")
    prefetched = Counter(width for width,_,pre,_ in batches.values() if pre)
    if result is not None:
        require(result["trace_sha256"]==digest.hexdigest(), "trace digest mismatch")
        require(("age36" in result)==(result["variant"]=="pipe20-vec40-wide16-age36"),
                "unexpected scheduling identity")
        if "age36" in result:
            proof = result["age36"]
            counts = proof["counts"]
            require(proof["prefetched"]==prefetched.total() and
                    proof["prefetched_rows"]==sum(k*n for k,n in prefetched.items()) and
                    proof["widths"]==[9,10,11] and len(counts)==3 and
                    all(type(n) is int and 0<=n<=prefetched[k] for k,n in enumerate(counts,9)) and
                    proof["advanced"]==sum(counts), "unsubstantiated scheduling counters")
    late = [r for r in first if r["ms"]>120]
    return dict(diagnostic_only=True,redacted=result is None,requests=len(events),batches=len(batches),
                prefetch_by_width=dict(sorted(prefetched.items())),first=profile(first),late_first=profile(late),
                worst_first_side_window_ms=max(map(p95,windows.values())),final=profile(final),
                late_finals=sum(row["ms"]>200 for row in final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing plan/plan.json and audit/events.jsonl")
    parser.add_argument("--redacted", action="store_true", help="timing-only export, no result identity checks")
    args = parser.parse_args()
    plan = json.loads((args.run/"plan/plan.json").read_bytes())
    result = None if args.redacted else json.loads((args.run/"result.json").read_bytes())
    with (args.run/"audit/events.jsonl").open("rb") as rows:
        print(json.dumps(inspect(plan,rows,result),allow_nan=False,indent=2))


if __name__=="__main__":
    main()
