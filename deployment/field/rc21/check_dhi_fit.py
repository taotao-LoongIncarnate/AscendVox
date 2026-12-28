"""Read-only CPU comparison of an RC3 DHI tuning and two resident sessions.

python3.11 -IBS check_dhi_fit.py TUNING CONTROL RESTORED
Print aggregate counts and times only. Use the same input orders for both sessions.
"""
import hashlib
import json
from pathlib import Path
import sys


class Invalid(Exception):
    pass


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def inspect(folder, restored=False):
    summary = read(folder/"summary.json")
    ready = read(folder/"performance-ready.json")
    fit = read(folder/"performance-calibration.json")
    loaded = read(folder/"loaded.json")
    meta = read(folder/"metadata.json")
    plan = meta["execution_plan"]
    check(summary["stopped_cleanly"] is ready["native_ready"] is True and ready["route"] == "DHI"
          and summary["new_calibration"] is (not restored) and plan["disk_replay"] is restored
          and summary["model"] == fit["model_id"] == ready["model_id"] == loaded["model_id"]
          and summary["weights_sha256"] == fit["weights_sha256"] == plan["weights_sha256"]
          and summary["calibration_key"] == fit["calibration_key"] == ready["calibration_key"]
          and summary["source_calibration"] == fit["inputs"] == ready["calibration_inputs"]
          and plan["graph_key"] == fit["graph_key"] == ready["graph_key"]
          and meta["cache_key"] == fit["runtime_key"] == loaded["cache_key"]
          and fit["profile"] == "fast" and fit["utterances"] == 20
          and set(fit["parameters"]) == {"fc1", "gain", "directions"}, "invalid_native_evidence")
    return summary, fit, loaded


def compare(tuning, control, restored):
    trial = tuning/"batch/dhi"
    summary, prior, probes = inspect(trial/"dhi")
    pin = read(tuning/"report.json")["selection"]["dhi_fit"]
    proof = read(trial/"result.json")
    check(proof["stage"] == "completed" and proof["calibration_overlap_rows"] == 0
          and proof["summary_sha256"] == sha(trial/"dhi/summary.json")
          and proof["probe_sha256"] == pin["probe_sha256"] == probes["probe_sha256"]
          and proof["calibration_key"] == pin["calibration_key"] == prior["calibration_key"]
          and pin["sha256"] == sha(trial/"dhi/dhi-fit-v1.bin") and summary["orders"], "invalid_source")
    source = dict(pin, graph_key=prior["graph_key"], runtime_key=prior["runtime_key"])
    runs, report = [], {}
    for name, root in (("control",control), ("restored",restored)):
        hit = name == "restored"
        s, fit, loaded = inspect(root/"dhi", hit)
        result = read(root/"result.json")
        orders = s["orders"]
        with (root/"events.jsonl").open("rb") as f:
            receipts = [r for r in map(json.loads,f) if r["event"] == "order"]
        check(result["native_exit"] == result["exit_code"] == result["incomplete_orders"] == 0
              and result["summary_sha256"] == sha(root/"dhi/summary.json")
              and result["submitted"] == result["reported"] == len(orders) == len(receipts) > 0, "incomplete_session")
        for i, r in enumerate(receipts):
            check(r["index"] == i and r["state"] == "complete" and r["count"] == orders[i]["count"]
                  and r["output_sha256"] == sha(root/f"dhi/outputs/{i:03d}.jsonl"), "changed_output")
        check(all(fit[k] == prior[k] for k in ("model_id","weights_sha256","inputs","algorithm",
                                               "utterances","tokens","parameters"))
              and loaded["probe_sha256"] == probes["probe_sha256"]
              and all((fit[k] != prior[k]) is hit for k in ("graph_key","runtime_key","calibration_key")),
              "different_weights_or_fit")
        if hit:
            check(result["dhi_fit"] == s["dhi_fit"] and result["dhi_fit"]["mode"] == "restored"
                  and fit["fit_source"] == result["dhi_fit"]["source"] == source, "different_source")
        else:
            teacher = result.get("dhi_teacher", dict(width=2, mode="original"))
            check(teacher["width"] in (2,4,10,20) and teacher["mode"] in ("original","grouped"), "wrong_teacher")
            report["teacher"] = dict(width=teacher["width"], mode=teacher["mode"])
        parts = {k:float(result["startup_parts_s"][k]) for k in ("verify","device","warm","load_model","fit","remaining")}
        report[name] = dict(startup_s=float(result["startup_s"]), parts_s=parts,
                            lookup_s=float(result.get("dhi_fit",{}).get("lookup_s",0)),
                            cold_first_s=float(orders[0]["cold_s"]), processing_s=[float(v["elapsed_s"]) for v in orders])
        runs.append(orders)
    counts, calls = [], []
    for i, (a,b) in enumerate(zip(*runs, strict=True)):
        count, fc = a["count"], a["engine807"]["order_calls"]
        check(a["failed"] == b["failed"] == a["empty"] == b["empty"] == 0 and b["count"] == count > 0
              and b["engine807"]["order_calls"] == fc and (fc > 0 if count >= 10 else fc == 0)
              and all(o["engine807"]["choice"] == "DHI" and
                      o["engine807"]["encoder_fc1"]["calibration"] == prior["parameters"]["fc1"]["sha256"]
                      for o in (a,b)), "incomplete_or_different_work")
        path = f"dhi/outputs/{i:03d}.jsonl"
        with (control/path).open("rb") as left, (restored/path).open("rb") as right:
            for j, one, two in zip(range(count), left, right, strict=True):
                x, y = json.loads(one), json.loads(two)
                check(all(r["index"] == j and r["ok"] is r["eos"] is True and r["error"] is None
                          and r["text"].strip() and r["tokens"] for r in (x,y)), "incomplete_row")
                check(all(x[k] == y[k] for k in ("request_id","language","pcm_sha256","samples","text","tokens")),
                      "different_input_or_output")
        counts.append(count)
        calls.append(fc)
    return dict(equal=True, counts=counts, fc1_calls=calls,
                cold_first_saved_s=report["control"]["cold_first_s"]-report["restored"]["cold_first_s"], **report)


if __name__=="__main__":
    try:
        print(json.dumps(compare(*map(Path,sys.argv[1:])), allow_nan=False))
    except (Invalid, OSError, TypeError, KeyError, ValueError, IndexError, AttributeError) as exc:
        print(json.dumps(dict(equal=False, reason=str(exc) if isinstance(exc,Invalid) else "invalid_evidence")))
        raise SystemExit(1)
