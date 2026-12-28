"""Score complete offline ASR runs from runner.py. Python 3.9+, standard library only.

Use 'score --help' or 'compare --help'. Never derives streaming latency from an
offline clip. The audio throughput is a replay metric, not production concurrency.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import unicodedata


def finite(value, positive=False):
    if isinstance(value, bool):
        return False
    try:
        n = float(value)
    except (ValueError, TypeError):
        return False
    return math.isfinite(n) and (n > 0 if positive else n >= 0)


def norm_words(text):
    # Keep tones and marks in Hausa/Igbo/Yoruba; leave lexical apostrophes intact.
    text = unicodedata.normalize("NFC", text.casefold()).replace("’", "'")
    chars = []
    for i, char in enumerate(text):
        inner = (char == "'" and 0 < i < len(text)-1 and
                 (text[i-1].isalnum() or unicodedata.category(text[i-1]).startswith("M"))
                 and text[i+1].isalnum())
        chars.append(" " if not inner and unicodedata.category(char).startswith("P") else char)
    return "".join(chars).split()


def edits(a, b):
    # Levenshtein word edits. Avoid quadratic memory on long transcriptions.
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]


def jsonl(path):
    result = {}
    with Path(path).open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError as err:
                raise ValueError(f"{path}:{n} invalid JSON ({err})") from err
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{n} expected an object")
            uid = item.get("id")
            if not isinstance(uid, str) or not uid:
                raise ValueError(f"{path}:{n} id must be a nonempty string")
            if uid in result:
                raise ValueError(f"{path}:{n} duplicate id {uid}")
            result[uid] = item
    return result


def percent(n, d):
    return None if not d else 100.0*n/d


def quantile(samples, q):
    return sorted(samples)[math.ceil(q*len(samples))-1] if samples else None


def language(item):
    return item.get("language", item.get("lang"))


def wordscores(rows):
    # All scheduled rows are included. Missing/error rows get the empty transcript
    # as an explicit availability-penalized diagnostic, never as successful samples.
    ok = [x for x in rows if x["ok"]]
    metrics = {}
    for subset, items in (("all", rows), ("successful", ok)):
        nw = sum(x["n"] for x in items)
        metrics[subset+"_ref_words"] = nw
        metrics[subset+"_edits"] = sum(x["e"] for x in items)
        metrics[subset+"_wer_pct"] = percent(metrics[subset+"_edits"], nw)
    lat = [x["lat"] for x in ok if x["lat"] is not None]
    silence = [x for x in rows if not x["n"]]
    metrics.update(scheduled=len(rows), successful=len(ok), failed=len(rows)-len(ok),
        error_pct=percent(len(rows)-len(ok),len(rows)),
        normalized_exact_match_pct=percent(sum(x["ok"] and not x["e"] for x in rows), len(rows)),
        raw_nfc_wer_pct=percent(sum(x["raw_e"] for x in rows),sum(x["raw_n"] for x in rows)),
        silence_clips=len(silence), silence_false_transcript=sum(x["ok"] and x["e"]>0 for x in silence),
        latencies_reported=len(lat), offline_batch_completion_p50_s=quantile(lat,.50),
        offline_batch_completion_p95_s=quantile(lat,.95), offline_batch_completion_p99_s=quantile(lat,.99))
    return metrics


def score(manifestfile, runfile, rate=None):
    manifest, run = jsonl(manifestfile), jsonl(runfile)
    if not manifest:
        raise ValueError("empty manifest")
    if rate is not None and not finite(rate, True):
        raise ValueError("hourly rate must be positive")
    meta = json.loads(Path(str(runfile)+".meta.json").read_text(encoding="utf-8-sig"))
    sha = hashlib.sha256(Path(manifestfile).read_bytes()).hexdigest()
    if meta.get("manifest_sha256") != sha:
        raise ValueError("manifest_sha256 in run metadata does not match input manifest bytes")
    if run.keys()-manifest.keys():
        raise ValueError("output contains IDs absent from manifest")
    rows = []
    for uid, ref in manifest.items():
        lg = language(ref)
        if not isinstance(lg,str) or not lg or not isinstance(ref.get("reference"),str):
            raise ValueError(f"{uid}: expected language and string reference in manifest")
        reftext = ref["reference"]
        rr = run.get(uid)
        if rr is not None:
            if language(rr) != lg:
                raise ValueError(f"{uid}: language mismatch")
            if rr.get("mode") != "offline":
                raise ValueError(f"{uid}: expected offline result")
            if "reference" in rr and rr["reference"] != reftext:
                raise ValueError(f"{uid}: result reference differs from manifest")
        ok = rr is not None and rr.get("status")=="ok"
        hyp = rr.get("prediction",rr.get("text")) if ok else ""
        if not isinstance(hyp,str):
            raise ValueError(f"{uid}: successful row missing string prediction")
        nwords, hwords = norm_words(reftext), norm_words(hyp)
        raw1 = unicodedata.normalize("NFC",reftext).split()
        raw2 = unicodedata.normalize("NFC",hyp).split()
        duration = rr.get("audio_seconds") if ok else None
        lat = rr.get("latency_s") if ok else None
        digest = rr.get("audio_sha256","") if rr else ""
        expected_digest = ref.get("audio_sha256",ref.get("sha256"))
        if rr and digest and expected_digest and digest!=expected_digest:
            raise ValueError(f"{uid}: audio hash differs from manifest")
        rows.append(dict(id=uid,lg=lg,ok=ok,n=len(nwords),e=edits(nwords,hwords),
            raw_n=len(raw1),raw_e=edits(raw1,raw2),sha=digest,
            secs=float(duration) if finite(duration,True) else None,
            lat=float(lat) if finite(lat) else None,
            failure=None if ok else ("missing" if rr is None else str(rr.get("status","unknown"))),
            speaker=str(ref.get("speaker_id") or uid)))
    groups=defaultdict(list)
    for r in rows:
        groups[r["lg"]].append(r)
    all_ok=all(x["ok"] for x in rows)
    wall=meta.get("wall_seconds",meta.get("wall_s"))
    wall=float(wall) if finite(wall,True) else None
    truncated=[u for u,x in run.items() if x.get("status")=="ok" and x.get("stop_reason")=="max_new_tokens"]
    valid_timing=(all_ok and not truncated and wall is not None and all(x["secs"] is not None and x["lat"] is not None for x in rows))
    aud=sum(r["secs"] or 0 for r in rows)
    throughput=60*aud/wall if valid_timing else None
    # Phase durations are recorded once per clip but measured once per batch.
    # Ignore incomplete batches, and never count a GPU forward pass twice.
    phases=("frontend_ms","transfer_ms","encoder_ms","decoder_ms","output_ms")
    batch_metrics={}
    for rr in run.values():
        if rr.get("status")!="ok" or rr.get("batch_id") is None or not all(finite(rr.get(k)) for k in phases):
            continue
        values=tuple(float(rr[k]) for k in phases)
        if rr["batch_id"] in batch_metrics and batch_metrics[rr["batch_id"]]!=values:
            raise ValueError("inconsistent phase durations within batch "+str(rr["batch_id"]))
        batch_metrics[rr["batch_id"]]=values
    phase_totals={k:sum(v[i] for v in batch_metrics.values()) for i,k in enumerate(phases)}
    phase_total=sum(phase_totals.values())
    report=dict(mode="offline",manifest_sha256=sha,run_file=str(runfile),run_meta=meta,
        complete_success=all_ok, failed_ids=[r["id"] for r in rows if not r["ok"]],
        truncated_ids=truncated,
        profiled_complete_batches=len(batch_metrics),
        profiled_wall_ms_by_phase=(phase_totals if batch_metrics else {}),
        profiled_wall_pct_by_phase={k:percent(v,phase_total) for k,v in phase_totals.items()} if phase_total else {},
        manifest_splits=dict(Counter(str(x.get("split","unspecified")) for x in manifest.values())),
        reference_kinds=dict(Counter(str(x.get("reference_kind","unspecified")) for x in manifest.values())),
        failure_counts=dict(Counter(r["failure"] for r in rows if not r["ok"])),
        overall=wordscores(rows), by_language={k:wordscores(v) for k,v in sorted(groups.items())},
        timed_wall_s=wall,successful_audio_seconds_known=aud,
        offline_audio_min_per_device_wall_hour=throughput,
        assumed_hourly_price_cny=rate,
        offline_compute_cost_cny_per_1000_audio_min=(None if not throughput or rate is None else 1000*rate/throughput),
        streaming_first_visible_p95_s=None,streaming_endpoint_to_final_p95_s=None,
        production_cost_cny_per_1000_min=None)
    return report, rows


def paired_ci(base, cand, draws, seed=20261208):
    # Sample speakers as whole clusters only where the manifest identifies them.
    grouped=defaultdict(lambda:[0,0])
    for l,r in zip(base,cand):
        v=grouped[l["speaker"]]
        v[0]+=r["e"]-l["e"]
        v[1]+=l["n"]
    values=list(grouped.values())
    if not draws or len(values)<2:
        return None
    rng=random.Random(seed)
    ans=[]
    for _ in range(draws):
        s=n=0
        for _ in values:
            e,w=values[rng.randrange(len(values))]
            s+=e
            n+=w
        if n:
            ans.append(100*s/n)
    return [quantile(ans,.025),quantile(ans,.975)] if ans else None


def compare(m, b, c, threshold=.5, baseline_rate=None, candidate_rate=None, bootstrap=0):
    if not finite(threshold) or not (0<=bootstrap<=10000):
        raise ValueError("invalid quality threshold or bootstrap count")
    br,bs=score(m,b,baseline_rate)
    cr,cs=score(m,c,candidate_rate)
    bm,cm=br["run_meta"],cr["run_meta"]
    blockers=[]
    if not bm.get("model_revision") or bm.get("model_revision")!=cm.get("model_revision"):
        blockers.append("model_revision missing or different")
    if not br["complete_success"] or not cr["complete_success"]:
        blockers.append("missing or failed clips")
    if br["truncated_ids"] or cr["truncated_ids"]:
        blockers.append("output token limit hit; transcription possibly incomplete")
    if bm.get("weight_sha256")!=cm.get("weight_sha256"):
        blockers.append("weight_sha256 differs")
    for key in ("max_new_tokens","num_beams"):
        if bm.get(key)!=cm.get(key):
            blockers.append(key+" differs; decoding workloads are not matched")
    mismatch=[l["id"] for l,r in zip(bs,cs) if not isinstance(l["sha"],str) or
        not re.fullmatch(r"[0-9a-fA-F]{64}",l["sha"]) or l["sha"]!=r["sha"]]
    if mismatch:
        blockers.append("missing/different audio file sha256 on paired clips")
    groups=sorted(br["by_language"])
    delta={}
    exceeded=[]
    for lg in groups:
        l=[x for x in bs if x["lg"]==lg]
        r=[x for x in cs if x["lg"]==lg]
        a=br["by_language"][lg]["all_wer_pct"]
        z=cr["by_language"][lg]["all_wer_pct"]
        v=None if a is None or z is None else z-a
        delta[lg]=dict(clips=len(l),candidate_minus_baseline_wer_pp=v,paired_ci95_pp=paired_ci(l,r,bootstrap))
        # A language bucket of exclusively silence has no lexical WER.
        if v is None:
            blockers.append("no scoreable reference words in "+lg)
        elif v>threshold+1e-9:
            exceeded.append(lg)
    if exceeded:
        blockers.append("language WER threshold exceeded: "+", ".join(exceeded))
    keys=("dtype","cache","batch_size","sort","max_new_tokens","num_beams","warmup","device")
    conditions={k:[bm.get(k),cm.get(k)] for k in keys}
    speedup=None
    t1=br["offline_audio_min_per_device_wall_hour"]
    t2=cr["offline_audio_min_per_device_wall_hour"]
    if not blockers and t1 and t2:
        speedup=t2/t1
    return dict(mode="paired_offline_replay",baseline=br,candidate=cr,
        delta_by_language=delta,conditions_baseline_candidate=conditions,audio_hash_mismatch_ids=mismatch,
        language_wer_precheck_pass=not blockers,quality_precheck_blockers=blockers,
        allowed_wer_increase_pp=threshold,bootstrap_draws=bootstrap,
        throughput_ratio_candidate_over_baseline=speedup,production_acceptance="not evaluated")


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="cmd",required=True)
    a=subs.add_parser("score"); a.add_argument("--run",required=True); a.add_argument("--hourly-rate",type=float)
    z=subs.add_parser("compare"); z.add_argument("--baseline",required=True);z.add_argument("--candidate",required=True)
    z.add_argument("--max-wer-increase-pp",type=float,default=.5)
    z.add_argument("--bootstrap",type=int,default=0,help="paired bootstrap draws per language, e.g. 1000")
    z.add_argument("--baseline-rate",type=float);z.add_argument("--candidate-rate",type=float)
    for sp in (a,z):
        sp.add_argument("--manifest",required=True);sp.add_argument("--out",required=True)
        sp.add_argument("--fail-on-gate",action="store_true",help="exit 3 after writing report if smoke/quality check fails")
    args=p.parse_args()
    try:
        if args.cmd=="score":
            result,_=score(args.manifest,args.run,args.hourly_rate)
            passed=result["complete_success"] and not result["truncated_ids"]
        else:
            result=compare(args.manifest,args.baseline,args.candidate,args.max_wer_increase_pp,args.baseline_rate,args.candidate_rate,args.bootstrap)
            passed=result["language_wer_precheck_pass"]
        dest=Path(args.out)
        if dest.resolve() in {Path(v).resolve() for v in
            [args.manifest]+([args.run,str(args.run)+".meta.json"] if args.cmd=="score" else [args.baseline,args.candidate,str(args.baseline)+".meta.json",str(args.candidate)+".meta.json"])}:
            raise ValueError("refusing to overwrite an input")
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
        print(f"wrote {dest}; offline precheck={passed}")
        return 3 if args.fail_on_gate and not passed else 0
    except (ValueError,TypeError,OSError) as err:
        print(f"ASR evaluation failed: {err}",file=sys.stderr);return 2


if __name__=="__main__":
    sys.exit(cli())
