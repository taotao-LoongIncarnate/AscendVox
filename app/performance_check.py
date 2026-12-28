"""Replay a local short144 registration, verifying both ports and the exact model.

This client only connects to loopback. No labels, paths or future speech lengths
are sent to the service. Keep scheduled times even when responses arrive late.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import contextlib
import gc
from hashlib import sha256
import http.client as http
import json
import math
from pathlib import Path
import re
import time
import uuid

from model_shape import decode, emit, identity, load, require
from offline752 import header, ingest
from performance import registration
from benchmarks.replay import cuts, schedule
from benchmarks.transport import drive
from evaluation.wer import words, distance, quality
from models.whisper.draft import reply_tokens

RATE = 16000
TRACE_CHARACTER_COUNTS = True
clock = time.perf_counter


def samples(manifest, bound, *, batch=False):
    rows, tasks = ingest(manifest, bound.langs)
    require(rows and len(rows)==len(tasks), "bad WAV, missing field or unregistered language")
    ids, seen, pool = set(), set(), []
    startup = {sha256(i.pcm).hexdigest() for group in
               (bound.data.parity, bound.data.warm, bound.data.fc1) for i in group}
    for row, path in tasks:
        n, pcm = header(path, True)
        rid = row['request_id']
        require(path.suffix.lower()=='.wav', "need WAVs")
        if not batch:
            require(2*RATE<=n<=4*RATE, "need 2 to 4 second WAVs")
        h = sha256(pcm).hexdigest()
        require(rid not in ids and h not in seen and h not in startup,
                "duplicate ID, duplicate PCM or calibration overlap")
        ids.add(rid)
        seen.add(h)
        payloads = {n:(None,h)}  # Batch comparisons retain only the PCM digest.
        if not batch:
            for size in cuts(n):
                raw = pcm[:2*size]
                payloads[size] = (raw, sha256(raw).hexdigest())
        pool.append((rid, row["language"], n, payloads))
    return pool


def references(pool, bound, native_run, labels, *, digests=None):
    native, gold = {}, {}
    native_digest, label_digest = sha256(), sha256()
    if native_run:
        summary = load(native_run/"summary.json")
        require(summary["model"]==bound.key and summary["stopped_cleanly"] and
                summary["engine"]=="eager" and len(summary["orders"])==1 and
                summary["bound_model"]["model_id"]==bound.key,
                "expected a single, completed eager order on this model")
        require(summary.get("plain_eager") is True and
                summary["execution_plan"]["weights_sha256"]==bound.sha,
                "use plain eager inference with the same checkpoint")
        with (native_run/"outputs/000.jsonl").open("rb") as f:
            for n, (line, row) in enumerate(zip(f, pool, strict=True)):
                native_digest.update(line)
                record = decode(line)
                rid, lang, length, payloads = row
                require(record["ok"] and record["eos"] and record["text"].strip()
                        and record["index"]==n and record["request_id"]==rid
                        and record["language"]==lang and record["samples"]==length
                        and record.get("pcm_sha256")==payloads[length][1], "native input or output mismatch")
                native[n] = (record["text"], tuple(record["tokens"]))
    if labels:
        with labels.open("rb") as f:
            for line in f:
                label_digest.update(line)
                data = decode(line)
                rid = data["request_id"]
                require(isinstance(data["reference"],str) and rid not in gold and words(data["reference"]),
                        "duplicate or empty transcript")
                gold[rid] = words(data["reference"])
        require(set(gold)=={x[0] for x in pool}, "reference ID mismatch")
    if digests is not None:
        digests.update(native_sha256=native_digest.hexdigest() if native_run else None,
                       labels_sha256=label_digest.hexdigest() if labels else None)
    return native, gold


def _read_owner(conn, bound, ports):
    conn.request("GET","/readyz")
    r = conn.getresponse()
    msg = decode(r.read(4<<20))
    require(type(msg) is dict and r.length in (None,0), "invalid or incomplete health reply")
    reg = msg.get("registration", {})
    require(type(reg) is dict and r.status==200 and msg["state"]=="ready" and reg.get("native_ready") is True
            and reg["model_id"]==bound.key and reg["weights_sha256"]==bound.sha
            and reg["profile"]==bound.profile and reg["route"]==bound.route
            and reg["graph_key"]==bound.plan["graph_key"]
            and reg["calibration_inputs"]==bound.data.digest and msg["ports812"]==list(ports)
            and msg["exact8"]["decoder_graphs"]==109 and msg["batch_limit"]==16,
            "wrong registration, route, calibration or service")
    require(type(msg.get("run_id")) is str and re.fullmatch("[A-Za-z0-9_.:-]{1,96}",msg["run_id"])
            and type(msg.get("simulation",False)) is bool and type(reg["selected"]) is dict,
            "invalid service provenance")
    simulated = msg.get("simulation",False) or "simulated" in (reg["cache_key"],reg["calibration_key"])
    if not simulated:
        # Recompute exactly Performance.ready's execution selection digest.
        # A valid digest binds the reported settings, not device execution.
        require(msg["card"]=="910B3" and msg["route812"]==bound.route
                and type(reg["calibration_key"]) is str and re.fullmatch("[a-f0-9]{64}",reg["calibration_key"])
                and reg["cache_key"]==identity([reg["calibration_key"],reg["selected"]]),
                "inconsistent service route or calibration readback")
    require(type(msg.get("backend_active",False)) is bool, "invalid backend activity")
    return msg, (msg["run_id"],reg["cache_key"],reg["calibration_key"]), simulated


_SERVER_COUNTERS = ("admitted","http_200","http_422","http_503","http_504",
                    "http_timeouts","queue_full","expired_before_admission","duplicate_active_id")


def health(conn, bound, ports, idle=False, *, details=None, counters=None):
    msg,owner,simulated = _read_owner(conn,bound,ports)
    if idle:
        # A final early reply can arrive before the backend has verified the
        # last batch. Only poll this postprocessing state, never retry audio or
        # conceal live traffic. These checks run outside the arrival timeline.
        until = clock()+20
        while True:
            require(msg["outstanding"]==msg["queue"]==0, "service must be drained")
            if not msg.get("backend_active",False):
                break
            require(clock()<until,"backend has not drained")
            time.sleep(.02)
            msg,current,source = _read_owner(conn,bound,ports)
            require(current==owner and simulated==source and "backend_active" in msg,
                    "owner changed during drain")
    if details is not None:
        # A local replay can check owner consistency, not certify the card.
        details.update(simulation=simulated,selected_sha256=identity(msg["registration"]["selected"]),
                       backend_drain_checked=idle and msg.get("backend_active") is False,
                       reported_card=msg.get("card"), device_verified=False)
    if counters is not None and "stats" in msg:
        require(type(msg["stats"]) is dict,"invalid owner counters")
        values = {k:msg["stats"].get(k,0) for k in _SERVER_COUNTERS}
        require(all(type(v) is int and v>=0 for v in values.values()),"invalid owner counters")
        counters.update(values)
    return owner


def prior(history, event):
    due, *_, size, first, _final = event
    if first:
        return []
    for turn, cut, end, tokens in reversed(history):
        if turn==event[3] and cut<size and end<=due:
            return tokens[:12]
    return []


def check_response(msg, request, port, lang, digest, final, draft, bound):
    ids = reply_tokens(msg,request,port,lang,digest,final,draft,denied=bound.denied,
                       expected_arm=bound.route.split(",")[1])
    require(msg["model_id"]==bound.key and msg["new_shape"] is False
            and msg["wide22"] is True and msg["cube19"] is True and msg["w10"] is True
            and msg["over18"]["mode"]=="fast", "unexpected runtime path")
    return ids


def replay(events, pool, bound, ports, lanes, snapshot, *, verify_owner=health,
           verify_reply=check_response, drafts=True, phases=None, driver="threads"):
    """Shared arrival schedule, acceptance checks and evidence for both platforms."""
    require(phases is None or len(phases)==len(events), "phase buffer length mismatch")
    batches = defaultdict(list)
    for j,x in enumerate(events):
        batches[x[1:3]].append((x[0],j))
    require(len(batches)==lanes, "plan misses active speakers")
    histories = {key:[] for key in batches}
    rows = [None]*len(events)
    uid = uuid.uuid4().hex

    def verify(conn):
        require(verify_owner(conn,bound,ports)==snapshot,"changed worker")

    def prepare(j):
        event = events[j]
        due, side, lane, turn, k, size, first, final = event
        history = histories[side,lane]
        if first or (history and turn!=history[-1][0]):
            history.clear()
        _, lang, _, payload = pool[k]
        audio, digest = payload[size]
        draft = prior(history,event) if drafts else []
        rid = uid+"-"+str(j)
        headers = {"Content-Type":"application/octet-stream", "X-Model-Id":bound.key,
                   "X-Request-Id":rid, "X-Language":lang, "X-Interim":"0" if final else "1"}
        if drafts:
            headers["X-Draft9"] = ",".join(map(str,draft))
            headers["X-Run-Id"] = snapshot[0]

        def complete(start, sent, raw, error, reused):
            value, packed = None, False
            if error is None:
                try:
                    msg = decode(raw)
                    token = verify_reply(msg,rid,ports[side],lang,digest,final,draft,bound)
                    if drafts:
                        require(msg.get("run_id",snapshot[0])==snapshot[0], "unexpected service owner")
                        require(msg["fold802"][3]==-1 or size<=32000, "long preview on half row")
                        packed = msg["fold802"][3]>=0
                    value = (msg["text"], tuple(token) if final else ())
                except (ValueError,TypeError,KeyError,IndexError) as exc:
                    error = type(exc).__name__
            end = clock()-start
            rows[j] = (end, sent, error, value, reused and error is None, packed)
            if error:
                history.clear()
                return False
            if not final and drafts:
                history.append((turn,size,end,token))
            if phases is not None:
                phases[j] = stage_times(msg, due, sent, end)
            return True

        return audio, headers, complete

    previous = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        drive([(ports[side],work) for (side,_),work in batches.items()], verify, prepare, clock, driver)
    finally:
        if previous:
            gc.enable()
    require(all(r is not None for r in rows), "incomplete replay")
    return rows


def elapsed_ms(end, start):
    """Compare integer nanoseconds so 30.2 - 30 counts as exactly 200 ms."""
    return (round(end * 1e9) - round(start * 1e9)) / 1e6


_STAGES = ("send_lag_ms", "queue_ms", "owner_ms", "io_ms")
_TRACE = _STAGES + ("batch_id", "graph_width", "encoder_rows", "prefetched", "lead_ms")


def _clock_value(value):
    try:
        return type(value) in (int,float) and math.isfinite(value*1e9)
    except OverflowError:
        return False


def stage_times(msg, due, sent, end):
    """Split one event, using only differences from the same monotonic clock.

    Owner time starts when an ordinary batch or a FIFO reservation is claimed.
    Lead time overlaps the previous batch and is NOT another additive stage.
    """
    start, dispatch, reply = (msg.get(k) for k in ("ingress_clock", "dispatch_clock", "reply_clock"))
    if not all(_clock_value(t) for t in (start,dispatch,reply)):
        return None
    server = elapsed_ms(reply,start)
    io = round(elapsed_ms(end,sent)-server, 6)
    if not start<=dispatch<=reply or io<0 or sent<due:
        return None
    bid, width = msg.get("batch_id"), msg.get("graph_width")
    if not (type(bid) is int and bid>0 and type(width) is int and 1<=width<=16):
        bid = width = None
    tag = msg.get("fold802")
    enc = tag[1] if isinstance(tag,list) and len(tag)==4 and type(tag[1]) is int else None
    overlap = msg.get("over18")
    lead = overlap.get("lead_ms") if isinstance(overlap,dict) else None
    dual = overlap.get("dual") if isinstance(overlap,dict) else None
    if type(dual) is not bool or not _clock_value(lead) or lead<0:
        lead = dual = None
    return (elapsed_ms(sent,due), elapsed_ms(dispatch,start), elapsed_ms(reply,dispatch), io,
            bid, width, enc, dual, lead)


def _prefix_evidence(state, event, text):
    """Measure revisions without exporting hypotheses, hashes or token IDs."""
    _, side, lane, turn, _, _, first, final = event
    key = side, lane
    before, prev, lead = state.get(key, (None, None, None))
    if first or before != turn:
        prev = lead = None
    fields = {}
    if text is not None:
        units = tuple(words(text))
        current = units, "".join(units)
        if lead is None and units:
            lead = current
        for i, name in enumerate(("words_prefix", "chars_prefix")):
            lengths = [len(current[i])]
            for ref in (prev, lead):
                common = 0
                if ref is not None:
                    for a, b in zip(current[i], ref[i]):
                        if a != b:
                            break
                        common += 1
                lengths.append(common)
            fields[name] = lengths
        prev = current
    if final:
        state.pop(key, None)
    else:
        state[key] = turn, prev, lead
    return fields


def write_events(path, events, rows, pool, gold, phases=None):
    """After the timed run, write one evidence row per scheduled request.

    No identifiers, paths, transcript, PCM, hypothesis tokens or timestamps
    outside the run's own relative timeline are copied to the trace.
    """
    require(phases is None or len(phases)==len(events), "phase buffer length mismatch")
    digest = sha256()
    scores = {}
    prefixes = {}
    with Path(path).open("xb") as output:
        for i, (event, result) in enumerate(zip(events,rows,strict=True)):
            due, _, _, _, clip, _, _, final = event
            end, sent, error, value, kept, folded = result
            require(math.isfinite(sent) and math.isfinite(end) and due<=sent<=end, "invalid clocks")
            data = dict(i=i, sent_s=sent, end_s=end, error=error, reused=kept, packed=folded,
                        nonempty=bool(not error and value[0].strip()))
            data.update(_prefix_evidence(prefixes, event, None if error else value[0]))
            if phases is not None and phases[i] is not None:
                data.update(zip(_TRACE,phases[i],strict=True))
            if not error and final and gold:
                ref = gold[pool[clip][0]]
                key = clip, value[0]
                if key not in scores:
                    hyp = words(value[0])
                    chars = "".join(ref)
                    scores[key] = dict(errors=distance(ref,hyp), ref_words=len(ref),
                                       char_errors=distance(chars,"".join(hyp)), ref_chars=len(chars))
                data.update(scores[key])
            line = (json.dumps(data,allow_nan=False,separators=(",",":"))+"\n").encode()
            output.write(line)
            digest.update(line)
    return digest.hexdigest()


def explain_windows(events, rows, phases, windows):
    """Direct benefit upper bound for each failed cell, holding other events fixed."""
    require(len(phases)==len(events), "phase buffer length mismatch")
    failed = {(w["start_s"],w["side"]): w for w in windows if not w["passed"]}
    cases = defaultdict(list)
    for event,result,phase in zip(events,rows,phases,strict=True):
        due,side,_,_,_,_,first,final = event
        key = int(due//30)*30,side
        if key in failed and (first or final) and not result[2]:
            cases[key, "first" if first else "final"].append((elapsed_ms(result[0],due),phase))
    for key,w in failed.items():
        for kind,limit in (("first",120),("final",200)):
            group = cases[key,kind]
            cell = w[kind]
            excess = max(0,cell["over"]-cell["n"]//20)
            if not excess:
                continue
            cell["late_excess"] = excess
            cell["missing_stages"] = sum(p is None for _,p in group)
            if cell["missing_stages"]:
                continue
            # Removing any single stage from EACH request is optimistic. A
            # passing counterfactual is a candidate for study, never a result.
            cell["fixed_trace"] = {}
            for j,stage in enumerate(_STAGES):
                rest = sorted(round(ms-p[j],6) for ms,p in group)
                cell["fixed_trace"][stage] = dict(
                    p95_without_ms=rest[len(rest)-len(rest)//20-1],
                    recovered=cell["over"]-sum(x>limit for x in rest))


def _live_quality(pool, counts, native, gold):
    # Recompute from final hypotheses after replay. Repeats contribute their
    # within-recording mean, not additional independent reference characters.
    groups = quality(pool,counts,native,gold)
    if not gold:
        return groups
    for k, (rid, lang, _, _) in enumerate(pool):
        variants = counts[k]
        if not variants:
            continue
        ref = "".join(gold[rid])
        group = groups[lang]
        group["reference_chars"] += len(ref)
        errors = sum(n*distance(ref,"".join(words(text))) for (text,_),n in variants.items())
        group["char_errors_equal_clip"] += errors / variants.total()
    for group in groups.values():
        if not group["missing_clips"]:
            group["cer_percent"] = 100*group["char_errors_equal_clip"] / group["reference_chars"]
    return groups


def metrics(events, rows, pool, seconds, native, gold, *, phases=None):
    counts, faults, windows = defaultdict(Counter), Counter(), {}
    for w in range(seconds//30):
        for side in (0,1):
            windows[w,side] = {"first":[],"final":[],"failed":0}
    starts, visible, first_all, final_all, send_delays = {}, [], [], [], []
    packed = reused = ontime = good_frames = 0
    for x, result in zip(events,rows,strict=True):
        due, side, lane, turn, k, size, first, final = x
        group = windows[int(due//30),side]
        key = side,lane,turn
        end,sent,error,value,kept,folded = result
        send_delays.append(elapsed_ms(sent,due))
        packed += int(folded)
        reused += int(kept)
        if first:
            starts[key] = due
        if error:
            faults[error] += 1
            group["failed"] += 1
            continue
        ms = elapsed_ms(end,due)
        if first:
            first_all.append(ms)
            group["first"].append(ms)
        if key in starts and value[0].strip():
            visible.append(elapsed_ms(end,starts.pop(key)))
        if final:
            group["final"].append(ms)
            final_all.append(ms)
            counts[k][value] += 1
            if ms<=200:
                ontime += 1
                good_frames += size
    def p95(v):
        return sorted(v)[len(v)-len(v)//20-1] if v else None
    def describe(v,limit):
        return dict(n=len(v), p95_ms=p95(v), over=sum(x>limit for x in v))
    side_windows, joint = [], 0
    for (w,side), group in windows.items():
        a, b = describe(group["first"],120), describe(group["final"],200)
        ok = bool(not group["failed"] and a["n"] and b["n"] and a["p95_ms"]<=120 and b["p95_ms"]<=200)
        side_windows.append(dict(start_s=30*w,side=side,first=a,final=b,failed=group["failed"],passed=ok))
        if side==1:
            joint += int(ok and side_windows[-2]["passed"])
    span = max(float(seconds),max(row[0] for row in rows))
    if phases is not None:
        explain_windows(events, rows, phases, side_windows)
    return dict(requests=len(rows), failures=dict(faults), reused=reused, packed_previews=packed,
                first=describe(first_all,120), final=describe(final_all,200),
                first_nonempty=describe(visible,120), first_without_observed_text=len(starts),
                send_lag_p95_ms=p95(send_delays), span_seconds=span, eligible_audio_seconds_per_s=good_frames/RATE/span,
                on_time_finals=ontime, paired_pass=joint, paired_total=seconds//30,
                side_pass=sum(i["passed"] for i in side_windows), windows=side_windows,
                character_counts=bool(gold), by_language=_live_quality(pool,counts,native,gold),
                timing_pass=not faults and joint==seconds//30 and reused==len(rows))


def compare_order(bound, pool, directory, index, native, gold, reference_probe):
    """Match a DHI order to the same checkpoint, PCM and reference positions."""
    ready = load(directory/"performance-ready.json")
    summary = load(directory/"summary.json")
    loaded = load(directory/"loaded.json")
    fitted = load(directory/"performance-calibration.json")
    require(summary["stopped_cleanly"] and summary["new_calibration"] and ready["native_ready"]
            and summary["model"]==ready["model_id"]==loaded["model_id"]==fitted["model_id"]==bound.key
            and summary["weights_sha256"]==ready["weights_sha256"]==fitted["weights_sha256"]==bound.sha
            and ready["profile"]==fitted["profile"]=="fast" and ready["route"]=="DHI"
            and loaded["probe_sha256"]==reference_probe and loaded["device"]=="npu"
            and summary["calibration_key"]==ready["calibration_key"]==fitted["calibration_key"]
            and ready["graph_key"]==fitted["graph_key"]==bound.plan["graph_key"]
            and summary["source_calibration"]==ready["calibration_inputs"]==fitted["inputs"]==bound.data.digest,
            "DHI model, calibration, graph or reference readback mismatch")
    require(0<=index<len(summary["orders"]), "missing DHI order")
    order = summary["orders"][index]
    require(order["count"]==len(pool) and not order["failed"] and not order["empty"]
            and order["engine807"]["choice"]=="DHI" and order["engine807"]["order_calls"]>0
            and order["engine807"]["encoder_fc1"]["calibration"]==fitted["parameters"]["fc1"]["sha256"],
            "incomplete batch or no calibrated DHI execution")
    counts = defaultdict(Counter)
    with (directory/"outputs"/f"{index:03d}.jsonl").open("rb") as stream:
        for k, (line, item) in enumerate(zip(stream, pool, strict=True)):
            rid, lang, length, payloads = item
            row = decode(line)
            require(row["request_id"]==rid and row["index"]==k and row["language"]==lang
                    and row["samples"]==length and row["pcm_sha256"]==payloads[length][1]
                    and row["ok"] and row["eos"] and row["text"].strip()
                    and isinstance(row["tokens"],list) and row["tokens"]
                    and all(type(v) is int and 0<=v<50257 and v not in bound.denied for v in row["tokens"]),
                    "bad output or PCM mismatch at row "+str(k))
            counts[k][row["text"],tuple(row["tokens"])] += 1
    seconds = sum(x[2] for x in pool)/RATE
    elapsed = (order["finish"]-order["begin"])/1e9
    require(summary["start_ns"]<=summary["ready_ns"]<=order["begin"]<order["finish"]<=summary["end_ns"]
            and math.isclose(seconds,order["valid_audio_s"]) and math.isclose(elapsed,order["elapsed_s"])
            and math.isclose(seconds/elapsed,order["complete_x"]), "inconsistent timing or audio total")
    return dict(model_id=bound.key, graph_key=ready["graph_key"], route=ready["route"],
                calibration_key=ready["calibration_key"], order=index, rows=len(pool),
                audio_seconds=seconds, processing_seconds=elapsed, batch_x=seconds/elapsed,
                cold_first_order_x=seconds*1e9/(order["finish"]-summary["start_ns"]) if index==0 else None,
                labels=bool(gold), by_language=quality(pool,counts,native,gold), quality_approved=False)


def compare(argv):
    p=argparse.ArgumentParser(allow_abbrev=False, description="Verify an offline DHI order against same-weight eager results.")
    for flag in ("registered","calibration","manifest","native-run","fast-run","run"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--expect-id",required=True)
    p.add_argument("--order-index",type=int,default=0)
    p.add_argument("--references",type=Path)
    a=p.parse_args(argv)
    root=a.run.resolve()
    bound=registration(a.registered,a.expect_id,root,a.calibration,"fast")
    pool=samples(a.manifest.resolve(strict=True),bound,batch=True)
    native,gold=references(pool,bound,a.native_run,a.references)
    reference=load(a.native_run/"summary.json")["bound_model"]
    stats=compare_order(bound,pool,a.fast_run,a.order_index,native,gold,reference["probe_sha256"])
    stats["reference_device"]=reference["device"]
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    emit(root/"comparison.json",stats)
    print(json.dumps(stats))
    return 0


def main(argv):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for flag in ("registered","calibration","manifest","run"):
        p.add_argument("--"+flag,required=True,type=Path)
    p.add_argument("--expect-id",required=True)
    p.add_argument("--ports",type=int,nargs=2,default=[18080,18081])
    p.add_argument("--seconds",type=int,default=1800)
    p.add_argument("--lanes",type=int,default=144)
    p.add_argument("--driver",choices=("threads","asyncio"),default="threads")
    p.add_argument("--seed",type=int,default=1217)
    p.add_argument("--native-run",type=Path)
    p.add_argument("--references",type=Path)
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--fallback",action="store_true")
    a=p.parse_args(argv)
    require(len(set(a.ports))==2 and all(1<=n<=65535 for n in a.ports),"need two different ports")
    # The default listeners each reserve 128 queue slots plus a batch of 16
    # and control connections. Keep 22 sockets per side free for diagnostics.
    require(2<=a.lanes<=256 and a.lanes%2==0 and 30<=a.seconds<=3600 and a.seconds%30==0,
            "use 2..256 even lanes and complete 30 s windows (30..3600 seconds)")
    root = a.run.resolve()
    bound = registration(a.registered,a.expect_id,root,a.calibration,"short144",fallback=a.fallback)
    pool = samples(a.manifest.resolve(strict=True),bound)
    digests = {}
    native,gold = references(pool,bound,a.native_run,a.references,digests=digests)
    events = schedule([row[2] for row in pool],a.lanes,a.seconds,a.seed)
    owner = dict(model_id=bound.key, graph_key=bound.plan["graph_key"],route=bound.route,
                 weights_sha256=bound.sha, calibration_inputs=bound.data.digest, **digests,
                 lanes=a.lanes, seconds=a.seconds, seed=a.seed, driver=a.driver, unique_inputs=len(pool),
                 schedule_sha256=sha256(json.dumps(events,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
                 inputs_sha256=identity([(lang,n,payload[n][1])
                 for _,lang,n,payload in pool]), planned=len(events), native=bool(native), labels=bool(gold))
    if a.plan_only:
        print(json.dumps(dict(check="plan_only",**owner)))
        return 0
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    emit(root/"plan.json",owner)
    def inspect():
        snapshots = []
        for port in a.ports:
            with contextlib.closing(http.HTTPConnection("127.0.0.1",port,timeout=20)) as conn:
                details, counters = {}, {}
                key = health(conn,bound,a.ports,True,details=details,counters=counters)
                snapshots.append((key,details,counters))
        require(snapshots[0]==snapshots[1],"listeners have different owners or activity")
        return snapshots[0]
    snapshot, details, before = inspect()
    phases = [None]*len(events)
    rows = replay(events,pool,bound,a.ports,a.lanes,snapshot,phases=phases,driver=a.driver)
    # Save failed runs too. Never promote successes if final owner/drain
    # checks fail after the last client response.
    after = None
    try:
        worker, info, after = inspect()
        owner_check = "ok" if (worker,info)==(snapshot,details) else "changed"
    except (OSError,http.HTTPException,ValueError,TypeError,KeyError,IndexError) as exc:
        owner_check = "failed_"+type(exc).__name__
    server_counts, accounting_check = None, "unavailable"
    if owner_check=="ok" and before and after:
        # Subtract earlier runs on a persistent owner. Foreign work observed
        # between checks invalidates even a completely successful client trace.
        server_counts = {k:after[k]-before[k] for k in _SERVER_COUNTERS}
        expected = dict.fromkeys(_SERVER_COUNTERS,0)
        expected.update(admitted=len(events),http_200=len(events))
        accounting_check = "ok" if server_counts==expected else "mismatch"
    trace = write_events(root/"events.jsonl",events,rows,pool,gold,phases)
    result = metrics(events,rows,pool,a.seconds,native,gold,phases=phases)
    result.update(**owner,**details,owner=snapshot,owner_check=owner_check,
                  server_counts=server_counts,accounting_check=accounting_check,
                  trace_sha256=trace,stage_count=sum(p is not None for p in phases),
                  quality_approved=False)
    result["backend_drain_checked"] = result["backend_drain_checked"] and owner_check=="ok"
    result["timing_pass"] = result["timing_pass"] and owner_check=="ok" and accounting_check=="ok"
    emit(root/"replay.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="windows"}))
    return 0 if result["timing_pass"] else 2
