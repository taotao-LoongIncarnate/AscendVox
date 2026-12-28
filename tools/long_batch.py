"""Transcribe local recordings through a single measured Direct batch session.

python3 -IBS Optimize/tools/long_batch.py TUNING_DIR a.wav b.wav --language en --out NEW
CSV columns: path,language,codec,request_id. Use --plan to prepare without inference.
Use --subtitles both for SRT and WebVTT cues on the original slice clock.
Segments are independent. Boundaries can change recognition accuracy.
"""
import argparse
from array import array
from bisect import bisect_right
from collections import Counter, deque
import csv
from dataclasses import replace
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import time
import wave

HERE = Path(__file__).resolve().parent
LONG = runpy.run_path(str(HERE/"long_samples.py"))
BATCH = runpy.run_path(str(HERE/"resident_batch.py"))
Resident = runpy.run_path(str(HERE/"resident_client.py"))["Resident"]
RATE, STEP, need = LONG["RATE"], LONG["STEP"], LONG["need"]
write_rows = BATCH["BATCH"]["write_rows"]
NOTICE = "Independent cuts can change recognition accuracy. Times refer to audio slices, not words."


def inputs(paths, default, pyav):
    if isinstance(paths, (str,os.PathLike)):
        paths = [paths]
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            for x in LONG["sources"](path, default, pyav)[0]:
                yield dict(path=x.path, language=x.language, codec=x.codec, role=x.role)
        elif path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                table = csv.DictReader(stream, strict=True)
                fields = table.fieldnames or []
                allowed = {"path", "codec", "language", "request_id", "role", "pcm_sha256"}
                need({"path"} <= set(fields) <= allowed and len(fields) == len(set(fields)),
                     "expected path and optional codec, language, request_id, role, pcm_sha256")
                for item in table:
                    need(None not in item and None not in item.values() and item["path"], "malformed CSV row")
                    item["path"] = (path.parent/item["path"]).resolve()
                    yield item
        else:
            yield dict(path=path)


def pause_cuts(levels, samples, limit):
    """Minimize cuts through speech under the actual graph's duration limit.

    On the 20 ms grid the best preceding split is a sliding minimum. The
    exact last sample stays off-grid when necessary. No speech is discarded.
    """
    if samples <= limit or not levels:
        return []
    quantiles = sorted(levels)
    peak = quantiles[9*len(levels)//10]
    if peak < 96:
        return []
    threshold = min(peak//10, max(48, 2*quantiles[len(levels)//5]))
    distance = array("B", [0])*(len(levels)+1)
    left = 0
    for i,value in enumerate(levels,1):
        left = min(left+1,12) if value<=threshold else 0
        distance[i] = left
    right = 0
    for i in reversed(range(len(levels))):
        right = min(right+1,12) if levels[i]<=threshold else 0
        distance[i] = min(distance[i],right)
    if max(distance)<2:
        return []
    minimum,maximum = RATE//STEP,limit//STEP
    last = (samples-RATE)//STEP
    cost = array("q",[-1])*(last+1)
    back = array("i",[-1])*(last+1)
    cost[0] = 0
    queue = deque()
    for i in range(minimum,last+1):
        j = i-minimum
        if cost[j]>=0:
            while queue and cost[queue[-1]] >= cost[j]:
                queue.pop()
            queue.append(j)
        while queue and queue[0]<i-maximum:
            queue.popleft()
        if not queue:
            continue
        # Favor the middle of a pause. Splitting active audio has a higher
        # cost than adding an extra segment at a nearby quiet boundary.
        if distance[i]:
            # Even a short, digitally quiet interval can be a stronger
            # boundary than a longer stretch of low-level speech.
            a,b = sorted((levels[i-1],levels[i]))
            if b <= 1:
                penalty = 45+3*(12-distance[i])
            elif a <= 1:
                penalty = 75+3*(12-distance[i])
            else:
                penalty = 100+10*(12-distance[i])
        else:
            edge = levels[i-1]+levels[i]
            penalty = 500+min(500,250*edge//peak)
        back[i] = queue[0]
        cost[i] = cost[queue[0]]+penalty
    first = (samples-limit+STEP-1)//STEP
    end = min((i for i in range(first,last+1) if cost[i]>=0),key=lambda i:(cost[i],-i))
    result = []
    while end:
        result.append((end*STEP,"pause" if distance[end] else "active"))
        end = back[end]
    return list(reversed(result))


def cuts(source, limit):
    """Use all available pauses, falling back to the sampler's cut points."""
    pauses = pause_cuts(getattr(source,"levels",None),source.samples,limit)
    if pauses:
        start = 0
        for end,reason in pauses:
            yield start,end,reason
            start = end
        yield start,source.samples,"end"
        return
    ends = [end*STEP for _, end, _ in source.units]
    start = 0
    while source.samples-start > limit:
        # Reserve a full second at EOF even on a short-window graph.
        last = min(start+limit, source.samples-RATE)
        i = bisect_right(ends, last)-1
        if i >= 0 and ends[i]-start >= limit*2//3:
            end, reason = ends[i], "candidate"
        else:
            end, reason = last, "limit" if last == start+limit else "tail"
        yield start, end, reason
        start = end
    yield start, source.samples, "end"


def flat(pcm, scale):
    # The phone interpolator retains original samples at even positions. Its
    # startup and flush can create small odd-sample transients on constant A-law.
    if scale == 2:
        return pcm[::4] == pcm[:1]*(len(pcm)//4) and pcm[1::4] == pcm[1:2]*(len(pcm)//4)
    return pcm == pcm[:2]*(len(pcm)//2)


def scan(x, phone, pyav, cache):
    """Decode compressed or phone audio once, then cut the verified PCM."""
    with cache.open("xb") as stream:
        x.levels = LONG["scan"](x, phone, pyav, cache=stream)
        if not stream.tell():
            return x
    need(BATCH["sha"](x.path) == x.file_pin, "input changed during audio conversion")
    return replace(x, path=cache, codec="pcm16k", file_pin=x.pin)


def prepare(item, source, folder, *, prompts, pyav, short, limit, phone):
    path, lang = item["path"], source["language"]
    need(path.is_file(), "missing audio file")
    need(lang in prompts, "use a registered language")
    need(item.get("role") in (None, "", "test"), "supply production audio only")
    codec = item.get("codec") or ("wav" if path.suffix.lower() == ".wav" else "pyav")
    need(codec in ("wav","pcma","pcmu","s16le","pcm16k") or pyav and codec == "pyav",
         "use WAV or declare raw codec in CSV")
    key = source["source"]
    x = LONG["Source"](key, path, path.name, lang, codec, "", "", "", "")
    parts, cursor, restored = [], 0, hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=folder) as work:
        normalized = scan(x, phone, pyav, Path(work)/"decoded.pcm")
        need(x.samples > 0, "empty audio")
        need(not item.get("pcm_sha256") or item["pcm_sha256"].lower() == x.pin, "source PCM digest changed")
        source.update(samples=x.samples, rate_hz=RATE, codec=x.decoded, pcm_sha256=x.pin, source_sha256=x.file_pin)
        scale = 2 if x.decoded in ("pcma","pcmu","s16le") else 1
        spans = [(2*a, 2*b, i, reason) for i,(a,b,reason) in enumerate(cuts(x,limit))]
        staged = Path(work)/"audio"
        staged.mkdir()
        for i,a,b,reason,pcm in LONG["extract"](normalized, spans, phone, pyav):
            need(a == cursor and 0 < b-a <= limit and len(pcm) == 2*(b-a), "gap or overlap in cuts")
            cursor = b
            restored.update(pcm)
            name = f"{i:06d}.wav"
            with wave.open(str(staged/name),"wb") as f:
                f.setparams((1,2,RATE,0,"NONE","NONE"))
                f.writeframes(pcm)
            part = dict(source=key, part=i, request_id=f"s{key:06d}-{i:06d}", language=lang,
                        path=f"audio/{key:06d}/{name}", samples=b-a, rate_hz=RATE,
                        start_sample=a, end_sample=b, start_s=a/RATE, end_s=b/RATE, cut=reason,
                        pcm_sha256=hashlib.sha256(pcm).hexdigest(), status="planned")
            if x.decoded != "pyav":
                need(a%scale == b%scale == 0, "not aligned with native clock")
                part.update(original_rate_hz=RATE//scale, original_start=a//scale, original_end=b//scale)
            if flat(pcm, scale):
                part.update(status="flat", text="")
            elif short and b-a < RATE:
                part.update(status="failed", error="short route requires at least one second")
            parts.append(part)
        need(cursor == x.samples and restored.hexdigest() == x.pin, "incomplete source reconstruction")
        staged.rename(folder/f"{key:06d}")
    return parts


class _Session(Resident):
    """Keep the original receipt for an incomplete order without relaxing submit()."""
    def _events(self):
        for kind, data in super()._events():
            if kind == "order":
                self.receipt = data
            yield kind, data

    def deliver(self, manifest):
        self.receipt = None
        index = self.submitted
        try:
            return self.submit(manifest)
        except RuntimeError:
            # Resident advances its index before the state check. Recheck the
            # output digest before accepting *any* sibling of an unsuccessful row.
            if not self.receipt or self.receipt["state"] != "incomplete" or self.submitted != index+1:
                raise
            path = Path(self.session["output_dir"])/f"{index:03d}.jsonl"
            if BATCH["sha"](path) != self.receipt["output_sha256"]:
                raise
            return dict(self.receipt, output=str(path))


def reconcile(order, receipt, pin):
    need(receipt["manifest_sha256"] == pin and receipt["count"] == len(order), "wrong order receipt")
    expected = {part["request_id"]:part for part in order}
    results = []
    with Path(receipt["output"]).open("rb") as f:
        for line in f:
            row = json.loads(line)
            part = expected.pop(row["request_id"], None)
            need(part is not None and row["index"] == part["order_row"]
                 and all(part[k] == row[k] for k in ("language","pcm_sha256","samples")),
                 "mismatched or duplicate segment")
            ok = (row["ok"] is True and row["eos"] is True and row["error"] is None
                  and isinstance(row["text"],str) and row["text"].strip()
                  and isinstance(row["tokens"],list) and row["tokens"])
            result = (dict(status="complete", text=row["text"], eos=True, token_count=len(row["tokens"]))
                      if ok else dict(status="failed", error=row["error"] or "empty or incomplete result"))
            results.append((part, result))
    need(not expected, "missing segment")
    complete = all(r["status"] == "complete" for _, r in results)
    need(receipt["state"] == ("complete" if complete else "incomplete"), "inconsistent order receipt")
    for part, result in results:
        part.update(result)


def summarize(source, parts, plan):
    if not parts:
        return
    counts = Counter(p["status"] for p in parts)
    source.update(segments=len(parts), segment_counts=dict(counts),
                  flat_samples=sum(p["samples"] for p in parts if p["status"]=="flat"))
    if counts["failed"] or counts["not_submitted"]:
        source.update(status="failed", error="inspect segments.jsonl", text=None)
    elif counts["flat"] == len(parts):
        source.update(status="flat", text="")
    elif plan:
        source.update(status="planned", text=None)
    else:
        # Same language grouping as Whisper's split_to_word_tokens. Preserve
        # repetitions even when adjacent windows have the same decoded text.
        sep = "" if source["language"] in {"zh","ja","th","lo","my","yue","km"} else " "
        source.update(status="complete", text=sep.join(p["text"].strip() for p in parts if p["status"]=="complete"))


@cache
def subtitle_renderer():
    return runpy.run_path(str(HERE.parent/"audio/subtitles.py"))["render_subtitles"]


def timed_result(source, parts, kind):
    """Expose only observed audio boundaries, including gaps in the original clock."""
    samples = source["samples"]
    if parts is None:  # A single verified HTTP clip, with no cuts.
        parts = [dict(status="complete", start_sample=0, end_sample=samples, text=source["text"])]

    def span(part):
        start, end = part["start_sample"], part["end_sample"]
        return dict(start=start/RATE, end=end/RATE, start_sample=start, end_sample=end)

    spoken = (p for p in parts if p["status"] == "complete")
    cues = (dict(span(p), id=i, text=p["text"]) for i,p in enumerate(spoken))
    if kind != "verbose_json":
        return subtitle_renderer()(cues,kind)
    result = dict(task="transcribe", language=source["language"], text=source["text"],
                  duration=samples/RATE, samples=samples, rate_hz=RATE, timestamp_basis="audio_slices",
                  segments=list(cues), flat_samples=source.get("flat_samples",0),
                  flat_intervals=[span(p) for p in parts if p["status"] == "flat"])
    if source.get("codec") in ("pcma","pcmu","s16le"):
        result.update(original_rate_hz=RATE//2, original_samples=samples//2)
    return result


def save_maps(root, sources, segments, plan, formats=()):
    """Keep the source clock on disk even if the host dies during inference."""
    for source,parts in zip(sources,segments,strict=True):
        summarize(source, parts, plan)
        if formats and source["status"] == "complete":
            try:
                rendered = {kind:timed_result(source,parts,kind) for kind in formats}
                (root/"subtitles").mkdir(exist_ok=True)
                paths = {kind:f"subtitles/{source['source']:06d}.{kind}" for kind in formats}
                for kind,path in paths.items():
                    staged = root/f".caption.{kind}.tmp"
                    staged.write_text(rendered[kind],encoding="utf-8")
                    staged.replace(root/path)
                source["subtitles"] = paths
            except (OSError, ValueError) as exc:
                source["subtitle_error"] = str(exc)
    for name,rows in (("sources",sources), ("segments",(p for pieces in segments for p in pieces))):
        staged = root/f".{name}.tmp"
        write_rows(staged,rows)
        staged.replace(root/f"{name}.jsonl")


def transcribe(tuning_dir, recordings, out, *, language=None, plan=False, window_seconds=None, max_order=200,
               pyav=False, max_wer_rise_pp=None, tail="auto", dhi_teacher=None, launcher=None,
               require_resident=False, subtitles=None):
    """Prepare and transcribe in a new private directory. Return a transcript-free summary."""
    before = time.monotonic()
    need(subtitles in (None,"srt","vtt","both"), "choose srt, vtt or both")
    formats = ("srt","vtt") if subtitles == "both" else (subtitles,) if subtitles else ()
    tuning = Path(tuning_dir).expanduser().resolve(strict=True)
    choice = BATCH["selection"](tuning, max_wer_rise_pp)
    route = choice.winner["route"]
    short = route in BATCH["SHORT"]
    cap = 4 if short else 30
    seconds = cap if window_seconds is None else window_seconds
    need(type(seconds) is int and 2 <= seconds <= cap, f"expected 2 to {cap} seconds")
    need(type(max_order) is int and max_order > 0, "expected positive order size")
    default = language or (choice.prompts[0] if len(choice.prompts)==1 else None)
    files = list(inputs(recordings,default,pyav))
    need(files, "no recordings")
    root = Path(out).expanduser().resolve()
    need(not any(root.is_relative_to(p) for p in (choice.registered,choice.calibration)),
         "keep the output separate from the registered model and calibration")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    audio = root/"audio"
    audio.mkdir()
    sources, segments = [], []
    phone = LONG["TABLE"]["decoder"]()
    for i, item in enumerate(files,1):
        source = dict(source=i, path=str(item["path"]), request_id=item.get("request_id") or f"source-{i}",
                      language=item.get("language") or default)
        try:
            parts = prepare(item, source, audio, prompts=choice.prompts, pyav=pyav,
                            short=short, limit=seconds*RATE, phone=phone)
        except (OSError, ValueError, wave.Error) as exc:
            source.update(status="failed", error=str(exc), text=None)
            parts = []
        sources.append(source)
        segments.append(parts)
    all_parts = [p for pieces in segments for p in pieces]
    active = sorted((p for p in all_parts if p["status"]=="planned"), key=lambda p:-p["samples"])
    orders = []
    for start in range(0,len(active),max_order):
        group = active[start:start+max_order]
        index = len(orders)
        manifest = root/f"order-{index:03d}.jsonl"
        for j,p in enumerate(group):
            p.update(order_index=index,order_row=j)
        write_rows(manifest, ({k:p[k] for k in ("request_id","path","language","pcm_sha256")} for p in group))
        orders.append((manifest,group,BATCH["sha"](manifest)))
    save_maps(root,sources,segments,True)
    prepared = time.monotonic()
    issue, exit_receipt, submitted = None, None, 0
    shared = False
    if orders and not plan:
        opts = ["--out",str(root/"session"),"--tail",tail]
        if dhi_teacher is not None:
            opts += ["--dhi-teacher",str(dhi_teacher)]
        if max_wer_rise_pp is not None:
            opts += ["--max-wer-rise-pp",str(max_wer_rise_pp)]
        local = runpy.run_path(str(HERE/"local_orders.py"))
        client = local["attach"](tuning,choice,root/"session",tail,dhi_teacher)
        shared = client is not None
        current = []
        try:
            if not shared:
                need(not require_resident, "start api with the same tuning directory first")
                client = _Session(tuning, options=opts, launcher=launcher)
            with client:
                for path,current,pin in orders:
                    receipt = client.deliver(path)
                    need(client.session["model_id"] == choice.expect_id and client.session["route"] == route,
                         "wrong session owner or route")
                    reconcile(current,receipt,pin)
                    current = []
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            issue = str(exc)
            for p in current:
                p.update(status="failed", error=issue)
            for p in active:
                if p["status"]=="planned":
                    p.update(status="not_submitted", error="session stopped before this order")
        if client is not None:
            exit_receipt, submitted = client.exit, client.submitted
        save_maps(root,sources,segments,False,formats)
    counts = Counter(s["status"] for s in sources)
    subtitle_errors = sum("subtitle_error" in s for s in sources)
    code = 2 if issue else int(counts["failed"]>0 or subtitle_errors>0)
    report = dict(schema="ascendvox-long-batch-v1", model_id=choice.expect_id, route=route, plan=plan,
                  window_seconds=seconds, max_order=max_order, source_counts=dict(counts), sources=len(files),
                  segment_counts=dict(Counter(p["status"] for p in all_parts)), segments=len(all_parts),
                  cut_counts=dict(Counter(p["cut"] for p in all_parts)),
                  samples=sum(p["samples"] for p in all_parts), rate_hz=RATE,
                  flat_samples=sum(p["samples"] for p in all_parts if p["status"]=="flat"),
                  completed_samples=sum(p["samples"] for p in all_parts if p["status"]=="complete"),
                  orders=len(orders), reported_orders=submitted, resident_exit=exit_receipt,
                  shared_resident=shared,
                  preparation_s=prepared-before, wall_s=time.monotonic()-before,
                  quality_approved=False, notice=NOTICE, error=issue, exit_code=code)
    if formats:
        report["subtitles"] = dict(formats=list(formats),failed=subtitle_errors,
                                   files=sum(len(s.get("subtitles",{})) for s in sources))
    (root/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("tuning_dir")
    p.add_argument("recordings",nargs="+",help="WAV files, WAV directories or production CSVs")
    p.add_argument("--out",required=True,help="new private output directory")
    p.add_argument("--language",help="default registered language")
    p.add_argument("--plan",action="store_true",help="write the complete audio and order plan without launching Direct")
    p.add_argument("--subtitles",choices=("srt","vtt","both"),help="one cue per completed audio slice, per successful source")
    p.add_argument("--window-seconds",type=int,help="maximum seconds (defaults to 4 on short graphs, 30 otherwise)")
    p.add_argument("--max-order",type=int,default=200,help="maximum segments per order (200)")
    p.add_argument("--pyav",action="store_true",help="use an existing PyAV environment for other local formats")
    p.add_argument("--max-wer-rise-pp",type=float)
    p.add_argument("--tail",choices=("auto","exact","reuse"),default="auto")
    p.add_argument("--dhi-teacher",type=int,choices=(2,4,10,20))
    p.add_argument("--launcher",type=Path,help="local AscendVox start.sh")
    p.add_argument("--require-resident",action="store_true",help="only submit to the API already serving this tuning directory")
    args = p.parse_args(argv)
    try:
        report = transcribe(**vars(args))
    except (ValueError,KeyError,TypeError,OSError,csv.Error) as exc:
        p.error(str(exc))
    print(json.dumps(report,ensure_ascii=False,allow_nan=False))
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
