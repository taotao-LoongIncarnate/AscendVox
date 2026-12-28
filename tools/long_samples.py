#!/usr/bin/env python3
"""Prepare unlabelled samples for local AscendVox optimize. 从长录音制备独立的拟合和选档样本。"""
import argparse
from array import array
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from functools import cache
import hashlib
import json
import math
import mmap
from operator import mul
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
import wave

TABLE = runpy.run_path(str(Path(__file__).with_name("voice_table.py")))
RATE = TABLE["RATE"]
STEP = RATE // 50  # 20 ms, in samples at the normalized rate
EXTRA = {".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".mp4", ".webm", ".amr"}


class InputError(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise InputError(message)


@dataclass
class Source:
    index: int
    path: Path
    name: str
    language: str
    codec: str
    speaker: str
    session: str
    role: str
    group: str
    units: list = field(default_factory=list)
    pin: str = ""
    samples: int = 0
    file_pin: str = ""
    decoded: str = ""


def sources(source, language, pyav):
    """Keep customer IDs and any whole-file transcripts out of derived tables."""
    directory = source.is_dir()
    base = source if directory else source.parent
    if directory:
        rows = []
        for p in sorted(base.rglob("*")):
            need(not p.is_symlink(), "remove linked inputs / 请移除链接文件")
            if p.is_dir() or p.name.startswith("."):
                continue
            suffix = p.suffix.lower()
            need(p.is_file() and (suffix == ".wav" or pyav and suffix in EXTRA),
                 "use a WAV folder, a CSV for raw audio, or enable --pyav / 请用 WAV 目录或 CSV")
            name = p.relative_to(base)
            role = name.parts[0] if name.parts[0] in ("fit", "test") else ""
            prompt = TABLE["folder_language"](name, language)
            rows.append(dict(path=name.as_posix(), role=role, language=prompt or ""))
    elif source.is_file() and (source.suffix.lower() == ".wav" or pyav and source.suffix.lower() in EXTRA):
        rows = [dict(path=source.name)]
    else:
        need(source.is_file() and source.suffix.lower() == ".csv", "provide a WAV directory or CSV")
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            fields = reader.fieldnames or []
            need({"path"} <= set(fields) <= TABLE["REQUIRED"] | TABLE["OPTIONAL"] | {"session"}
                 and len(fields) == len(set(fields)), "use a path column and documented CSV fields")
            rows = list(reader)
    out, discarded = [], 0
    for i, row in enumerate(rows, 1):
        need(None not in row and None not in row.values(), f"source {i}: malformed CSV")
        row = {k: v.strip() for k, v in row.items()}
        name = Path(row["path"])
        path = base/name
        need(not name.is_absolute() and path.is_file() and path == path.resolve()
             and path.is_relative_to(base), f"source {i}: use local relative paths without links")
        lang = row.get("language") or language or ""
        need(re.fullmatch("[a-z][a-z0-9_-]{0,15}", lang) and lang != "auto",
             f"source {i}: set --language or language in the CSV / 请提供语种")
        codec = row.get("codec") or ("wav" if path.suffix.lower() == ".wav" else "pyav")
        need(codec in ("wav", "pcma", "pcmu", "s16le", "pcm16k") or (pyav and codec == "pyav"),
             f"source {i}: declare raw codec or enable --pyav")
        role = row.get("role", "")
        need(role in ("", "fit", "test"), f"source {i}: use fit, test or blank")
        discarded += bool(row.get("reference") or row.get("critical_phrases"))
        out.append(Source(i, path, name.as_posix(), lang, codec, row.get("speaker", ""),
                          row.get("session", ""), role, row.get("group", "")))
    need(out, "no local recordings / 找不到录音")
    return out, discarded


# RC3 Direct's original ARM64 Python archive and its bundled PyAV 16.1 files.
DIRECT_ARM = "695d36892c88ef35c3c215dc7564d77e5bfaaccfae43e185828334ce8008adf6"
DIRECT_MEDIA = "16de9297c32067266ed0c05f94f0459646745b99d66e341e30ebf53daf411c19"


def media_digest(site):
    """Hash just the two PyAV subtrees pinned in the ARM64 offline payload."""
    digest = hashlib.sha256()
    for f in sorted((p for name in ("av", "av.libs") for p in (site/name).rglob("*")), key=str):
        need(not f.is_symlink(), "unexpected linked media file")
        if f.is_dir():
            continue
        with f.open("rb") as stream:
            digest.update(f.relative_to(site).as_posix().encode()+b"\0"+hashlib.file_digest(stream,"sha256").digest())
    return digest.hexdigest()


def direct_media(home):
    record = json.loads((home/"installs"/(DIRECT_ARM+".json")).read_bytes())
    folder = record["folder"]
    need(record["kit"] == DIRECT_ARM and re.fullmatch("[a-z0-9_-]+", folder), "invalid Direct install record")
    site = home/"versions"/folder/"opt/whisper/site"
    need(site.resolve() == site and media_digest(site) == DIRECT_MEDIA, "check the installed Direct media files")
    return site


@cache
def media_backend():
    """Use host PyAV if available. Otherwise reuse the installed ARM64 library without starting Direct."""
    try:
        import av
        return av
    except ImportError:
        pass
    home = Path(os.environ.get("ASCENDVOX_HOME",Path.home()/".local/share/ascendvox")).expanduser()
    try:
        if sys.version_info[:2] != (3,11):
            raise ImportError
        site = str(direct_media(home))
        old = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        sys.path.append(site)
        try:
            import av
            return av
        finally:
            sys.path.remove(site)
            sys.dont_write_bytecode = old
    except (OSError, ImportError, KeyError, TypeError, json.JSONDecodeError):
        raise InputError("Use Python 3.11 with Direct installed or an environment with PyAV / "
                         "请用已安装 Direct 的 Python 3.11 或带 PyAV 的 Python") from None


def media(path):
    """Decode the first local audio track, blocking external protocols."""
    av = media_backend()
    try:
        yield from decode_media(path, av)
    except av.FFmpegError:
        raise InputError("cannot decode the local audio track / 音轨损坏或格式不支持") from None


def decode_media(path, av):
    opts = {"protocol_whitelist": "pipe,fd",
            "format_whitelist": "wav,flac,ogg,mp3,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,aac,amr,opus"}
    with path.open("rb") as stream, av.open(stream, options=opts, metadata_errors="ignore") as container:
        need(container.streams.audio, "missing audio track")
        container.streams.audio[0].thread_count = 1
        converter = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        def convert(frame):
            for f in converter.resample(frame):
                yield bytes(memoryview(f.planes[0])[:2*f.samples])
        for frame in container.decode(audio=0):
            frame.pts = None
            yield from convert(frame)
        yield from convert(None)


def chunks(source, phone, pyav):
    """Normalize a whole call before cutting so the phone filter retains its history."""
    with source.path.open("rb") as stream:
        need(os.fstat(stream.fileno()).st_size, "empty audio")
        data = memoryview(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ))
    pin = hashlib.sha256(data).hexdigest()
    need(not source.file_pin or source.file_pin == pin, "input file changed between passes")
    source.file_pin = pin
    codec = source.codec
    if codec == "wav":
        try:
            data, codec = TABLE["unpack_wav"](data)
        except TABLE["Problem"] as exc:
            if not pyav:
                raise InputError(str(exc)) from None
            codec = "pyav"
    elif codec != "pyav":
        need(data[:4] not in (b"RIFF", b"RF64", b"RIFX"), "use codec wav for a WAV container")
    source.decoded = codec
    if codec == "pyav":
        yield from media(source.path)
        return
    width = 2 if codec in ("s16le", "pcm16k") else 1
    need(len(data) and len(data) % width == 0, "partial audio sample")
    decoder = None if codec == "pcm16k" else phone(codec)
    step = width * (RATE if decoder is None else 8000)
    for i in range(0, len(data), step):
        b = bytes(data[i:i+step])
        yield b if decoder is None else decoder.feed(b, final=i+step >= len(data))


def windows(levels):
    """Prefer low-energy boundaries. Leave original gaps intact and never pad or overlap."""
    if len(levels) < 100:
        return
    quantiles = sorted(levels)
    threshold = max(48, min(quantiles[len(levels)*9//10]//4, 3*quantiles[len(levels)//5]))
    active = array("I", [0])
    for level in levels:
        active.append(active[-1] + (level >= threshold))
    pos = cycle = 0
    while pos+100 <= len(levels):
        hot = pos
        while hot < len(levels) and levels[hot] < threshold:
            hot += 1
        if hot == len(levels):
            break
        start = min(max(pos, hot-6), len(levels)-100)
        target = (120, 160, 190, 140)[cycle % 4]
        last = min(len(levels), start+200)
        if last < len(levels) < last+100:
            last = len(levels)-100
        choices = [j for j in range(start+100, last+1)
                   if 3*(active[j]-active[start]) >= j-start]
        if not choices:
            pos = hot + 1
            continue
        def cost(end):
            edge = sum(levels[max(start,end-2):end+2])
            return (abs(end-start-target) + min(60, edge//max(1, threshold)), end)
        end = min(choices, key=cost)
        yield start, end, active[end]-active[start]
        pos, cycle = end, cycle+1


def energy(data, np):
    """20 ms standard deviations. Accumulate in signed 64-bit and round as integers."""
    if np is not None:
        x = np.frombuffer(data, dtype="<i2").reshape(-1, STEP).astype(np.int64)
        # STEP**2 * 32768**2 < 2**47 at the fixed 16 kHz clock.
        squares = STEP * (x*x).sum(axis=1) - x.sum(axis=1)**2
        for value in squares.tolist():
            yield math.isqrt(value)//STEP
        return
    for j in range(0,len(data),2*STEP):
        samples = array("h")
        samples.frombytes(data[j:j+2*STEP])
        if sys.byteorder == "big":
            samples.byteswap()
        yield math.isqrt(STEP*sum(map(mul, samples, samples))-sum(samples)**2)//STEP


def scan(source, phone, pyav, *, cache=None):
    try:
        import numpy as np
    except ImportError:
        np = None
    raw = hashlib.sha256()
    levels = array("H")
    left = b""
    for chunk in chunks(source, phone, pyav):
        if cache is not None and source.decoded != "pcm16k":
            cache.write(chunk)
        raw.update(chunk)
        source.samples += len(chunk)//2
        data = left + chunk
        n = len(data)//(2*STEP) * (2*STEP)
        # Standard deviation removes DC, including silent nonzero A-law frames.
        levels.extend(energy(memoryview(data)[:n],np))
        left = data[n:]
    source.pin = raw.hexdigest()
    source.units = list(windows(levels))
    return levels


def pairs(source):
    """A pair occupies two disjoint short candidates on the same recording clock."""
    units = source.units
    i = 0
    while i+1 < len(units):
        a, b = units[i:i+2]
        if 200 < b[1]-a[0] <= 1500 and b[0]-a[1] <= 50 and 4*(a[2]+b[2]) >= b[1]-a[0]:
            yield i
            i += 2
        else:
            i += 1


def partition(items, count):
    """Close speaker, session and complete PCM equivalences before choosing roles."""
    parent, seen, unique = {}, {}, {}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for x in items:
        parent[x.index] = x.index
        for kind in ("speaker", "session", "pin"):
            value = getattr(x, kind)
            if value:
                other = seen.setdefault((kind, value), x.index)
                parent[find(x.index)] = find(other)
        need(unique.setdefault(x.pin, x).language == x.language, "same audio assigned different languages")
    groups = defaultdict(list)
    for x in items:
        groups[find(x.index)].append(x)
    forced, free = {}, []
    for key, group in groups.items():
        roles = {x.role for x in group if x.role}
        need(len(roles) <= 1, "split conflict on a recording, session or speaker / 同一录音、会话或说话人跨组")
        if roles:
            forced[key] = roles.pop()
        else:
            free.append(key)
    sizes = defaultdict(Counter)
    for x in unique.values():
        sizes[find(x.index)].update(short=len(x.units), pairs=sum(1 for _ in pairs(x)))
    test = sum(sizes[k]["short"] for k in groups if forced.get(k) == "test")
    room = sum((sizes[k] for k in groups if forced.get(k) != "test"), Counter())
    # Reserve small independent groups first. Keep one source for testing even if
    # none can be spared for fitting. Explicit roles always win.
    for key in sorted(free, key=lambda k: (sizes[k]["pairs"], sizes[k]["short"], k)):
        remaining = room - sizes[key]
        native = room["pairs"] >= 20 and room["short"] >= 64
        retain = (remaining["pairs"] >= 20 and remaining["short"] >= 64 if native
                  else remaining["short"] >= 4)
        if not test or (test < count and (retain or room["short"] < 4)):
            forced[key] = "test"
            test += sizes[key]["short"]
            room = remaining
        else:
            forced[key] = "fit"
    for x in items:
        x.role = forced[find(x.index)]
    return list(unique.values()), len({find(x.index) for x in items if x.units})


def balanced(options, count):
    """Round-robin sources, then spread each source's quota over its timeline."""
    slots = []
    for i in range(max(map(len, options.values()), default=0)):
        for key, spans in options.items():
            if len(slots) >= count:
                break
            if i < len(spans):
                slots.append((key, i))
        if len(slots) >= count:
            break
    quota = Counter(key for key, _ in slots)
    for key, i in slots:
        seq = options[key]
        yield key, seq[(2*i+1)*len(seq)//(2*quota[key])]


def choose(items, count):
    train = {x.index:x for x in items if x.role == "fit"}
    available = sum(len(x.units) for x in train.values())
    pair_pool = {k:list(pairs(x)) for k, x in train.items()}
    # Merge whole adjacent pairs to vary long durations. Keep at least 20 long
    # and 24 short candidates whenever the initial partition can supply them.
    total = sum(map(len, pair_pool.values()))
    extra = max(0, min(total-20, (available-64)//2))
    pool = defaultdict(list)
    for k, seq in pair_pool.items():
        units, pos = train[k].units, 0
        allowance = round(extra*len(seq)/total) if total else 0
        total -= len(seq)
        while pos < len(seq):
            i, limit = seq[pos], (1, 4, 2, 3)[len(pool[k]) % 4]
            pos += 1
            end = i+2
            while allowance and pos < len(seq) and seq[pos] == end and end-i < 2*limit:
                if units[end][0]-units[end-1][1] > 50 or units[end+1][1]-units[i][0] > 1500:
                    break
                end += 2
                pos += 1
                allowance -= 1
                extra -= 1
            pool[k].append((i,end))
    limit = min(20, max(0, (available-4)//2))
    extended = [(k,i,j) for k,(i,j) in balanced(pool, limit)]
    used = {(k, n) for k, i, j in extended for n in range(i,j)}
    short = {k:[i for i in range(len(x.units)) if (k,i) not in used] for k, x in train.items()}
    tests = {x.index:range(len(x.units)) for x in items if x.role == "test"}
    return ([(k, i, i+1) for k, i in balanced(short, 24)] + extended
            + [(k, i, i+1) for k, i in balanced(tests, count)])


def extract(x, spans, phone, pyav):
    """Second pass stores only the chosen windows. Bind them to the original scan."""
    offset, digest = 0, hashlib.sha256()
    targets = iter(sorted(spans))
    target = next(targets, None)
    buf = bytearray()
    for chunk in chunks(x, phone, pyav):
        digest.update(chunk)
        while target and target[0] < offset+len(chunk):
            start, end, index, active = target
            buf.extend(chunk[max(0,start-offset):end-offset])
            if end > offset+len(chunk):
                break
            need(len(buf) == end-start, "recording length changed")
            yield index, start//2, end//2, active, bytes(buf)
            buf.clear()
            target = next(targets, None)
        offset += len(chunk)
    need(not target and digest.hexdigest() == x.pin, "audio changed during sample preparation")


def write(root, items, selected, phone, pyav):
    audio = root/"audio"
    audio.mkdir(mode=0o700)
    by_id = {x.index:x for x in items}
    spans, rows, seen = defaultdict(list), {}, set()
    for index, (key, i, j) in enumerate(selected, 1):
        parts = by_id[key].units[i:j]
        spans[key].append((2*STEP*parts[0][0], 2*STEP*parts[-1][1], index, sum(p[2] for p in parts)))
    aliases = {"session":{}, "speaker":{}}
    def alias(x, key):
        v = getattr(x, key)
        return aliases[key].setdefault(v, f"{key}-{len(aliases[key])+1}") if v else ""
    with (root/"sources.jsonl").open("x", encoding="utf-8") as log:
        for x in items:
            TABLE["emit"](log, dict(source=x.index, path=x.name, language=x.language, codec=x.decoded,
                                    role=x.role, speaker=alias(x,"speaker"), session=alias(x,"session"),
                                    source_sha256=x.file_pin, pcm_sha256=x.pin, samples=x.samples, rate_hz=RATE,
                                    candidates=len(x.units)))
    for key, cuts in spans.items():
        x = by_id[key]
        for idx, begin, end, active, pcm in extract(x, cuts, phone, pyav):
            digest = hashlib.sha256(pcm).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            rid = f"sample-{idx:06d}"
            path = audio/(rid+".wav")
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, RATE, 0, "NONE", "NONE"))
                f.writeframes(pcm)
            row = dict(request_id=rid, path=path.relative_to(root).as_posix(), language=x.language,
                       role=x.role, group=x.group, speaker=alias(x,"speaker"), reference="")
            trace = dict(request_id=rid, path=row["path"], role=x.role, source=x.index, rate_hz=RATE,
                         start_sample=begin, end_sample=end, start_s=begin/RATE, end_s=end/RATE,
                         pcm_sha256=digest, active_fraction=round(active*STEP/(end-begin), 4))
            if x.decoded != "pyav":
                scale = 1 if x.decoded == "pcm16k" else 2
                trace.update(original_rate_hz=RATE//scale, original_start=begin//scale, original_end=end//scale)
            rows[idx] = (row, trace)
    need(any(row["role"] == "test" for row, _ in rows.values()),
         "need independent active test audio (2–4 s) / 需要独立、非静音的测试录音")
    ordered = [rows[i] for i in sorted(rows)]
    with (root/"samples.csv").open("x", encoding="utf-8", newline="") as f, \
         (root/"segments.jsonl").open("x", encoding="utf-8") as log:
        writer = csv.DictWriter(f, fieldnames=list(ordered[0][0]))
        writer.writeheader()
        for row, trace in ordered:
            writer.writerow(row)
            TABLE["emit"](log, trace)
    return [trace for _, trace in ordered]


def prepare(source, destination, *, language=None, test_count=32, pyav=False):
    """Publish a new private samples.csv and local timeline receipts together."""
    source, destination = Path(source).expanduser(), Path(destination).expanduser().absolute()
    need(not source.is_symlink(), "provide the original directory or CSV")
    source = source.resolve(strict=True)
    need(not destination.exists() and not destination.is_symlink()
         and not destination.resolve().is_relative_to(source), "choose a new output outside input audio")
    need(type(test_count) is int and test_count >= 1, "choose a positive test count")
    items, discarded = sources(source, language, pyav)
    phone = TABLE["decoder"]()
    for x in items:
        try:
            scan(x, phone, pyav)
        except InputError as exc:
            raise InputError(f"source {x.index}: {exc}") from None
        except (ValueError, OSError, EOFError) as exc:
            raise ValueError(f"source {x.index}: check format, codec and audio data ({type(exc).__name__})") from None
    unique, groups = partition(items, test_count)
    chosen = choose(unique, test_count)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".samples-", dir=destination.parent) as tmp:
        root = Path(tmp)/"prepared"
        root.mkdir(mode=0o700)
        rows = write(root, items, chosen, phone, pyav)
        test = sum(r["role"] == "test" for r in rows)
        short = sum(r["role"] == "fit" and r["end_sample"]-r["start_sample"] <= 4*RATE for r in rows)
        long = len(rows)-test-short
        ready = short >= 16 and long >= 20 and short+long >= 44
        notes = []
        if groups < 2:
            notes.append("one independent source group; test only / 只有一个独立来源组，仅能测试")
        if not ready:
            notes.append("insufficient independent fit audio for native 44 / 独立拟合样本不足 44 条")
        if short < 4:
            notes.append("insufficient audio to fit short positions / 短窗拟合需另外四条录音")
        if test < 10:
            notes.append("native batch requires 10 test clips / 原生批量需至少 10 条测试录音")
        if not all(x.speaker for x in items):
            notes.append("speaker separation unverified / 缺少完整说话人信息")
        report = dict(schema="ascendvox-long-samples-1", source_files=len(items),
                      unique_files=len(unique), independent_groups=groups,
                      test_sources=len({r["source"] for r in rows if r["role"] == "test"}),
                      fit_sources=len({r["source"] for r in rows if r["role"] == "fit"}),
                      unusable_sources=sum(not x.units for x in items), discarded_whole_labels=discarded,
                      duplicate_clips=len(chosen)-len(rows), test=test, fit=short+long, short_fit=short,
                      long_fit=long, short_fit_ready=short >= 4, native_fit_ready=ready,
                      speaker_info_complete=all(x.speaker for x in items),
                      session_info_complete=all(x.session for x in items),
                      quality_basis="output_comparison_only", notes=notes)
        with (root/"summary.json").open("x", encoding="utf-8") as out:
            TABLE["emit"](out, report)
        root.rename(destination)
    return report


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("source", type=Path, help="local WAV file, WAV folder or UTF-8 source CSV")
    parser.add_argument("--out", type=Path, required=True, help="new private directory for samples.csv")
    parser.add_argument("--language", help="default language prompt, e.g. en")
    parser.add_argument("--test-count", type=int, default=32, help="maximum short test rows (default 32)")
    parser.add_argument("--pyav", action="store_true", help="enable other formats via host PyAV or installed Direct media")
    a = parser.parse_args(argv)
    try:
        result = prepare(a.source, a.out, language=a.language, test_count=a.test_count, pyav=a.pyav)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except ValueError as exc:
        print("Cannot prepare samples / 取样未完成", exc, file=sys.stderr)
    except (OSError, EOFError, csv.Error, wave.Error, RuntimeError) as exc:
        print(f"Check input and output files ({type(exc).__name__})", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
