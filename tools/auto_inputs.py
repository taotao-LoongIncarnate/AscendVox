"""Make disjoint Direct orders from WAV folders or a customer CSV. No SDK dependencies."""
import csv
from itertools import zip_longest
from io import StringIO
import json
from pathlib import Path
import runpy
import statistics
import wave


TABLE = runpy.run_path(str(Path(__file__).with_name("voice_table.py")))
need, RATE = TABLE["need"], TABLE["RATE"]


def wav_samples(path):
    need(path.stat().st_size <= 8 << 20, "use clips up to 30 s, or use transcribe for long files")
    data, codec = TABLE["unpack_wav"](path.read_bytes())
    return len(data) // 2 if codec == "pcm16k" else len(data) if codec == "s16le" else 2 * len(data)


def reserve(files, lengths, workload, prefer_native, join_short=False):
    """Only split unlabelled directories without an explicit partition. Never slice a clip."""
    short = [p for p in files if 2*RATE <= lengths[p] <= 4*RATE]
    long = [p for p in files if lengths[p] > 4*RATE]
    live = workload == "live" or (workload == "auto" and len(short) == len(files))
    need(not live or short, "no 2–4 s live clips. Choose batch, or prepare independent short samples")
    fit = set(files).difference(short) if live else set()
    if prefer_native and len(short) >= 16 and len(long) >= 20:
        startup = set(short[:16] + long[:20])
        remaining = [p for p in files if p not in startup]
        # For a live order leave as many 2–4 s clips as possible in evaluation.
        if live:
            remaining.sort(key=lambda p: p not in fit)
        startup.update(remaining[:8])
        if len(startup) == 44 and len(set(files) - (fit | startup)) >= (4 if live else 10):
            return fit | startup
    if join_short and prefer_native and live and len(short) >= 68:
        # At most 24 intact clips plus 20 triples. Keep live evaluation disjoint.
        return fit | set(short[:min(84,len(short)-4)])
    if (live or len(short) == len(files)) and len(short) >= 12 and sum(RATE <= lengths[p] <= 4*RATE for p in fit) < 4:
        fit.update(short[:4])
    return fit


def folder_rows(source, workload, prefer_native, language, join_short=False):
    """Unlabelled WAV folders may use test/ and fit/, each optionally split by language."""
    files, ignored = [], 0
    for path in sorted(source.rglob("*")):
        need(not path.is_symlink(), "use ordinary files and folders without symbolic links")
        if path.is_dir() or path.name.startswith("."):
            continue
        if path.is_file() and (path.suffix.lower() in {".txt", ".md", ".json", ".jsonl"}
                               or path.name.upper() in {"LICENSE", "README"}):
            ignored += 1
            continue
        need(path.is_file() and path.suffix.lower() == ".wav",
             "use a folder of WAV clips, or supply a CSV for telephone codecs")
        files.append(path.relative_to(source))
    need(files, "no WAV files found")
    explicit = any(p.parts[0] in ("fit", "test") for p in files)
    if explicit:
        fit = {p for p in files if p.parts[0] == "fit"}
    else:
        lengths = {p: wav_samples(source / p) for p in files}
        fit = reserve(files, lengths, workload, prefer_native, join_short)
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["path", "language", "role"])
    for p in files:
        parts = p.parts[1:] if p.parts[0] in ("fit", "test") else p.parts
        folder = parts[0] if len(parts) > 1 else ""
        prompt = TABLE["folder_language"](p, language or folder)
        need(prompt, "use --language, language folders, or a CSV with a language column")
        writer.writerow([p.as_posix(), prompt, "fit" if p in fit else "test"])
    buffer.seek(0)
    return buffer, "explicit" if explicit else "automatic", ignored


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def describe(root, name):
    for item in rows(root / name):
        with wave.open(str(root / item["path"]), "rb") as f:
            samples = f.getnframes()
            pcm = f.readframes(samples)
        yield item, samples, pcm == pcm[:2] * samples


def native_representatives(root):
    """Choose the four acoustic teachers without changing language or prefix length.

    RC3 round-robins the languages and consumes the first twenty long clips.
    It uses 1, 2, 3, 4 s cyclically for decoder calibration, and the first
    four of those prefixes for fitting encoder positions. Swap only within
    an identical language and duration slot. Never read test audio or labels.
    """
    features = runpy.run_path(str(Path(__file__).with_name("tune_short.py")))["acoustic_features"]
    rows = []
    by_lang = {}
    for item,n,constant in describe(root,"calibration.jsonl"):
        if not constant and n>4*RATE:
            by_lang.setdefault(item["language"],[]).append(len(rows))
        rows.append(item)
    ordered = [i for block in zip_longest(*(by_lang[k] for k in sorted(by_lang)))
               for i in block if i is not None][:20]
    need(len(ordered)==20,"need twenty long calibration clips")
    chosen = []
    for j in range(4):
        first = ordered[j]
        batch = {}
        for index in ordered[j::4]:
            if rows[index]["language"]!=rows[first]["language"]:
                continue
            with wave.open(str(root/rows[index]["path"]),"rb") as f:
                vector = features(f.readframes((j+1)*RATE))
            if vector:
                batch[index] = vector[1:]
        best = first
        if batch:
            columns = list(zip(*batch.values()))
            centers = [statistics.median(values) for values in columns]
            scales = [max(.0001,statistics.median(abs(x-y) for x in xs))
                      for xs,y in zip(columns,centers)]
            def distance(index):
                return sum(min(4,abs(x-y)/z) for x,y,z in zip(batch[index],centers,scales))
            best = min(batch,key=distance)
        chosen.append(ordered.index(best))
        rows[first],rows[best] = rows[best],rows[first]
    target = root/"fit-native.jsonl"
    with target.open("x",encoding="utf-8") as stream:
        for item in rows:
            TABLE["emit"](stream,item)
    return target, chosen


def prepare(source, root, *, workload, language, prefer_native, prompts=None, from_long=False, pyav=False, join_short=False):
    """Return only counts and language codes. Keep PCM paths and text in the private run."""
    source = source.resolve()
    segmentation = None
    if from_long:
        dest = root.parent/"segments"
        tool = runpy.run_path(str(Path(__file__).with_name("long_samples.py")))
        segmentation = tool["prepare"](source, dest, language=language, pyav=pyav)
        source = dest/"samples.csv"
    generated, partition, ignored = None, "csv", 0
    if source.is_dir():
        generated, partition, ignored = folder_rows(source, workload, prefer_native, language, join_short)
        source = source / "in-memory.csv"
    else:
        need(source.is_file(), "supply a local WAV folder or CSV")
    summary = TABLE["prepare"](source, root, "optimize", default_language=language, rows=generated)
    if segmentation:
        summary["segmentation"] = segmentation
        partition = "source_groups"
    test = list(describe(root, "order.jsonl"))
    fit = list(describe(root, "calibration.jsonl")) if summary["fit"] else []
    languages = sorted({item["language"] for item, _, _ in test + fit})
    if prompts is not None:
        missing = sorted(set(languages) - set(prompts))
        need(not missing, "unavailable language prompts for this model: " + ", ".join(missing))
    lengths = [n for _, n, _ in test]
    live_ok = min(lengths) >= 2*RATE and max(lengths) <= 4*RATE
    need(workload != "live" or live_ok, "live test rows must be 2–4 s. Use batch or separate fit rows")
    mode = ("live" if live_ok else "batch") if workload == "auto" else workload
    usable = [(r, n) for r, n, constant in fit if not constant]
    native_warm = sum(2*RATE <= n <= 4*RATE for r, n in usable)
    native_long = sum(n > 4*RATE for r, n in usable)
    native_ready = len(usable) >= 44 and native_warm >= 16 and native_long >= 20
    short = [r for r, n in usable if RATE <= n <= 4*RATE]
    if len(short) >= 4:
        with (root/"fit-short.jsonl").open("x", encoding="utf-8") as f:
            for row in short:
                TABLE["emit"](f, row)
    return dict(summary, partition=partition, workload=mode, languages=languages, ignored_metadata_files=ignored,
                short_fit_count=len(short), native_warm=native_warm, native_long=native_long,
                native_fit_ready=native_ready, native_usable=len(usable),
                constant_fit_skipped=len(fit)-len(usable), short_fit_ready=len(short) >= 4,
                min_seconds=min(lengths)/RATE, max_seconds=max(lengths)/RATE)
