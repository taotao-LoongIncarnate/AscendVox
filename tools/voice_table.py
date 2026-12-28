#!/usr/bin/env python3
"""Prepare local Direct orders, short-window calibration and quality labels from UTF-8 CSV."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import struct
import sys
import tempfile
import wave


HERE = Path(__file__).resolve().parent
SCORE = runpy.run_path(str(HERE / "regional_score.py"))
REQUIRED = {"path", "language", "reference"}
OPTIONAL = {"codec", "role", "group", "speaker", "critical_phrases", "request_id"}
RATE = 16000


class Problem(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise Problem(message)


def folder_language(relative, default, prompts=()):
    """Resolve the first folder below an optional fit/test partition, never a filename."""
    parts = relative.parts
    if parts[0] in ("fit", "test"):
        parts = parts[1:]
    if len(parts) > 1:
        name = parts[0]
        if name in prompts or (name not in ("raw", "wav") and re.fullmatch("[a-z]{2,3}", name)):
            return name
    return default


def unpack_wav(blob):
    """Read the audio chunks only. Legacy INFO text need not be UTF-8."""
    need(blob[:4] == b"RIFF" and blob[8:12] == b"WAVE", "expected a RIFF WAVE file")
    limit = int.from_bytes(blob[4:8], "little") + 8
    need(12 <= limit <= len(blob), "truncated WAVE")
    pos, chunks = 12, {}
    while pos < limit:
        need(pos + 8 <= limit, "incomplete WAVE chunk header")
        tag, n = struct.unpack_from("<4sI", blob, pos)
        pos += 8
        need(pos + n <= limit, "truncated WAVE chunk")
        if tag in (b"fmt ", b"data"):
            need(tag not in chunks, "expected one WAVE format and one data chunk")
            chunks[tag] = blob[pos:pos+n]
        pos += n + (n % 2)
    fmt = chunks.get(b"fmt ", b"")
    need(len(fmt) >= 16 and chunks.get(b"data"), "missing WAVE format or samples")
    code, channels, rate, _, width, bits = struct.unpack_from("<HHIIHH", fmt)
    need(channels == 1, "split channels before import")
    if code == 65534:
        need(len(fmt) >= 40 and fmt[16:20] == b"\x16\x00\x10\x00" and
             fmt[24:40] == bytes.fromhex("0100000000001000800000aa00389b71"),
             "expected PCM16 for WAVE extensible")
        code = 1
    if (code, width, bits) == (1, 2, 16) and rate in (8000, RATE):
        codec = "s16le" if rate == 8000 else "pcm16k"
    else:
        need(code in (6, 7) and (rate, width, bits) == (8000, 1, 8),
             "use 8/16 kHz mono PCM16 or 8 kHz G.711 A-law or mu-law")
        codec = "pcma" if code == 6 else "pcmu"
    return chunks[b"data"], codec


def decoder():
    for root in (HERE.parent, HERE.parent / "app", HERE):
        file = root / "audio" / "_phone_decoder.py"
        if not file.is_file():  # Legacy standalone host kits.
            file = root / "audio" / "telephony.py"
        if file.is_file():
            return runpy.run_path(str(file))["PhoneDecoder"]
    raise Problem("keep the supplied audio/telephony.py with this tool")


def audio(path, codec, phone):
    need(path.is_file() and path.stat().st_size <= 8 << 20, "use one local clip up to 8 MiB")
    data = path.read_bytes()
    if codec == "wav":
        data, codec = unpack_wav(data)
    else:
        need(codec in ("pcma", "pcmu", "s16le", "pcm16k"), "unknown codec")
        need(data[:4] not in (b"RIFF", b"RF64", b"RIFX"), "use wav for a WAVE container")
    width = 2 if codec in ("s16le", "pcm16k") else 1
    need(data and len(data) % width == 0, "empty or incomplete audio sample")
    if codec == "pcm16k":
        return data, codec, 0
    need(len(data) <= 30*8000*width, "split longer phone clips before import")
    adapter = phone(codec)
    size = 8000*width
    pcm = b"".join(adapter.feed(data[i:i+size], final=i+size >= len(data))
                   for i in range(0, len(data), size))
    return pcm, codec, adapter.clipped


def emit(fp, row):
    fp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def build(csv_path, root, purpose, pair_by_speaker, *, default_language=None, rows=None):
    phone = decoder()
    counts, codecs, samples = Counter(), Counter(), Counter()
    speakers, identifiers, seen = {}, set(), {}
    missing_speakers = clipped = 0
    line = 1
    (root / "audio").mkdir(mode=0o700)
    optimizing = purpose == "optimize"
    labelled = 0
    custom_groups = {}
    stream = csv_path.open("r", encoding="utf-8-sig", newline="") if rows is None else nullcontext(rows)
    with stream as f, \
         (root / "order.jsonl").open("x", encoding="utf-8") as jobs, \
         (root / "paired.jsonl").open("x", encoding="utf-8") as paired, \
         (root / "labels.jsonl").open("x", encoding="utf-8") as labels, \
         (root / "calibration.jsonl").open("x", encoding="utf-8") as fit:
        table = csv.DictReader(f, strict=True)
        names = table.fieldnames or []
        required = {"path"} if optimizing else REQUIRED
        need(required <= set(names) <= REQUIRED | OPTIONAL and len(names) == len(set(names)),
             "use path,language,reference and only the optional columns listed in --help")
        source = csv_path.parent
        for i, row in enumerate(table, 1):
            line = table.line_num
            try:
                need(None not in row and None not in row.values(), "wrong number of CSV fields")
                row = {k:v.strip() for k,v in row.items()}
                role = row.get("role") or "test"
                need(role == "test" or (purpose in ("short","optimize") and role == "fit"), "invalid role for this purpose")
                speaker = row.get("speaker")
                if speaker:
                    need(speakers.setdefault(speaker, role) == role, "speaker shared by fit and test")
                else:
                    missing_speakers += 1
                language = row.get("language") or default_language or ""
                need(re.fullmatch("[a-z][a-z0-9_-]{0,15}", language) and language != "auto",
                     "give a language prompt supported by your model")
                name = row.get("request_id") or f"clip-{i:06d}"
                need(name not in identifiers and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", name),
                     "use unique request IDs with letters, numbers, dot, hyphen or underscore")
                identifiers.add(name)
                filename = Path(row["path"])
                path = (source / filename).resolve()
                need(not filename.is_absolute() and path.is_relative_to(source), "use a relative path under the CSV folder")
                pcm, codec, peaks = audio(path, row.get("codec") or "wav", phone)
                n = len(pcm)//2
                if purpose == "short":
                    need((1 if role == "fit" else 2)*RATE <= n <= 4*RATE,
                         "short test clips must last 2–4 seconds, fit clips 1–4 seconds")
                else:
                    need(1 <= n <= 30*RATE, "use a nonempty clip up to 30 seconds for files")
                pin = hashlib.sha256(pcm).hexdigest()
                need(pin not in seen, f"duplicate audio from CSV line {seen.get(pin)}")
                seen[pin] = line
                target = root / "audio" / f"{i:06d}.wav"
                with wave.open(str(target), "wb") as out:
                    out.setparams((1,2,RATE,0,"NONE","NONE"))
                    out.writeframes(pcm)
                entry = dict(request_id=name, language=language, path=target.relative_to(root).as_posix())
                emit(fit if role == "fit" else jobs, dict(**entry, pcm_sha256=pin))
                if role == "test":
                    emit(paired, entry)
                    if optimizing and row.get("group") and not row.get("reference"):
                        need(len(row["group"]) <= 96, "use a group up to 96 characters")
                        custom_groups[name] = row["group"]
                if role == "test" and (not optimizing or row.get("reference")):
                    group = row.get("group") or language
                    need(len(group) <= 96 and SCORE["words"](row["reference"]),
                         "use a group up to 96 characters and a nonempty reference")
                    ref = dict(request_id=name, language=language, pcm_sha256=pin, group=group,
                               reference=row["reference"])
                    if pair_by_speaker:
                        need(speaker, "supply a pseudonymous speaker ID for every test row")
                        ref["cluster"] = speaker
                    if row.get("critical_phrases"):
                        try:
                            ref["critical_phrases"] = json.loads(row["critical_phrases"])
                            SCORE["_phrases"](ref, line)
                        except (ValueError,RecursionError):
                            raise Problem("use a JSON array of critical phrases in reference order") from None
                    emit(labels, ref)
                    labelled += 1
                elif optimizing:
                    need(not row.get("critical_phrases"), "critical phrases require a test reference")
                counts[role] += 1
                samples[role] += n
                codecs[codec] += 1
                clipped += peaks
            except Problem as exc:
                raise Problem(f"CSV line {line}: {exc}") from None
            except (OSError,RuntimeError,ValueError) as exc:
                raise Problem(f"CSV line {line}: cannot import audio ({type(exc).__name__})") from None
    need(counts["test"], "include test recordings")
    need(optimizing or not counts["fit"] or counts["fit"] >= 4, "include at least four fit clips or none")
    if not counts["fit"]:
        (root / "calibration.jsonl").unlink()
    summary = dict(schema="ascendvox-voice-table-1", purpose=purpose, test=counts["test"],
                   fit=counts["fit"], test_samples=samples["test"], fit_samples=samples["fit"],
                   rate_hz=RATE, sources=dict(codecs), clipped_interpolated_samples=clipped,
                   speaker_ids=len(speakers), rows_without_speaker=missing_speakers,
                   pair_by_speaker=pair_by_speaker)
    if optimizing:
        need(labelled in (0, counts["test"]), "provide references for every test row or none")
        summary["labelled"] = bool(labelled)
        if not labelled:
            (root/"labels.jsonl").unlink()
            if custom_groups:
                with (root/"comparison-groups.json").open("x", encoding="utf-8") as out:
                    emit(out, custom_groups)
    with (root/"summary.json").open("x", encoding="utf-8") as out:
        emit(out, summary)
    return summary


def prepare(csv_path, destination, purpose="short", *, pair_by_speaker=False, default_language=None, rows=None):
    """Publish the prepared order after all rows have been read successfully."""
    need(purpose in ("short", "files", "optimize"), "use short, files or optimize")
    need(purpose == "optimize" or (default_language is None and rows is None),
         "supply a standalone CSV for validation")
    need(not destination.exists() and not destination.is_symlink(), "choose a fresh output directory")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".voice-", dir=destination.parent) as temp:
        root = Path(temp) / "prepared"
        root.mkdir(mode=0o700)
        result = build(csv_path.resolve(), root, purpose, pair_by_speaker,
                       default_language=default_language, rows=rows)
        root.rename(destination)
    return result


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--csv", type=Path, required=True, help="path,language,reference and optional " +
                   ", ".join(sorted(OPTIONAL)))
    p.add_argument("--out", type=Path, required=True, help="new private output folder")
    p.add_argument("--pair-by-speaker", action="store_true",
                   help="copy pseudonymous test speaker IDs into cluster labels for paired evaluation")
    p.add_argument("--purpose", choices=["short","files"], default="short",
                   help="short accepts fit clips 1–4 s and test clips 2–4 s. files accepts test clips up to 30 s")
    args = p.parse_args()
    try:
        print(json.dumps(prepare(args.csv, args.out, args.purpose, pair_by_speaker=args.pair_by_speaker)))
    except Problem as exc:
        print(exc, file=sys.stderr)
        return 2
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        print(f"Cannot prepare the CSV or output directory ({type(exc).__name__})", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
