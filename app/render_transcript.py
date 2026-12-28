"""Render a new set of caption files from an existing local AscendVox transcript."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import tempfile
import json
import math
import os
from pathlib import Path

from model_shape import canonical, digest, require
from core.paths import external_output
from transcribe_file import _publish
from transcript_json import read_captions
from audio.display import BACKEND, VERSION, VARIANTS, display_segments
from audio.subtitles import iter_subtitles


def _write_report(out, report, views):
    """Keep the original sorted canonical document without collecting segments."""
    out.write(b"{")
    for i, key in enumerate(sorted([*report, "segments"])):
        if i:
            out.write(b",")
        out.write(canonical(key)+b":")
        if key != "segments":
            out.write(canonical(report[key]))
            continue
        out.write(b"[")
        views.seek(0)
        for j, line in enumerate(views):
            if j:
                out.write(b",")
            out.write(line.rstrip(b"\n"))
        out.write(b"]")
    out.write(b"}\n")


def render(source, output, variant, subtitles):
    require(source.is_file() and not source.is_symlink(), "expected a regular transcript JSON file")
    require(variant in VARIANTS and subtitles in ("none","srt","vtt","both"), "invalid display format")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output = external_output(output)
    pin = digest(source)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ExitStack() as stack:
        def staging():
            return stack.enter_context(tempfile.NamedTemporaryFile(dir=output.parent))
        raw = stack.enter_context(tempfile.TemporaryFile(dir=output.parent))
        model, info = read_captions(source, raw)
        duration = info.get("duration")
        require(type(duration) in (int,float) and math.isfinite(duration) and duration >= 0,
                "invalid audio duration")
        require(info.get("language") is None or type(info["language"]) is str, "invalid transcript language")
        rows = display_segments(map(json.loads, raw), variant=variant, language=info.get("language"))
        views = stack.enter_context(tempfile.TemporaryFile(dir=output.parent))
        text = staging()
        previous = count = converted = changed = 0
        for row in rows:
            a, b = row["start"], row["end"]
            require(type(a) in (int,float) and type(b) in (int,float) and previous <= a < b <= duration+1e-6
                    and row["text"].strip(), "invalid caption timeline or empty text")
            require(row["language"] is None or type(row["language"]) is str, "invalid caption language")
            previous = b
            count += 1
            changed += row["changed"]
            converted += row["language"] in ("zh","yue") and variant != "original"
            views.write(canonical(row)+b"\n")
            text.write((row["text"]+"\n").encode("utf-8"))
        raw.close()
        kinds = ("srt","vtt") if subtitles=="both" else () if subtitles=="none" else (subtitles,)
        pending = {"display.txt":text}
        for fmt in kinds:
            views.seek(0)
            dst = staging()
            for part in iter_subtitles(map(json.loads, views), fmt):
                dst.write(part.encode("utf-8"))
            pending["display."+fmt] = dst
        files = {}
        for name, dst in pending.items():
            dst.flush()
            files[name] = digest(Path(dst.name))
        report = dict(source_sha256=pin, model_id=model, variant=variant,
                      renderer=f"{BACKEND}=={VERSION}" if converted else "original",
                      segment_count=count, converted=converted, changed=changed, files=files)
        metadata = staging()
        _write_report(metadata, report, views)
        require(source.is_file() and not source.is_symlink() and digest(source)==pin,
                "raw transcript changed during rendering")
        output.mkdir(mode=0o700, exist_ok=False)
        for name, dst in pending.items():
            _publish(dst, output/name)
        _publish(metadata, output/"display.json")
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="asr.py render",description=__doc__,allow_abbrev=False)
    parser.add_argument("--transcript",type=Path,required=True)
    parser.add_argument("--variant",choices=VARIANTS,default="original")
    parser.add_argument("--subtitles",choices=["srt","vtt","both","none"],default="both")
    parser.add_argument("--run",type=Path,required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        report = render(args.transcript,args.run,args.variant,args.subtitles)
    except (OSError,ValueError,OverflowError,RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(report,sort_keys=True))
    return 0
