"""Prepare two local AMI EN2002a excerpts. No network, models or transcription."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import wave
from xml.etree import ElementTree
from zipfile import ZipFile

SOURCE = "https://groups.inf.ed.ac.uk/ami/"
WAV = "EN2002a.Mix-Headset.wav"
ZIP = "ami_public_manual_1.6.2.zip"
PINS = {
    WAV: "a15017d0d3c871866971ee178052a0ce3a7e44d6fbf89fc23dcab326511b65f5",
    ZIP: "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d",
}
URLS = {WAV: SOURCE + "AMICorpusMirror/amicorpus/EN2002a/audio/" + WAV,
        ZIP: SOURCE + "AMICorpusAnnotations/" + ZIP}
RATE = 16000
# Fixed in milliseconds before either recognizer ran. Interior boundaries
# are inside the longest annotation-free gaps near 45, 85 and 160 seconds.
EXCERPTS = ((0, 46913), (85615, 161710))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timeline(archive):
    """Read only the four word layers. The ZIP digest is checked before opening."""
    with ZipFile(archive) as z:
        for speaker in "ABCD":
            name = f"words/EN2002a.{speaker}.words.xml"
            item = z.getinfo(name)
            require(item.file_size < 1_000_000, "unexpected annotation size")
            xml = z.read(item)
            require(b"<!DOCTYPE" not in xml and b"<!ENTITY" not in xml, "unexpected XML declaration")
            for position, x in enumerate(ElementTree.fromstring(xml)):
                if x.tag == "disfmarker" or x.get("punc") == "true":
                    continue
                require(x.tag in ("w", "vocalsound", "gap"), "unexpected annotation type")
                a, b = (Decimal(x.attrib[k]) * RATE for k in ("starttime", "endtime"))
                require(0 <= a <= b and a == int(a) and b == int(b), "invalid alignment time")
                yield (int(a), speaker, position, int(b), x.tag, x.text, x.get("trunc") == "true")


def overlap(rows, begin, end):
    """Approximate lexical activity per speaker, counting simultaneous voices only once."""
    edges = defaultdict(Counter)
    for a, speaker, _, b, *_ in rows:
        edges[a][speaker] += 1
        edges[b][speaker] -= 1
    active, previous = Counter(), begin
    duration = Counter()
    for pos in sorted(set(edges) | {end}):
        duration[sum(v > 0 for v in active.values())] += pos - previous
        active.update(edges[pos])
        previous = pos
    return dict(samples_without_lexical_alignment=duration[0],
                simultaneous_lexical_samples=sum(v for k, v in duration.items() if k >= 2))


def reference(items, begin, end):
    """A gap marker is an annotation warning even when its duration is zero."""
    selected = []
    other = Counter()
    for row in items:
        a, _, _, b, event, text, _ = row
        if not (begin <= a < end or a < begin < b):
            continue
        require(event != "gap", "unscorable annotation gap")
        require(begin <= a <= b <= end, "cut intersects an annotated event")
        if event != "w":
            other[event] += 1
            continue
        require(text and text.strip(), "missing lexical reference")
        selected.append(row)
    selected.sort(key=lambda row: row[:3])
    require(selected, "no lexical data")
    metadata = dict(speakers=len({r[1] for r in selected}), lexical_elements=len(selected),
                    truncated_elements=sum(r[6] for r in selected), gap_markers=0,
                    nonlexical_sounds=other["vocalsound"], **overlap(selected, begin, end))
    return " ".join(r[5] for r in selected), metadata


def prepare(folder, output):
    paths = {name: folder / name for name in PINS}
    for name, p in paths.items():
        require(p.is_file() and not p.is_symlink() and digest(p) == PINS[name], "wrong source for " + name)
    items = list(timeline(paths[ZIP]))
    pairs = []
    for start_ms, end_ms in EXCERPTS:
        begin, end = start_ms * 16, end_ms * 16
        label, metadata = reference(items, begin, end)
        pairs.append((begin, end, label, metadata))
    require(not output.exists() and not output.is_symlink()
            and not output.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
            "use a new private directory outside the checkout")
    report = dict(attribution="AMI Consortium, AMI Meeting Corpus, EN2002a, manual annotations built by Jonathan Kilgour",
                  source=SOURCE + "corpus/", license="https://creativecommons.org/licenses/by/4.0/",
                  changes="Extracted continuous PCM excerpts and serialized manual words in onset order.",
                  annotations="Download 1.6.2, bundled 00README_MANUAL.txt reports 1.7",
                  alignment="automatic, not ground truth", urls=URLS, sha256=PINS, excerpts=[])
    output.mkdir(parents=True, mode=0o700)
    order, labels = [], []
    with wave.open(str(paths[WAV])) as audio:
        require((audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype())
                == (1, 2, RATE, "NONE"), "wrong source audio format")
        for i, (begin, end, label, meta) in enumerate(pairs):
            audio.setpos(begin)
            pcm = audio.readframes(end - begin)
            require(len(pcm) == 2 * (end - begin), "short read")
            rid = f"ami-{i}"
            name = rid + ".wav"
            with wave.open(str(output / name), "wb") as out:
                out.setparams((1, 2, RATE, 0, "NONE", "NONE"))
                out.writeframes(pcm)
            order.append(dict(request_id=rid, language="en", path=name))
            labels.append(dict(request_id=rid, language="en", cluster="EN2002a", reference=label))
            report["excerpts"].append(dict(start_sample=begin, end_sample=end, **meta,
                                           pcm_sha256=hashlib.sha256(pcm).hexdigest()))
    for name, p in paths.items():
        require(digest(p) == PINS[name], "source changed during extraction")
    for name, payload in (("order.jsonl", order), ("refs.jsonl", labels)):
        path = output / name
        with path.open("x", encoding="utf8") as stream:
            for row in payload:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        report[name] = digest(path)
    with (output / "provenance.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help=f"local directory with {ZIP} and {WAV}")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
