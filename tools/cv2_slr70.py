"""Pair 31 Nigerian English transcripts with their OpenSLR 70 listening controls.

The references stay on the evaluation host. The synthesis voice is provided
by the operator and is independent of the speakers in this corpus.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen
import wave
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_listen as files
from tools.cv2_paired import write_pairs
from tools.cv2_west_africa import SLR70, SLR_PINS, _lines, choose, source

# Byte lengths, central directory lengths and central directory SHA-256.
ARCHIVES = {
    "female": (759856787, 194458, "bdec86e656e6f7c8845d8bccf0ab2a45f2d0add7740f11cbd99b1c82fd822177"),
    "male": (454098409, 125013, "aba168bf26a831a799bc76302fb2da397adca9cbf6d2aeecba83db0ec2bdc830"),
}
AUDIO_SET = "347b953dc943f6591af2fcde2d3e8c4535a816623ba422ca251e1e50a49cf651"


def select(rows):
    """One utterance per archive and source prefix. Prefixes are not identities."""
    groups = defaultdict(list)
    for name, text in rows:
        if 6 <= len(text.split()) <= 17:
            groups[name.rsplit("_", 1)[0]].append((name, text))
    return [choose(group, "ng-en", 1111, 1)[0] for _, group in sorted(groups.items())]


def _range(archive, size, start, stop):
    if not 0 <= start < stop <= size or stop - start > 5 << 20:
        raise ValueError("unexpected archive entry")
    span = f"{start}-{stop-1}"
    for base in reversed(SLR70):
        request = Request(base + archive, headers={"Range": "bytes=" + span})
        try:
            with urlopen(request, timeout=30) as response:
                if response.status == 206 and response.headers.get("Content-Range") == f"bytes {span}/{size}":
                    data = response.read(stop - start + 1)
                    if len(data) == stop - start:
                        return data
        except (URLError, OSError):
            continue
    raise ValueError("cannot fetch selected OpenSLR archive segment")


def _fetch(folder, group, wanted):
    # Fetch the directory and just the selected members. ZIP offsets remain
    # valid in the sparse file. ZipFile checks local headers and entry CRCs.
    size, length, pin = ARCHIVES[group]
    archive = f"en_ng_{group}.zip"
    tail = _range(archive, size, size-length, size)
    if sha256(tail).hexdigest() != pin:
        raise ValueError("changed SLR70 directory")
    with tempfile.TemporaryFile() as scratch:
        scratch.seek(size - length)
        scratch.write(tail)
        scratch.flush()
        with zipfile.ZipFile(scratch) as z:
            members = z.infolist()
            end = z.start_dir
            for entry in reversed(members):
                start = entry.header_offset
                if entry.filename in wanted:
                    if entry.file_size > 5 << 20:
                        raise ValueError("unexpected SLR70 WAV size")
                    scratch.seek(start)
                    scratch.write(_range(archive, size, start, end))
                    scratch.flush()
                    data = z.read(entry)
                    with (folder / entry.filename).open("xb") as out:
                        out.write(data)
                end = start


def export(cache, output, voice, *, fetch=False):
    cache = files.external(cache)
    if fetch:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    picks = select(source(cache, "ng-en", fetch))
    if fetch:
        for group in ARCHIVES:
            prefix = "ng" + group[0] + "_"
            wanted = {key+".wav" for key, _ in picks
                      if key.startswith(prefix) and not (cache / (key+".wav")).exists()}
            if wanted:
                _fetch(cache, group, wanted)
    audio = [files.read(cache / (key+".wav"), 5 << 20) for key, _ in picks]
    if sha256(b"".join(sha256(data).digest() for data in audio)).hexdigest() != AUDIO_SET:
        raise ValueError("unexpected SLR70 audio set")
    receipt = dict(schema="cv2-slr70-v1", title="OpenSLR SLR70, Google i18n Nigerian English",
                   url="https://openslr.org/70/", license="https://creativecommons.org/licenses/by-sa/4.0/",
                   source_indices=SLR_PINS, source_audio_set_sha256=AUDIO_SET,
                   changes="Picked one sentence per filename prefix, collapsed whitespace, "
                           "resampled recordings from 48 to 24 kHz and assigned synthesis parameters.")
    rows = ((key, text, raw) for (key, text), raw in zip(picks, audio, strict=True))
    return write_pairs(output, voice, rows, receipt, rate=48000, language="en", text_language="en")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        sys.stdout.buffer.write(_lines([export(args.cache, args.output, args.voice, fetch=args.fetch)]))
    except (ValueError, OSError, ImportError, wave.Error, zipfile.BadZipFile, files.Failure):
        parser.error("Check the OpenSLR 70 cache, NumPy, SciPy, voice and new output path.")


if __name__ == "__main__":
    main()
