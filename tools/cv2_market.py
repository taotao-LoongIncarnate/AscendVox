"""Prepare Nigerian market scripts and only the verbatim SautiLedger audio controls."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import os
import sys
import unicodedata
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cosyvoice2.requests import validate_request
from tools import cv2_listen as files
from tools.cv2_cases import _new_directory
from tools.cv2_fetch import _directory
from tools.cv2_paired import resample_mono
from tools.cv2_west_africa import _lines, asset

DATA = "https://huggingface.co/datasets/dagbolade/sautiledger-market-speech"
REV = "652ce3efc538f117ee80803479412f07f57c4cb3"
ORIGIN = f"{DATA}/resolve/{REV}/"
META = "aa51089dd75a580e953552a010409e803bfe8d8c1568167bbcf70eea432a0073"
# SHA-256 in file order (slms-pcm-001 to 015). Benchmark IDs are not consecutive.
PCM = (
    "8dc96eaa065ec12537553b53787e03bc24079be5a56e16a5a374e89f2041c860",
    "3319fdb46e2aacef24688e3a0b970deb68f953ed293e40e46314965110839684",
    "e591e5c4de2db047568347e53974b316706747fe1508f6cebe8d4e22f8dcf634",
    "4cf94848d80032e172f86f69be0c10fb4b116cdb15ba95cf5ea2d5b1b9e5c406",
    "1b1b886244c59bfde719b6c907486cd27644732826db8fdc9cc8ad6d0a7af9d9",
    "04e2423405bae1af64b19f693f731b384b0eb07af5b5a6693fff05b5bd51098e",
    "18179ecc2d2b433d24fcc258f63245b61db8db99fd19cb93679a9b696c6681b8",
    "ac2dfbe94e280d1f4e7642242ecaebbcaab9a4a4378d5d0c9a1f165920218b9f",
    "b0733c209402712dc9bb105c2ee3275a71bf46e3042f8ecfc4286903c872c5c9",
    "e4f4c304612b90ffc07755050e8026908c6575b3a34af5ff8866065e557af1b7",
    "a34077097e94d4609a4acf46550d17c1d988ef7cc7d4523fe547bc6f0adc6f77",
    "194f29cf9b133a6241df09a2fd24038f3713a5349c46cac9c239b9fa2307fcf7",
    "428007fa92a34f02be72ce2a8f7d6f3d5ea81ca4e50e09d651c92c0e1be3fddb",
    "2ff2d6087bc3483cc45ba2870f80cc1a3c88217aa63f9ab674742a67e2f9ba15",
    "9b4a65ad7d5396034d604d70552d1ad1192ba8fb5d8b5cc4caa09b708beff8b0",
)


def cases(rows):
    """Keep script-only items separate even when their original prices look plausible."""
    for row in rows:
        if row["speaker_country"] != "NG":
            continue
        verbatim = row["transcription_is_verbatim"] == "True"
        lang = "pcm" if verbatim else "yo"
        key = row["benchmark_clip_id"]
        field = "transcription" if verbatim else "script_text"
        text = unicodedata.normalize("NFC", " ".join(row[field].split()))
        yield dict(id="slms-" + key, reference=text, unit="word", language=lang, field=field,
                   intent=row["intent"], source_price_warning=key in ("yo04", "yo10"))


def export(cache, output, voice, *, fetch=False, recordings=False):
    folder = files.external(cache) / "sautiledger"
    if fetch:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    metadata = asset(folder, "metadata.csv", META, [ORIGIN], fetch)
    with metadata.open(encoding="utf-8-sig", newline="") as source:
        scripts = list(cases(csv.DictReader(source)))
    orders, pcm, yo, pairs, review = [], [], [], [], []
    report = dict(schema="cv2-market-v1", title="SautiLedger Market Speech", author="Agbolade, D. (2026)",
                  source=f"{DATA}/tree/{REV}", metadata_sha256=META, controls=0, files={},
                  license="https://creativecommons.org/licenses/by/4.0/",
                  changes="Selected Nigerian scripts. NFC, normalized whitespace, synthesis settings. "
                          "Only verbatim controls, if requested, resampled 16 to 24 kHz.",
                  intents=Counter(r["intent"] for r in scripts), quality_approved=False)
    with _new_directory(output) as root:
        for i, item in enumerate(scripts):
            order = dict(text=item["reference"], mode="cross_lingual", voice=voice, stream=False,
                         text_language="auto", seed=1111 + 4*i, speed=1.)
            validate_request(order, [voice])
            orders.append(order)
            row = dict(item, index=i, candidate=dict(wav=f"audio/{i:06d}.wav"))
            (pcm if item["language"] == "pcm" else yo).append(row)
            review.append(row)
        bundle = {"offline.jsonl": orders, "stream.jsonl": [dict(r, stream=True) for r in orders],
                  "pcm.scripts.jsonl": pcm, "yo.scripts.jsonl": yo, "review.jsonl": review}
        if recordings:
            os.mkdir("natural", 0o700, dir_fd=root)
            natural = []
            with _directory("natural", root, private=True) as dest:
                for j, (item, pin) in enumerate(zip(pcm, PCM, strict=True), 1):
                    path = asset(folder, f"slms-pcm-{j:03d}.wav", pin, [ORIGIN+"data/"], fetch, limit=512 << 10)
                    data = resample_mono(path.read_bytes(), 16000)
                    name = f"{item['index']:06d}.wav"
                    files.write(dest, name, data)
                    base = dict(wav="natural/"+name)
                    report["files"][base["wav"]] = files.digest(data)
                    pairs.append(dict(item, baseline=base))
                    natural.append(dict(item, candidate=base))
            bundle.update({"pcm.pairs.jsonl": pairs, "pcm.natural.jsonl": natural})
            report["controls"] = len(pairs)
        report["orders"] = len(orders)
        for name, rows in bundle.items():
            payload = _lines(rows)
            files.write(root, name, payload)
            report["files"][name] = files.digest(payload)
        files.write(root, "index.json", _lines([report]))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voice", required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--recordings", action="store_true", help="Add 15 verified Pidgin WAVs for ASR controls only.")
    a = p.parse_args(argv)
    os.umask(0o077)
    try:
        result = export(a.cache, a.output, a.voice, fetch=a.fetch, recordings=a.recordings)
    except (ImportError, OSError, ValueError, wave.Error, files.Failure) as exc:
        p.error(str(exc) if isinstance(exc, (ValueError, ImportError)) else "Check data cache and new output.")
    print(_lines([result]).decode(), end="")


if __name__ == "__main__":
    main()
