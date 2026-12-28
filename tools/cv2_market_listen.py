"""Prepare four private, single-play listening forms for the Nigerian market study."""
import argparse
from base64 import b64encode
import csv
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import secrets
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_listen as files, cv2_market as market
from tools.cv2_cases import _new_directory
from tools.cv2_dictation import _audio
from tools.cv2_transactions import _phone_path
from tools.cv2_west_africa import _lines

SCHEMA = "cv2-market-listening-v1"
SEATS = {"pcm": ("A", "B"), "yo": ("C", "D")}
CREDIT = dict(title="SautiLedger Market Speech", author="Agbolade, D. (2026)",
              source=f"{market.DATA}/tree/{market.REV}",
              license="https://creativecommons.org/licenses/by/4.0/",
              changes="Nigerian texts selected, spacing and Unicode normalised, speech synthesised "
                      "and audio processed for listening. No source recordings included.")


def references(root, metadata):
    raw = files.read(metadata, files.MIB)
    files.require(files.digest(raw) == market.META, "unexpected metadata")
    source = [r for r in csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""))
              if r["speaker_country"] == "NG"]
    scripts = list(market.cases(source))
    files.require([r["language"] for r in scripts] == ["pcm"] * 15 + ["yo"] * 15, "unexpected groups")
    # Reconstruct the entire index. Never take a path or a reference from an unchecked manifest.
    expected = _lines(dict(s, index=i, candidate={"wav": f"audio/{i:06d}.wav"}) for i, s in enumerate(scripts))
    files.require(files.read(root / "review.jsonl", files.MIB) == expected, "unexpected review index")
    items = []
    for script, row in zip(scripts, source, strict=True):
        parse = files.decode_request(row["expected_parse_json"])
        files.require(parse["intent"] == script["intent"], "inconsistent intent")
        items.append(dict(script, expected_parse_json=parse))
    return items, files.digest(expected)


def design(items):
    """Alternate within intent, then randomise the presentation order independently."""
    rng = secrets.SystemRandom()
    forms = {}
    for language, seats in SEATS.items():
        group = [i for i, item in enumerate(items) if item["language"] == language]
        rng.shuffle(group)
        group.sort(key=lambda i: items[i]["intent"])
        flip = rng.randrange(2)
        for seat in seats:
            trials = [dict(index=i, ticket=files.code(), phone=bool((j + flip) % 2))
                      for j, i in enumerate(group)]
            rng.shuffle(trials)
            forms[seat] = dict(language=language, trials=trials)
            flip ^= 1
    return forms


def clips(root, items):
    phone = _phone_path("mulaw")
    batch = hashlib.sha256()
    result = {}
    for i, item in enumerate(items):
        raw = files.read(root / "audio" / f"{i:06d}.wav", 2 * files.MIB)
        batch.update(raw)
        item["wav_sha256"] = files.digest(raw)
        _, pcm = files.decode_wave(raw, False)
        if sys.byteorder != "little":
            pcm.byteswap()
        native = pcm.tobytes()
        for channel, samples in ((False, native), (True, phone(native))):
            result[i, channel] = _audio(samples)
    return result, batch.hexdigest()


def templates():
    listener = Path(__file__).with_suffix(".html").read_text("utf-8")
    review = Path(__file__).with_name("cv2_market_review.html").read_text("utf-8")
    # Draft restore and coordinator import use the same strict ballot validator.
    common, delim, _ = listener.split("<script>", 1)[1].partition("// Listener controls")
    files.require(delim and review.count("@SHARED@") == 1, "missing shared script")
    for html in (listener, review.replace("@SHARED@", common)):
        for tag in ("script", "style"):
            body = html.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
            pin = b64encode(hashlib.sha256(body.encode()).digest()).decode()
            html = html.replace("@" + tag.upper() + "@", "sha256-" + pin)
        files.require(html.count("@DECK@") == 1, "missing deck")
        yield html.encode()


def render(template, data):
    payload = files.pack(data).replace(b"<", b"\\u003c").replace(b">", b"\\u003e").replace(b"&", b"\\u0026")
    return template.replace(b"@DECK@", payload)


def prepare(directory, metadata, output):
    root = files.external(directory)
    items, review_sha256 = references(root, metadata)
    shared = dict(schema=SCHEMA, study=files.code(), credit=CREDIT)
    key = dict(shared, forms=design(items), items=items, metadata_sha256=market.META,
               review_sha256=review_sha256, codec="mulaw", quality_approved=False)
    listener, review = templates()
    with _new_directory(output) as target:
        audio, key["audio_sha256"] = clips(root, items)
        for name in ("Study", "Key"):
            os.mkdir(name, 0o700, dir_fd=target)
        with files._directory("Study", target, private=True) as study:
            for name, form in key["forms"].items():
                trials = [dict(ticket=t["ticket"], audio=audio[t["index"], t["phone"]]) for t in form["trials"]]
                page = render(listener, dict(shared, form=name, trials=trials))
                form["sha256"] = files.digest(page)
                files.write(study, f"Listen-{name}.html", page)
        with files._directory("Key", target, private=True) as keeper:
            files.write(keeper, "key.json", files.pack(key))
            files.write(keeper, "Review.html", render(review, key))
    return dict(study=key["study"], seats=SEATS, clips_per_seat=15,
                key_sha256=files.digest(files.pack(key)), quality_approved=False)


def main(argv=None):
    parser = files._Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("prepare",))
    parser.add_argument("directory", type=Path, help="market folder with review.jsonl and synthetic audio/")
    parser.add_argument("--metadata", type=Path, required=True, help="pinned local SautiLedger metadata.csv")
    parser.add_argument("--output", type=Path, required=True, help="new private directory outside the checkout")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prepare(args.directory, args.metadata, args.output), sort_keys=True))
        return 0
    except ImportError:
        print("The telephone simulation requires NumPy and SciPy.", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, IndexError, files.Failure):
        print("Check the pinned CSV, review index, synthesis batch and new output path.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
