"""Offline, text-blind value listening for the synthetic NG/GH transaction probes."""
import argparse
import base64
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import secrets
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_listen as files, cv2_transactions as tx
from tools.cv2_cases import _new_directory

SCHEMA = "cv2-dictation-v1"
MOBILE = "cv2-mobile-dictation-v1"
FORMS = ("A", "B", "C", "D")


def design(probes=tx.PROBES):
    """Two cohorts with complementary channel assignments. No repeated sentence per listener."""
    rng = secrets.SystemRandom()
    groups = {}
    for i, probe in enumerate(probes):
        groups.setdefault((probe.market, probe.kind == "money"), []).append(i)
    slots = {name: [] for name in FORMS}
    for rows in groups.values():
        rng.shuffle(rows)
        for j, index in enumerate(rows):
            for channel in (0, 1):
                name = FORMS[2 * ((j // 2) % 2) + (j % 2 ^ channel)]
                slots[name].append(dict(index=index, phone=bool(channel)))
    for form in slots.values():
        rng.shuffle(form)
    return slots


def _audio(samples, rate=24000):
    data = BytesIO()
    with wave.open(data, "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(samples)
    return base64.b64encode(data.getvalue()).decode("ascii")


def _mobile_pair(pcm, codec):
    """Play the real service's Ogg and expand G.711 at its native rate."""
    from array import array
    from audio.opus import OpusEncoder
    from audio.preview import expand_g711
    from audio.telephony import TelephonyEncoder

    opus = OpusEncoder()
    try:
        encoded = b"".join(opus.blocks(pcm)) + opus.finish()
    finally:
        opus.close()
    phone = TelephonyEncoder(codec)
    narrow = phone.feed(pcm) + phone.finish()
    if codec != "pcm_s16le":
        table = [expand_g711(i, codec) for i in range(256)]
        linear = array("h", (table[c] for c in narrow))
        if sys.byteorder != "little":
            linear.byteswap()
        narrow = linear.tobytes()
    return base64.b64encode(encoded).decode("ascii"), _audio(narrow, 8000)


def review_page(key, probes=tx.PROBES):
    markets = {"ng": "Nigeria", "gh": "Ghana"}
    items = [dict(market=markets[p.market], kind=p.kind, money=p.kind == "money",
                  value=p.source, sentence=p.frame.format(p.reading)) for p in probes]
    template = Path(__file__).with_name("cv2_dictation_review.html").read_text("utf-8")
    return template.replace("__STUDY_KEY__", files.pack(dict(key, items=items)).decode("ascii")).encode()


def prepare(directory, output, *, wav_dir=None, codec="mulaw", mobile=False):
    root = files.external(directory)
    references = files.read(root / "references.jsonl", files.MIB)
    probes = tx.identify(references)
    folder = files.external(wav_dir) if wav_dir else root / "audio"
    process = None if mobile else tx._phone_path(codec)
    template = Path(__file__).with_suffix(".html").read_text("utf-8")
    prompt = ("Type the code using digits, * for star and # for hash. Keep every zero. Do not dial these codes."
              if probes is tx.SHORT_CODES else
              "Write only the amount with its currency, or the code or phone number. Keep all letters and zeros.")
    template = template.replace("__PROMPT__", prompt)
    key = dict(schema=MOBILE if mobile else SCHEMA, study=files.code(), codec=codec, forms=design(probes), files={},
               references=files.digest(references))
    if mobile:
        key["reference_codec"] = "opus"
    clips = {}
    for i in range(len(probes)):
        _, pcm = files.decode_wave(files.read(folder / f"{i:06d}.wav", 2 * files.MIB), False)
        if sys.byteorder != "little":
            pcm.byteswap()
        native = pcm.tobytes()
        if mobile:
            clips[i, False], clips[i, True] = _mobile_pair(native, codec)
        else:
            clips[i, False], clips[i, True] = _audio(native), _audio(process(native))
    with _new_directory(output) as target:
        for name, rows in key["forms"].items():
            # No text, currencies, source file names or condition labels reach the browser.
            audio = [clips[row["index"], row["phone"]] for row in rows]
            data = dict(schema=key["schema"], study=key["study"], form=name, audio=audio)
            html = template.replace("__STUDY_DATA__", files.pack(data).decode("ascii")).encode()
            key["files"][name] = files.digest(html)
            files.write(target, f"Listen-{name}.html", html)
        files.write(target, "coordinator.json", files.pack(key))
        files.write(target, "Review.html", review_page(key, probes))
    return dict(study=key["study"], pages=len(FORMS), clips_per_page=len(key["forms"]["A"]),
                codec=codec, key_sha256=files.digest(files.pack(key)))


def _classify(probe, answer):
    if not isinstance(answer, dict) or type(answer.get("unsure")) is not bool:
        raise ValueError("invalid answer")
    value, plays = answer.get("value"), answer.get("plays")
    if not isinstance(value, str) or len(value) > 160 or type(plays) is not int or plays < 0:
        raise ValueError("invalid value or play count")
    words = tx._words(value)
    if not plays or answer["unsure"] or not words:
        return "needs_review", "not_heard_or_unsure"
    check = tx._money if probe.kind == "money" else tx._identifier
    return check(probe, words)


def score(key_path, responses):
    key = tx.decode_request(files.read(key_path, files.MIB))
    probes = next((p for p in (tx.PROBES, tx.SHORT_CODES)
                   if files.digest(tx._references(p)) == key["references"]), None)
    reference = {SCHEMA: "native", MOBILE: "opus"}.get(key["schema"])
    if not reference or probes is None or set(key["forms"]) != set(FORMS):
        raise ValueError("wrong study key")
    seen, records = set(), []
    for path in responses:
        obj = tx.decode_request(files.read(path, files.MIB))
        name = obj["form"]
        if (obj["schema"] != key["schema"] or obj["study"] != key["study"] or name not in FORMS or name in seen
                or not isinstance(obj["answers"], list)):
            raise ValueError("wrong or duplicate form")
        seen.add(name)
        for row, answer in zip(key["forms"][name], obj["answers"], strict=True):
            probe = probes[row["index"]]
            status, reason = _classify(probe, answer)
            records.append(dict(form=name, id=probe.id, market=probe.market, kind=probe.kind,
                                path=key["codec"] if row["phone"] else reference, plays=answer["plays"],
                                status=status, reason=reason))
    counts = {}
    channels = (reference, key["codec"])
    for channel in channels:
        total = Counter(r["status"] for r in records if r["path"] == channel)
        counts[channel] = {status: total[status] for status in tx.STATES}
    paired = {}
    for probe in probes:
        pair = {r["path"]: r["status"] for r in records if r["id"] == probe.id}
        if set(pair) == set(channels):
            paired[probe.id] = pair
    return dict(schema=key["schema"], study=key["study"], received=sorted(seen), missing=sorted(set(FORMS)-seen),
                counts=counts, paired=paired, rows=records, quality_approved=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="job", required=True)
    create = jobs.add_parser("prepare")
    create.add_argument("directory", type=Path)
    create.add_argument("--wav-dir", type=Path)
    create.add_argument("--codec", choices=("mulaw", "alaw", "pcm_s16le"), default="mulaw")
    create.add_argument("--mobile", action="store_true", help="compare Ogg Opus and 8 kHz telephone audio")
    create.add_argument("--output", type=Path, required=True)
    check = jobs.add_parser("score")
    check.add_argument("--key", type=Path, required=True)
    check.add_argument("--answers", type=Path, nargs="+", required=True)
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    from audio.opus import OpusUnavailable
    try:
        if args.job == "prepare":
            result = prepare(args.directory, args.output, wav_dir=args.wav_dir, codec=args.codec, mobile=args.mobile)
        else:
            result = score(args.key, args.answers)
            with files.publish(args.output) as folder:
                files.write(folder, "result", files.pack(result))
            result.pop("rows")
            result["paired"] = len(result["paired"])
        print(json.dumps(result, sort_keys=True))
        return 0
    except (ValueError, TypeError, KeyError, IndexError, OSError, files.Failure):
        print("Check the transaction audio, matching study forms and new output path.", file=sys.stderr)
        return 2
    except OpusUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ImportError:
        print("Install NumPy and SciPy to simulate the telephone channel.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
