"""Create parallel African language and English TTS trials using FLEURS test data."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from unicodedata import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cosyvoice2.requests import validate_request
from tools import cv2_listen as files
from tools.cv2_cases import _new_directory
from tools.cv2_west_africa import _lines, asset, latin_probe

REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DATA = "https://huggingface.co/datasets/google/fleurs"
PINS = {
    "ha_ng": "59592d7ca3a5b0d32161a4d3e023d7a62698f98507208679a02ad126ea6d2884",
    "ig_ng": "a30899c052e7d77187a91825517abf4a48678366fbe01f20f434359c584427e2",
    "yo_ng": "544a9de2feebdc9af543d856c23ae6788530d2c46b715c6bf04dc23a649473ef",
    "sw_ke": "74218f52a1f930dcf92cba7367e87cba753b47bc0661c05e22b5e631b4c9cf6c",
    "en_us": "74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca",
}

AUDIO = {
    "ha_ng": (602186873, "3302c045c14ad6fc11bfc7291b32b04c4c6c27d867bded65b2620da5d868b337"),
    "ig_ng": (793270844, "15d86018ab820be2a79f631917893bfb548c56ac8221628767c9a6c93e3af783"),
    "yo_ng": (692401948, "80f3a2ba2ea9f7da76d744d4e8eda813eaa76eadab9bfda59608ff56fc822bcf"),
    "sw_ke": (333019109, "8f893fd1f8ab0e53022297a0a89de0454a8a94fcd50c8d2d8784e3dc3261570f"),
    "en_us": (289851356, "d9c2e37b41aacd41bc283554a0a82b5476b36887049774ecb2819dcaaa55a356"),
}


def _clips(folder, locale, selected, fetch):
    """Verify the release before reading any member. Never extract archive paths."""
    from tempfile import TemporaryFile
    from urllib.request import urlopen
    import tarfile

    archive = folder / "test.tar.gz"
    size, pin = AUDIO[locale]
    use_local = archive.exists()
    if not use_local and not fetch:
        raise ValueError(f"expected {locale}/test.tar.gz or --fetch")
    url = f"{DATA}/resolve/{REV}/data/{locale}/audio/test.tar.gz"
    got = {}
    with (archive.open("rb") if use_local else TemporaryFile(dir=folder)) as handle:
        digest = sha256()
        source = handle if use_local else urlopen(url, timeout=90)
        try:
            while block := source.read(1 << 20):
                if not use_local:
                    handle.write(block)
                if handle.tell() > size:
                    raise ValueError(f"{locale} archive exceeds published size")
                digest.update(block)
        finally:
            if not use_local:
                source.close()
        if handle.tell() != size or digest.hexdigest() != pin:
            raise ValueError(f"{locale} archive size or digest mismatch")
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode="r|gz", bufsize=1 << 20) as tar:
            for member in tar:
                name = Path(member.name).name
                if member.isfile() and name in selected:
                    got[name] = tar.extractfile(member).read()
                    if len(got) == len(selected):
                        break
    if got.keys() != selected:
        raise ValueError(f"incomplete {locale} audio")
    return got


def _convert(raw, frames):
    from io import BytesIO
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile

    source, rate = soundfile.read(BytesIO(raw), dtype="float32")
    if rate != 16000 or source.shape != (frames,) or not np.isfinite(source).all():
        raise ValueError("unexpected FLEURS recording format or sample count")
    pcm = np.clip(np.rint(resample_poly(source, 3, 2) * 32768), -32768, 32767).astype("<i2")
    data = BytesIO()
    soundfile.write(data, pcm, 24000, format="WAV", subtype="PCM_16")
    return data.getvalue()


def _originals(root, cache, review, fetch, recordings, receipt, bundle):
    from tools.cv2_fetch import _directory

    os.mkdir("natural", 0o700, dir_fd=root)
    details = {}
    with _directory("natural", root, private=True) as output:
        for locale in PINS:
            if recordings == "ng" and not locale.endswith("_ng"):
                continue
            folder = files.external(cache) / locale
            rows = [r for r in review if r["locale"] == locale]
            # Multiple speakers may have read the same translation. Commit
            # to the first TSV occurrence before inspecting any audio.
            first = {}
            for line in (folder / "test.tsv").read_text(encoding="utf8").splitlines():
                key, name, _, _, _, frames, _ = line.split("\t")
                first.setdefault(int(key), (name, int(frames)))
            names = {first[r["source_id"]][0] for r in rows}
            clips = _clips(folder, locale, names, fetch)
            details[locale] = dict(archive_sha256=AUDIO[locale][1], count=len(rows))
            for row in rows:
                name, frames = first[row["source_id"]]
                wav = _convert(clips[name], frames)
                target = f'{row["index"]:06d}.wav'
                files.write(output, target, wav)
                receipt["files"]["natural/" + target] = files.digest(wav)
    for group in ("ng", "en"):
        if group == "ng" or recordings == "all":
            source = "ng.naija.jsonl" if group == "ng" else "en.asr.jsonl"
            bundle[group + ".pairs.jsonl"] = [
                dict(row, baseline=dict(wav="natural/" + Path(row["candidate"]["wav"]).name))
                for row in bundle[source]]
    receipt["recordings"] = details
    receipt["changes"] += " First recording per selected test ID resampled to 24 kHz mono PCM16."


def texts(cache, locale, fetch):
    folder = files.external(cache) / locale
    if fetch:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = f"{DATA}/resolve/{REV}/data/{locale}/"
    path = asset(folder, "test.tsv", PINS[locale], (base,), fetch, limit=1 << 20)
    rows = {}
    for line in path.read_text(encoding="utf8").splitlines():
        number, _, raw, _, _, _, _ = line.split("\t")
        # Multiple recordings may describe the same translated sentence.
        text = normalize("NFC", " ".join(raw.split()))
        if rows.setdefault(int(number), text) != text:
            raise ValueError("inconsistent translation")
    return rows


def choose(tables, seed, count):
    common = set.intersection(*(set(rows) for rows in tables.values()))
    eligible = [k for k in common if all(24 <= len(rows[k]) <= 120 and not re.search(
        r"[\d@<>\[\]|/\\]|https?://|www\.", rows[k], re.I) for rows in tables.values())]
    eligible.sort(key=lambda k: sha256(f"parallel/{seed}/{k}".encode()).digest())
    if not 1 <= count <= len(eligible):
        raise ValueError(f"expected 1..{len(eligible)} aligned sentences")
    return len(common), len(eligible), eligible[:count]


def export(cache, output, voice, *, seed=1111, count=4, fetch=False, tokenizer=None, probe=False,
           recordings=None):
    tables = {locale: texts(cache, locale, fetch) for locale in PINS}
    total, available, keys = choose(tables, seed, count)
    stats = {}
    for locale, rows in tables.items():
        scores = Counter(sentences=len(rows))
        if tokenizer:
            for text in rows.values():
                try:
                    parts = list(tokenizer.segments(text))
                except ValueError:
                    scores["invalid"] += 1
                    continue
                scores["segments"] += len(parts)
                scores["tokens"] += sum(map(len, parts))
                scores["characters"] += len(text)
        stats[locale] = dict(scores)
    requests, review, controls = [], [], {"ng": [], "en": []}
    for key in keys:
        draw = int.from_bytes(sha256(f"seed/{seed}/{key}".encode()).digest()[:8], "big") >> 1
        for locale, rows in tables.items():
            text = rows[key]
            i = len(requests)
            order = dict(text=text, voice=voice, stream=False, mode="cross_lingual", seed=draw)
            validate_request(order, [voice])
            requests.append(order)
            item = dict(id=f"{locale}-{key}", language=locale[:2], reference=text, unit="word",
                        candidate=dict(wav=f"audio/{i:06d}.wav"))
            review.append(dict(item, locale=locale, source_id=key, index=i))
            if locale.endswith("_ng"):
                controls["ng"].append(item)
            elif locale == "en_us":
                controls["en"].append(item)
    bundle = {"offline.jsonl": requests, "stream.jsonl": [dict(r, stream=True) for r in requests],
              "review.jsonl": review, "ng.naija.jsonl": controls["ng"], "en.asr.jsonl": controls["en"]}
    if probe:
        # Isolate only the spelling change for the three Nigerian languages.
        variant = [dict(r, text=latin_probe(r["text"])) if m["locale"].endswith("_ng") else r
                   for r, m in zip(requests, review, strict=True)]
        for order in variant:
            validate_request(order, [voice])
        bundle["latin.offline.jsonl"] = variant
        bundle["ng.latin.jsonl"] = [dict(r, baseline=r["candidate"],
                                         candidate=dict(wav="latin-"+r["candidate"]["wav"]))
                                    for r in controls["ng"]]
    receipt = dict(schema="cv2-fleurs-v1", title="FLEURS, Google Research", sources=PINS,
                   url=f"{DATA}/tree/{REV}", license="https://creativecommons.org/licenses/by/4.0/",
                   changes="Deduplicated and matched test IDs, normalized whitespace and NFC, selected texts, "
                           "assigned synthesis parameters." + (" Included spelling ablations." if probe else ""),
                   seed=seed, groups=stats, common=total, eligible=available, selected=keys,
                   orders=len(requests), quality_approved=False, files={})
    with _new_directory(output) as folder:
        if recordings is not None:
            if recordings not in ("ng", "all"):
                raise ValueError("expected ng or all")
            _originals(folder, cache, review, fetch, recordings, receipt, bundle)
        for name, rows in bundle.items():
            blob = _lines(rows)
            files.write(folder, name, blob)
            receipt["files"][name] = files.digest(blob)
        files.write(folder, "index.json", _lines([receipt]))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--voice", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--latin-probe", action="store_true")
    p.add_argument("--recordings", choices=("ng", "all"),
                   help="pair with test audio for Nigeria (2.09 GB) or all five groups (2.71 GB)")
    options = p.parse_args()
    os.umask(0o077)
    try:
        tokenizer = None
        if options.model_dir:
            from models.cosyvoice2.inventory import inspect_model
            from models.cosyvoice2.text import Text
            tokenizer = Text(inspect_model(options.model_dir))
        report = export(options.cache, options.output, options.voice, seed=options.seed, count=options.count,
                        fetch=options.fetch, tokenizer=tokenizer, probe=options.latin_probe,
                        recordings=options.recordings)
        print(json.dumps(report, sort_keys=True))
    except (OSError, ValueError, files.Failure) as exc:
        p.error(str(exc) if isinstance(exc, ValueError) else "Check FLEURS cache and new external output.")


if __name__ == "__main__":
    main()
