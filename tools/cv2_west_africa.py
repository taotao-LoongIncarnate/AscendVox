"""Prepare local CosyVoice 2 workloads from pinned public text and transcript indices.

Source text, request records and references live outside the distribution.
Only --ng-controls and --gh-controls use recordings, on the local evaluation host.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cosyvoice2.requests import validate_request

REV = "bc7b22e6177b86aeb9a30f70ebc40b05fcdaf3cf"
WAXAL = "https://huggingface.co/datasets/google/WaxalNLP"
WAZOBIA = "https://huggingface.co/datasets/Axiveri/wazobia-tts-cc"
WAZOBIA_REV = "6dfa17500a21bba7e53973bf6cfd4460a0225050"
WAZOBIA_PIN = "aeb0d6cf156ef42d7a304cd7ddf4a0b0ff47ce0a8c93ed7878b0021035c68f9e"
MANIFEST = f"{WAXAL}/resolve/{REV}/data/v3/metadata/manifest/tts/"
SLR70 = ("https://openslr.trmal.net/resources/70/", "https://www.openslr.org/resources/70/",
         "https://openslr.elda.org/resources/70/")
# V3 metadata only. Original speaker names and recordings are not needed.
WAXAL_PINS = {
    "ng-hau": "2297f1758509e70d29a87a0d79149c8634127e66e1619dea4c809d3b71689dda",
    "ng-ibo": "19a0d0f7a3d4e709137f0c6f957877ab41a8ae073f7b39119e0de8564ffe5221",
    "ng-pcm": "aa26193d86e76e33cce8b814dbf66f081582b626b5b02b38a6e0faabe009dd49",
    "ng-yor": "fc03df76f7d33e5338b4c712f90e83bd5e433fff9b6ce9cea5be4e3671351a50",
    "gh-ewe": "ed14b177944c6e894b05443983d178983a250593a5d8aaee78401d64f1e2a14e",
    "gh-fat": "0e11026c0958d43d40f814788cf6add630b2f3e4f71d4b48bbb82fc9f1f179f6",
    "gh-twi": "b2fa58552190390a9108640a3b086967e25743e167a74eb6ddd9450f02905fe2",
}
SLR_PINS = {
    "line_index_female.tsv": "618c611f9d7b189602927e7ed534f19ad0a8f75e59c0a2bf465acbbb9a11ddda",
    "line_index_male.tsv": "1fcfc8aab97ab1b87d0d9aecd255decd76222fcc9d17f45c4430ccc529a67684",
}
GROUPS = ("ng-en", *WAXAL_PINS)
NAIJA_LANGUAGES = {"ng-en": "en", "ng-hau": "ha", "ng-ibo": "ig", "ng-pcm": "pcm", "ng-yor": "yo"}

KHAYA_LANGUAGES = {"gh-ewe": "ee", "gh-fat": "fat", "gh-twi": "tw"}


def asset(cache, name, pin, origins, fetch, *, limit=256 << 10):
    path = cache / name
    if fetch and not path.exists():
        for base in origins:
            try:
                with urlopen(base + name, timeout=30) as response:
                    data = response.read(limit)
            except (URLError, OSError):
                continue
            if sha256(data).hexdigest() == pin:
                with path.open("xb") as dst:
                    dst.write(data)
                break
    if not path.is_file() or path.is_symlink() or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError(f"missing or changed public index {name}")
    return path


def wazobia_manifest(cache, fetch):
    """Use only retained text. The manifest also contains rejected recordings."""
    folder = cache / "wazobia-tts-cc"
    if fetch:
        folder.mkdir(mode=0o700, exist_ok=True)
    origin = f"{WAZOBIA}/resolve/{WAZOBIA_REV}/"
    path = asset(folder, "manifest.jsonl", WAZOBIA_PIN, [origin], fetch, limit=3 << 20)
    by_language = {lang: [] for lang in NAIJA_LANGUAGES.values()}
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if not row["dropped"] and row["transcribed"]:
                by_language[row["lang"]].append((f"wazobia-{i}", row["text"]))
    return {group: by_language[lang] for group, lang in NAIJA_LANGUAGES.items()}


def source(cache, group, fetch):
    if group == "ng-en":
        for file, pin in SLR_PINS.items():
            path = asset(cache, file, pin, SLR70, fetch)
            for row in path.read_text(encoding="utf8").splitlines():
                key, text = row.split("\t", 1)
                yield key, text
    else:
        try:
            import duckdb
        except ImportError:
            raise ValueError("WAXAL manifests require DuckDB in the data preparation environment") from None
        file = group[3:] + ".parquet"
        path = asset(cache, file, WAXAL_PINS[group], (MANIFEST,), fetch)
        with duckdb.connect(config={"threads": 1}) as db:
            yield from db.execute(
                "SELECT id, cleaned_text FROM read_parquet(?) WHERE v3_split = 'test'", [str(path)]
            ).fetchall()


def choose(rows, group, seed, count):
    """Freeze selection before generation. Keep the original diacritics."""
    def rank(r):
        return sha256(f"{group}/{seed}/{r[0]}".encode()).digest()

    selected, seen = [], set()
    for key, raw in sorted(rows, key=rank):
        sentence = " ".join(raw.split())
        if (not 24 <= len(sentence) <= 120 or sentence in seen or not any(c.isalpha() for c in sentence)
                or re.search(r"[\d@<>\[\]|/\\]|https?://|www\.", sentence, re.I)):
            continue
        seen.add(sentence)
        selected.append((key, sentence))
        if len(selected) == count:
            break
    if len(selected) < count:
        raise ValueError(f"not enough distinct eligible rows in {group} (found {len(selected)})")
    return selected


def latin_probe(text):
    """Reproduce the spelling ablation without altering any production input or reference."""
    table = str.maketrans({"ɗ": "d", "ŋ": "ng", "ƒ": "f", "ɔ": "o",
                           "ɖ": "d", "ɣ": "gh", "ʋ": "v", "ɛ": "e"})
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if not unicodedata.category(c).startswith("M")).translate(table)


def _save(directory, name, data):
    with (directory / name).open("xb") as out:
        out.write(data)
    return sha256(data).hexdigest()


def _lines(rows):
    return b"".join((json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":"))+"\n").encode()
                    for r in rows)


def export(cache, output, voice, *, groups=None, count=4, seed=1111, fetch=False, tokenizer=None,
           ng_controls=False, gh_controls=False, probe=False, wazobia=False):
    if groups is None:
        groups = tuple(NAIJA_LANGUAGES) if wazobia else GROUPS
    if wazobia and (ng_controls or gh_controls or set(groups) - NAIJA_LANGUAGES.keys()):
        raise ValueError("Wazobia supplies text only for the five Nigerian varieties")
    if not 1 <= count <= 1024 or not groups or len(set(groups)) != len(groups):
        raise ValueError("specify unique groups and 1..1024 rows per group")
    if ROOT in cache.resolve().parents or ROOT in output.resolve().parents or ROOT in (cache.resolve(), output.resolve()):
        raise ValueError("choose external cache and output directories")
    if fetch:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts = wazobia_manifest(cache, fetch) if wazobia else None
    requests, tasks, asr, naija, khaya, stats = [], [], [], [], [], {}
    for group in groups:
        records = transcripts[group] if wazobia else list(source(cache, group, fetch))
        chosen = choose(records, group, seed, count)
        summary = dict(available=len(records), selected=len(chosen))
        if tokenizer is not None:
            counts = Counter()
            for _, text in records:
                try:
                    sizes = list(map(len, tokenizer.segments(text)))
                except ValueError:
                    counts["invalid"] += 1
                    continue
                counts["valid"] += 1
                counts["segments"] += len(sizes)
                counts["tokens"] += sum(sizes)
                counts["characters"] += len(text)
            summary["frontend"] = dict(counts)
        stats[group] = summary
        for key, text in chosen:
            i = len(requests)
            rid = ("wazobia-" if wazobia else "") + f"{group}-{i:06d}"
            # A group's random draws must not depend on which other groups are enabled.
            row_seed = int.from_bytes(sha256(f"{seed}/{group}/{key}".encode()).digest()[:8], "big") >> 1
            row = dict(text=text, voice=voice, seed=row_seed, mode="cross_lingual", stream=False)
            validate_request(row, {voice})
            requests.append(row)
            filename = f"audio/{i:06d}.wav"
            tasks.append(dict(id=rid, group=group, source_id=key, index=i, reference=text, wav=filename))
            if group == "ng-en":
                asr.append(dict(id=rid, language="en", reference=text, candidate=dict(wav=filename)))
            if group in NAIJA_LANGUAGES:
                naija.append(dict(id=rid, language=NAIJA_LANGUAGES[group], reference=text, candidate=dict(wav=filename)))
            if group in KHAYA_LANGUAGES:
                khaya.append(dict(id=rid, language=KHAYA_LANGUAGES[group], reference=text, candidate=dict(wav=filename)))
    output.mkdir(mode=0o700)
    payload = {"offline.jsonl": requests, "stream.jsonl": [dict(r, stream=True) for r in requests],
               "review.jsonl": tasks}
    if asr:
        payload["ng-en.asr.jsonl"] = asr
    if naija:
        payload["ng.naija.jsonl"] = naija
    if khaya:
        payload["gh.khaya.jsonl"] = khaya
    if probe:
        alternate = [dict(r, text=latin_probe(r["text"])) for r in requests]
        for original, variant, task in zip(requests, alternate, tasks):
            validate_request(variant, {voice})
            if original != variant:
                group = stats[task["group"]]
                group["probe_changed"] = group.get("probe_changed", 0) + 1
        payload["latin.offline.jsonl"] = alternate
        payload["latin.stream.jsonl"] = [dict(r, stream=True) for r in alternate]
        for key, labels in (("ng", naija), ("gh", khaya)):
            if labels:
                payload[f"{key}.latin.jsonl"] = [
                    dict(row, baseline=row["candidate"], candidate=dict(wav="latin-" + row["candidate"]["wav"]))
                    for row in labels]
    pins = {name: _save(output, name, _lines(rows)) for name, rows in payload.items()}
    credit = {}
    if not wazobia and "ng-en" in groups:
        credit["ng-en"] = dict(title="OpenSLR SLR70, Google i18n Nigerian English", url="https://openslr.org/70/",
                               license="https://creativecommons.org/licenses/by-sa/4.0/", sha256=SLR_PINS)
    for group in groups:
        if wazobia:
            credit[group] = dict(title="WazobiaVoice TTS", provider="Axiveri",
                                 url=f"{WAZOBIA}/tree/{WAZOBIA_REV}", sha256=WAZOBIA_PIN,
                                 transcript="NaijaVox-2.0 automatic transcripts, not human-verified",
                                 license="https://creativecommons.org/licenses/by/4.0/")
        elif group in WAXAL_PINS:
            gh = group.startswith("gh-")
            credit[group] = dict(title="Google WAXAL v3 TTS test", provider="University of Ghana" if gh else "Media Trust",
                                 url=f"{WAXAL}/tree/{REV}", sha256=WAXAL_PINS[group],
                                 license="https://creativecommons.org/licenses/" + ("by" if gh else "by-sa") + "/4.0/")
    receipt = dict(schema="cv2-west-africa-v1", seed=seed, groups=stats, sources=credit, files=pins,
                   changes="Selected texts, collapsed whitespace, assigned local synthesis parameters.",
                   rows=len(requests), quality_approved=False)
    if probe:
        receipt["changes"] += " Added experimental spellings without combining marks and with eight letter mappings."
    for enabled, country, languages in ((ng_controls, "ng", NAIJA_LANGUAGES), (gh_controls, "gh", KHAYA_LANGUAGES)):
        if not enabled:
            continue
        from tools.cv2_waxal_control import SHARDS, controls, shards
        selected = [g for g in groups if g in languages and g in WAXAL_PINS]
        if not selected:
            raise ValueError(f"choose at least one WAXAL language for --{country}-controls")
        original, paired = [], []
        for row, wav in controls(cache, tasks, base=f"{WAXAL}/resolve/{REV}/data/TTS", fetch=fetch, groups=selected):
            group = row["group"]
            name = row["id"] + ".wav"
            pins[name] = _save(output, name, wav)
            digests = [SHARDS[key][2] for key in shards(group[3:])]
            credit[group]["audio_sha256"] = digests if len(digests) > 1 else digests[0]
            natural = dict(id=row["id"], language=languages[group], reference=row["reference"],
                           candidate=dict(wav=name))
            original.append(natural)
            paired.append(dict(natural, baseline=natural["candidate"], candidate=dict(wav=row["wav"])))
        for suffix, rows in (("natural", original), ("pairs", paired)):
            name = f"{country}.{suffix}.jsonl"
            pins[name] = _save(output, name, _lines(rows))
        receipt["changes"] += f" Selected {country.upper()} controls, applied v3 audio repairs and resampled to 24 kHz."
    receipt["sha256"] = _save(output, "index.json", _lines([receipt]))
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voice", required=True)
    p.add_argument("--groups", choices=GROUPS, nargs="+")
    p.add_argument("--wazobia", action="store_true", help="use Nigerian WazobiaVoice automatic transcripts only")
    p.add_argument("--count", type=int, default=4, help="number of phrases per group")
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--fetch", action="store_true", help="download missing public indices and any requested controls")
    p.add_argument("--ng-controls", action="store_true", help="also extract local Nigerian WAXAL ASR controls")
    p.add_argument("--gh-controls", action="store_true", help="also extract local Ghanaian WAXAL ASR controls")
    p.add_argument("--latin-probe", action="store_true", help="also export experimental spelling pairs")
    p.add_argument("--model-dir", type=Path, help="also measure tokenizer coverage over all source rows")
    opts = p.parse_args(argv)
    os.umask(0o077)
    try:
        tokenizer = None
        if opts.model_dir:
            from models.cosyvoice2.inventory import inspect_model
            from models.cosyvoice2.text import Text
            tokenizer = Text(inspect_model(opts.model_dir))
        report = export(opts.cache, opts.output, opts.voice, groups=opts.groups, count=opts.count,
                        seed=opts.seed, fetch=opts.fetch, tokenizer=tokenizer, ng_controls=opts.ng_controls,
                        gh_controls=opts.gh_controls, probe=opts.latin_probe, wazobia=opts.wazobia)
    except (ValueError, OSError) as exc:
        p.exit(2, f"{exc}\n")
    print(json.dumps({k: report[k] for k in ("sha256", "groups", "rows")}, sort_keys=True))


if __name__ == "__main__":
    main()
