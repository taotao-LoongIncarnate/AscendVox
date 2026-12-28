"""Prepare interleaved private Whisper trials from hash-pinned FLEURS parquet exports."""
import argparse
import collections
import hashlib
from importlib import metadata
import io
import itertools
import json
import os
from pathlib import Path
import wave

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
ORIGIN = "https://huggingface.co/datasets/google/fleurs"
# Language, validation file, test file. These are LFS payload hashes, not pointer hashes.
PINS = {
    "ha": ("ha_ng", (352484513, "938145b2ed635c338b7b9f3f643038dbfb0f7b194208a87c4dcf0a4e9f592796"),
           (769629837, "043de65e388c690083f667cb3d3b1702434c55525bda2b8e7c92f3a4e74563a3")),
    "yo": ("yo_ng", (394493446, "772b98feb754861ede009040b6043f2f266e6d7fab8ed5fdd5f49209afca771d"),
           (867069401, "73192a28ac3e79603a1ec081b5a2852fc44eb54b70e2c8441462ecebe37842d4")),
    "zh": ("cmn_hans_cn", (287985961, "18698ffdd46c36c54af641821684d3f0313a7b64e0a49615597ec61a98f2b57e"),
           (695674033, "87c0aebbe183f3a36ac87b5c3421b6ab57036824744ff695029a3f858e7622fd")),
    "es": ("es_419", (307966502, "4318ab0fdf28bc413a209b77afc19b1d0b466e9166e5852b217de5fe94225f1c"),
           (703040007, "f1e8b7f6eecb91d16b79d91bc1838d8b0e5ebc0b37b317e2b58eb8694c64d3c0")),
    "en": ("en_us", (236549523, "7c3eeb11a9597bd52cdc1b0d637e85389fe094cfd8763913e7bf4fdf7a853959"),
           (401722686, "6428a4d04d3aac29e16b45e039bb1470a8bd7aa334cf92f7984c9c520d1f234d")),
    "ja": ("ja_jp", (215814170, "4636065a2eb7d1bb07007d3193092eb1856cf101360831c61d6dfa611e579071"),
           (541651710, "e954b67e934b9a31d7a74a070a75225379660d50c8d1aacdb755852c57f23e6b")),
    "yue": ("yue_hant_hk", (262851501, "c399b8c9cbaea183183f8031c29bf641112600a3c6c77903fec1cd381a2c3d85"),
            (610288065, "48e9772174c16500920b8dca35e9c4073831c337a3490c442070a0902a86e553")),
}


def signature(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check(path, size, sha):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size or signature(path) != sha:
        raise ValueError("expected the pinned FLEURS export at " + str(path))


def parquet_rows(path):
    import pyarrow.parquet as pq
    columns = ["id", "num_samples", "audio", "transcription"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def decode_pcm(audio, expected):
    import numpy as np
    import soundfile as sf
    with sf.SoundFile(io.BytesIO(audio["bytes"])) as stream:
        if (stream.samplerate, stream.channels, stream.frames) != (16000, 1, expected):
            raise ValueError("audio metadata mismatch")
        values = stream.read(dtype="float32")
    if not np.isfinite(values).all():
        raise ValueError("non-finite waveform")
    scaled = np.rint(values * 32768)
    n = int(np.count_nonzero((scaled < -32768) | (scaled > 32767)))
    return scaled.clip(-32768, 32767).astype("<i2").tobytes(), n


def partition(prompt):
    """Keep readings and translations with identical prompt IDs on the same side."""
    pin = hashlib.sha256(f"fleurs-prompt-v1:{prompt}".encode("ascii")).digest()
    return "holdout" if int.from_bytes(pin, "big") % 5 == 0 else "development"


def convert(rows, lang, target, seen, limit, *, decode=decode_pcm, subset="all", split="validation",
            prompt_scope="language"):
    if prompt_scope not in ("language", "source"):
        raise ValueError("expected language or source prompt scope")
    stats = collections.Counter()
    ids = {}
    selected = []
    for index, row in enumerate(rows):
        size, prompt, label = (row[k] for k in ("num_samples", "id", "transcription"))
        if (type(size) is not int or size < 1 or type(prompt) is not int
                or not isinstance(label, str) or not label.strip()):
            raise ValueError("invalid FLEURS metadata")
        stats["scanned"] += 1
        if subset != "all" and partition(prompt) != subset:
            stats["outside_subset"] += 1
            continue
        if size > 480000:
            stats["over_30s"] += 1
            continue
        pcm, clipped = decode(row["audio"], size)
        if len(pcm) != 2*size:
            raise ValueError("wrong PCM length")
        h = hashlib.sha256(pcm).digest()
        if h in seen:
            stats["duplicates"] += 1
            continue
        seen.add(h)
        if ids.setdefault(prompt, label) != label:
            raise ValueError("inconsistent labels for one prompt")
        prefix = "fleurs" if split == "validation" else "fleurs-test"
        rid = f"{prefix}-{lang}-{index:05d}"
        path = target / (rid+".wav")
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            out.writeframes(pcm)
        manifest = dict(request_id=rid, language=lang, path=path.name)
        # Multiple readers can share a prompt. These groups are NOT speaker IDs.
        family = lang if prompt_scope == "language" else "source"
        ref = dict(request_id=rid, reference=label, cluster=f"prompt-{family}-{prompt}")
        selected.append((manifest, ref))
        stats.update(clips=1, samples=size, saturated_samples=clipped)
        if limit and len(selected) == limit:
            break
    if not selected or (limit and len(selected) < limit):
        raise ValueError("not enough eligible recordings")
    stats["distinct_prompts"] = len(ids)
    return selected, dict(stats)


def write_order(target, groups):
    with (target/"order.jsonl").open("x") as order, (target/"refs.jsonl").open("x") as refs:
        for batch in itertools.zip_longest(*groups):
            for pair in batch:
                if pair:
                    for row, out in zip(pair, (order, refs)):
                        out.write(json.dumps(row, sort_keys=True)+"\n")
    return {name: signature(target/name) for name in ("order.jsonl", "refs.jsonl")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--subset", choices=["all","development","holdout"], default="all",
                        help="optional deterministic 80/20 partition by source prompt ID")
    parser.add_argument("--prompt-scope", choices=["language", "source"], default="language",
                        help="group equal prompt IDs within each language or across all languages")
    parser.add_argument("--languages", nargs="+", choices=sorted(PINS), default=["zh", "es"])
    parser.add_argument("--limit-per-language", type=int, default=0, help="first eligible clips per language, 0 for all")
    args = parser.parse_args(argv)
    limit, langs = args.limit_per_language, args.languages
    if len(set(langs)) != len(langs) or limit < 0:
        parser.error("use unique languages and a non-negative limit")
    if args.split == "test" and args.subset != "all":
        parser.error("use subsets of validation for development")
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("keep audio and transcripts outside the application tree")
    os.umask(0o077)
    pins = {}
    for lang in langs:
        code, val, test = PINS[lang]
        size, h = val if args.split == "validation" else test
        path = args.source / f"{code}-{args.split}.parquet"
        check(path, size, h)
        pins[lang] = (path, size, h)
    args.output.mkdir(mode=0o700, parents=True)
    meta = dict(origin=ORIGIN, revision=REVISION, source_license="CC-BY-4.0", split=args.split,
                authors="FLEURS, Conneau et al. (2022)", label="transcription",
                license_url="https://creativecommons.org/licenses/by/4.0/",
                subset=args.subset, stack={k:metadata.version(k) for k in ("numpy","pyarrow","soundfile")},
                transform="WAV float32 to PCM16 16 kHz mono, round to even and saturate, no gain",
                selection="parquet order, <=30s, unique PCM across languages, round robin",
                cluster="prompt ID within language, not speaker", languages=langs,
                limit_per_language=limit, counts={})
    groups, seen = [], set()
    for lang in langs:
        path, size, h = pins[lang]
        items, counts = convert(parquet_rows(path), lang, args.output, seen, limit,
                                subset=args.subset, split=args.split, prompt_scope=args.prompt_scope)
        check(path, size, h)
        meta["counts"][lang] = dict(counts, dataset=PINS[lang][0], sha256=h, bytes=size)
        groups.append(items)
    if args.prompt_scope == "source":
        languages = collections.defaultdict(set)
        for items in groups:
            for request, annotation in items:
                languages[annotation["cluster"]].add(request["language"])
        meta.update(cluster="source prompt ID across languages, not speaker",
                    cluster_namespace="fleurs.source-prompt.v1", clusters=len(languages),
                    shared_clusters=sum(len(v) > 1 for v in languages.values()))
    meta["files"] = write_order(args.output, groups)
    (args.output/"provenance.json").write_text(json.dumps(meta, sort_keys=True, indent=2)+"\n")
    print(json.dumps(meta["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
