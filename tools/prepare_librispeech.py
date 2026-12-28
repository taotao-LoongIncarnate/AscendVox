"""Rebuild private speaker-balanced Whisper trials from immutable LibriSpeech Parquet exports."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256, file_digest
from importlib import metadata
import io
import json
import os
from pathlib import Path
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"app"), str(ROOT)]
from evaluation.wer import words

ORIGIN = "https://huggingface.co/datasets/openslr/librispeech_asr"
REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
PINS = {
    "dev": ("clean/validation", 341833540, "c816e936fed8b83d5e3de28795bff1bcd3b46b3f1a5815bad4395d20186a9770"),
    "clean": ("clean/test", 350452636, "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0"),
    "other": ("other/test", 332873172, "38e0c86a8104585c577badd707ca4331e20fa2c645f46180af0b7bcdecff9249"),
}
DUMMY = "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603"
SEED = "av-whisper-v1"
EXTRA_DEV = ("other/validation", 318349937,
             "bcc1554c0d29e7e7f6902886ccdc089cc2cd3ce21b8396e62722bc7652cfcd06")


def quotas(per_speaker, additional):
    """Append extra development speakers last to preserve all historical outputs."""
    base = {name: 4 if name == "dev" else per_speaker for name in PINS}
    if additional:
        base["devother"] = 4
    return base


def digest(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def check(path, size, pin):
    if (path.is_symlink() or not path.is_file() or (size is not None and path.stat().st_size != size)
            or digest(path) != pin):
        raise ValueError("expected the pinned LibriSpeech export")


def ranked(key):
    return sha256((SEED+":"+str(key)).encode("utf-8")).hexdigest()


def decode(value):
    import soundfile as sf
    with sf.SoundFile(io.BytesIO(value["bytes"])) as clip:
        if (clip.channels, clip.samplerate, clip.format, clip.subtype) != (1, 16000, "FLAC", "PCM_16"):
            raise ValueError("expected an original mono FLAC at 16 kHz")
        data = clip.read(dtype="int16").astype("<i2").tobytes()
        if not clip.frames or len(data) != 2*clip.frames:
            raise ValueError("incomplete PCM")
        return data


def load(path):
    import pyarrow.parquet as pq
    content = pq.ParquetFile(path).read(columns=["id", "speaker_id", "text", "audio"], use_threads=False)
    meta = content.select(["id", "speaker_id", "text"]).to_pylist()
    return meta, content.column("audio")


class Cohorts:
    """Reserve entire speakers across partitions. Reject duplicate signals, labels and IDs."""
    def __init__(self):
        self.speakers, self.ids, self.pcm, self.labels = set(), set(), set(), set()

    def select(self, meta, get, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError("positive per-speaker count required")
        candidates, stats = defaultdict(list), Counter(total=len(meta))
        seen = set()
        for i, row in enumerate(meta):
            user, rid = row["speaker_id"], row["id"]
            if (type(user) is not int or user < 0 or not isinstance(rid, str) or not rid
                    or rid in seen or not isinstance(row["text"], str) or not words(row["text"])):
                raise ValueError("invalid recording metadata")
            seen.add(rid)
            if user in self.speakers:
                stats["prior_speaker"] += 1
            else:
                candidates[user].append((ranked(rid), i))
        accepted = []
        for user in sorted(candidates, key=ranked):
            entries = []
            for _, i in sorted(candidates[user]):
                row = meta[i]
                rid, label = row["id"], tuple(words(row["text"]))
                if rid in self.ids or label in self.labels:
                    stats["duplicate_id_or_label"] += 1
                    continue
                data = get(i)
                if not data or len(data)%2:
                    raise ValueError("empty or partial PCM")
                if len(data) > 960000:
                    stats["over_window"] += 1
                    continue
                pin = sha256(data).hexdigest()
                if pin in self.pcm:
                    stats["duplicate_pcm"] += 1
                    continue
                self.pcm.add(pin)
                self.ids.add(rid)
                self.labels.add(label)
                stats["eligible"] += 1
                if len(entries) < limit:
                    entries.append((i, pin, len(data)//2))
            if len(entries) != limit:
                raise ValueError("insufficient eligible recordings for a speaker")
            accepted.append(entries)
        if not accepted:
            raise ValueError("no eligible speakers")
        self.speakers.update(candidates)
        ordered = [item for group in zip(*accepted, strict=True) for item in group]
        stats.update(speakers=len(accepted), clips=len(ordered), samples=sum(n for _, _, n in ordered))
        return ordered, dict(stats)

    def exclude(self, path):
        check(path, None, DUMMY)
        meta, audio = load(path)
        if len(meta) != 73 or len({r["speaker_id"] for r in meta}) != 1:
            raise ValueError("unexpected development sample")
        for i, row in enumerate(meta):
            self.speakers.add(row["speaker_id"])
            self.ids.add(row["id"])
            self.labels.add(tuple(words(row["text"])))
            self.pcm.add(sha256(decode(audio[i].as_py())).hexdigest())
        check(path, None, DUMMY)


def write(folder, key, items):
    proof = {}
    for part, suffix in enumerate(("", "-refs")):
        file = folder / (key+suffix+".jsonl")
        with file.open("x", encoding="utf-8") as f:
            for pair in items:
                f.write(json.dumps(pair[part], sort_keys=True, ensure_ascii=False)+"\n")
        proof[file.name] = digest(file)
    return proof


def prepare(source, folder, split, state, limit):
    prefix, size, pin = EXTRA_DEV if split == "devother" else PINS[split]
    path = source / (split+".parquet")
    check(path, size, pin)
    meta, audio = load(path)
    def get(i):
        return decode(audio[i].as_py())
    ordered, counts = state.select(meta, get, limit)
    pairs = []
    for k, (index, signature, n) in enumerate(ordered):
        data = get(index)
        if sha256(data).hexdigest() != signature or len(data) != 2*n:
            raise ValueError("changed input")
        rid = f"libri-{split}-{k:05d}"
        name = rid+".wav"
        with wave.open(str(folder/name), "wb") as out:
            out.setparams((1,2,16000,0,"NONE","NONE"))
            out.writeframes(data)
        row = meta[index]
        pairs.append((dict(request_id=rid, language="en", path=name),
                      dict(request_id=rid, reference=row["text"], cluster="reader-"+ranked(row["speaker_id"]))))
    check(path, size, pin)
    files = write(folder, split, pairs)
    if split == "dev":
        half = len(ordered)//2
        files.update(write(folder, "cal", pairs[:half]))
        files.update(write(folder, "tune", pairs[half:]))
    return dict(source=prefix+"/0000.parquet", sha256=pin, bytes=size, counts=counts, files=files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--exclude-dummy", type=Path)
    parser.add_argument("--per-speaker", type=int, default=16)
    parser.add_argument("--additional-development", action="store_true",
                        help="also use devother.parquet after excluding all three existing speaker cohorts")
    args=parser.parse_args(argv)
    if args.per_speaker < 1 or args.output.resolve().is_relative_to(ROOT):
        parser.error("use a positive count and a new directory outside the checkout")
    os.umask(0o077)
    state=Cohorts()
    if args.exclude_dummy:
        state.exclude(args.exclude_dummy)
    out=args.output
    out.mkdir(parents=True, mode=0o700)
    counts={}
    for split, limit in quotas(args.per_speaker, args.additional_development).items():
        counts[split]=prepare(args.source, out, split, state, limit)
    doc=dict(origin=ORIGIN, revision=REVISION, source_license="CC-BY-4.0",
             authors="LibriSpeech, Panayotov et al. (2015), OpenSLR 12",
             license_url="https://creativecommons.org/licenses/by/4.0/",
             changes="speaker-balanced selection, lossless FLAC to PCM16 WAV, pseudonymous IDs",
             seed=SEED, exclude_dummy_sha256=DUMMY if args.exclude_dummy else None, splits=counts,
             packages={k:metadata.version(k) for k in ("pyarrow","soundfile","numpy")})
    (out/"provenance.json").write_text(json.dumps(doc, sort_keys=True, indent=2)+"\n")
    print(json.dumps({k:v["counts"] for k,v in counts.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
