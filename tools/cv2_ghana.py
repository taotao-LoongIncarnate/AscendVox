"""Build Ghanaian financial and Twi/English code-switching listening controls."""
import argparse
import os
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cosyvoice2.requests import validate_request
from tools import cv2_listen as files
from tools.cv2_cases import _new_directory
from tools.cv2_fetch import _directory
from tools.cv2_waxal_control import _wave, recording_shard
from tools.cv2_west_africa import _lines, latin_probe

DATA = "https://huggingface.co/datasets/PrinceAlhassanNasamu/tekyerema-pa-asr"
REV = "00d07a37dfd76d47945dd249f8e6f17838b6d3fb"
FISD = dict(title="Financial Inclusion Speech Dataset, Ashesi University and Nokwary Technologies",
            url="https://github.com/Ashesi-Org/Financial-Inclusion-Speech-Dataset",
            license="https://creativecommons.org/licenses/by/4.0/")
KASA = dict(title="Ghana English-Twi Code-switching Speech, Kennethdot",
            url="https://huggingface.co/datasets/Kennethdot/Ghana_English-Twi_Code-switching_Speech",
            license="https://www.apache.org/licenses/LICENSE-2.0")
# Zero-based file row numbers in the pinned test partitions. Select distinct
# texts, not the several readings of the same sentence present in each file.
GROUPS = {
    "fisd_akuapem": (19405493, "84a7781ea8b36210c7ab6054a0a024fb5923ec4589a9f0afedfd939ca506b892",
                     FISD, [53, 65, 146, 78]),
    "fisd_asante": (5471064, "41d9255213699da274f0b8f1ad52c743ff2a92dc8c33370270bbbfdd614a8f01",
                    FISD, [11, 24, 51, 64]),
    "kasaspeech": (252992728, "80af3422114b6986134754b6c12c6ae5a4667eb2950b4f519f670a2006681b6f",
                   KASA, [8, 10, 18, 33, 606, 622, 627, 754, 783, 836, 1011, 1162, 1169, 1278, 1420, 1643]),
}


def controls(cache, group, fetch):
    import duckdb

    size, pin, credit, indices = GROUPS[group]
    url = f"{DATA}/resolve/{REV}/{group}/test-00000-of-00001.parquet"
    path = recording_shard(cache, group, url, size, pin, fetch)
    fields = "file_row_number, text, speaker_id, duration_s, audio.bytes"
    with duckdb.connect(config={"threads": 1}) as db:
        data = db.execute(f"SELECT {fields} FROM read_parquet(?, file_row_number=true) "
                          "WHERE file_row_number IN (SELECT unnest(?))", [str(path), indices]).fetchall()
        total, texts, speakers = db.execute(
            "SELECT count(*), count(distinct text), count(distinct speaker_id) FROM read_parquet(?)",
            [str(path)]).fetchone()
    selected = {index: (text, duration, raw) for index, text, _, duration, raw in data}
    record = dict(url=url, upstream=credit, sha256=pin, rows=total, texts=texts, speaker_labels=speakers,
                  selected=indices, selected_speaker_labels=len({r[2] for r in data if r[2] is not None}))
    return record, [(i, *selected[i]) for i in indices]


def export(cache, output, voice, *, groups=tuple(GROUPS), fetch=False, probe=False):
    import torch

    torch.set_num_threads(1)
    cache = files.external(cache)
    if fetch:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("expected unique data groups")
    receipt = dict(schema="cv2-ghana-v1", source=f"{DATA}/tree/{REV}", groups={}, files={},
                   quality_approved=False, changes="Selected test rows. Normalized whitespace and NFC. "
                   "Resampled mono audio from 16 to 24 kHz. Assigned synthesis parameters."
                   + (" Added spelling ablation." if probe else ""))
    orders, review = [], []
    manifests = {}
    with _new_directory(output) as root:
        os.mkdir("natural", 0o700, dir_fd=root)
        with _directory("natural", root, private=True) as dest:
            for group in groups:
                receipt["groups"][group], rows = controls(cache, group, fetch)
                natural, pairs, latin = [], [], []
                for index, raw, duration, audio in rows:
                    i = len(orders)
                    name = f"{i:06d}.wav"
                    text = unicodedata.normalize("NFC", " ".join(raw.split()))
                    key = f"{group}-{index}"
                    req = dict(text=text, voice=voice, mode="cross_lingual", stream=False, seed=1111+4*i)
                    validate_request(req, [voice])
                    orders.append(req)
                    wav = _wave(audio, 16000, False, None, None, duration)
                    files.write(dest, name, wav)
                    row = dict(id=key, reference=text, language="tw", unit="word")
                    baseline, candidate = dict(wav="natural/"+name), dict(wav="audio/"+name)
                    review.append(dict(row, group=group, index=i, natural_sha256=files.digest(wav),
                                       baseline=baseline, candidate=candidate))
                    natural.append(dict(row, candidate=baseline))
                    pairs.append(dict(row, baseline=baseline, candidate=candidate))
                    if probe:
                        latin.append(dict(row, baseline=candidate, candidate=dict(wav="latin-audio/"+name)))
                manifests[group+".natural.jsonl"] = natural
                manifests[group+".pairs.jsonl"] = pairs
                if probe:
                    manifests[group+".latin.jsonl"] = latin
        manifests.update({"offline.jsonl": orders, "stream.jsonl": [dict(r, stream=True) for r in orders],
                          "review.jsonl": review})
        if probe:
            variant = [dict(r, text=latin_probe(r["text"])) for r in orders]
            for req in variant:
                validate_request(req, [voice])
            manifests["latin.offline.jsonl"] = variant
        receipt["orders"] = len(orders)
        for name, rows in manifests.items():
            data = _lines(rows)
            files.write(root, name, data)
            receipt["files"][name] = files.digest(data)
        files.write(root, "index.json", _lines([receipt]))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voice", required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    p.add_argument("--latin-probe", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    try:
        result = export(a.cache, a.output, a.voice, groups=a.groups, fetch=a.fetch, probe=a.latin_probe)
    except (ImportError, OSError, ValueError, files.Failure) as exc:
        p.error(str(exc) if isinstance(exc, (ValueError, ImportError)) else "Check data cache and new output.")
    print(_lines([result]).decode(), end="")


if __name__ == "__main__":
    main()
