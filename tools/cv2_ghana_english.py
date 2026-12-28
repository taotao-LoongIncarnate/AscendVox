"""Prepare the 40 Ghanaian English validation clips and their paired TTS inputs."""
import argparse
import os
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_listen as files
from tools.cv2_paired import write_pairs
from tools.cv2_waxal_control import recording_shard
from tools.cv2_west_africa import _lines

DATA = "https://huggingface.co/datasets/ghanaopendata/ghana-english-speech-ipa"
REV = "439d03c135608507b0e1430790f165d977c4dcaa"
URL = f"{DATA}/resolve/{REV}/English_eng/validation-00000-of-00001.parquet"
SHA = "561a76d8e865aa1f093ec80fe7c57627e24528768fd4c432e6fc872b9263aadd"


def export(cache, output, voice, *, fetch=False):
    import duckdb

    cache = files.external(cache)
    if fetch:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = recording_shard(cache, "ghana-english", URL, 9814917, SHA, fetch)
    with duckdb.connect(config={"threads": 1}) as db:
        rows = db.execute(
            "SELECT file_row_number, text, audio.bytes, ipa FROM read_parquet(?, file_row_number=true) "
            "ORDER BY file_row_number", [str(path)]).fetchall()
    # Source IDs may repeat. Use the row in the fixed validation split.
    pairs, phones = [], {}
    for index, text, recording, ipa in rows:
        key = f"gh-en-{index}"
        pairs.append((key, unicodedata.normalize("NFC", " ".join(text.split())), recording))
        phones[key] = ipa.split()
    receipt = dict(schema="cv2-ghana-english-v1", title="Ghanaian English Speech — Audio with IPA Transcripts",
                   publisher="Ghana Open Data", url=URL, sha256=SHA, split="validation",
                   license="https://creativecommons.org/licenses/by/4.0/",
                   changes="Full validation split in source order. Normalized whitespace and NFC. "
                           "Resampled audio from 16 to 24 kHz. Retained machine-generated IPA separately.")
    return write_pairs(output, voice, pairs, receipt, rate=16000, language="en",
                       text_language="en", phonemes=phones)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voice", required=True)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    try:
        result = export(a.cache, a.output, a.voice, fetch=a.fetch)
    except (ImportError, OSError, ValueError, files.Failure) as exc:
        p.error(str(exc) if isinstance(exc, (ValueError, ImportError)) else "Check data cache and new output.")
    print(_lines([result]).decode(), end="")


if __name__ == "__main__":
    main()
