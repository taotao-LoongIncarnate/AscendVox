"""Build paired speech controls from Nigerian Pidgin 1.0 test recordings."""
import argparse
import os
from pathlib import Path
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_listen as files
from tools.cv2_paired import write_pairs
from tools.cv2_waxal_control import recording_shard
from tools.cv2_west_africa import _lines

DATA = "https://huggingface.co/datasets/asr-nigerian-pidgin/nigerian-pidgin-1.0"
REV = "87c615091844ac1b44b91d8831683641b02df447"
URL = f"{DATA}/resolve/{REV}/data/test-00000-of-00001-16c049b6814bb7ff.parquet"
SHA = "b441e2c00fc5386d60675e2db89af092e985e10d32341c7524e61ed37a2510d7"

# Zero-based positions, in manifest order. Each pair in the second group comes
# from the same filename code. These codes do not establish speaker identity.
GROUPS = {
    "commerce": [18, 32, 61, 182, 469, 632, 682, 702, 729, 886],
    "general": [479, 577, 227, 594, 810, 678, 65, 485, 10, 374],
}


def export(cache, output, voice, *, fetch=False):
    import duckdb

    cache = files.external(cache)
    if fetch:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = recording_shard(cache, "pidgin", URL, 195493858, SHA, fetch)
    ids = [i for group in GROUPS.values() for i in group]
    with duckdb.connect(config={"threads": 1}) as db:
        selected = db.execute(
            "SELECT file_row_number, sentence, audio.bytes FROM read_parquet(?, file_row_number=true) "
            "WHERE file_row_number IN (SELECT unnest(?))", [str(path), ids]).fetchall()
    table = {i: (" ".join(text.split()), data) for i, text, data in selected}
    rows = ((f"pcm-{group}-{i}", *table[i]) for group, indices in GROUPS.items() for i in indices)
    receipt = dict(schema="cv2-pidgin-v1", title="Nigerian Pidgin ASR dataset v1.0",
                   authors="Amina Mardiyyah Rufai, Afolabi Abeeb, Esther Oduntan, Tayo Arulogun, "
                           "Oluwabukola Adegboro, Daniel Ajisafe",
                   paper="https://arxiv.org/abs/2010.11123", url=URL, sha256=SHA,
                   license="https://creativecommons.org/licenses/by/4.0/", source_indices=GROUPS,
                   changes="Selected test rows, collapsed whitespace, resampled reference recordings "
                           "from 16 to 24 kHz and assigned synthesis parameters.")
    return write_pairs(output, voice, rows, receipt, rate=16000, language="pcm", text_language="en")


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
    except (ImportError, OSError, ValueError, wave.Error, files.Failure) as exc:
        p.error(str(exc) if isinstance(exc, (ValueError, ImportError)) else "Check data cache and new output.")
    print(_lines([result]).decode(), end="")


if __name__ == "__main__":
    main()
