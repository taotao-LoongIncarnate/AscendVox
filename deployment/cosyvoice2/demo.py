"""Assemble an optional, offline SFT trial from the pinned FunAudioLLM speaker table."""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deployment.cosyvoice2.package import HERE, ROOT, read, rows
from deployment.cosyvoice2.verify import digest, require
from models.cosyvoice2.inventory import inspect_model
from models.cosyvoice2.voice_pack import save_pack
from sdk._files import _new_file
from tools.cv2_fetch import MODEL_ID

BASE = "CV2-Speakers"
REVISION = "fbb71de2afe387ed854eebd80b9f3d078c6b9869"
TABLE = "e3b1d62ca87cdcb25a9003fa0c8f2cba5c94f55b0d5f80f0b63ef8c22d919cfc"
CARD = "13b251e689c546090c41c5ebb86e9569f79da5e80ab2df2e61df9fce478dfb92"
LAUNCH = b"""#!/usr/bin/env bash
set -euo pipefail
umask 077
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
if [[ $# == 0 || ! -f "$1" ]]; then
    echo 'Usage: bash start.sh ./install-cv2.sh --into "$HOME/cv2" --card 0' >&2
    echo '       bash start.sh "$HOME/cv2/launch.sh" --card 0' >&2
    exit 2
fi
launcher=$1
shift
(cd -- "$here" && sha256sum --quiet -c SHA256SUMS)
exec bash -- "$launcher" "$@" --voices "$here" --voice-pack-sha256 @DIGEST@ --first-request "$here/first.json"
"""


def request(text, **fields):
    row = dict(**fields, voice="英文女", mode="sft", text=text, text_language="en", seed=1111, stream=True)
    return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")


def contents(kit, model, table, card):
    source = read(table.absolute())
    notice = read(card.absolute())
    require(sha256(source).hexdigest() == TABLE and sha256(notice).hexdigest() == CARD,
            "expected the CosyVoice-300M-SFT table and model card from " + REVISION)
    inv = inspect_model(model)
    require(inv.model_id == MODEL_ID, "the trial requires the pinned CosyVoice2-0.5B model")
    import torch
    from models.cosyvoice2.frontend import Prompt
    speakers = torch.load(io.BytesIO(source), map_location="cpu", weights_only=True)
    voices = {key: Prompt.from_table(row) for key, row in sorted(speakers.items())}
    buf = io.BytesIO()
    pin = save_pack(inv, voices, buf)
    menu = read(kit.resolve(strict=True) / "examples/ivr.jsonl")
    entries = [json.loads(line) for line in menu.splitlines()]
    require([r["id"] for r in entries] == ["payments", "support", "repeat"], "unexpected kit menu")
    return {
        "voices.safetensors": buf.getvalue(),
        "first.json": request("Welcome. Your voice service is ready."),
        "menu.jsonl": b"".join(request(r["text"], id=r["id"]) for r in entries),
        "start.sh": LAUNCH.replace(b"@DIGEST@", pin.encode("ascii")),
        "MODEL-CARD.txt": notice,
        "Apache-2.0.txt": read(ROOT / "licenses/Apache-2.0.txt"),
        "START-HERE.md": read(HERE / "SFT-TRIAL.md"),
    }


def build(output, **inputs):
    entries = contents(**inputs)
    entries["SHA256SUMS"] = rows({k: sha256(v).hexdigest() for k, v in entries.items()})
    with _new_file(output.absolute()) as stream, tarfile.open(fileobj=stream, mode="w:",
                                                             format=tarfile.GNU_FORMAT) as archive:
        for name, data in sorted(entries.items()):
            info = tarfile.TarInfo(BASE + "/" + name)
            info.mode = 0o700 if name == "start.sh" else 0o600
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return digest(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "model", "table", "card", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    os.umask(0o077)
    try:
        print(build(**vars(parser.parse_args())))
    except (ValueError, OSError, tarfile.TarError) as exc:
        parser.error(str(exc))
