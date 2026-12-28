"""Bind a local installation script to the exact archives chosen by a release maintainer."""
import argparse
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deployment.cosyvoice2.verify import ARCHIVE, digest, require
from sdk._files import _new_file
from tools.cv2_fetch import REVISION


def build(kit, model, image, output):
    require(re.fullmatch(r"AscendVox-CosyVoice2-[0-9][A-Za-z0-9.-]*\.tar", kit.name), "unexpected kit name")
    require(model.name == f"CosyVoice2-0.5B-{REVISION[:7]}.tar", "unexpected model archive name")
    require(image is None or image.name == ARCHIVE, "unexpected Docker archive name")
    template = Path(__file__).with_name("install.sh.in").read_text(encoding="utf-8")
    values = dict(DEFAULT_NAME=kit.stem, KIT=kit.name, MODEL=model.name, KIT_HASH=digest(kit),
                  MODEL_HASH=digest(model), IMAGE_HASH=digest(image) if image is not None else "")
    for key, value in values.items():
        field = f"@{key}@"
        require(template.count(field) == 1, "invalid installer template")
        template = template.replace(field, value)
    with _new_file(output) as stream:
        stream.write(template.encode("utf-8"))
    return digest(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--image", type=Path, help="matching Docker archive")
    backend.add_argument("--native-only", dest="image", action="store_const", const=None,
                         help="build a native installer without Docker")
    for option in ("kit", "model", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        print(build(**vars(args)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
