from pathlib import Path
import hashlib, json
from calibration812 import read_items

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def asjson(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()
