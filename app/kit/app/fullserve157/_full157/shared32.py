from pathlib import Path
import json,hashlib
from . import decoder_opt as old,whisper_backend as hf
D=Path(__file__).resolve().parent
def sha(p):
    if isinstance(p,bytes):return hashlib.sha256(p).hexdigest()
    h=hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda:f.read(4194304),b""):h.update(data)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
