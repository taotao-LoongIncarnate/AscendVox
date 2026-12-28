"""Stage the public files= interface for the same verified directory importer."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .registry import SHARD
from .ggml import MAGIC as GGML_MAGIC
from .shape import require
from .torch_zip import INDEX as TORCH_INDEX, SHARD as TORCH_SHARD, OPENAI

# Data files only, at one level. The importer validates actual roles, tensor
# contents, aliases, vocabulary, indexing and identity after staging.
_METADATA = {
    "config.json", "preprocessor_config.json", "processor_config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json", "added_tokens.json", "vocab.json",
    "merges.txt", "special_tokens_map.json", "normalizer.json",
    "model.safetensors.index.json", "vocabulary.txt", "vocabulary.json", TORCH_INDEX,
}
GGML_FILE = re.compile(r"(?:ggml[-.][A-Za-z0-9_.-]{1,144}\.bin|[A-Za-z0-9][A-Za-z0-9_.-]{0,149}\.ggml)")


def _copy(value, out):
    if isinstance(value, (bytes, bytearray, memoryview)):
        out.write(value)
        return
    require(callable(getattr(value, "read", None)), "files= expects bytes or binary streams")
    start = value.tell() if getattr(value, "seekable", lambda: False)() else None
    try:
        while True:
            data = value.read(4 << 20)
            require(isinstance(data, bytes), "files= streams must produce bytes")
            if not data:
                break
            out.write(data)
    finally:
        if start is not None:
            value.seek(start)


@contextmanager
def model_files(files):
    """Preserve the user's mapping and never materialize a supplied path."""
    require(isinstance(files, Mapping) and 1 <= len(files) <= 256 + len(_METADATA),
            "expected a nonempty local model file mapping")
    entries = tuple(files.items())
    for name, _ in entries:
        require(isinstance(name, str) and (name in _METADATA or name in ("model.bin","pytorch_model.bin") or
                SHARD.fullmatch(name) or TORCH_SHARD.fullmatch(name) or OPENAI.fullmatch(name)
                or GGML_FILE.fullmatch(name)),
                "unsupported model filename")
    with TemporaryDirectory(prefix="asc-whisper-import-") as folder:
        root = Path(folder)
        for name, value in entries:
            with (root / name).open("xb") as out:
                _copy(value, out)
                require(out.tell() > 0, "empty model file: " + name)
            if GGML_FILE.fullmatch(name):
                with (root/name).open("rb") as block:
                    require(block.read(4)==GGML_MAGIC,"expected a whisper.cpp GGML file")
            elif name!="model.bin" and name.endswith((".pt",".bin")):
                with (root/name).open("rb") as block:
                    require(block.read(4)==b"PK\x03\x04","torch ZIP container required")
        yield root
