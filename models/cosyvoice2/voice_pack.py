"""Private CPU prompt cache, bound to one CosyVoice 2 model and frontend ABI.

An operator must protect these files like reference recordings. Token IDs,
speaker features and UTF-8 voice names can be recovered from the tensor data.
"""
from hashlib import sha256 as digest
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import unicodedata

from core.graph import fingerprint
from core.quantization import fingerprints
from .requests import decode_request


SCHEMA = "cv2-voice-pack-v1"
PROMPT_ABI = "cv2-prompt-i32-f32-v1"
MAX_VOICES = 128
MAX_BYTES = 64 << 20
_MAX_HEADER = 256 << 10
_SHA = re.compile("[a-f0-9]{64}")
_BASE = Path(__file__).resolve().parent
_ROOT = _BASE.parents[1]
_TYPES = {"name": "U8", "text": "I32", "speech": "I32", "mel": "F32", "embedding": "F32"}


class VoicePackError(ValueError):
    """Only fixed diagnostics without file paths, voice names or prompt contents."""


def _require(ok, why="invalid voice pack"):
    if not ok:
        raise VoicePackError(why)


def _frontend():
    sources = {name: digest((_BASE / name).read_bytes()).hexdigest()
               for name in ("frontend.py", "text.py", "reading.py")}
    return fingerprint(sources)


def _identity(inventory):
    model = inventory.model_id
    _require(type(model) is str and re.fullmatch("cv2-[a-f0-9]{64}", model), "invalid model identity")
    return dict(format="pt", schema=SCHEMA, abi=PROMPT_ABI, model_id=model, frontend=_frontend())


def _local(path):
    location = Path(path).absolute()
    _require(location.anchor == "/" and location.name and ".." not in location.parts
             and not location.is_relative_to(_ROOT) and ":" not in str(location) and "\\" not in str(location),
             "use a local path outside the source tree")
    return location


def pack_path(inventory, path):
    """Validate path policy for both a new pack and an existing one."""
    try:
        p = _local(path)
        _require(p.suffix == ".safetensors" and not p.is_relative_to(inventory.root)
                 and not p.is_symlink() and p.parent.resolve(strict=True) == p.parent,
                 "use a local .safetensors outside source and model directories")
        return p
    except (OSError, RuntimeError, TypeError, ValueError):
        raise VoicePackError("invalid voice pack path") from None


def _read_regular(path, limit, *, private=False):
    """Use one stable, bounded non-link file descriptor, including for source audio."""
    location = _local(path)
    flags = os.O_DIRECTORY | os.O_PATH | os.O_NOFOLLOW
    parent = os.open("/", flags)
    try:
        for component in location.parent.parts[1:]:
            child = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        name = location.name
        first = os.stat(name, dir_fd=parent, follow_symlinks=False)
        _require(stat.S_ISREG(first.st_mode) and first.st_nlink == 1 and 0 < first.st_size <= limit,
                 "expected a bounded regular file without links")
        _require(not private or not first.st_mode & 0o077, "voice pack must be private")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as f:
            _require(os.path.samestat(first, os.fstat(fd)), "file replaced before reading")
            data = f.read(first.st_size + 1)
            last = os.fstat(fd)
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            _require(os.path.samestat(first, current) and first.st_size == last.st_size == len(data)
                     and last.st_nlink == 1 and first.st_ctime_ns == last.st_ctime_ns == current.st_ctime_ns,
                     "file changed during reading")
            return data
    finally:
        os.close(parent)


def _name(name, seen):
    _require(type(name) is str and 1 <= len(name) <= 256 and name.strip() and name.isprintable(),
             "invalid voice name")
    key = unicodedata.normalize("NFC", name)
    _require(key not in seen, "duplicate voice name")
    seen.add(key)


def _validated(prompt):
    """Revalidate under the current Prompt contract, including mutable tensor contents."""
    import torch
    from .frontend import Prompt

    _require(type(prompt) is Prompt and type(prompt.text) is tuple and type(prompt.speech) is tuple
             and (prompt.speech or not prompt.text), "inconsistent prompt kind")
    for x in (prompt.mel, prompt.embedding):
        _require(type(x) is torch.Tensor and x.device.type == "cpu" and x.layout == torch.strided
                 and x.dtype == torch.float32 and not x.requires_grad, "expected CPU FP32 prompt features")
    Prompt(prompt.text, prompt.speech, prompt.mel, prompt.embedding)
    _require(math.isfinite(float(prompt.embedding.norm())), "invalid embedding norm")


def _tensors(voices):
    import torch

    _require(type(voices) is dict and 1 <= len(voices) <= MAX_VOICES, "expected 1..128 voices")
    tensors, seen = {}, set()
    for i, (name, prompt) in enumerate(voices.items()):
        _name(name, seen)
        _validated(prompt)
        # Clone to avoid aliasing even if two registrations use the same prompt.
        base = str(i) + "."
        tensors[base + "name"] = torch.tensor(list(name.encode()), dtype=torch.uint8, device="cpu")
        tensors[base + "text"] = torch.tensor(prompt.text, dtype=torch.int32, device="cpu")
        tensors[base + "speech"] = torch.tensor(prompt.speech, dtype=torch.int32, device="cpu")
        tensors[base + "mel"] = prompt.mel.detach().contiguous().clone()
        tensors[base + "embedding"] = prompt.embedding.detach().contiguous().clone()
    return tensors


def _container(tensors, meta):
    """Use safetensors for the tensor layout. Sort metadata for reproducible file bytes."""
    from safetensors.torch import save

    meta["digest"] = fingerprint([meta, fingerprints(tensors)])
    raw = save(tensors, metadata=meta)
    end = 8 + int.from_bytes(raw[:8], "little")
    header = json.dumps(decode_request(raw[8:end]), sort_keys=True, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    _require(len(header) <= _MAX_HEADER and 8 + len(header) + len(raw) - end <= MAX_BYTES,
             "voice pack too large")
    return len(header).to_bytes(8, "little") + header + raw[end:]


def save_pack(inventory, voices, stream):
    """Write to an empty private binary file or BytesIO. Return the whole-file SHA-256."""
    _require(stream.writable() and stream.tell() == 0 and stream.seek(0, os.SEEK_END) == 0,
             "voice pack needs a new binary stream")
    if not isinstance(stream, io.BytesIO):
        meta = os.fstat(stream.fileno())
        _require(stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1 and not meta.st_mode & 0o077,
                 "voice pack needs a private regular file")
    tensors = _tensors(voices)
    data = _container(tensors, dict(_identity(inventory), rows=str(len(voices))))
    _require(stream.write(data) == len(data), "short voice pack write")
    return digest(data).hexdigest()


def _descriptor(entry, dtype, shape, size):
    _require(type(entry) is dict and entry.keys() == {"dtype", "shape", "data_offsets"}
             and entry["dtype"] == dtype)
    dims, offsets = entry["shape"], entry["data_offsets"]
    _require(type(dims) is list and all(type(d) is int for d in dims) and dims == shape
             and type(offsets) is list and len(offsets) == 2 and all(type(d) is int for d in offsets))
    start, end = offsets
    _require(0 <= start <= end <= size and end - start == math.prod(shape) * (1 if dtype == "U8" else 4))
    return start, end


def _metadata(data):
    length = int.from_bytes(data[:8], "little")
    _require(0 < length <= _MAX_HEADER and length % 8 == 0 and len(data) > 8 + length and data[8:9] == b"{",
             "invalid voice pack header")
    header = decode_request(data[8:8+length])
    _require(type(header) is dict)
    meta = header.pop("__metadata__", None)
    return meta, header, length


def check_frontend(path, sha256):
    """Detect stale packs before starting an engine. read_pack still verifies every binding."""
    data = _read_regular(path, MAX_BYTES, private=True)
    _require(digest(data).hexdigest() == sha256, "voice pack SHA-256 mismatch")
    meta, _, _ = _metadata(data)
    _require(type(meta) is dict and meta.get("abi") == PROMPT_ABI and meta.get("frontend") == _frontend(),
             "Voice pack frontend mismatch. Use --voices with the original voices.json and approved WAVs "
             "or rebuild with this release's --cli voices and supply its new SHA-256.")


def _header(inventory, data):
    """Reject unbounded shapes, gaps, overlaps and extra keys before tensor allocation."""
    meta, header, length = _metadata(data)
    expected = _identity(inventory)
    _require(type(meta) is dict and meta.keys() == expected.keys() | {"rows", "digest"}
             and all(type(v) is str for v in meta.values()) and _SHA.fullmatch(meta["digest"])
             and re.fullmatch("[1-9][0-9]{0,2}", meta["rows"]), "invalid voice pack metadata")
    _require(all(meta[k] == v for k, v in expected.items()), "voice pack model or frontend mismatch. "
             "Rebuild from the original approved recordings with the selected model and current release.")
    count = int(meta["rows"])
    _require(1 <= count <= MAX_VOICES and header.keys() ==
             {f"{i}.{k}" for i in range(count) for k in _TYPES}, "unexpected voice pack entries")
    size, spans = len(data)-8-length, []
    for i in range(count):
        row = {k: header[f"{i}.{k}"] for k in _TYPES}
        lengths = {}
        for k, maximum in (("name", 1024), ("text", 1024), ("speech", 750)):
            item = row[k]
            _require(type(item) is dict and type(item.get("shape")) is list and len(item["shape"]) == 1)
            n = item["shape"][0]
            _require(type(n) is int and (1 if k == "name" else 0) <= n <= maximum)
            lengths[k] = n
        _require(lengths["speech"] or not lengths["text"], "inconsistent prompt kind")
        shapes = dict({k: [n] for k, n in lengths.items()}, mel=[1, 2*lengths["speech"], 80], embedding=[1, 192])
        for k, dtype in _TYPES.items():
            spans.append(_descriptor(row[k], dtype, shapes[k], size))
    cursor = 0
    for start, end in sorted(spans):
        _require(start == cursor, "non-contiguous voice pack")
        cursor = end
    _require(cursor == size, "trailing or missing voice features")
    return meta, count


def _decode(inventory, raw):
    meta, count = _header(inventory, raw)
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import load
    from .frontend import Prompt

    try:
        # The service may have changed PyTorch's default device. Keep empty
        # SFT/cross-lingual tensors on the CPU as well as the nonempty rows.
        with torch.device("cpu"):
            tensors = load(raw)
    except (SafetensorError, RuntimeError, TypeError, ValueError, OverflowError):
        raise ValueError("invalid voice pack tensors") from None
    stored = meta.pop("digest")
    _require(stored == fingerprint([meta, fingerprints(tensors)]), "voice pack contents changed")
    voices, seen = {}, set()
    for i in range(count):
        row = {k: tensors[f"{i}.{k}"] for k in _TYPES}
        name = bytes(row["name"].tolist()).decode("utf-8")
        _name(name, seen)
        prompt = Prompt(tuple(row["text"].tolist()), tuple(row["speech"].tolist()), row["mel"], row["embedding"])
        _require(math.isfinite(float(prompt.embedding.norm())), "invalid embedding norm")
        voices[name] = prompt
    return voices


def read_pack(inventory, path, *, sha256=None):
    """Return a complete new prompt dictionary or fail before registering any voice."""
    try:
        _require(sha256 is None or (type(sha256) is str and _SHA.fullmatch(sha256)), "invalid voice pack SHA-256")
        raw = _read_regular(pack_path(inventory, path), MAX_BYTES, private=True)
        _require(sha256 is None or digest(raw).hexdigest() == sha256, "voice pack SHA-256 mismatch")
        return _decode(inventory, raw)
    except (OSError, UnicodeError, TypeError, KeyError, RecursionError, OverflowError):
        raise ValueError("invalid or inaccessible private voice pack") from None
