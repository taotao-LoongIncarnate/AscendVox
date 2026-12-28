"""Read local NeMo exports without importing targets or extracting archive paths."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import TemporaryFile
import unicodedata

from core.graph import fingerprint


def _name(name):
    name = name.removeprefix("./")
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts or name != path.as_posix()
            or "\\" in name or "\0" in name):
        raise ValueError("unsafe NeMo member path")
    return name


def _yaml(data):
    import yaml

    class Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
        def construct_mapping(self, node, deep=False):
            values = super().construct_mapping(node, deep=deep)
            if len(values) != len(node.value):
                raise ValueError("duplicate NeMo configuration key")
            return values

    try:
        config = yaml.load(data, Loader=Loader)
    except yaml.YAMLError as exc:
        raise ValueError("invalid model_config.yaml") from exc
    if not isinstance(config, dict) or any(not isinstance(config.get(k), dict)
                                           for k in ("preprocessor", "encoder", "tokenizer")):
        raise ValueError("expected a complete ASR model_config.yaml")
    return config


def _digest(stream):
    h = hashlib.sha256()
    while chunk := stream.read(4 << 20):
        h.update(chunk)
    stream.seek(0)
    return h.hexdigest()


def _snapshot(fd):
    st = os.fstat(fd.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _plain_tar(archive, stack, *, limit=64 << 30):
    """Spool a compressed archive once before torch.load seeks inside its ZIP.

    A reverse seek through a gzip stream otherwise decompresses the checkpoint
    again. The private temporary file has no archive-controlled filename.
    """
    magic = archive.read(6)
    archive.seek(0)
    if magic.startswith(b"\x1f\x8b"):
        from gzip import GzipFile as Reader
        reader = Reader(fileobj=archive, mode="rb")
    elif magic.startswith(b"BZh"):
        from bz2 import BZ2File
        reader = BZ2File(archive)
    elif magic == b"\xfd7zXZ\x00":
        from lzma import LZMAFile
        reader = LZMAFile(archive)
    else:
        return archive
    plain = stack.enter_context(TemporaryFile(mode="w+b"))
    size = 0
    with reader:
        while part := reader.read(4 << 20):
            size += len(part)
            if size > limit:
                raise ValueError("compressed NeMo archive exceeds the expanded size limit")
            plain.write(part)
    plain.seek(0)
    return plain


@dataclass(frozen=True)
class Bundle:
    config: dict
    tokenizer: object
    weights: str
    metadata: str
    vocabulary: str
    container: str
    state: dict | None
    tensor_bytes: int
    source_format: str = "nemo"

    @property
    def model_id(self):
        return fingerprint(["fastconformer-v1", self.weights, self.metadata, self.vocabulary])


@contextmanager
def _members(path):
    """Only open the config, referenced tokenizer and main checkpoint.

    The optional timestamp ASR in Canary can be larger than the decoder itself.
    Its token IDs and weights belong to a different model.
    """
    with ExitStack() as stack:
        opened = {}

        def stable(file):
            if file.is_symlink() or not file.is_file():
                raise ValueError(f"missing or linked model component: {file.name}")
            handle = stack.enter_context(file.open("rb"))
            opened[file] = (handle, _snapshot(handle))
            return handle

        if path.is_dir():
            def member(name, limit):
                file = path / _name(name)
                if file.resolve(strict=True) != file:
                    raise ValueError("linked NeMo member")
                fp = stable(file)
                size = _snapshot(fp)[2]
                if not 0 < size <= limit:
                    raise ValueError(f"invalid size for {name}")
                return fp, size

            yield member, ""
        else:
            archive = stable(path)
            archive_digest = _digest(archive)
            with tarfile.open(fileobj=_plain_tar(archive, stack), mode="r:") as tar:
                index = {}
                for item in tar:
                    if item.isdir() and item.name in ("", ".", "./"):
                        continue
                    name = _name(item.name)
                    if item.isdir():
                        continue
                    if (not item.isfile() or item.sparse is not None or name in index
                            or len(index) >= 1024 or item.offset_data + item.size > 64 << 30):
                        raise ValueError("unsupported or duplicate NeMo archive member")
                    index[name] = item

                def member(name, limit):
                    item = index.get(_name(name))
                    if item is None or not 0 < item.size <= limit:
                        raise ValueError(f"missing or invalid size for {name}")
                    return stack.enter_context(tar.extractfile(item)), item.size

                yield member, archive_digest
        for file, (fp, before) in opened.items():
            if _snapshot(fp) != before or not os.path.samestat(os.fstat(fp.fileno()), file.stat()):
                raise ValueError("model source changed during load")


def _vocabulary(cfg, tokenizer):
    if cfg.get("prompt_format") in ("canary", "canary2"):
        return
    vocab = [tokenizer.id_to_piece(i) for i in range(len(tokenizer))]
    head = cfg.get("joint", cfg.get("decoder", {}))
    if not isinstance(head, dict) or head.get("vocabulary") != vocab:
        raise ValueError("ordered head vocabulary differs from the SentencePiece model")
    aux = cfg.get("aux_ctc", {}).get("decoder", {}).get("vocabulary")
    if (aux and aux != vocab) or (cfg.get("labels") and cfg["labels"] != vocab):
        raise ValueError("inconsistent label or auxiliary vocabulary")
    for size in (head.get("num_classes"), cfg.get("decoder", {}).get("vocab_size")):
        if size not in (None, -1, len(vocab)):
            raise ValueError("vocabulary size differs from the head")


def load_nemo(source, *, tensors=True, expected_id=None):
    """Check local bytes on every open, including metadata-only inspection.

    The container digest records provenance. Model identity uses the actual
    components so a byte-preserving unpack does not change the owner.
    """
    import sentencepiece as sp

    path = Path(source).expanduser().resolve(strict=True)
    with _members(path) as (member, container):
        raw = member("model_config.yaml", 16 << 20)[0].read()
        cfg = _yaml(raw)
        if cfg["tokenizer"].get("type") == "agg" and cfg.get("prompt_format") in ("canary", "canary2"):
            from models.canary import load_aggregate
            tokenizer, vocabulary = load_aggregate(cfg, member)
        else:
            tok = cfg["tokenizer"].get("model_path")
            if not isinstance(tok, str):
                raise ValueError("a local tokenizer.model_path is required")
            proto = member(tok.removeprefix("nemo:"), 64 << 20)[0].read()
            tokenizer = sp.SentencePieceProcessor(model_proto=proto)
            _vocabulary(cfg, tokenizer)
            vocabulary = hashlib.sha256(proto).hexdigest()
        ckpt, size = member("model_weights.ckpt", 32 << 30)
        result = Bundle(cfg, tokenizer, _digest(ckpt), hashlib.sha256(raw).hexdigest(),
                        vocabulary, container, None, size)
        if expected_id is not None and expected_id != result.model_id:
            raise ValueError("unexpected model identity")
        if tensors:
            import torch
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            if not isinstance(state, dict) or not state or any(
                not isinstance(k, str) or type(v) is not torch.Tensor or v.layout != torch.strided
                for k, v in state.items()
            ):
                raise ValueError("expected a flat dense NeMo state_dict")
            result = Bundle(cfg, tokenizer, result.weights, result.metadata, result.vocabulary,
                            container, state, size)
        return result


def load_source(source, *, tensors=True, expected_id=None):
    """Select the serialization from local components, never a model name."""
    path = Path(source).expanduser().resolve(strict=True)
    if path.is_dir():
        names = {p.name for p in path.iterdir()}
        if "config.json" in names and any(name.endswith(".safetensors") for name in names):
            if "model_config.yaml" in names or "model_weights.ckpt" in names:
                raise ValueError("ambiguous NeMo and Transformers directory")
            from .huggingface import load_hf
            return load_hf(path, tensors=tensors, expected_id=expected_id)
    return load_nemo(path, tensors=tensors, expected_id=expected_id)


class TextCodec:
    """NeMo BPE text conventions, including the one-space punctuation rule."""
    def __init__(self, cfg, tokenizer):
        self.tokenizer = tokenizer
        pieces = (tokenizer.id_to_piece(i) for i in range(len(tokenizer)))
        marks = {char for piece in pieces if not piece.startswith(("▁", "##"))
                 and not (piece.startswith("[") and piece.endswith("]"))
                 and not (piece.startswith("<") and piece.endswith(">"))
                 for char in piece if unicodedata.category(char).startswith("P")}
        self.pattern = re.compile(r"\s(?=[" + re.escape("".join(sorted(marks))) + "])") if marks else None
        decoding = cfg.get("decoding", {})
        self.strip_tags = decoding.get("strip_lang_tags", False)
        if self.strip_tags and decoding.get("lang_tag_pattern") is not None:
            raise ValueError("custom language-tag patterns are not supported")

    def decode(self, ids):
        text = self.tokenizer.decode_ids(list(ids))
        if self.pattern:
            text = self.pattern.sub("", text)
        if self.strip_tags:
            text = re.sub(r"\s*<[a-z]{2}-[A-Z]{2}>", "", text).strip()
        return text
