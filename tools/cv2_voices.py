"""Build a private CosyVoice 2 prompt pack using only local CPU frontends."""
import argparse
import io
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cosyvoice2.inventory import inspect_model
from models.cosyvoice2.requests import decode_request
from models.cosyvoice2.text import Text, normalize
from models.cosyvoice2.voice_pack import (MAX_VOICES, SCHEMA, VoicePackError, _local, _name, _read_regular, _require,
                                         pack_path, save_pack)
from sdk.cosyvoice2 import _new_file


def _manifest(path):
    """The SDK JSON schema, with strict local paths and bounded voice count."""
    path = _local(path)
    manifest = decode_request(_read_regular(path, 1 << 20))
    _require(type(manifest) is dict and 1 <= len(manifest) <= MAX_VOICES, "invalid voice count")
    seen, rows = set(), []
    for name, row in manifest.items():
        _name(name, seen)
        _require(type(row) is dict and row.keys() == {"prompt_wav", "prompt_text"},
                 "invalid voice manifest fields")
        text, audio = row["prompt_text"], row["prompt_wav"]
        _require(type(text) is str and len(text) <= 4096 and type(audio) is str and audio
                 and not audio.startswith("//"), "invalid voice manifest entry")
        wav = _local(path.parent / audio)
        _require(wav.is_relative_to(path.parent), "voice audio outside manifest directory")
        rows.append((name, normalize(text), wav))
    return rows


def _audio(path):
    raw = _read_regular(path, 64 << 20)
    # libsndfile may shorten a damaged WAV silently. Check its container first.
    if raw[:4] == b"RIFF" or path.suffix.lower() == ".wav":
        _require(len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
                 and int.from_bytes(raw[4:8], "little") == len(raw) - 8, "invalid prompt RIFF")
        i = 12
        chunks = {}
        while i < len(raw):
            _require(i + 8 <= len(raw), "truncated prompt WAV")
            kind, size = struct.unpack_from("<4sI", raw, i)
            i += 8
            if kind in (b"fmt ", b"data"):
                _require(kind not in chunks and i + size <= len(raw), "invalid prompt WAV chunks")
                chunks[kind] = memoryview(raw)[i:i+size]
            i += size + size % 2
        fmt = chunks.get(b"fmt ", b"")
        frames = len(chunks.get(b"data", b""))
        width = int.from_bytes(fmt[12:14], "little")
        _require(i == len(raw) and len(fmt) >= 16 and width and frames and frames % width == 0,
                 "truncated prompt WAV frames")
    return io.BytesIO(raw)


def _extract(inventory, rows):
    from models.cosyvoice2.frontend import AcousticFrontend

    tokenizer = Text(inventory)
    prompts = [(name, tokenizer.encode(text), wav) for name, text, wav in rows]
    _require(all(len(tokens) <= 1024 for _, tokens, _ in prompts), "prompt text too long")
    del tokenizer
    frontend = AcousticFrontend(inventory)
    voices = {}
    for name, tokens, wav in prompts:
        with _audio(wav) as audio:
            voices[name] = frontend.extract(tokens, audio)
    return voices


def prepare(model_dir, voices, output, *, trusted_frontends=None):
    rows = _manifest(voices)
    inventory = inspect_model(model_dir, trusted_frontends=trusted_frontends)
    target = pack_path(inventory, output)
    with _new_file(target) as stream:
        prompts = _extract(inventory, rows)
        for asset in inventory.files:
            inventory.path(asset.name)
        sha = save_pack(inventory, prompts, stream)
        size = stream.tell()
    return dict(schema=SCHEMA, model_id=inventory.model_id, rows=len(prompts), bytes=size, sha256=sha)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid arguments. Use --help for usage.\n")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--voices", type=Path, required=True, help="local UTF-8 JSON voice manifest")
    parser.add_argument("--output", type=Path, required=True, help="new private .safetensors outside source/model")
    parser.add_argument("--threads", type=int, choices=range(1, 65), default=1, metavar="N",
                        help="PyTorch CPU threads during preparation, 1..64 (default 1)")
    parser.add_argument("--campplus-sha256")
    parser.add_argument("--speech-tokenizer-sha256")
    args = parser.parse_args(argv)
    pins = {"campplus.onnx": args.campplus_sha256, "speech_tokenizer_v2.onnx": args.speech_tokenizer_sha256}
    try:
        import torch
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(args.threads)
            result = prepare(args.model_dir, args.voices, args.output,
                             trusted_frontends={k: v for k, v in pins.items() if v is not None})
        finally:
            torch.set_num_threads(previous)
    except VoicePackError as exc:
        print("Voice pack creation failed. " + str(exc), file=sys.stderr)
        return 1
    except FileExistsError:
        print("Voice pack output already exists. Choose a new private file.", file=sys.stderr)
        return 1
    except Exception:
        # Backend exceptions may contain filenames, source content or raw tensor values.
        print("Voice pack creation failed. Check model, inputs, dependencies and private output.", file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
