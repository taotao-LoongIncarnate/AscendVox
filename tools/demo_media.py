"""Export the approved synthetic CPU demo only. No uploads or arbitrary directory copies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "docs/site/demo.json"
SYNTHETIC = "Please open the window and turn on the light."
MEDIA = {"input.wav": 16000, "reference.wav": 16000, "reply.wav": 24000, "chunks.wav": 24000}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def details(path, rate):
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= 1024**2,
            "untrusted demo file")
    with wave.open(str(path), "rb") as wav:
        n = wav.getnframes()
        pcm = wav.readframes(n)
        require(wav.getparams()[:3] == (1, 2, rate) and wav.getcomptype() == "NONE"
                and 0 < n <= 10 * rate and len(pcm) == 2*n and any(pcm), "invalid demo WAV")
    return dict(sha256=sha256(path.read_bytes()).hexdigest(), rate=rate,
                frames=n, pcm=sha256(pcm).hexdigest())


def validate(data):
    require(set(data["files"]) == set(MEDIA), "wrong demo file set")
    rows = data["events"]
    count = data["files"]["input.wav"]["frames"]
    require([row["samples"] for row in rows] == [*range(1280, count, 1280), count, count]
            and all(set(r) == {"samples", "final", "text"} and SYNTHETIC.startswith(r["text"])
                    and r["final"] is (i == len(rows) - 1) for i, r in enumerate(rows))
            and rows[-1]["text"] == SYNTHETIC, "unexpected native stream")
    require(all(type(i) is int and i > 0 for i in data["chunks"])
            and sum(data["chunks"]) == data["files"]["chunks.wav"]["frames"], "wrong packet lengths")


def inventory():
    data = json.loads(PUBLIC.read_bytes())
    validate(data)
    return data


def verify(folder):
    record = inventory()
    require(folder.resolve(strict=True) == folder and folder.is_dir(), "use a real media directory")
    for name, rate in MEDIA.items():
        require(details(folder / name, rate) == record["files"][name], "unapproved demo bytes: " + name)
    return record


def export(samples, voice, stream, output, review=False):
    files = {"input.wav": samples / "speech.wav", "reference.wav": samples / "reference.wav",
             "reply.wav": voice / "speech.wav", "chunks.wav": voice / "stream.wav"}
    tts, asr = [json.loads((p / "result.json").read_bytes()) for p in (voice, stream)]
    for result, family in ((tts, "cosyvoice2"), (asr, "nemotron")):
        require(result["execution"]["family"] == family and result["execution"]["device"] == "cpu",
                "use the two CPU example outputs")
    data = dict(files={n: details(p, MEDIA[n]) for n, p in files.items()},
                chunks=tts["stream_frames"], events=asr["stream"],
                models={r["execution"]["family"]: r["execution"]["model_id"] for r in (tts, asr)})
    require(data["files"]["reply.wav"]["pcm"] == tts["pcm_sha256"]
            and data["files"]["chunks.wav"]["pcm"] == tts["stream_pcm_sha256"], "output PCM mismatch")
    validate(data)
    if review:
        # Print only metadata for a new manual review. Never approve or copy new recordings here.
        print(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2))
        return
    require(data == inventory(), "demo differs from reviewed fixtures, keep the outputs private")
    require(not output.exists() and not output.is_symlink() and not output.resolve().is_relative_to(ROOT),
            "choose a new external destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "media"
        stage.mkdir()
        for name, src in files.items():
            (stage / name).write_bytes(src.read_bytes())
        verify(stage)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("samples", "voice", "stream"):
        parser.add_argument("--" + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--review", action="store_true")
    args = parser.parse_args()
    export(args.samples.absolute(), args.voice.absolute(), args.stream.absolute(), args.output, args.review)
