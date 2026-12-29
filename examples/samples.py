"""Create two public synthetic speech fixtures using FFmpeg with the Flite filter."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import wave

SAMPLES = {"speech": "Please open the window and turn on the light.",
           "reference": "Good morning. The weather is beautiful today. Would you like a cup of coffee?"}


def generate(directory):
    if directory.exists() or directory.is_symlink():
        raise ValueError("choose a new output directory")
    directory = directory.resolve()
    if directory.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("keep generated audio outside the checkout")
    directory.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    with tempfile.TemporaryDirectory(dir=directory.parent) as folder:
        output = Path(folder) / "samples"
        output.mkdir()
        for name, words in SAMPLES.items():
            reference = output / (name + ".txt")
            reference.write_text(words + "\n", encoding="utf-8")
            # Only fixed text and the public Flite SLT voice, no user input or network.
            pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                                           "-i", f"flite=textfile={name}.txt:voice=slt",
                                           "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                                          cwd=output, timeout=30)
            if not (32000 <= len(pcm) <= 320000 and len(pcm) % 2 == 0 and any(pcm)):
                raise ValueError("unexpected PCM from Flite")
            path = output / (name + ".wav")
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(pcm)
            rows[name] = dict(sha256=sha256(path.read_bytes()).hexdigest(), frames=len(pcm) // 2, rate=16000)
        if directory.exists() or directory.is_symlink():
            raise ValueError("output appeared during generation")
        output.rename(directory)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(generate(args.output), indent=2))
    except (subprocess.SubprocessError, ValueError, OSError) as exc:
        parser.error(f"{exc}. Install FFmpeg with the flite filter.")
