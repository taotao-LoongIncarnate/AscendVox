"""Stream an authorized mono PCM16 WAV and display partial and final text."""

import argparse
import json
import wave
from pathlib import Path


def packets(source, samples):
    while packet := source.readframes(samples):
        yield packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Nemotron Speech Streaming EN 0.6B export")
    parser.add_argument("audio", type=Path, help="16 kHz mono signed PCM16 WAV")
    parser.add_argument("--device", default="cpu", help="cpu or a supported device such as npu:0")
    args = parser.parse_args()

    with wave.open(str(args.audio), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                audio.getcomptype()) != (1, 2, 16000, "NONE") or not audio.getnframes():
            parser.error("provide a nonempty 16 kHz mono PCM16 WAV")

        import ascendvox as av

        with av.stream(
            "nemotron", str(args.model), packets(audio, 1280), task="transcribe",
            require="native", model_options={"device": args.device},
        ) as updates:
            for event in updates:
                print(json.dumps({
                    "samples": event.samples,
                    "final": event.final,
                    "text": event.text,
                }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
