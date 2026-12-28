"""One short144 utterance. Only final=True commits the text."""
import argparse
import json
import wave
from faster_whisper.ascend import ShortSession

def main():
    p = argparse.ArgumentParser()
    p.add_argument("wav", help="One 16 kHz, signed PCM16 mono WAV, up to four seconds")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--language", required=True, help="A language enabled by the running model")
    p.add_argument("--expect-id", help="Pin a registered model ID on all requests and replies")
    a = p.parse_args()
    with wave.open(a.wav, "rb") as src:
        if (src.getnchannels(), src.getsampwidth(), src.getframerate(), src.getcomptype()) != (1, 2, 16000, "NONE"):
            p.error("Expected mono 16 kHz PCM16")
        n = src.getnframes()
        if not 1 <= n <= 64000:
            p.error("Expected 1 to 64000 samples")
        audio = src.readframes(n)
        if len(audio) != n * 2:
            p.error("Truncated WAV")
    with ShortSession(a.port, a.language, timeout=30, expected_id=a.expect_id) as stream:
        for i in range(0, len(audio), 32000):
            chunk = audio[i:i + 32000]
            result = stream.feed(chunk, final=(i + len(chunk) == len(audio)))
            print(json.dumps(dict(final=result.final, samples=result.samples, text=result.text),
                             ensure_ascii=False))

if __name__ == "__main__":
    main()
