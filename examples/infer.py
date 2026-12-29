"""Local, one-model SDK examples. Use a new private output folder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import wave

FAMILIES = ("whisper", "cosyvoice2", "parakeet", "nemotron", "canary")
TEXT = "Please open the window and turn on the light."


def packets(wav):
    while chunk := wav.readframes(1280):
        yield chunk


def identity(result):
    run = result.execution
    return dict(family=run.family, model_id=run.model_id, device=run.device,
                precision=run.precision, profile=run.profile)


def speech(av, model, samples, out, device):
    reference = str(samples / "reference.wav")
    words = (samples / "reference.txt").read_text(encoding="utf-8").strip()
    options = dict(prompt_wav=reference, prompt_text=words, seed=42)
    result = av.synthesize(model, TEXT, device=device, **options)
    result.save(out / "speech.wav")
    counts = []
    digest = sha256()
    with av.stream("cosyvoice2", model, TEXT, task="synthesize", require="output",
                   model_options={"device": device}, **options) as chunks:
        with wave.open(str(out / "stream.wav"), "wb") as wav:
            wav.setparams((1, 2, result.sample_rate, 0, "NONE", "not compressed"))
            for packet in chunks:
                if not packet or len(packet) % 2:
                    raise ValueError("invalid PCM16 chunk")
                wav.writeframesraw(packet)
                counts.append(len(packet) // 2)
                digest.update(packet)
    if not counts:
        raise ValueError("empty audio stream")
    return dict(execution=identity(result), sample_rate=result.sample_rate, frames=result.frames,
                pcm_sha256=sha256(result.pcm).hexdigest(), stream_frames=counts,
                stream_pcm_sha256=digest.hexdigest())


def recognize(av, family, model, samples, out, device):
    source = str(samples / "speech.wav")
    options = {"language": "en"} if family in ("whisper", "canary") else {}
    settings = {}
    if family == "whisper":
        settings.update(registry=out / "registry", compute_type="float16")
        options.update(beam_size=1, word_timestamps=True)
    result = av.transcribe(model, source, family=family, device=device, model_options=settings, **options)
    report = dict(execution=identity(result), text=result.text)
    if family == "canary":
        translated = av.translate(model, source, family=family, device=device, language="en", target_language="es")
        report.update(translation=translated.text, translation_execution=identity(translated))
    if family in ("parakeet", "canary"):
        batch = av.run(family, model, [source, source], task="transcribe", execution_mode="batch",
                       model_options={"device": device}, batch_size=2, **options)
        report.update(batch=[row.text for row in batch], batch_execution=[identity(row) for row in batch])
    if family == "whisper":
        report["word_count"] = sum(len(line.words or ()) for line in result.segments)
        with av.stream(family, model, source, task="transcribe", require="windowed", language="en",
                       model_options={"device": device, **settings}) as rows:
            report["windowed"] = [dict(start=s.start, end=s.end, text=s.text) for s in rows]
    elif family == "nemotron":
        with wave.open(source, "rb") as wav:
            if wav.getparams()[:3] != (1, 2, 16000) or wav.getcomptype() != "NONE":
                raise ValueError("use mono PCM16 at 16 kHz")
            with av.stream(family, model, packets(wav), task="transcribe", require="native",
                           model_options={"device": device}) as events:
                report["stream"] = [dict(samples=u.samples, final=u.final, text=u.text) for u in events]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("model", type=Path)
    parser.add_argument("samples", type=Path, help="directory produced by samples.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "npu:0"), default="cpu")
    args = parser.parse_args()
    import ascendvox as av
    out = args.output
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if args.family == "cosyvoice2":
        result = speech(av, str(args.model), args.samples, out, args.device)
    else:
        result = recognize(av, args.family, str(args.model), args.samples, out, args.device)
    result["sdk"] = av.__version__
    data = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
    (out / "result.json").write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
