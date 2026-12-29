# Listen and follow a stream

[中文](demo.zh-CN.md) · [First run](start.md) · [Offline site](site/README.md)

Open this page in the generated media edition of the documentation for audio controls. The plain Markdown and default site carry the transcript and packet metadata without media. The full offline site works from a local file with no microphone, model, account or server.

## What to listen for

1. The input is a 16 kHz Flite SLT rendering of “Please open the window and turn on the light.”
2. Replay the **recorded** Nemotron updates. Each input block holds up to 1,280 samples. Empty early text is expected. The last input block and the final flush can have the same sample count. The player advances on the **input audio timeline**. It cannot measure inference latency.
3. Compare a synthetic reference, a 24 kHz CosyVoice 2 WAV and the same request with streamed PCM. The two synthesis modes can sound different. The chunk indicator follows the recorded output sample boundaries.

The reviewed [trace and file hashes](site/demo.json) come from the public examples on the pinned CPU stack. No real speaker supplied reference audio. See the [Flite project](https://github.com/festvox/flite) and [CMU ARCTIC](http://www.festvox.org/cmu_arctic/) for the synthetic voice source. See the [Flite notice](../licenses/Flite.txt). Preserve the relevant terms when preparing samples for others.

## Run live on your host

Run [the Nemotron example](start.md#nemotron-speech) first. Use its active venv, local weights and WAV. Each line is printed when the SDK yields an event. The generator supplies samples on demand, without artificial pacing.

```bash
python -IB "$ROOT/examples/stream_nemotron.py" "$MODEL" "$AUDIO" --device cpu
```

The following Python snippet shows how to consume partial results. It requires a 16 kHz mono signed PCM16 WAV.

```python
import os, wave
import ascendvox as av

with wave.open(os.environ["AUDIO"], "rb") as src:
    assert src.getparams()[:3] == (1, 2, 16000)
    chunks = iter(lambda: src.readframes(1280), b"")
    with av.stream("nemotron", os.environ["MODEL"], chunks, task="transcribe",
                   require="native", model_options={"device": "cpu"}) as events:
        for event in events:
            print(event.samples, event.final, event.text, flush=True)
```

For synthesized speech, [infer.py](../examples/infer.py) consumes `require="output"` and writes the PCM while checking chunks. For incremental text from a remote application use [CosyVoice duplex](cosyvoice2-duplex.md). Whisper offers windowed segments. Do not infer native streaming support from the presence of an iterator.
