# Synthesize a WAV

Use [the short path](start.md) for a verified public wheel, a consented checkpoint, generated input and expected output. For target-specific dependencies follow the [package matrix](components.md). This page also covers manual and custom inputs.

Use an authorized voice and the text actually spoken in its reference clip.
This guide uses local inference. No unrelated speech recognition installation
is required. For 910B3 deployment, use the
[ARM64 kit](../deployment/cosyvoice2/README.md) with its matching runtime.

## Install and check the environment

From the checked source release, create a fresh x86-64 Linux environment.
Choose a disk with room for the model and several GiB of free RAM.

```bash
export WORK="$(mktemp -d)"
python3.12 -m venv "$WORK/tts"
. "$WORK/tts/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.7.1+cpu' 'torchaudio==2.7.1+cpu'
python -m pip install -Cmodels=cosyvoice2 '.[cosyvoice2]'
cd "$WORK"
ascendvox doctor cosyvoice2 --files
ascendvox doctor cosyvoice2 --probe
```

You can substitute the wheel's absolute path followed by `[cosyvoice2]`
for `-Cmodels=cosyvoice2 '.[cosyvoice2]'`. Use a
[bundle that includes CosyVoice 2 or its component](python-builds.md).
The optional probe also tests CPU audio libraries,
resampling and the ONNX CPU provider. Neither check opens a model.

## Select a checkpoint

Set `MODEL` to the trusted, complete checkpoint directory. To download
the pinned CosyVoice2-0.5B snapshot instead, use an absolute path with
an existing parent and no symbolic links.

```bash
export MODEL="$WORK/CosyVoice2-0.5B"
ascendvox cosyvoice2 fetch --source auto --model-dir "$MODEL"
ascendvox cosyvoice2 verify --model-dir "$MODEL"
```

These two commands target the pinned public snapshot. For your own fine-tune
start with the [component and frontend requirements](cosyvoice2-import.md).
Changing a tokenizer or embedding model changes the model identity. Use
the full CLI or SDK to supply independently verified frontend hashes.

## Check how numbers will be read

The [local text preview](sdk.md#preview-a-reading) works before you choose
a checkpoint. For example, `ascendvox preview --text-language en-NG --text
'Send ₦2.50 today.'` expands the amount to “two naira and fifty kobo”.
Pass the same language choice and original input to synthesis.

## Run and listen

Prepare a clear, short, single-speaker WAV and an exact UTF-8 transcript
outside the checkout. Use a reference you have permission to process for
this purpose. Avoid background music and long silences. Shell arguments
can be visible to other local users. Use the Python API for sensitive input.

```bash
export PROMPT=/data/authorized-reference.wav
export TRANSCRIPT=/data/authorized-reference.txt
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
ascendvox inspect cosyvoice2 "$MODEL" --analyze
ascendvox synthesize "$MODEL" --device cpu --seed 42 \
  --prompt-wav "$PROMPT" --prompt-text "$(cat "$TRANSCRIPT")" \
  --text 'Please open the window and turn on the light.' --output "$WORK/first.wav"
python -c 'import sys,wave; print(wave.open(sys.argv[1]).getparams())' "$WORK/first.wav"
```

The output is a new 24 kHz, mono, signed 16-bit WAV. The command refuses
to overwrite files. Play the result locally and check words, pauses, speaker
and any clipping. The JSON reports `model_id`, profile, rejected candidates
and work counted at each stage. Set `--expected-id` on later runs.
Checkpoints with trained speakers can use `--voice` for SFT. A named
reference from a voice registry uses the separate `cosyvoice2 speak` command.

## Call Python

```python
import os
from pathlib import Path
import ascendvox as av

reference = Path(os.environ["TRANSCRIPT"]).read_text(encoding="utf-8").strip()
speech = av.synthesize(os.environ["MODEL"], "Please open the window and turn on the light.",
                       prompt_wav=os.environ["PROMPT"], prompt_text=reference, device="cpu", seed=42)
speech.save(Path(os.environ["WORK"]) / "python.wav")
print(speech.frames / speech.sample_rate, speech.execution.profile)
```

The convenience call materializes the utterance. For multiple requests, keep
one `av.open_cosyvoice2(...)` context open and consume `model.synthesize`
incrementally. Close a partially consumed iterator. For concurrent users,
follow the [HTTP guide](cosyvoice2-http.md), [standalone client guide](cosyvoice2-client.md)
and [voice handling guide](cosyvoice2-voices.md). For throughput tests, log
the seed, CPU thread count, runtime, precision, workload, and graph hit counts.
Compare intelligibility and speaker similarity before accepting an
[optimized configuration](cosyvoice2-optimize.md).
