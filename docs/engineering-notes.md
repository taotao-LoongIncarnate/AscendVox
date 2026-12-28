# Validation notes for model maintainers

These notes describe evaluation methods and known limitations of the
individual model paths. The [current evidence](evidence.md) separately
identifies the tests completed on this build.

## Whisper Python

Use [Python migration](python-whisper.md) to identify compatible parameters.
Compare the same audio and registered weights in a new process. Consume each
iterator before stopping the timer. Verify tokens, text, language, segment
boundaries and word times. [Import comparisons](../tests/compare_local_import.py)
check a full CT2 Tiny export and the corresponding canonical registration.

## Whisper boundaries

Long audio can be accepted in full while text near a hard window splice is
lost or assigned to the wrong segment. Test both zero overlap and overlap,
with and without VAD. Align finals to the original utterances and retain
empty finals. Inspect [splice comparisons](../tests/probe_whisper_splices.py)
and [stream checks](whisper-stream.md).

## Whisper endpoints

A speculative final may be reused only when its exact endpoint and input
agree with the confirmed segmentation. Check short first-preview intervals,
silence, overwritten drafts and forced boundaries. Count extra work and time
to **confirmed** text. See [endpoint tests](../tests/test_whisper_endpoints.py).

## Whisper tails

Inspect capture gaps and weak consonants first. Run a matched tail with
and without the guard and compare text, repeated words, silence insertions
and end times. Use [reference tails](../tests/probe_whisper_tail_reference.py)
and [tail guard probes](../tests/probe_whisper_tail_guard.py) on authorized
audio. A change that restores one recording may harm a different speaker.

## CosyVoice parity

[Compare FP32 execution](../tools/cv2_parity.py) against these pinned sources.

| Component | Revision |
| --- | --- |
| [CosyVoice](https://github.com/FunAudioLLM/CosyVoice/tree/06becc8476ae40d1cb9afe8143e7311e650a301c) | `06becc8476ae40d1cb9afe8143e7311e650a301c` |
| [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS/tree/dd9105b34bf2be2230f4aa1e4769fb586a3c824e) | `dd9105b34bf2be2230f4aa1e4769fb586a3c824e` in `third_party/Matcha-TTS` |
| [CosyVoice2-0.5B](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/eec1ae6c79877dbd9379285cf8789c9e0879293d) | `eec1ae6c79877dbd9379285cf8789c9e0879293d` |

Use a separate comparison environment. Reference versions include CPython
3.12, PyTorch and torchaudio 2.7.1 CPU, transformers 4.51.3, tokenizers
0.21.4, onnxruntime 1.22.1, openai-whisper 20250625, NumPy 1.26.4,
SciPy 1.15.3, librosa 0.10.2.post1, soundfile 0.13.1, diffusers 0.29.0,
omegaconf 2.3.0, inflect 7.3.1, conformer 0.3.2, lightning 2.5.2 and
PyYAML 6.0.2. Supply clean, trusted sources. The verifier checks both
package trees before importing them. Use an authorized prompt and matching
UTF-8 files.

The upstream comparison environment also needs its tooling dependencies,
including hydra-core 1.3.2, rootutils 1.0.7, rich 13.9.4, gdown 5.2.0,
wget 3.2, matplotlib 3.10.3 and contourpy 1.3.2. Keep NumPy pinned while
resolving these packages. They are separate from the serving installation.

```bash
python -I -B tools/cv2_parity.py --upstream "$COSYVOICE" --model-dir "$MODEL" \
  --prompt-wav "$PROMPT" --prompt-text-file "$TRANSCRIPT" --text-file "$TARGET" \
  --seed 1111 --forced-steps 15
```

Inspect waveform resampling, Mel features, tokenizer IDs, speech tokens,
speaker vector, logits, sampled sequence, Flow and HiFT separately. Use
`--bistream` with sufficient target text to exercise interleaving. Check
that final text and remaining prompt tokens are consumed before an EOS.
For sampled sequences a small logit difference can change later tokens.

## CosyVoice graphs

Count actual device graph hits and eager tails by shape after warmup.
Include cold compilation, prompt length, queue depth, batch occupancy and
peak memory. Keep prompt prefixes private to their authorized reference.
A cached acoustic prefix requires matching conditioning, step schedule,
guidance, device and dtype. Compare against full recomputation. Two-step
FSU and four-step multistep solvers trade numerical fidelity for fewer
solver evaluations. Always compare against the original ten-step schedule
on held-out speech and listen for changed phonemes. See
[tuning](cosyvoice2-tuning.md) and [duplex delivery](cosyvoice2-duplex.md).
Earlier single-request experiments with the 0.5B checkpoint found a
shorter first solver step on CPU with cached prefixes. Single-row testing
on a 910B3 did not establish a consistent gain. Keep the feature opt-in.

## CosyVoice quantization

Distinguish restore-to-float import from actual quantized computation.
Compare floating point, uncalibrated and calibrated W8A8 and sensitive-layer
exclusions under identical weights, prompts and seeds. Check hardware
coverage and revalidate content and voice before enabling a candidate.

## CosyVoice onset

Keep leading-silence trimming opt-in. Quiet consonants can look like silence.
Measure discarded samples, first audible speech, playback reserve and gaps
at the listener. In particular, a smaller first chunk can exhaust the
buffer while the next chunk is still being synthesized.

## CosyVoice variants

For a third-party language fine-tune, freeze the base components and
frontends, inspect replaced tensors and derive a fresh model ID.
For [GGUF](cosyvoice2-gguf.md) and [MLX](cosyvoice2-mlx.md), compare restored
parameters before running synthesis, independent transcription and speaker
checks against the unconverted model. A successful tensor comparison leaves
listening and accelerator validation open.

## CosyVoice modes

Qualify zero-shot, cross-lingual, instruction, trained speakers and voice
conversion separately. Require authorization for each reference and source.
Record transcript accuracy and speaker similarity per language. Compare
offline, streamed and incremental text behavior with controlled seeds.
See [mode requirements](cosyvoice2.md).

## CosyVoice transactions

Use synthetic names, amounts, refunds and short codes. Check every digit
including leading zeros, currency modifiers, sign, order, stars and hashes.
Do not accept a sentence solely on aggregate word error. Compare a clean
reference with decoded telephone audio on each target device. See
[transaction checks](cosyvoice2-transactions.md) and
[regional examples](cosyvoice2-west-africa.md).

## CosyVoice service

Separate registered voices from reference uploads. Include multipart upload,
preprocessing and the actual wire codec in end-to-end measurements.
Measure a fixed workload after explicit warmup and compare cold starts
separately. Measure first playable audio and later gaps at the client.
Use [HTTP](cosyvoice2-http.md) and [acceptance](cosyvoice2-accept.md) for
repeatable comparisons. Published RTF, concurrent QPS and stream latency
have different denominators. Compare only matched conditions.

## CosyVoice packaging

[Build a code package](rebuild.md), authenticate its outer digest, then
build the [client](cosyvoice2-client.md) or the
[Ascend kit](../deployment/cosyvoice2/README.md). Recheck the target device,
voice, model and real output. A clean archive or simulation alone cannot
establish inference performance.
