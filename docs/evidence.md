# What has been tested

Historical results below are specific to the recorded artifacts. Use [the release validation guide](validation.md) to check a new version. A release screen, a production workload and an upstream comparison answer different questions.

A checkpoint inspection establishes format or file integrity. An inference
test additionally exercises the numerical path. Acceleration needs a matched
control and proof of the operations actually used. Capacity needs a sustained
run on a specified machine. Keep these results separate when choosing hardware.

## Five-model Ascend check

The [910B3 comparison](ascend-910b3.md) pairs each model with its own
reference implementation on the same card. It covers warm SDK calls, selected
quality checks and streaming behavior. The independent Canary package passed
the short screen. The five-model bundle has an unresolved Canary timing issue.
This check does not establish a production concurrency limit.

## Local development preview

### Distribution checks

On Linux x86-64, CPython 3.11.18 and 3.12.14 produced identical wheel and
source archives for all 31 nonempty selections of the five models and for
eight separately versioned components. The components comprise the core,
five providers, FastConformer and the transducer library. Each archive was
checked against its selected inputs. The build frontend, pip and a rebuild
from a frozen source archive produced identical wheels. The default build
also matched the explicit Whisper and CosyVoice 2 bundle.

| Installed bundle | Tests run | Skipped within that total | Failures |
| --- | ---: | ---: | ---: |
| Whisper | 510 | 0 | 0 |
| CosyVoice 2 | 428 | 13 | 0 |
| Parakeet | 96 | 0 | 0 |
| Nemotron Speech | 55 | 0 | 0 |
| Canary | 58 | 0 | 0 |

Each row used its own Python 3.12 environment and the installed wheel.
The synthesis bundle skips five Whisper transport tests, two source-only
calibration tests, five checks requiring extra local assets and one native
device test. A second pass supplied local assets for those five checks,
including GGUF, MLX, quantization, dequantization and voice preparation.
The table retains the original skip counts. To reproduce the packaging
checks or test one release, see [Python builds](python-builds.md).

### CPU results

Linux x86-64, CPython 3.12, CPU only. Each model used a separate environment,
a local public checkpoint and short synthetic English or Spanish speech. No production
traffic was replayed. The tests compare output with the corresponding
single-model implementation under the same settings. The small sample
does not estimate error rates, listening quality, latency or concurrency.

| Check | Conditions | Observation |
| --- | --- | --- |
| Whisper transcription | [Tiny.en CT2](https://huggingface.co/Systran/faster-whisper-tiny.en/tree/0d3d19a32d3338f10357c0889762bd8d64bbdeba), registered FP16, PyTorch 2.9.0 CPU, eager, English, greedy, word timestamps | Same segments and word timings through the SDK and isolated CPU image. Legacy JSON, SRT and VTT matched the baseline byte for byte |
| Whisper identity | Keep the Tiny.en model open and also load [multilingual Tiny](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) in FP32 | Both crossed expected IDs rejected. Independent owners. Reusing the first model gave the original result. Multilingual Tiny inserted one comma |
| Whisper HTTP | One offline request and the same complete recording to two local listeners using `verify-model` | Two successful online responses, zero differences from offline |
| CosyVoice 2 synthesis | [CosyVoice2-0.5B](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/eec1ae6c79877dbd9379285cf8789c9e0879293d), 13 files, PyTorch and torchaudio 2.7.1 CPU, eager FP32, zero-shot, seed 42 | One 4.00 s, 96,000-frame 24 kHz PCM16 WAV. Matching bytes from the baseline, assembled code, installed SDK, isolated CPU image and non-streaming HTTP client under matched settings |
| CosyVoice 2 import | Component and frontend checks on the pinned snapshot. Separate GGUF and MLX weight fixtures | 639,174,467 elements in the analyzed FP32 model. Additional tensor and conversion checks with the quantized fixtures. No native low-bit execution claim |
| Independent readback | [Whisper Small](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d), English, greedy, no target-text prompt | Both the original and the integrated synthesis matched the sentence. A separate Tiny.en readback rendered the last word as “lights” |
| Parakeet TDT 0.6B v3 | Transformers, 725 verified tensors, eager FP32 on PyTorch 2.7.1 CPU | Same 17 token IDs, times, durations and English transcript in the standalone implementation and installed provider |
| Nemotron Speech Streaming EN 0.6B | Transformers, 653 verified tensors, same CPU settings | All 28 updates matched, including the flush. The final text matched recognition of the complete recording |
| Canary 180M Flash | NeMo archive, 808 verified tensors, same CPU settings | English recognition and English-to-Spanish translation both reached EOS. Hypotheses and prompt IDs matched the separate implementation |

The [NVIDIA checkpoint revisions](../licenses/NVIDIA-Speech-NOTICE.md) used
the same 42,579-sample 16 kHz mono recording as a single input and twice
in one physical batch. The streaming comparison split PCM16LE bytes into
3,201-byte chunks, with a shorter final chunk and a separate flush. One
utterance tests integration and partial samples. It cannot establish
accuracy across speakers, languages, tasks or recording conditions.

**Reproduction inputs.** The synthetic source was eSpeak NG, US English at
148 words per minute, 22,050 Hz mono. The reference was “Good morning. The
weather is beautiful today. Would you like a cup of coffee?” (about 5.01 s).
The target and the separate ASR recording used “Please open the window and
turn on the light.” (about 2.66 s on input). The HTTP ASR manifest used a
16 kHz mono copy. The reference was generated before the target. Different
speech generator versions and inputs can change the exact output.

**Reproduction limits.** The two-thread synthesis used `OMP_NUM_THREADS=2`,
`MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`. The matched WAV digest was
`6afd00496665eccbb36a947f8206aaf73bb4e26abff6793b343abbaff280131f`.
With one thread the implementations also agreed with each other, but the WAV
differed from the two-thread run. Keep thread counts, model, input bytes,
seed, dependency versions and processor fixed for byte comparisons. Use
numerical and listening checks when changing any of these. The CPU image
runs used separate dependency locks, no external network, a read-only root
filesystem and a non-root process.

**Python packaging.** On the same Tiny.en input, the combined wheel and
two independently installed providers produced identical segment data to
the earlier SDK with PyTorch 2.7.1 CPU at two and four threads. The standalone
Whisper bundle reproduced the PyTorch 2.9.0 CPU baseline. Across these two
PyTorch versions, text, token IDs and times agreed, while 11 likelihood
fields differed by up to 0.000762. Compare the same library builds when
attributing numerical changes to an SDK update.

In a separate five-provider process, the order was Whisper, Parakeet,
CosyVoice 2, Nemotron, Canary, then Whisper again. A second process with
independently installed components ran Canary, Nemotron, CosyVoice 2,
Parakeet and Whisper. The two-thread PyTorch 2.7.1 CPU runs agreed with
the matching controls for Whisper segments, synthesis bytes and NVIDIA
hypotheses. Each worker released its model before the next one opened.
These runs do not measure concurrent accelerator residency.

With the same synthetic 16 kHz recording, a local Nemotron client sent
26 uneven PCM packets over one persistent connection. Coalescing and
phase-aware subsampling preserved all incremental tokens, frame indices
and the final sample offset against the unbuffered control. The frontend
ran 3 times instead of 27, including the flush. This count does not
predict a latency gain. On Parakeet a single window matched the ordinary
decode and token sample clock. A forced four-window split with a one-second
cap covered the entire file and flagged an ambiguous join for review.

**HTTP audio.** A separate standard-library client received an uncompressed
WAV, a streamed Ogg Opus file and a streamed G.711 µ-law response from a
local server. The service drained and exited cleanly. Independent decoding
gave 192,000 consecutive Opus samples at 48 kHz and 32,000 µ-law samples at
8 kHz. Both covered four seconds. The decoded floating-point Opus peak was
1.1794 with 37 samples above full scale in magnitude. The non-streaming WAV
peak was 0.9900 with zero clipped samples. These are distinct render paths.
Check the decoder's output gain and integer conversion for clipping and
assess the actual playback chain before choosing a deployment codec.

### Translation and incremental recognition

Two Spanish utterances synthesized with eSpeak NG at 148 words per minute
contained 72,342 and 49,007 samples after 16 kHz decoding. We compared
CPU FP32, beam width 3, Spanish source, separate transcription and English
translation tasks. Both engines received the same samples. The control used
Transformers 4.57.6 on PyTorch 2.9.0 CPU. We compared the complete text
after removing surrounding whitespace, keeping case and punctuation.

| Checkpoint | Exact transcriptions vs control | Exact translations vs control | Limitation |
| --- | --- | --- | --- |
| Multilingual Tiny | 1 / 2 | 0 / 2 | Both implementations produced a repetitive mistranslation on the first utterance. The number of repetitions differed. The previous AscendVox entry and the task endpoint agreed on that example |
| Multilingual Small | 2 / 2 | 2 / 2 | Two inputs only. No claim of general accuracy or parity on other settings |

The prompts were “Buenos días. Hoy hace mucho sol. ¿Quieres una taza de
café?” and “La reunión empieza mañana a las diez de la mañana.” No text
was supplied to either recognizer. Small produced “Good morning. Today
is sunny. Do you want a cup of coffee?” and “The meeting begins tomorrow
at 10 in the morning.” The Tiny.en owner rejected translation. A
non-English target was rejected. A separate Tiny.en test reused a
resident owner for two English recordings in A, B, A order. Both A
results matched, including the word timestamps. A second owner ran
the same 2.66 s sentence in 27 and 134 PCM chunks. Both windowed
streams recovered the original sentence. The owners refused further
work after draining.

We also ran the [paired scorer](compare-speech.md) on the Spanish
examples. Reference transcriptions were the two prompts above. The
English references were “Good morning. It is very sunny today. Would
you like a cup of coffee?” and “The meeting starts tomorrow at ten in
the morning.” These are two possible translations. A different valid
phrasing can score below 100. Both Tiny implementations had 8 errors
in 21 normalized words (38.10% WER) despite differences in text. Both
Small runs had zero word errors. Corpus chrF2 (SacreBLEU 2.5.1) was
4.14 for the Tiny control and 13.84 for Tiny on AscendVox. Both Small
runs scored 57.90. These examples reveal a specific failure mode.
They cannot establish a model ranking or a translation quality gain.

### Synthesis checks

* An independent [upstream comparison](engineering-notes.md#cosyvoice-parity)
  on the pinned floating model used seed 1111 and 15 forced decoder steps.
  All 19 checks passed. Free decoding agreed on all 84 tokens and EOS.
  The two 80,640-sample pipeline outputs had maximum absolute difference
  0.00511146, RMS difference 0.00025997 and cosine 0.99999721. The 3.36 s
  comparison is separate from the 4 s SDK example.
* We restored the [GGUF Q8 input](https://huggingface.co/Tinysoft/Cosyvoice2-0.5B-GGUF/tree/8c8443b92b10ee6a95cb70758054e57d9ccbfc74)
  and the [MLX 4-bit input](https://huggingface.co/mlx-community/CosyVoice2-0.5B-4bit/tree/cb3383463f173cb5c630ab2c8eebe35c7333bd20)
  against their matching base. Both acquired new identities and rejected
  the original model ID. The same prompt and sentence produced 3.60 s
  and 3.52 s of speech. Small recovered the words of both, adding a comma
  for MLX. WeSpeaker cosine to the prompt was 0.7247 for the base,
  0.6716 for GGUF and 0.6937 for MLX. No sample reached integer full scale.
  One synthetic voice cannot establish speaker retention or naturalness.
  These measurements used restored weights, not native low-bit kernels.
* The CPU kit launcher imported the GGUF input, reused the verified
  result after restart and refused both an incorrect input ID and a
  substituted receipt. Three local offline orders produced 6.08 s of
  PCM in total, with no failures. The first WAV matched the single-thread
  SDK. A second submission to the same output directory was refused.

## Earlier Ascend results

The [published benchmark](https://github.com/taotao-LoongIncarnate/AscendVox/blob/ddcee51df2f29c488bbcd78bb28e89a26d46d76a/docs/benchmarks.md)
and [local tables](benchmarks.md) cover NaijaVox-2.0, one 910B3, Linux ARM64,
CANN 8.5.1 and the pinned earlier model and implementation.

* **Short utterances.** 144 active streams on two listeners for 30 minutes
  replaying 74 recordings. First and final P95 were 113.11 and 119.65 ms
  measured from scheduled availability. Both P95 targets were met together
  in 59 of 60 paired windows. Five of 90,065 finals missed 200 ms.
* **Separate batch test.** 1,000 clips in five languages. The fast policy
  processed 725.59 seconds of audio per second on a warm repeat and 147.70
  including startup. Read the quality comparison before selecting it.

These figures do not apply to this development build, a new fine-tune,
another device or speech synthesis. The newer SDK checks used different
checkpoints and workloads. Revalidate the complete target installation,
operators and sustained load before using any historical capacity number.

## How to qualify a deployment

1. [Rebuild](rebuild.md), verify the package independently, keep the model
   ID and use [the same input set](compatibility.md) across controls.
   Record device, stack versions, precision, thread settings and all tuning.
2. Verify actual execution, calibration hits, graph dimensions, fallbacks,
   errors and output completeness. Recheck with an incompatible identity.
3. For [Whisper](acceptance.md), separate time to first visible text and
   final transcript. Include all scheduled requests, misses, per-language
   WER or CER, sustained active sessions and audio seconds per wall second.
   Check [both listeners](online-replay.md).
4. For [CosyVoice 2](cosyvoice2-accept.md), report first playable audio,
   interruptions, effective audio throughput, decoding accuracy, speaker
   similarity and authorized blind listening. Check the intended codec
   and client playout. Include cold and warm runs.
5. Publish duration, load, counts, quality thresholds, per-window results
   and unsuccessful cases. Treat unmatched hardware or workload comparisons
   as exploratory.
