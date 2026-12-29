# Five speech models on Ascend 910B3

**Historical integration record for dev1.** Preserve its model versions, checkpoints and comparison criteria when citing it. See [the current candidate protocol](validation.md) for separate package checks. This page contains no new external benchmark results.

[Choose a package](quickstart.md) · [CPU evidence](evidence.md) · [Production checklist](production-readiness.md)

The **0.1.0.dev1** integration check compares each model's dedicated inference
implementation with its own packaged implementation. All five independent
packages passed the 12 warm performance screens. The combined build passed
9 of 12. For Canary, start with the [standalone build](#canary).

The candidate and the MIT distribution have matching installed runtime
files for each provider and the five-family bundle. Release documentation
and license metadata changed after the device comparison. Model weights,
evaluation audio, service logs and native toolchains are separate.

## What the comparison measures

Each pair used the same physical Ascend 910B3 (64 GiB), weights, model settings,
inputs and four compute threads, with one run active at a time. Three ARM64
hosts were used across comparisons. The device stack was driver 26.2.rc1,
CANN 8.5.1, Python 3.11.14, PyTorch 2.9.0+cpu and torch_npu 2.9.0.
Backend execution counters and device allocations were checked. Each family
was evaluated in its own dependency environment, including for the combined build.

| Family | Checkpoint | Path exercised |
| --- | --- | --- |
| Whisper | Tiny.en CT2 and [Large-v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) in the extended test | FP16, greedy decoding, beam 1, word timestamps |
| CosyVoice 2 | 0.5B | Zero-shot synthesis, streaming, playback, cancellation |
| Parakeet | TDT 0.6B v3 | FP16, encoder graph, fused normalization and attention, TDT |
| Nemotron Speech | Streaming EN 0.6B | FP16, RNNT, causal convolution, streaming and flush |
| Canary | 180M Flash | FP16, encoder graph, packed QKV, eager decoder, ASR and translation |

For the short screen, the two synthetic English inputs contained 42,579 and
36,782 samples at 16 kHz. A paired request counts as one call. The streaming
recognizer received unpaced 3,201-byte packets. Synthesis used a synthetic
reference. After three warm-ups per case and process, runs used ABBA or
BAAB order. A is the family-specific implementation. B loads the corresponding
wheel via `ascendvox.open_model`. The tables show **A → B**. Reversed-order
rechecks are included. Compare within a row because input durations and
batch sizes differ.

Each call includes input processing, inference, collecting all output and
device synchronization. The timers exclude installation, model load and
scoring. P50 and P95 use nearest rank. Throughput in × real time divides
input audio seconds for recognition, or delivered audio seconds for synthesis,
by total call time. A rise above 5% in P50 or 10% in P95, or a throughput drop
above 5%, triggers a review. First nonempty text and first playable PCM are
timed separately. This small paired screen cannot establish a service SLA.

## Independent wheels

| SDK path | Warm calls per side | P50 (ms) | P95 (ms) | Throughput (×) | Throughput change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whisper Tiny.en clip 1 | 96 | 67.50 → 66.30 | 70.50 → 69.52 | 39.241 → 39.818 | +1.47% |
| Whisper Tiny.en clip 2 | 96 | 67.80 → 67.33 | 75.34 → 71.25 | 33.390 → 34.565 | +3.52% |
| CosyVoice 2 full sentence | 20 | 2640.46 → 2640.98 | 2651.32 → 2654.20 | 1.379 → 1.378 | -0.04% |
| CosyVoice 2 stream | 20 | 3412.97 → 3439.07 | 3499.80 → 3455.21 | 1.057 → 1.060 | +0.28% |
| Parakeet single | 80 | 13.81 → 13.68 | 14.04 → 13.86 | 192.155 → 194.143 | +1.03% |
| Parakeet pair | 80 | 15.27 → 15.32 | 15.33 → 15.41 | 325.010 → 324.361 | -0.20% |
| Nemotron single | 64 | 19.99 → 19.94 | 20.25 → 20.16 | 133.194 → 133.516 | +0.24% |
| Nemotron pair | 64 | 23.87 → 24.03 | 24.98 → 24.25 | 202.621 → 206.732 | +2.03% |
| Nemotron stream | 64 | 43.26 → 43.47 | 43.59 → 44.43 | 61.469 → 61.075 | -0.64% |
| Canary single | 48 | 121.36 → 122.18 | 123.81 → 123.55 | 21.891 → 22.002 | +0.51% |
| Canary pair | 48 | 118.92 → 118.21 | 122.17 → 120.65 | 41.684 → 42.016 | +0.80% |
| Canary English to Spanish | 48 | 142.80 → 140.59 | 146.59 → 141.30 | 18.820 → 19.021 | +1.07% |

The two CosyVoice 2 and Nemotron streaming paths delivered the first audio
and first nonempty text at P95 of 2,416.97 ms and 15.95 ms respectively.
The Nemotron packets were fed without waiting for real-time audio capture.

## Combined build

| SDK path | Warm calls per side | P50 (ms) | P95 (ms) | Throughput (×) | Throughput change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whisper Tiny.en clip 1 | 48 | 65.24 → 64.71 | 66.95 → 66.90 | 40.643 → 40.888 | +0.60% |
| Whisper Tiny.en clip 2 | 48 | 64.87 → 64.67 | 65.63 → 67.00 | 35.384 → 35.237 | -0.42% |
| CosyVoice 2 full sentence | 20 | 2635.85 → 2608.33 | 2683.41 → 2621.05 | 1.378 → 1.396 | +1.27% |
| CosyVoice 2 stream | 20 | 3394.53 → 3368.67 | 3477.22 → 3454.32 | 1.065 → 1.075 | +0.93% |
| Parakeet single | 80 | 13.74 → 13.81 | 13.89 → 14.00 | 194.056 → 192.210 | -0.95% |
| Parakeet pair | 80 | 15.41 → 15.42 | 15.59 → 15.58 | 320.888 → 321.010 | +0.04% |
| Nemotron single | 64 | 19.93 → 20.09 | 20.08 → 20.31 | 133.508 → 132.588 | -0.69% |
| Nemotron pair | 64 | 23.95 → 24.02 | 24.11 → 24.19 | 206.952 → 207.090 | +0.07% |
| Nemotron stream | 64 | 43.03 → 43.30 | 43.17 → 44.43 | 61.891 → 61.461 | -0.70% |
| Canary single | 96 | 122.10 → 127.21 | 129.59 → 164.02 | 21.617 → 20.096 | -7.04% |
| Canary pair | 96 | 120.38 → 126.05 | 165.35 → 200.28 | 40.110 → 37.206 | -7.24% |
| Canary English to Spanish | 96 | 144.06 → 151.03 | 176.71 → 201.85 | 18.194 → 16.989 | -6.62% |

## Canary

On the combined build with default CPU scheduling, all three Canary paths
ran **6.62–7.24%** lower in throughput and **14.23–26.56%** higher in P95.
The 63 Python sources from the individual Canary wheel were byte-identical
in the combined build. A follow-up used eight logical CPUs from one NUMA
node, four compute threads and 192 measured calls per path per side.
Throughput changes ranged from −1.27% to +2.26%. CPU affinity, duration
and the test period all changed, so that result cannot isolate the cause.

An extended standalone translation test also showed P95 variation.
With 48 calls per side interleaved between two isolated processes, P95
changed by +4.64% and throughput by −1.18%. Check CPU placement, graph
cache pressure and tail latency on your target. We recommend the
[independent Canary package](quickstart.md#canary) for evaluation.

## Real speech and output quality

The recognition set contained **173 distinct recordings in 25 languages**
(1,674.90 seconds), including 100 FLEURS test clips and 73 LibriSpeech
clips (40 test-clean and 33 test-other). The subsets overlap. English-only
paths used 77 recordings. The dedicated and standalone implementations
matched on the checked recognition outputs with no empty transcripts.

| Path | Recordings | Word edits / reference words | WER |
| --- | ---: | ---: | ---: |
| Whisper Tiny.en | 77 | 134 / 1,497 | 8.95% |
| Whisper Large-v3 Turbo | 77 | 39 / 1,497 | 2.61% |
| Parakeet TDT 0.6B v3 | 173 | 300 / 3,545 | 8.46% |
| Nemotron Speech offline | 77 | 43 / 1,497 | 2.87% |
| Nemotron Speech streaming | 77 | 42 / 1,497 | 2.81% |
| Canary 180M Flash | 89 | 52 / 1,842 | 2.82% |

Scoring uses NFC, case folding, alphanumeric word splitting and summed edit
distance. Language and recording selection differ across rows. Use these
values to check a matched implementation. An accuracy ranking would need
a common evaluation set and appropriate scoring for each language.

- **Canary translation.** Sixteen English, French, Spanish and German clips
  produced the same nonempty outputs, tokens and termination across the pair.
  No translation reference was used.
- **Nemotron Speech.** All 7,227 streaming events per side matched.
  A separate eight-recording real-time replay measured median time to first
  visible text of 1,134.75 ms and final delay of 13.12 ms from the last sample.
  Cancellation and reopening were also exercised.
- **CosyVoice 2.** The single-request test at 24 kHz matched on PCM and chunk
  boundaries. The eight-stream playback check included cancellation and
  recovery. First-chunk P50 rose by 6.63% on one card and changed by −0.19%
  on a second card. Concurrent waveforms varied in both implementations.
  Across 256 readbacks of four texts, the English word errors came from a
  single amount. Verify numbers and voice similarity by listening before use.

## Applying the results

For a new checkpoint, rerun [recognition acceptance](acceptance.md) or
[synthesis acceptance](cosyvoice2-accept.md). This comparison excludes
long-running HTTP capacity, tenant isolation, other driver stacks,
Parakeet 1.1B, Canary 1B and arbitrary fine-tunes. No new capacity figure
is assigned to those deployments. The older [Whisper benchmark](benchmarks.md)
used a separate NaijaVox checkpoint and workload.
