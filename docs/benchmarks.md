# Single-card benchmarks

These measurements apply to the pinned deployment. The [registered model procedure](registered-performance.md) explains how to repeat the checks for a fine-tune. The profile name alone conveys no throughput or quality guarantee.

[Online delivery](#online-delivery-by-stream-count) · [Online accuracy](#recognition-on-the-same-74-recordings) · [Offline batches](#offline-batch-transcription) · [Data files](#data-and-verification)

## Model, hardware and workloads

All runs used [NaijaVox-2.0](https://huggingface.co/Axiveri/NaijaVox-2.0/tree/22b94de94e59419cc9d6e25e6eaeceb1f1c42d00), a Whisper Large-v3 fine-tune. Each deployment used one accelerator. The online and offline tests ran separately.

| Setting | AscendVox | faster-whisper |
| --- | --- | --- |
| Accelerator | Huawei Ascend 910B3 | NVIDIA L20 |
| Inference stack | Linux ARM64, CANN 8.5.1, PyTorch and torch-npu 2.9.0 | faster-whisper 1.2.1, CTranslate2 4.6.2 |
| Live inference | `short144`, calibrated short-utterance kernels, one engine and two listeners | `WhisperModel.transcribe`, `int8_float16`, beam size 1, VAD off |
| Scheduling | 72 active connections per listener | Two workers per process. Dual processes share compute through CUDA MPS with a 21 GiB memory limit per process |
| Languages | English and Nigerian Pidgin with a supplied language hint | Same languages, with the Pidgin prompt mapped in the converted tokenizer |

**Online workload.** Both clients used the same 74 public development recordings and scheduling code. Each active stream played utterances back to back with a staggered start. A persistent HTTP connection sent the accumulated audio at one-second intervals and the complete utterance at the end. The scheduler omitted a preview if the final frame was due within 200 ms. The different stream counts and run lengths produced different request schedules.

**Offline workload.** A separate set of 1,000 recordings contains 200 each in English, Hausa, Igbo, Nigerian Pidgin and Yoruba. The batch comparison covers two policies in the current AscendVox runtime. The L20 runs below measured online delivery.

## Online delivery by stream count

Time starts at the scheduled availability of the first second of audio for the first response, or at the last audio frame for the final transcript. It ends when the client receives the complete response. Queueing and late submission count toward latency. Percentiles use the nearest rank.

The table reports latency for returned responses and uses **all scheduled finals** for the 200 ms deadline. A stream already more than two seconds behind skipped its overdue request in the L20 client. Those skips remain in the denominators. The AscendVox client submitted every scheduled request.

| Deployment | Active streams | Duration | Responses / planned | First P95 | Final P95 | Finals within 200 ms / planned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AscendVox · 910B3 | **144** | 30 min | 286,021 / 286,021 | **113.11 ms** | **119.65 ms** | **90,060 / 90,065** |
| faster-whisper · L20, one process | 1 | 30 min | 1,988 / 1,988 | 125.84 ms | 170.00 ms | 618 / 626 |
| faster-whisper · L20, one process | 2 | 30 s | 66 / 66 | 124.05 ms | 189.98 ms | 19 / 20 |
| faster-whisper · L20, one process | 6 | 30 s | 198 / 198 | 299.79 ms | 333.04 ms | 26 / 63 |
| faster-whisper · L20, one process | 30 | 30 s | 357 / 992 | 4,764.69 ms | 4,866.10 ms | 1 / 313 |
| faster-whisper · L20, one process | 40 | 30 s | 368 / 1,327 | 5,702.49 ms | 5,873.90 ms | 0 / 417 |
| faster-whisper · L20, two processes | 15 + 15 | 60 s | 759 / 1,988 | 4,492.15 ms | 4,664.26 ms | 0 / 628 |
| faster-whisper · L20, two processes | 20 + 20 | 60 s | 776 / 2,649 | 5,310.19 ms | 5,615.58 ms | 0 / 834 |

Under continuous speech, AscendVox delivered **99.994%** of scheduled finals within 200 ms at 144 streams. On the L20, both dual-process loads built a backlog. At 30 streams the client received 220 of 628 finals and at 40 streams it received 199 of 834. All of those finals arrived late. The L20 single-stream run delivered 98.72% on time.

A capacity ratio would require a sustained load sweep on both systems using the same latency, quality and submission rules. The L20 has no 144-stream measurement in this comparison.

## AscendVox latency over 30 minutes

The service completed 90,069 first requests, 105,887 intermediate updates and 90,065 finals. Some utterances crossed the start or end of the measurement window. The run took 1,800.073 seconds including the final drain. Model loading and warm-up took a separate 270.07 seconds.

| Metric | P95 | P99 | Deadline misses |
| --- | ---: | ---: | ---: |
| First complete response | 113.11 ms | 130.16 ms | 2,411 above 120 ms |
| First nonempty text | 113.12 ms | — | — |
| Final transcript | 119.65 ms | 143.77 ms | 5 above 200 ms |

The first nonempty text appeared about **1.113 seconds after speech began** at P95, including one second of audio capture. Counting only finals delivered within 200 ms gives **50.03 transcripts/s** and **143.97 seconds of original audio per second**. Each utterance contributes its audio duration once.

### Latency by listener and window

Each listener has 60 consecutive 30-second windows. A paired window passes when both listeners meet both P95 limits in the same interval.

| First / final P95 limits | Listener windows passing | Paired windows passing |
| --- | ---: | ---: |
| 120 / 200 ms | 119 / 120 | 59 / 60 |
| 170 / 200 ms | 120 / 120 | 60 / 60 |

From minute 19:00 to 19:30, the second listener had a first-response P95 of 121.65 ms. Of 748 first responses, 44 exceeded 120 ms. All 756 finals in that window arrived within 200 ms. Across the full run, the highest first-response P95 of any individual connection was 119.97 ms.

## Recognition on the same 74 recordings

For each recording, average the word edit count across its final transcripts, then sum these averages and divide by the total number of reference words. The L20 reference uses complete, consistently decoded transcripts. Equal weighting across repetitions keeps frequently replayed clips from dominating the result.

| Language | Recordings | Reference words | faster-whisper L20 WER | AscendVox 910B3 WER | Difference in percentage points |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 28 | 157 | 3.185% | 3.185% | 0.000 |
| Nigerian Pidgin | 46 | 398 | 18.342% | 18.942% | +0.600 |
| **All** | **74** | **555** | **14.054%** | **14.485%** | **+0.431** |

The observed difference came from Nigerian Pidgin. Replaying these clips increased the service load while the independent sample count stayed at 74.

## Offline batch transcription

Each AscendVox policy started in a fresh process and handled a 1,000-clip order, a 48-clip subset and the same 1,000-clip order again. The large order contained 13,591.6925 seconds of original audio. The small order contained 573.7749 seconds.

Real-time factor expressed as a speed multiple equals audio duration divided by wall time. Processing includes reading the order, inference and writing results. Cold timing starts at process launch after kernel compilation. Warm timing measures the final order in the same process.

| Stage | Default `fast` | `auto` |
| --- | ---: | ---: |
| Process launch to ready | 73.19 s | 111.89 s |
| First 1,000 clips including startup | 92.02 s · 147.70× | 154.36 s · 88.05× |
| First 1,000 clips, processing only | 18.82 s · 722.31× | 42.48 s · 319.98× |
| 48 clips | 2.09 s · 274.52× | 2.25 s · 255.46× |
| Repeat 1,000 clips, warm | **18.73 s · 725.59×** | 42.30 s · 321.35× |

The default policy groups clips by length, overlaps encoder work and quantizes the first feed-forward projection. It processed the warm order **2.26×** as fast as `auto`. Accuracy was scored once per recording on the 1,000-clip order.

| Language | Reference words | `auto` word errors | `fast` word errors | Additional errors |
| --- | ---: | ---: | ---: | ---: |
| English | 4,117 | 738 | 745 | 7 |
| Hausa | 4,807 | 1,107 | 1,128 | 21 |
| Igbo | 4,821 | 1,736 | 1,739 | 3 |
| Nigerian Pidgin | 4,119 | 712 | 718 | 6 |
| Yoruba | 4,693 | 2,270 | 2,280 | 10 |
| **All** | **22,557** | **6,563** | **6,610** | **47** |

The default policy increased WER from 29.095% to 29.304%, a difference of **0.208 percentage points** calculated before rounding. Hausa accounted for 21 of the 47 additional errors.

## Data and verification

- [Online response counts, L20 runs and recognition scores](streaming.json)
- [Per-listener measurements for all 120 windows](online-windows.csv)
- [AscendVox timing and five-language batch totals](results.json)
- [Run the same service profiles](deployment.md)

Run `python -B -S tools/check_research.py` in a research checkout or `python -B tools/check_release.py` in a staged build tree from the repository root to check the published totals against these files. The measurements used native execution on the listed devices. The public data files contain aggregate metrics only.
