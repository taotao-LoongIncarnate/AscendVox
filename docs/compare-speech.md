# Compare recognition and speech translation runs

Use the full source checkout to compare two engines against the **same human
references**. This tool joins results by request ID after the model's own
runner has finished. It does not run a model, impose a chunk size or require
a particular type of decoder. Supply local consented data. Keep the input
file outside the source tree because it contains transcripts.

```bash
python -B -S tests/test_paired_speech.py
python -B -S tools/compare_speech.py /data/comparison.json > /data/scores.json
```

For speech translation include an English or other target-language reference
for every translation request. Run the scorer in an isolated evaluation
environment with SacreBLEU. Recognition-only reports use the standard library.

```bash
python -m venv /tmp/av-eval
/tmp/av-eval/bin/python -m pip install sacrebleu==2.5.1
/tmp/av-eval/bin/python -B tools/compare_speech.py /data/translation.json
```

## Minimal untimed comparison

Save the following as a local JSON document. These two attempts are the
first and second plays of one recording. The engine names and outputs
are illustrative.

```json
{
  "schema": "speech-comparison-v1",
  "cases": [
    {"id": "r1", "audio": "clip1", "samples": 16000, "sample_rate": 16000,
     "task": "transcribe", "source": "en", "metric": "wer", "reference": "open now"},
    {"id": "r2", "audio": "clip1", "samples": 16000, "sample_rate": 16000,
     "task": "transcribe", "source": "en", "metric": "wer", "reference": "open now"}
  ],
  "baseline": {
    "family": "example", "model_id": "checkpoint1", "engine": "control",
    "device": "cpu", "precision": "fp32", "environment": "host1",
    "protocol": "set1", "phase": "warm", "mode": "single",
    "results": [
      {"id": "r1", "status": "ok", "text": "open"},
      {"id": "r2", "status": "ok", "text": "open now"}
    ]
  },
  "candidate": {
    "family": "example", "model_id": "checkpoint1", "engine": "updated",
    "device": "cpu", "precision": "fp32", "environment": "host1",
    "protocol": "set1", "phase": "warm", "mode": "single",
    "results": [
      {"id": "r2", "status": "ok", "text": "open now"},
      {"id": "r1", "status": "ok", "text": "Open now."}
    ]
  }
}
```

The control's WER is 50% on the first attempt and 25% across both
plays. The candidate scores 0% on each view. Its first output still
differs in punctuation and case. The exact match count exposes this.

## Data and scoring rules

- Use a unique `id` per scheduled request. Assign the same opaque `audio`
  ID to replays and all tasks on the same recording. Report input samples
  and sample rate per channel after decoding. These fields must agree on
  every replay. Only distinct IDs are countable, so verify the underlying
  audio independently. A sample count alone cannot prove distinctness.
- Select `transcribe` with `wer` or `cer`. Both apply NFC, case folding
  and the existing [word normalization](../evaluation/wer.py). WER counts
  words. CER removes word separators and counts Unicode code points.
  Scores are 100 times total edit distance divided by total reference
  units. Silence can add insertions. With zero reference units the rate
  is null and the edit count remains available.
- For translation replace the task fields with
  `"task":"translate", "source":"es", "target":"en", "metric":"chrf"`
  and supply a target-language reference. Each direction is separate.
  We use corpus chrF2 on the original strings with one reference,
  SacreBLEU character order 6 and word order 0. The scorer records its
  signature. Higher chrF2 and lower WER or CER are better. Inspect
  omissions, repeated phrases, dates, numbers and names even when
  scores agree.
- Use a result for **every** ID on both sides. The four outcomes are
  `ok`, `timeout`, `cancelled` and `error`. Only `ok` includes text.
  Record all failures, including failed batches. The CLI returns 0 for
  complete pairs, 1 with a report for incomplete successes, and 2 for
  malformed input or an unavailable required scorer. A missing row, a
  duplicate ID and an unrecognized field are errors.
- `quality_first_attempts` selects the first scheduled play in each
  task/language group **before** checking for success on both sides.
  Replaying after a failure cannot restore this pair. The separate
  `quality_all_pairs` counts every jointly successful request. Both
  views report coverage. An empty comparison produces null scores.
- Use non-sensitive IDs for model, engine, environment and protocol.
  These values appear in the report. Keep an independent record of
  weights, actual backend and fallback, device type, driver, libraries,
  decoding options, input hashes, order, chunk sizes, concurrency and
  load. Bind `environment` and `protocol` to these records. Changing
  conditions are listed explicitly. No automatic speedup, equivalence
  or release approval is inferred from the caller's labels.

## Timing online or offline requests

Use `single`, `batch`, `windowed` or `native` as the mode. Select
`cold`, `warm` or `steady` and do a separate comparison per phase.
On one side of the comparison either time **all** attempts or omit all
times. Use one monotonically increasing clock per run with integer
nanoseconds. The two engines can have different clock origins.

| Field | Observation |
| --- | --- |
| `start_ns` | Scheduled arrival before queueing, on every attempt |
| `dispatch_ns` | Work begins, on each success |
| `input_end_ns` | Last input sample arrives, on each success. For a file already present this can equal arrival |
| `first_output_ns` | Optional first visible text, including a later retracted preview. Streaming modes only |
| `first_commit_ns` | Optional first stable text. Include first visible time too, even when equal |
| `end_ns` | Full response received or failure observed, on every attempt |

Queue, response and first text latencies start at scheduled arrival. Tail
latency starts at the last input sample. P50, P95, P99 and P100 use nearest
rank over successful pairs and report observation counts. An absent event
is never a zero-latency sample. Aggregate throughput divides all completed
input seconds on one side by the interval from the earliest scheduled
request to the last termination on that side, including failed attempts.
This counts delivered work for repeated requests. It cannot certify native
streaming, state reuse, real-time playback or translation correctness.
For finer checks retain the [Whisper streaming audit](acceptance.md)
and [synthesis playback checks](cosyvoice2-accept.md).
