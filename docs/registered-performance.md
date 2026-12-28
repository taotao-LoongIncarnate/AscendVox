# Accelerated Large-v3 fine-tunes

Use one merged checkpoint for both the short-utterance server and offline batches. Each process loads the selected snapshot, measures fresh calibration parameters and constructs its own graphs. The two workloads run separately on an idle 910B3.

**Validation boundary.** This revision has local CPU tests. The published 144-stream and batch figures belong to an earlier pinned NaijaVox deployment. For every new checkpoint, validate the selected route, latency and accuracy separately on the target hardware.

## Register once

Run these commands from the Docker bundle directory on an ARM64 Linux host. Set ASR_CARD to the physical device index. Supply a merged Hugging Face export under `models/customer/` with `config.json`, `generation_config.json`, `preprocessor_config.json`, `tokenizer.json` and `model.safetensors` or the complete indexed safetensors shard set. A loose adapter must first be merged into its base model. Keep original weights outside the image.

```bash
export ASR_CARD=0
bash deploy.sh register --source /models/customer --registry /state/models --languages en ha yo
```

Choose languages actually present in that checkpoint. Omit `--languages` to use all recognized language prompts. For a single weight file, `--expect-sha256` can also verify the original export. Copy the entire returned `model_id`. Use a new run directory for each job.

```bash
ID=lv3-REPLACE_WITH_COMPLETE_ID
REG="/state/models/$ID"
CAL="/state/startup-$ID"
bash deploy.sh inspect --registered "$REG" --expect-id "$ID"
```

Check `performance.profiles` and `performance.blocked_by`. The optimized paths require the original Large-v3 geometry (32 encoder and 32 decoder layers, 20 heads, 1,280 hidden units, 5,120 intermediate units, 128 mel bins, 1,500 source and 448 target positions). The quantized kernels require a tied output projection, EOS 50257, space 220, no extra lexical tokens and a verified vocabulary size of 51,866 or 51,868. Additional registered language prompts still use the local tokenizer and suppression policy. General eager inference handles supported registrations outside this accelerated layout. Incompatible architectures fail registration.

## Prepare the startup set

Use original 16 kHz mono PCM16 WAV files. Paths in UTF-8 JSONL manifests are relative to the manifest. Each line looks like this.

```jsonl
{"request_id":"clip-001","language":"en","path":"wav/001.wav"}
```

Prepare at least 44 distinct nonconstant recordings, each at most 30 seconds. Include 16 recordings of 2–4 seconds, 20 longer than 4 seconds and 8 more for a full-window decoder comparison. Use representative examples across the enabled languages. Keep the evaluation recordings separate. The startup set requires no transcripts.

```bash
bash deploy.sh prepare-calibration --registered "$REG" --expect-id "$ID" \
  --manifest /data/clips.jsonl --run "$CAL"
bash deploy.sh up --registered "$REG" --expect-id "$ID" \
  --profile short144 --calibration "$CAL" --check
bash deploy.sh offline --registered "$REG" --expect-id "$ID" \
  --offline-policy fast --calibration "$CAL" --manifest /data/order.jsonl \
  --run /state/check-batch01 --check
```

These commands work without an accelerator. `--check` reports the planned route and `device_verified=false`. The startup directory contains audio and a checked manifest. It contains no reusable trained parameters. Keep it private. Each accelerated process derives its own statistics even when the raw calibration recordings are unchanged. The general engine's `select` and `calibrate` profiles are separate and cannot be mixed with `--calibration`.

## Live service

For a same-model comparison, collect a plain eager order first. Use an independent `eval.jsonl` of distinct 2–4 second WAVs. Stop any previous owner before running the order.

```bash
bash deploy.sh offline --registered "$REG" --expect-id "$ID" --engine eager \
  --manifest /data/eval.jsonl --run /state/reference01
bash deploy.sh up --registered "$REG" --expect-id "$ID" \
  --profile short144 --calibration "$CAL"
curl --noproxy '*' -fsS http://127.0.0.1:18080/readyz
curl --noproxy '*' -fsS http://127.0.0.1:18081/readyz
```

Check that both listeners report the same owner and `registration.model_id`. The default short route is `W_stage,D`. Only interim audio up to two seconds is eligible for half-row packing. Final requests always occupy an entire logical row. Draft verification, batching and compression can still change the transcript. All requests must fit the four-second audio limit.

Use `ShortSession(port, language, expected_id=ID)` from `faster_whisper.ascend`, one instance per active stream. Feed only the new PCM16LE chunk at each step. The client retains the prefix. For a short WAV, the example client can run in the active container.

```bash
cp examples/short_client.py data/
docker exec "ascendvox-card-$ASR_CARD" /opt/whisper/bin/whisper-entry \
  python /data/short_client.py /data/short.wav --language en --expect-id "$ID"
```

With direct HTTP, POST the accumulated PCM16LE bytes to `/v1/transcribe` with `Content-Type: application/octet-stream`, `X-Language`, a unique `X-Request-Id` and the expected `X-Model-Id`. An ID mismatch returns 409. Use `X-Interim: 1` only while recording and `X-Interim: 0` on submission. Discard previews on failure. Commit only a successful final response with the matching ID and EOS.

## Verify active streams

The replay client checks listener ownership, calibration, request and audio identity, draft acceptance, per-lane connection reuse and whole-row final execution. It records each listener's 30-second windows. It schedules cumulative audio every second using 72 active sessions per port at 144 lanes. Use the same seed and ordered manifest across runs.

```bash
bash deploy.sh replay-registered --registered "$REG" --expect-id "$ID" \
  --calibration "$CAL" --manifest /data/eval.jsonl --native-run /state/reference01 \
  --lanes 144 --seconds 1800 --seed 1217 --run /state/replay01
bash deploy.sh stop
```

Add `--plan-only` to validate inputs without running the service or sending requests. For a real run, review `replay.json` even if the command exits with status 2. A timing pass needs every window on both listeners at or below 120 ms first-response P95 and 200 ms final P95 with all requests successful and connections reused. First nonempty response, send lag and timely final audio are recorded separately. A timing pass provides no quality approval. Test a second order and longer speech using the appropriate route before making capacity claims.

## Batch jobs

Use a fresh process for each model or engine. A fast run requires WAV-only orders and at least one manifest with ten or more supported entries. The 200-row scheduler uses 672, 1,056 and 1,500 positions. Shorter tail jobs are handled separately. Measure cold startup and steady-state orders separately.

```bash
bash deploy.sh offline --registered "$REG" --expect-id "$ID" --engine eager \
  --manifest /data/order.jsonl --run /state/batch-ref01
bash deploy.sh offline --registered "$REG" --expect-id "$ID" \
  --offline-policy fast --calibration "$CAL" --run /state/batch01 \
  --manifest /data/order.jsonl --manifest /data/small.jsonl --manifest /data/order.jsonl
bash deploy.sh compare-registered --registered "$REG" --expect-id "$ID" \
  --calibration "$CAL" --manifest /data/order.jsonl --native-run /state/batch-ref01 \
  --fast-run /state/batch01 --order-index 2 --run /state/compare01
```

The comparison reads the existing files with no card. Use order 0 for the cold first order. It checks the model ID, loaded parameter probes, PCM digests, output order, graph, calibration and DHI execution before reporting `batch_x`. This is total input audio time divided by that order's elapsed processing time, including input checks and output writes. The startup-inclusive figure is available for order 0. `summary.json` also records full process and per-order boundaries. Failures and empty outputs invalidate the comparison.

In a Python process with access to the runtime and an idle device, the same path is available via the SDK.

```python
from faster_whisper.ascend import offline_orders

files = offline_orders(["/data/order.jsonl"], "/state/batch-sdk01",
                       registered=REG, expected_id=ID, policy="fast", calibration=CAL)
```

Both `replay-registered` and `compare-registered` accept `--references /data/labels.jsonl`. Include exactly one `{"request_id":"clip-001","reference":"transcript"}` per evaluation ID. Only the comparison process reads references. Per-language word error rates use NFC, case folding and letter, mark and number runs. Repeated live results receive equal total weight per recording. With no labels, compare output drift only. Do not infer an error rate from agreement with another engine.

## Route selection and recovery

| Request | Behavior |
| --- | --- |
| `up` with `--registered` and `--calibration` | Chooses short144 for eligible models with no general-engine override. Recordings over four seconds require the general service. |
| Registered `offline` with `--calibration` and automatic policy | Uses DHI for eligible WAV batches. Raw PCM, an unsupported layout or small-only jobs select the general path. |
| Explicit `--profile short144` or `--offline-policy fast` | Requires the requested optimized path. A failed check stops startup. |
| Registered `up` or `offline` without startup data | Uses general inference by default. |
| Short service with `--fallback` | Keeps the selected model and recalibrates for `W_flow,A`. Use the same flag in the replay client. |

For a general restart, stop the service, omit `--calibration` and use `--profile general` for live speech or `--offline-policy general` for batches. To change models, stop the owner, verify a different ID, and start a new process. Only compiled code can be shared. Compare `loaded.json`, `performance-calibration.json` and `performance-ready.json` across runs. Their weight digest, model ID, calibration inputs and selected graphs identify the execution. A failed model or calibration check does not select a different checkpoint.

The registered short engine fits the acoustic positions and weights, encoder FC1 ranges and decoder quantization from the current checkpoint. It checks all 16 batch widths and both attention paths. The registered batch engine regenerates encoder FC1 ranges, folded cross-attention projections and K/V gains before capture. An unsupported fit or failed parity check requires investigation or a general restart.
