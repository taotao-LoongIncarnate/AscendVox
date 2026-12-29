# Validate the installed product

[Install the stack](installation.md) · [Maintenance](maintenance.md) · [Historical dev1 device notes](ascend-910b3.md)

Keep four questions separate. Does a package install independently? Can it run the intended model on the target? Does packaging affect that model's own execution? How does it compare with an external implementation? Only the first three are addressed here. No external quality or speed claims follow from these checks.

## Verify provenance and behavior

Use the same release ledger for every candidate comparison. Start in an empty directory outside the source tree and use a clean venv per form. Record CPU/driver/toolkit versions, checkpoint, sample hashes, device, execution mode, precision, and actual wheel SHA256. The [installed acceptance script](../tools/accept_installed.py) matches packaged files against the installed distribution, checks the provider registry and verifies a real CLI and Python request. Use [CPU first run](start.md#install-components) or [direct ARM64 installation](installation.md#verify-one-allocated-device).

| Model | Required sample checks |
| --- | --- |
| Whisper | Transcript and nonempty word times, plus windowed SDK results |
| CosyVoice 2 | One complete JSON stdout, PCM agreement for a seeded request, and nonempty PCM stream |
| Parakeet | Single transcript and two batch rows in input order |
| Nemotron Speech | Single transcript, monotonic native stream offsets, one final event covering the input |
| Canary | Single transcript, batch and English-to-Spanish translation via the installed CLI and SDK |

The receipt stores hashes and counts. Keep audio and raw logs private. Compare equivalent outputs from the same hardware and checkpoint. Device and reference variants can have different numerics. Do not call an unverified CPU fallback a device run. The `doctor --npu` probe checks the accelerator with an actual FP16 operation before model testing.

## Canary

The combined package showed a timing issue in [dev1](ascend-910b3.md#canary). Check functionality independently of scheduling. Keep the single-model package available. For a local A/B screen, install the candidate standalone and bundle in **different** venvs against exactly the same Ascend lock. Follow [direct installation](installation.md) twice using `FORM=standalone` and `FORM=bundle`, keeping the first venv before changing `WORK`. Save absolute paths to the venv roots as `SOLO` and `JOINT`.

With a single allocated 910B3 exposed, a trusted CANN environment, the pinned Canary 180M Flash and the same two generated WAVs, run from the checkout. For different approved weights, substitute the expected model ID from the verified model record. Leave enough time for eight fresh interpreter starts.

```bash
python3.11 -IBS tools/cpu_placement.py --cores 8 --threads 4
python3.11 -IBS tools/compare_canary.py "$MODEL" "$CACHE/samples/speech.wav" "$CACHE/samples/reference.wav" \
  --standalone "$SOLO" --bundle "$JOINT" --release "$REL" --ledger "$LEDGER" \
  --model-id 623ef5dd2302b26022ca3e29868bf2a001681c95f330ffed44ce911c157e5e3d \
  --device npu:0 --seconds 8 --warmup 3 --threads 4 --cores 8 --output "$WORK/paired.json"
```

- One worker at a time. Each CPU policy has two fresh windows per form, with opposite order. The order of placements is fixed, default, default, fixed. No machine-wide changes are made.
- The fixed policy selects distinct cores from one NUMA node inside the process's allowed mask. `--node` selects a node explicitly. Threads are checked before and after measurement. Anonymous page locality is observed when Linux exposes it. CPU affinity does not force a memory policy.
- Single ASR, two-file ASR and English-to-Spanish translation have equal wall-time windows. The NPU path requires graph replay and the packed decoder, verifies execution counters, checks every token/timestamp digest and synchronizes every request. A request crossing the window boundary is excluded from throughput and latency. All traces retain the crossing request.
- The review thresholds flag a median increase above 5%, a p95 increase above 10%, or an audio-throughput loss exceeding 5% relative to standalone. A flag requires review of placement, load, variation and repeats. A short run is insufficient to clear a production regression. No automated service tuning is performed.
- To launch a worker with a known CPU policy, use `python3.11 -IBS tools/cpu_placement.py --cores 8 --threads 4 -- COMMAND ARGS` after testing it on your host. Default launches keep the caller's policy. Too few cores or conflicting affinity settings stop the check.

## Version boundaries

The historical [CPU and device evidence](evidence.md) remains tied to its recorded checkpoints, variants and hardware. When a newer report is available, keep the old raw evidence and identify exactly which files changed. For a public performance comparison require measured upstream versions, shared task definitions, input identities, warm-up protocol, quality metrics and uncertainty. Do not mix numerical unit tests, synthetic examples, graph counters and service capacity.
