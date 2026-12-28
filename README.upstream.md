# AscendVox

> Legacy Whisper runtime guide. Start with the [multi-model quickstart](docs/quickstart.md) and [stage the build inputs](tools/README.md) before using the commands below.

Run Whisper Large-v3 on a single **Huawei Ascend 910B3**. AscendVox serves live speech over HTTP, transcribes files in batches and loads local fine-tunes that use the Large-v3 architecture.

[Deployment guide](docs/deployment.md) · [Single-card benchmarks](docs/benchmarks.md) · [Python examples](examples/) · [Build instructions](tools/README.md) · [Model and dependency notices](NOTICE.md)

## Choose a runtime

| Workload | Entry point | Model |
| --- | --- | --- |
| Two HTTP listeners sharing one engine | `bash deploy.sh up` | Local Large-v3 checkpoint |
| Live previews and final text for utterances up to 4 seconds | `bash deploy.sh up --registered "$REG" --profile short144 --calibration "$CAL"` | Compatible registered Large-v3 or [pinned NaijaVox-2.0](docs/deployment.md#live-previews-for-short-utterances) |
| Full-batch transcription | `bash deploy.sh offline --registered "$REG" --offline-policy fast --calibration "$CAL" --manifest /data/order.jsonl --run /state/batch01` | Compatible registered Large-v3 or pinned NaijaVox-2.0 |
| Long recordings, language detection and word timestamps | [Python example](examples/transcribe_local.py) | Local Large-v3 checkpoint |

For a fine-tune, follow [Register, calibrate and verify a high-throughput model](docs/registered-performance.md). Both optimized engines fit new parameters from local recordings and check the selected model before serving. A general deployment without a startup set remains available.

## Quick start

Check a staged source tree with Python 3.11 or 3.12. This step runs on a CPU and needs no weights.

```bash
python -B tools/check_release.py
python -B tools/test_registered.py
```

Build the Linux ARM64 Docker bundle. The builder downloads pinned CANN layers and Python wheels. Supply your own model and audio.

```bash
python -m pip install packaging==24.1
python -B tools/build_release.py --image --download
python -B dist/verify_release.py --deep
```

Copy `dist/` to a [compatible Ascend host](docs/deployment.md#host-and-inputs). Put your merged Hugging Face checkpoint in `dist/models/customer/` and run the following commands on that host.

```bash
cd dist
export ASR_CARD=0
bash verify_container.sh --npu
bash deploy.sh up
curl -fsS http://127.0.0.1:18080/healthz
```

[Send your first request](docs/deployment.md#serve-a-local-checkpoint), then run `bash deploy.sh stop` to drain the service. For hosts with CANN and Python already installed, use the [native build](tools/README.md#native-runtime).

## Single-card measurements

These historical results used the same [pinned NaijaVox-2.0 checkpoint](NOTICE.md) on one 910B3. Online and offline workloads ran separately. A new checkpoint needs its own latency, throughput and accuracy measurements. The registered high-throughput paths have local CPU coverage only.

| Workload | Input | Result |
| --- | --- | --- |
| Live speech | 144 active streams for 30 minutes | **113.11 ms** first response P95 and **119.65 ms** final P95 |
| Final delivery | 90,065 planned transcripts | **90,060** returned within 200 ms of the last audio frame |
| Offline batch | 1,000 recordings in five languages, 13,591.69 s of audio | **725.59×** real time warm and **147.70×** including startup |

Both listeners met the 120 ms first-response and 200 ms final P95 targets in **59 of 60** half-minute windows. First-response timing starts when the first second of audio is ready.

The [NVIDIA L20 comparison](docs/benchmarks.md#online-delivery-by-stream-count) uses upstream faster-whisper with `int8_float16`. It shows the measured stream counts, response coverage and latency for each setup. On the same 74 recordings, final word error rate was **14.48% for AscendVox** and **14.05% for faster-whisper**.

See [online timing and accuracy](docs/benchmarks.md) and [offline speed and accuracy](docs/benchmarks.md#offline-batch-transcription) for the test conditions and full results.
