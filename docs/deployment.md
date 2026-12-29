# Deploy AscendVox

This guide describes the native Whisper service. For packaged Python inference across all five families, use [ARM64 and Docker installation](installation.md) and the [component matrix](components.md).

[Build the bundle](../tools/README.md) · [Short speech](#live-previews-for-short-utterances) · [Batch transcription](#batch-transcription) · [Python API](#long-recordings-and-the-python-api)

## Host and inputs

Use a Linux ARM64 host with a 910B3, a driver compatible with CANN 8.5.1, Bash and Docker. Verify that `npu-smi` is on the host path and that the driver directory `/usr/local/Ascend/driver` and device nodes `/dev/davinciN`, `/dev/davinci_manager`, `/dev/devmm_svm` and `/dev/hisi_hdc` are available.

Before running the supplied scripts, [verify the release](../tools/README.md#arm64-docker-image) against the SHA-256 digest of `SHA256SUMS` received from the publisher through a trusted channel. Full image verification can run on a separate machine.

Run the following commands from the generated `dist/` directory. Set `ASR_CARD` to the physical device number. Use one online service or one offline process on the selected card at a time.

```bash
export ASR_CARD=0
export ASR_RELEASE_SHA256="$RELEASE_SHA256"
mkdir -p models data state
bash verify_container.sh --npu
```

`RELEASE_SHA256` is the trusted lowercase digest of `SHA256SUMS`. The optional `ASR_RELEASE_SHA256` setting repeats that check on the target host. The container check always verifies all eleven files, inspects the exact loaded image ID and Linux ARM64 layer count, then runs the CLI and CPU checks with empty temporary mounts. It leaves the customer's `models`, `data` and `state` directories out of these containers. Docker still uses the build volume for this release, card and slot. With `--npu` the script also requires a successful hardware diagnostic for one visible 910B3. A nonzero exit prints the failing stage. Look for `CONTAINER_CPU_PASS` and, when requested, `CONTAINER_NPU_PROBE_PASS`. These checks do not run a trained model.

The launcher reserves a Docker name for the selected card. A second launcher targeting the same card stops before starting another device job. For an additional host check, use `ASR_REQUIRE_IDLE=1 bash verify_container.sh --npu` or `ASR_REQUIRE_IDLE=1 bash deploy.sh up`. This opt-in check needs a local Linux Docker host, host root permissions, `fuser` and `timeout`. It fails on visible users of the selected device node, diagnostic errors or a timeout. It cannot see every possible host namespace or prevent unrelated programs from starting later. Verify card allocation and isolation with the operator before performance tests.

| Host directory | Container path | Contents |
| --- | --- | --- |
| `models/` | `/models`, read-only | Checkpoints and their configuration files |
| `data/` | `/data`, read-only | Audio, manifests and client scripts |
| `state/` | `/state`, writable | Registered models, build logs and output |

Set `ASR_MODELS`, `ASR_DATA` and `ASR_STATE` to use different directories. The initial launch compiles kernels on demand and caches them by image, device and build slot. Use a fresh path for every `--run` argument. The `up` command generates its own run directory.

`bash deploy.sh doctor --resources` reports the CPU affinity, cgroup v2 limits and a device hint. Use `doctor --npu` to check the one mapped 910B3. The probe multiplies two 32×32 FP16 matrices of ones, synchronizes, checks the logical device, shape and dtype, then verifies all 1,024 results on the CPU. Passing this check establishes basic device arithmetic only. CPU diagnostics use `--device cpu`. The launcher keeps the Ascend device requirement for `--device auto` on the target host. The application makes its final choice inside the container.

For CPU runs the launcher sets `ASCENDVOX_CPU_ONLY=1` and `TORCH_DEVICE_BACKEND_AUTOLOAD=0` before Python starts. The image keeps the `torch-npu` distribution metadata visible to the doctor and adds the backend code to Python's search path only for device runs. This prevents optional imports by Transformers from requiring a host driver on CPU. A CPU pass does not exercise CANN or verify card mapping. If you run your own Python process inside the image, set both variables at process startup for CPU tests.

Use `bash deploy.sh render --transcript /state/transcript01/transcript.json --variant zh-Hans --run /state/display01` for [Chinese display text and subtitles](python-whisper.md). Rendering runs locally without a card and leaves the raw transcript in place.

### Optional public checkpoint cache

For an offline install, copy your own export to `models/customer` and skip this step. To obtain a pinned public checkpoint, first review the model, revision, license, sizes and hashes. The following commands show a download plan, explicitly download a checkpoint, and verify the cached files offline.

```bash
bash deploy.sh fetch --list
bash deploy.sh fetch tiny.en
bash deploy.sh fetch tiny.en --download
bash deploy.sh fetch tiny.en --check
```

Only `fetch --download` starts a container on the Docker bridge for HTTPS. It mounts just `state/sources` at `/state/sources`, without the other state, model or data directories, build volume or accelerator. Reserve this directory for public exports. The cache is bound to an exact repository and commit. Use the printed `path` as `--source`. Each explicit offline setting among `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `ASCENDVOX_OFFLINE` blocks this download. The Docker image itself contains no trained weights.

## Serve a local checkpoint

Put your exported Hugging Face model in `models/customer/`. Include `config.json`, `preprocessor_config.json`, `tokenizer.json` and either `model.safetensors` or `model.safetensors.index.json` with all listed shards. Keep the matching generation configuration. For a separate PEFT LoRA, use `bash deploy.sh merge-adapter --help` to inspect it and merge it against a verified registration. Other adapter types require a merged checkpoint from the training framework.

Run `bash deploy.sh probe --source /models/customer` for a structural report before importing. The importer validates weight layouts, dimensions, vocabulary and language prompts. Registration additionally verifies the tensor values and builds an immutable FP16 snapshot. See [Whisper imports](whisper-import.md) for supported OpenAI, Hugging Face and CTranslate2 formats, and [batch calibration](whisper-batches.md) to measure a separate validation set. The optimized direct kernels require a compatible Large-v3 architecture. Other supported shapes use the general engine. Each model needs its own quality and performance checks.

```bash
bash deploy.sh up
bash deploy.sh status
curl --noproxy '*' -fsS http://127.0.0.1:18080/healthz
curl --noproxy '*' -fsS http://127.0.0.1:18081/healthz
```

Both loopback ports use one inference engine. To change them, pass `--ports 19080 19081` to `up`. The launcher reports `READY` only after both ports return a matching live service identity. The general profile checks `/healthz` for the owner PID, mode, listener and languages. The short profile checks `/readyz` for the active run, model and route. `status` repeats the check for services launched with `up` or `online --run /state/NAME`. Use letters, digits, hyphens and underscores in each directory name. `status` returns a nonzero exit if either listener or the run identity cannot be confirmed. `stop` is limited to managed services from the matching image. It refuses to interrupt offline jobs. A successful check establishes readiness to accept traffic. Measure cold latency, sustained capacity and recognition quality separately. Send **raw 16 kHz mono signed PCM16 little-endian** audio without a WAV header.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/transcribe \
  -H 'Content-Type: application/octet-stream' \
  -H 'X-Language: en' -H 'X-Request-Id: test-001' \
  --data-binary @data/sample.pcm
bash deploy.sh stop
```

Check the request ID, `ok`, `eos` and transcript before committing the result. `stop` drains the service and keeps the model and output directories.

For the registered general profile, first save an offline reference with identical weights and inputs. Follow the [dual-port replay guide](online-replay.md) to test complete utterances at their scheduled recording rates. Set an explicit latency limit. Check every window and the final partial interval for missed, failed or late requests. An open connection alone does not establish sustained capacity.

## Register and verify a fine-tune

Use explicit registration to keep several models on the same host.

```bash
bash deploy.sh register --source /models/customer --registry /state/models
```

Copy the complete `model_id` into `ID`. Prepare `data/smoke.jsonl` using the [manifest format](#audio-manifests).

```bash
ID='lv3-REPLACE_WITH_THE_COMPLETE_ID'
REG="/state/models/$ID"
bash deploy.sh inspect --registered "$REG" --expect-id "$ID"
bash deploy.sh verify-model --registered "$REG" --expect-id "$ID" \
  --manifest /data/smoke.jsonl --run /state/verify01
```

Check `state/verify01/acceptance.json` for differences between offline and online output. To switch checkpoints, stop the current service and run `bash deploy.sh up --registered "$REG" --expect-id "$ID"` with the chosen ID. Keep each snapshot intact.

## Audio manifests

Use UTF-8 JSON Lines with one unique request ID per entry. Paths are relative to the manifest. For each clip, use a 16 kHz mono PCM16 WAV or raw `.pcm` file up to 30 seconds long.

```jsonl
{"request_id":"s001","language":"en","path":"wav/a.wav"}
{"request_id":"s002","language":"ha","path":"wav/b.wav"}
```

The language code `pcm` means Nigerian Pidgin. The extension `.pcm` identifies raw audio.

## Select a backend

Automatic selection checks the model structure and vocabulary. To measure compatible backends on your own hardware, use separate calibration and validation sets. Include at least two distinct calibration clips and one independent validation clip.

```bash
bash deploy.sh select --registered "$REG" --expect-id "$ID" \
  --calibration-manifest /data/train.jsonl \
  --validation-manifest /data/hold.jsonl --run /state/search01
```

Save the SHA-256 digest printed by `select`. Pin the result when starting the service.

```bash
PIN='REPLACE_WITH_THE_PRINTED_SHA256'
bash deploy.sh up --registered "$REG" --expect-id "$ID" \
  --selection /state/search01/selection.json --selection-sha256 "$PIN"
bash deploy.sh stop
```

Run selection again after a change of model, vocabulary, hardware or runtime. Use `--engine eager` without a selection file for the general implementation.

## Live previews for short utterances

For a fine-tune, use the [registered short144 and full-batch procedure](registered-performance.md). It covers model-specific startup audio, admission checks, the Python API and same-weight validation. Use the commands below only for the historical pinned profile.

The `short144` profile uses the [pinned NaijaVox-2.0 checkpoint](../NOTICE.md) at `models/naijavox/model.safetensors`. The expected SHA-256 is `7d026e7088605bf2cfa35c8e00985ab4284f6a02ef29e80c2d2465556a6309f7`.

Create `data/clips.jsonl` with 44 or more distinct, nonconstant recordings for startup. Include 16 clips lasting 2–4 seconds, four clips longer than 4 seconds in each of `en`, `pcm`, `ha`, `ig` and `yo`, and eight additional clips for checking the output. Calibration audio can affect recognition, so keep it separate from evaluation audio.

```bash
bash deploy.sh prepare-calibration --manifest /data/clips.jsonl --run /state/short-cal
bash deploy.sh up --profile short144 --calibration /state/short-cal
curl --noproxy '*' -fsS http://127.0.0.1:18080/readyz
curl --noproxy '*' -fsS http://127.0.0.1:18081/readyz
```

Put an English WAV of at most four seconds in `data/short.wav` and run the [example client](../examples/short_client.py).

```bash
cp examples/short_client.py data/
docker exec "ascendvox-card-$ASR_CARD" /opt/whisper/bin/whisper-entry \
  python /data/short_client.py /data/short.wav --language en
bash deploy.sh stop
```

The Python `ShortSession.feed` method accepts **new** audio chunks. With direct HTTP, send the **entire accumulated** PCM buffer each time, up to 64,000 samples. Include `X-Interim: 1` while recording and `X-Interim: 0` at the end. A later update may revise preview text. Commit the final response only.

## Batch transcription

Stop the online service first. Submit several manifests to share the cost of loading a model. Results in the run's `outputs/` directory follow input order.

```bash
bash deploy.sh offline --weights /models/naijavox/model.safetensors \
  --manifest /data/order.jsonl --manifest /data/small.jsonl \
  --manifest /data/order.jsonl --run /state/batch01
```

The fast policy is the default for the pinned NaijaVox weights. Use WAV input with at least ten eligible clips in one manifest. Raw PCM entries or smaller jobs trigger the general batch path. For an accuracy comparison, repeat the job with `--offline-policy auto` and a fresh run directory.

For a registered checkpoint, select [DHI with a startup set](registered-performance.md#batch-jobs) for eligible WAV batches. The following command uses the general path.

```bash
bash deploy.sh offline --registered "$REG" --expect-id "$ID" \
  --manifest /data/smoke.jsonl --run /state/custom01
```

## Long recordings and the Python API

The [Python example](../examples/transcribe_local.py) uses `WhisperModel` and `BatchedInferencePipeline`. These classes support common faster-whisper calls with local weights. Omit the language for automatic detection. Word timestamps use attention alignment and add computation.

```bash
cp examples/transcribe_local.py data/
bash deploy.sh python /data/transcribe_local.py /data/input.wav \
  --model /models/customer --batch-size 2 --beam-size 3
bash deploy.sh transcribe --registered "$REG" --expect-id "$ID" \
  --audio /data/input.wav --word-timestamps --no-context \
  --min-silence-ms 600 --speech-pad-ms 180 --run /state/transcript01
```

For a known input language, pass `--language pcm` for Nigerian Pidgin or `--language ig` for Igbo on a matching registration. To identify each window independently, use `--multilingual`. This can override an explicit hint. With that option the CLI summary adds `segment_language_counts` for emitted segments, including an empty object when none are emitted. The original `language` field remains the file-level language. Inspect `segments[].language` in `transcript.json` for each actual decoder prompt. A prompt count cannot establish that detection was correct.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Image digest mismatch | Run `python3 verify_release.py --deep` and copy the full build directory together. |
| Container check fails at `release` or `image` | Check the complete transfer and trusted digest. Inspect the exact loaded image ID, OS, architecture and layer count. |
| Container check fails at `target`, `sdk` or `npu` | Check the CANN and Python versions, then run `doctor --target --resources`. For the device stage verify allocation before running `doctor --npu`. |
| Card already reserved | Inspect the named container. Coordinate with its owner before retrying. Do not remove another job's container or state directory. |
| First start takes too long | Read `state/up-card-*.container.log`. `ASR_READY_SECONDS` defaults to 1,200 seconds. |
| Interrupted kernel build | Keep the log and retry with `export ASR_BUILD_SLOT=retry2` to use a fresh volume. |
| Device unavailable | Check the physical card index and driver on the host, then run `bash deploy.sh doctor --npu`. |
| Selection verification fails | Confirm the model ID and saved digest, then rerun selection in a new directory if the environment changed. |
