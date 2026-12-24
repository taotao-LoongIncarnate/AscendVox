# Deploy AscendVox

[Build the bundle](../tools/README.md) · [Short speech](#live-previews-for-short-utterances) · [Batch transcription](#batch-transcription) · [Python API](#long-recordings-and-the-python-api)

## Host and inputs

Use a Linux ARM64 host with a 910B3, a driver compatible with CANN 8.5.1, Bash and Docker. Verify that `npu-smi` is on the host path and that the driver directory `/usr/local/Ascend/driver` and device nodes `/dev/davinciN`, `/dev/davinci_manager`, `/dev/devmm_svm` and `/dev/hisi_hdc` are available.

Run the following commands from the generated `dist/` directory. Set `ASR_CARD` to the physical device number. Use one online service or one offline process on the selected card at a time.

```bash
export ASR_CARD=0
mkdir -p models data state
bash verify_container.sh --npu
```

| Host directory | Container path | Contents |
| --- | --- | --- |
| `models/` | `/models`, read-only | Checkpoints and their configuration files |
| `data/` | `/data`, read-only | Audio, manifests and client scripts |
| `state/` | `/state`, writable | Registered models, build logs and output |

Set `ASR_MODELS`, `ASR_DATA` and `ASR_STATE` to use different directories. The initial launch compiles kernels on demand and caches them by image, device and build slot. Use a fresh path for every `--run` argument. The `up` command generates its own run directory.

## Serve a local checkpoint

Put your exported Hugging Face model in `models/customer/`. Include `config.json`, `preprocessor_config.json`, `tokenizer.json` and either `model.safetensors` or `model.safetensors.index.json` with all listed shards. Keep the matching generation configuration. Merge adapters into the base model before export.

Registration supports Large-v3 with 32 encoder and 32 decoder layers, 1,280 hidden units, a 5,120-wide feed-forward layer, 20 attention heads, 128 mel bins and 1,500 source and 448 target positions. The importer checks tensor names, shapes, values, vocabulary and language prompts, then creates an FP16 snapshot from FP16, BF16 or FP32 tensors.

```bash
bash deploy.sh up
bash deploy.sh status
curl -fsS http://127.0.0.1:18080/healthz
curl -fsS http://127.0.0.1:18081/healthz
```

Both loopback ports use one inference engine. To change them, pass `--ports 19080 19081` to `up`. Send **raw 16 kHz mono signed PCM16 little-endian** audio without a WAV header.

```bash
curl -fsS http://127.0.0.1:18080/v1/transcribe \
  -H 'Content-Type: application/octet-stream' \
  -H 'X-Language: en' -H 'X-Request-Id: test-001' \
  --data-binary @data/sample.pcm
bash deploy.sh stop
```

Check the request ID, `ok`, `eos` and transcript before committing the result. `stop` drains the service and keeps the model and output directories.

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

The `short144` profile uses the [pinned NaijaVox-2.0 checkpoint](../NOTICE.md) at `models/naijavox/model.safetensors`. The expected SHA-256 is `7d026e7088605bf2cfa35c8e00985ab4284f6a02ef29e80c2d2465556a6309f7`.

Create `data/clips.jsonl` with 44 or more distinct, nonconstant recordings for startup. Include 16 clips lasting 2–4 seconds, four clips longer than 4 seconds in each of `en`, `pcm`, `ha`, `ig` and `yo`, and eight additional clips for checking the output. Calibration audio can affect recognition, so keep it separate from evaluation audio.

```bash
bash deploy.sh prepare-calibration --manifest /data/clips.jsonl --run /state/short-cal
bash deploy.sh up --profile short144 --calibration /state/short-cal
curl -fsS http://127.0.0.1:18080/readyz
curl -fsS http://127.0.0.1:18081/readyz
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

For a registered checkpoint, use its ID and snapshot.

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

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Image digest mismatch | Run `python3 verify_release.py --deep` and copy the full build directory together. |
| First start takes too long | Read `state/up-card-*.container.log`. `ASR_READY_SECONDS` defaults to 1,200 seconds. |
| Interrupted kernel build | Keep the log and retry with `export ASR_BUILD_SLOT=retry2` to use a fresh volume. |
| Device unavailable | Check the physical card index and driver on the host, then run `bash deploy.sh doctor --npu`. |
| Selection verification fails | Confirm the model ID and saved digest, then rerun selection in a new directory if the environment changed. |
