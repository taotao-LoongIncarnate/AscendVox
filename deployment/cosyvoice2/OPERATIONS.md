# Operating the CosyVoice 2 kit

Use [START-HERE.md](START-HERE.md) for the first WAV. These examples assume an authorised local deployment, an available device and the default loopback port 8787. Use a private work directory outside the kit. Run a single service per card until you have measured a different arrangement. Never publish model files, voice features, prompts, logs, tokens or real transaction details.

## What travels together

- In the full ARM64 kit, `host/` contains a private Python 3.11 interpreter. Keep its contents and executable permissions intact. `start.sh` uses it for `native`, `arm-cpu`, Docker and the local client. `installed` and `cpu` use the active environment. See `host/README.md` for provenance.
- `runtime/` contains the inference code, local model tools, notices, Dockerfile and hash-locked ARM64 wheels. Keep this directory unchanged.
- `runtime.sha256` identifies that package. `wheels.cdx.json` inventories the bundled Python wheels and hashes. The base operating system, CANN, host drivers, downloaded weights and optional evaluation models have separate provenance and terms.
- `client/` contains a standard-library Python client, [integration guide](client/README.md) and [OpenAPI 3.1 contract](client/openapi.json). It does not install a model server.
- A matching offline Docker release also includes `image/` and `image.sha256`. The large file `ascendvox-cosyvoice2-arm64.tar` is delivered separately. Place it directly under `image/` without unpacking it. The Docker backend then selects that image automatically. Otherwise it builds from the runtime. Verify the kit against the external checksum **before** running any code from it.

```bash
sha256sum --quiet -c SHA256SUMS
bash runtime/deploy.sh verify --wheels --expect "$(cat runtime.sha256)"
# With a complete offline image only
bash start.sh --verify-image --expect "$(cat image.sha256)"
```

The image checks its embedded application files on startup. The service runs under the caller's user and groups. The Docker launcher mounts only the requested physical card, the management devices, the driver and the supplied read-only inputs. A container sees the selected card as logical device 0. Use a host driver compatible with CANN 8.5.1. In an existing provider container, select `--backend installed` when its Python and CANN environment are already configured. Avoid starting nested Docker.

## Prepare a recording in the browser

Open [VOICE.html](VOICE.html) in a recent browser. Choose an authorised local recording, or select **Record** and allow the microphone for this take. File decoding and trimming happen on the device. If the browser restricts microphone access for local pages, select a recorded file. Leave both ends of each word intact. Use **Trim quiet edges** to suggest a cut and listen before saving. Move the edge markers or edit the start and end times to refine it.

Save `approved.wav` and, for zero-shot use, a matching `approved.txt`. The exported audio is 24 kHz, mono, signed 16-bit PCM. The input should be at least 16 kHz. If the browser cannot report the original rate, check the recorder settings. Conversion cannot recover lost frequencies. A browser may add a suffix on a second download. Verify both file names on the deployment host. Clear the recording when finished. Keep only the files needed for the authorised task.

## Voice registry and customer weights

To serve upstream form clients, add `--cosyvoice-api` to the launch command. This opt-in enables `/inference_sft`, `/inference_zero_shot`, `/inference_cross_lingual`, `/inference_instruct2` and `/inference_vc`. Voice conversion accepts two authorized recordings of up to 4 MiB each. Allow 8 MiB plus 64 KiB for the complete multipart request on this route. See [the per-request example](client/README.md) and [the API contract](client/openapi.json). Do not cache form bodies in a gateway. The registered voice used for the first WAV and Studio is unchanged.

If the users supply their own references, you can start with `--cosyvoice-api` alone in place of `--reference`, `--voices`, `--model-speaker` or an optimization. The launcher prints the Studio URL as soon as the model is ready. Skip `--once` and `--first-request` in this mode. A user can now connect and generate speech without storing a recording in the service directory.

For frequent uploads on 910B3, try `--cosyvoice-api --npu-prompts`. This option loads the official speech tokenizer and CAMPPlus speaker encoder in FP32 on the device (about 500 MiB of weights plus graph buffers and workspace). Each upload is analysed independently on a dedicated stream. The host handles spectra. A trusted custom speaker encoder stays on the host. Registration and precomputed voice packs keep their original path. Compare outputs on your own recordings before rollout, as rounding near a discrete code boundary can change a token. Omit `--npu-prompts` when running on CPU, using a different speech tokenizer or replaying a saved optimization.

Use `--reference` for one voice. To start with multiple voices, pass `--voices /path/to/voices` instead. Place the following structure in `voices.json` inside that directory. Replace the filenames and transcript with authorised material. Do not put credentials or unrelated files in a mounted directory.

```json
{"accra":{"prompt_wav":"accra.wav","prompt_text":"Thank you for calling."},"lagos":{"prompt_wav":"lagos.wav","prompt_text":""}}
```

The default first request uses cross-lingual mode. For a single reference the test selects the registered demo voice even when a fine-tuned model also ships named speakers. An empty transcript can be used for that mode. Provide the verbatim transcript when using zero-shot synthesis. Choose the first test voice with `--voice accra`. For a voice pack use a different directory containing only `voices.safetensors` and supply `--voice-pack-sha256` from its trusted preparation record. A voice pack is private and bound to its model and frontend.

After upgrading the text or audio frontend, keep the old pack for rollback. To start immediately, use `--voices` pointing to the original `voices.json` folder and omit `--voice-pack-sha256`. To prepare a new pack from those approved recordings, run this from the kit directory. Use the exact model you plan to serve.

```bash
ready="$(mktemp -d "$HOME/voices.XXXXXX")"
bash start.sh --backend native --cli voices --model-dir "$MODEL" \
  --voices /srv/tts/source/voices.json --output "$ready/voices.safetensors"
```

Keep the printed SHA-256 with the deployment record. Use the new directory with `--voices "$ready"` and the new digest with `--voice-pack-sha256`. Repeat tuning if you use a saved plan. The launcher checks frontend compatibility before loading the engine. The engine also verifies the model, file digest and prompt data before accepting any voice.

升级文本或音频前端后，旧声线包留给旧版本回滚。可以直接用 `--voices` 指定原始 `voices.json` 和录音所在目录，省略 `--voice-pack-sha256`。也可以用上方命令针对实际部署的模型重新制包，将新目录和新摘要用于启动。使用测量计划时需重新寻优。

For a complete customer model use `--model DIR`. Omit `--download` for custom models. Check the architecture and input identities on a trusted machine first. The supported family is CosyVoice2-0.5B. The model must include the matching acoustic components, tokenizer and the two verified ONNX frontends for prompt extraction. A standalone fine-tune or quantised LLM can require conversion against its exact floating-point base. Run the inspection tool before conversion. It rejects unrecognised combinations. Preserve the source model and write conversions into new directories.

```bash
bash start.sh --backend native --cli prepare --source /srv/tts/customer
bash start.sh --backend native --cli prepare --help
```

### Import and launch a derived model

For a local export trained on the official CosyVoice2-0.5B base, combine conversion, tuning and startup. Set `--model` to the unmodified training base. The export stays on this machine. The example uses a private state directory outside both input directories.

```bash
bash start.sh --backend native --card 0 --model /srv/tts/base \
  --import-weights /srv/exports/customer --state "$HOME/cv2-customer" \
  --reference "$HOME/approved.wav" --tune-for west-africa --tune-workers 4
```

For conversion alone, omit the reference and tuning options and add `--prepare-only`. The first run reports the input ID, rebuilds the model on CPU and reloads its components. Reserve another 4 GiB in the private state directory. Repeating the import checks the source, base and cached model identity. For quicker restarts pass just the printed `--model` path with your normal voice or optimisation settings. Repeat tuning after changing models. A precomputed voice pack is bound to its model. Register the reference again for the new weights.

* To use a different compatible training base, supply its recorded `--base-id cv2-…`. Pass `--input-id` to require an expected export identity. A single unnamed native checkpoint may require `--component llm`, `flow`, `hift` or `hifigan`.
* For the reviewed partial Tinysoft Q4_K, Q6_K and F16 exports, point `--import-weights` at the individual GGUF file and explicitly add `--gguf-base-bias` to inherit the official speech output bias. Complete GGUF exports do not need this switch.
* The Docker launcher performs this CPU conversion using the kit’s ARM64 Python and local wheels. It mounts the resulting model read-only for inference. Installed and CPU backends use your activated Python environment.
* Use the full directory directly with `--model` for an already assembled fine-tune or one with a trained speaker table. The shortcut imports model components, omitting speaker tables.

For an exported language model, `prepare` supports complete CosyVoice 2 and GRPO layouts with AWQ GEMM, GPTQ and bitsandbytes NF4, FP4 or row-major INT8 projections. Use the original training base and its trusted model ID. First inspect the export, then pass the reported `input_id` as `INPUT_ID`. The new folder contains floating-point projections and the acoustic components from the base. The original quantisation error remains. Do not use a text-only Qwen checkpoint.

```bash
bash start.sh --backend native --cli prepare --source /srv/tts/export \
  --model-dir /srv/tts/base --base-id "$TRAINED_ON"
bash start.sh --backend native --cli prepare --source /srv/tts/export \
  --model-dir /srv/tts/base --base-id "$TRAINED_ON" --input-id "$INPUT_ID" \
  --output /srv/tts/restored
bash start.sh --backend native --cli prepare --source /srv/tts/restored --analyze
```

## Start with your own first sentence

By default the service synthesises the English welcome sentence. With a single reference using the default demo voice, add `--first-request examples/ng.json` for a Nigerian refund or `--first-request examples/gh.json` for a Ghanaian refund. Check the kobo or pesewas and the recipient's name. For a language-specific voice, supply one private UTF-8 JSON file with the same fields as a single `POST /v1/tts` request. The launcher reads it once. It checks the chosen voice against the live registry and saves the reply with a new name. It does not print the input text. The first request changes the launch check only.

```bash
umask 077
WORK="$(mktemp -d "$HOME/cv2-first.XXXXXX")"
cat > "$WORK/first.json" <<'EOF'
{"voice":"demo","text":"Adé, your refund is ₦20.05.","mode":"cross_lingual","text_language":"en","seed":1111,"stream":true}
EOF
bash start.sh --backend native --model "$HOME/cv2-model" --reference "$HOME/approved.wav" \
  --first-request "$WORK/first.json" --once
```

For a fine-tuned model with an embedded trained speaker, use `--model /srv/tts/finetune --model-speaker NAME` in place of the model and reference arguments. Use the exact name in the first request and set `"mode":"sft"`. This uses the model's `spk2info.pt` on all backends. Docker mounts the model read-only. You can omit the separate voice registry. Run `--diagnose` with the same model and speaker options to check the table file. The first request checks the speaker name. When using zero-shot and a recording, include `--transcript-file "$HOME/approved.txt"` at launch. Always listen to the result, including names and payment amounts, before using the script on a live call.

## Local inference and batch

### Ghana and Nigeria

Use `text_language="en-GH"` for Ghana or `text_language="en-NG"` for Nigeria with client 0.15.0 and the matching server. The same codes work in JSONL, Studio and incremental text. Keep the code fixed for one utterance. These options choose how to read text. The reference recording and the model determine the voice and accent.

- Both read `02/03/2027` as the second of March. Use a four-digit year. Send ISO dates if your source mixes date conventions.
- `GHc 20.05` reads as twenty cedis and five pesewas. `NGN 2.5k` reads as two thousand, five hundred naira. The multiplier applies only to explicit local currency prefixes. Use `GHS` for the current Ghana cedi. Convert old currency amounts upstream.
- Use labels like `Account No.` and `Ref:` for identifiers. After a contact cue such as `to`, local mobile formats follow the selected country. Keep leading zeroes and group long identifiers for clarity.

Try `--batch examples/markets.jsonl` with the bundled launcher, a reference WAV and an output directory. Have local listeners verify names, fees and dates. For transaction-critical digits use reviewed recordings.

To review the spoken text before loading weights, see [local reading preview](client/README.md#check-readings-before-synthesis).

Open Studio and choose **Check reading** to see the active model's segment boundaries, wording and token counts before synthesis. This runs the text frontend on the host. For an authenticated application see the [preview method](client/README.md#check-the-services-actual-text-segments).

### Submit batches without reloading the model

When a compatible service is already running, use [the client batch command](client/README.md#submit-orders-to-a-running-service). With an idle service you can process several short jobs without starting a separate model on the same card. Large jobs benefit from a dedicated server or the offline pipeline below.

### Write a folder of WAVs

Put an approved 16–192 kHz recording in `$HOME/approved.wav`. Run this from the kit directory. It uses eight English requests for payments, travel and customer support in Ghana and Nigeria.

```bash
work="$(mktemp -d "$HOME/voice-orders.XXXXXX")"
bash start.sh --backend native --model /srv/tts/model --reference "$HOME/approved.wav" \
  --batch examples/batch.jsonl --output-dir "$work/results" --preset throughput
```

Open `results/index.html` from the extracted job folder to listen, filter failed lines and compare costs. Keep the `audio` folder beside it. The page reads only the local results. `results/summary.json` includes setup, any in-process download or tuning, and shutdown. `results/report.json` keeps the SDK timing for the order alone. Each zero-based row maps to `results/audio/000000.wav`, `000001.wav` and so on. A failed row has an error code and no file. The command exits with an error after writing successful rows so you can retry just the missing lines in a new directory. Keep one JSON object per line, use the exact registered voice name and set `"stream": false`. The example recording is registered as `demo`. Replace `--reference` with `--voices DIR` to use a registry. Docker batch runs with networking disabled and the order file mounted read only. This mode starts no service and needs no token.

For several files that share a model and voice registry, repeat `--batch`. This runs one engine and combines the orders before scheduling. For example, use `--batch morning.jsonl --batch evening.jsonl` with a single `--output-dir`. Each file keeps its argument order and line numbers, even without a final newline. Filter by order number in the report. `summary.json` lists each file's first zero-based WAV index, number of rows, successes, failures and total audio seconds. File 2 starts immediately after file 1's last row, including failed rows. The launcher keeps its temporary merged input in private state and removes it after the job. Both tuning and production use this same merged list. Use separate commands when voices, access rights or model settings differ.

- For a reference run omit `--preset throughput`. Throughput uses 12 workers feeding eight BF16 decode slots and four acoustic steps. It overlaps the Flow stage of the next group with the current vocoder output on a separate Ascend stream. Adjust the number of submitters with `--workers`. Compare pronunciations and voice consistency before choosing a faster mode.
- For measured settings replace `--preset throughput` with `--tune-for order`. The launcher samples the real job locally, preferring a mix of voices, languages, modes and sentence lengths. It takes up to eight rows by default, or twice the requested worker count when that is larger. Missing seeds get a fixed value for measurement only. You can also use `--tune-for west-africa` or a separate `--tune-for examples/batch.jsonl` with explicit seeds. Use `--tune-workers` to set search concurrency. An offline winner restores its own voice pack and worker count. Reuse the printed plan options in place of the voice and tuning options.
- If you run identical lines with multiple voices, `--reuse-speech-tokens` lets compatible rows with the same seed share language model work for this job. Each voice still generates its own audio.
- Use `--price-per-hour` for a cost estimate in the currency you pay. The report divides the hourly rate by generated hours per wall hour, including WAV writes. Use the row including setup when estimating the cost of one-off jobs.
- With `--eos-retries 1` the engine retries only rows that missed the end token, using a new seed.

### Local SDK commands

Run these commands from the kit directory on an idle card with CANN activated. The native backend uses the same wheel reader as the prebuilt image. It unpacks the locked dependencies in the private state directory without pip, build tools or a package server. `--cli` reuses that installation. For an already configured interpreter, replace `native` with `installed`. Put all inference options after the subcommand, including the logical device index. The examples assume the voice registry above.

```bash
umask 077
MODEL=/srv/tts/model
VOICE=/srv/tts/voices/voices.json
WORK="$(mktemp -d "$HOME/tts-job.XXXXXX")"
bash start.sh --backend native --cli inspect --model-dir "$MODEL" --analyze
bash start.sh --backend native --cli speak --model-dir "$MODEL" --device npu:0 --npu-base-format \
  --voices "$VOICE" --voice accra --mode cross_lingual --text-language en \
  --text "Ama, your parcel is ready." --output "$WORK/first.wav"
cat > "$WORK/order.jsonl" <<'EOF'
{"text":"Please collect your order in Accra.","voice":"accra","mode":"cross_lingual","stream":false,"text_language":"en","seed":11}
{"text":"Your parcel arrived in Lagos.","voice":"lagos","mode":"cross_lingual","stream":false,"text_language":"en","seed":12}
EOF
bash start.sh --backend native --cli batch --model-dir "$MODEL" --device npu:0 --npu-base-format \
  --voices "$VOICE" --requests "$WORK/order.jsonl" --output-dir "$WORK/audio"
```

To compare supported execution settings on an idle card, start with `bash start.sh --backend native --cli optimize --help`. For Docker use the assembled launcher with a directory containing `requests.jsonl` and the voice registry. Use a new private empty output directory. Approximate solvers and calibration are opt-in. Before deploying the winner, review the resulting report, content and voice quality. Repeat tuning after a model, device, driver, CPU thread or voice workload change.

### Measure and launch in one command

Start on an idle card. With a local model and an approved recording you can try a measured configuration with a single command.

```bash
bash start.sh --backend native --model "$MODEL" --reference "$HOME/approved.wav" \
  --card 0 --tune-for west-africa --tune-workers 4 --once
```

The built-in workload contains eight English messages for Lagos, Accra and Abuja. It uses the reference voice in cross-lingual mode, an explicit `--voice NAME` for a registry, or the selected `--model-speaker` in SFT mode. To measure your own traffic, replace `west-africa` with a JSONL path. Use 1–64 registered-voice requests with `"stream":true` and an integer seed on every line. Include at least one request per worker. The default is up to four workers on Ascend and one on CPU.

The Ascend search uses BF16, a graph reference, one warmup and two measured passes. It includes approximate candidates. Add `--tune-int8` to fit and compare W8A8 on the same workload. On CPU the comparison uses FP32. The launcher saves the selection and private prompt pack under `STATE/search-*/optimized`, verifies the report and starts the measured service. With `--once` it saves a first WAV and stops. If no configuration passes, review the rejected candidates in `tuning.json` and try a lower worker count. No fallback starts automatically.

For a restart, keep the model, backend and device. Replace the voice input and all tuning options with the printed `--optimization DIR --optimization-sha256 DIGEST`. Keep the same pronunciation dictionary and digest if used. In Docker use the copy of `lexicon.json` in the selected directory. For an SFT first reply pass `--first-request` with that speaker and `"mode":"sft"`. Check held-out names, amounts and speaker identity before serving customer traffic. The tuning scores cover the SDK on this host. Measure network and player delay separately.

### Serving multiple callers

Use `--preset throughput` on an idle 910B3 with CANN 8.5.1 to evaluate eight concurrent slots. The language model uses fused BF16 decoding. The acoustic model selects one, two or four rows for each FP16 graph, a 22-token first hop and a four-step multistep solver. Up to four CPU workers can prepare vocoder noise during acoustic generation. This preset needs more memory than `fast`. Eight slots set an admission limit. Measure sustainable concurrency, playable onset and playback gaps on your own request mix. Listen for changes to names, numbers, pauses and voice identity before switching traffic.

If complete sentences arrive at once and users play the response as it arrives, try `--preset playback` and send `stream=true`. The same eight slots use a 28-token first hop and a matching 56-frame HiFT graph. A long enough utterance provides about 960 ms of first-chunk audio after overlap, compared with 720 ms under `throughput`. Short utterances can finish before this boundary. Compare the first playable time and subsequent gaps on your own requests. The change may raise start latency, and different chunk boundaries can change the waveform. This preset is for a running service. Offline orders keep their own settings.

For a small number of live calls, start with the row matching your expected peak. For each preset the service also keeps one worker for complete sentences. A shorter initial chunk starts playback sooner and gives the next packet less time to arrive. Test at the listed limit with your text arrival pattern and network, including slow readers. Use a larger preset if playback runs out. These settings apply to incremental text.

| Concurrent live text streams | Option | Initial speech tokens |
|---:|---|---|
| 2 | `--preset duplex-2` | 12, 12, 18, 28 |
| 4 | `--preset duplex-4` | 16, 12, 18, 28 |
| 6 | `--preset duplex-6` | 22, 18, 28 |
| 8 | `--preset duplex` | 32, 18, 28 |
| 10 | `--preset duplex-10` | 40, 28, 36, 36 |
| 12 | `--preset duplex-12` | 40, 28, 36, 36 |

For eight incremental streams, try `--preset duplex` on an idle 910B3. The server has nine workers, including one reserved for ordinary synthesis. Up to eight live text streams can enter. This limit does not guarantee uninterrupted playback. The live text schedule starts with 32 speech tokens, then sends chunks of 18 and 28 before returning to the regular cadence. This provides more initial audio at a small cost in time to the first packet. The language model combines ready decoding steps without waiting for more text. It also replays 23 common text spans at their exact lengths. Other lengths keep the original attention calculation. Starting a call with a complete sentence or a source recording keeps the original chunk schedule. Check for gaps with your own text arrival pattern and playback buffer. See [Streaming and telephone audio](#streaming-and-telephone-audio).

For a higher number of simultaneous live users, `--preset duplex-10` admits up to ten live streams and reserves a worker for complete sentences. It produces 40 speech tokens in the first chunk and follows it with 28, 36 and 36 before switching to longer chunks. The larger first chunk takes longer to arrive. All live presets use four Flow steps and fast BF16 decoding. Check voice similarity and timing with your actual prompts. `--preset duplex-12` accepts two more text streams with the same initial pacing and reserves one HTTP worker for complete sentences. Check your own mix with `--evaluate capacity` before raising the service limit.

For a phone trial with long initial silence, add `--trim-leading-ms 750` to the launcher. The model checks the beginning of each utterance once and keeps at least 160 ms before detected activity when it trims. The limit is a ceiling. For streaming, a cut must leave at least 400 ms in the audio already generated. Live text with the duplex preset retains at least 960 ms. A shorter start passes through uncut. An early breath, a soft start or uncertain activity can leave the audio intact. The default is `0` and voice conversion always bypasses trimming. A saved optimization supplies its own settings. Compare time to the first audible sound, underruns and quiet consonants on the same calls before enabling it. Waiting for a second chunk can delay playback.

To serve unregistered callers who upload authorised WAV files, add `--cosyvoice-api` and optionally `--npu-prompts`. Keep the launcher on loopback and use your authenticated gateway for remote callers. For a workload-specific configuration, run a separate search using `--quick --allow-approximate --precision bf16 --workers 8` with more than eight seeded requests. The search also measures a four-step fused decoder configuration when it can fit acoustic graphs to the warm-up data.

## Replay a measured configuration

For recurring names and brands, ask local reviewers to compare the original text and a proposed spelling. For example, a fictional `lexicon.json` can contain `{"VoxBay":"Vox Bay"}`. Keep the spelling on customer records unchanged. To use an approved UTF-8 dictionary, add `--lexicon /srv/tts/lexicon.json --lexicon-sha256 "$LEXICON_SHA256"` to the launch command. Keep the digest from the review. For Docker with a registry or optimization result, put the dictionary beside the registry or the result under the exact name `lexicon.json`. For a single reference the launcher stages a private copy. The dictionary applies to complete text and to incremental text with `text_language="en"` or `"zh"`. The default incremental mode skips it.

For local Ascend tuning use an idle card and a new output directory. Start with the previous section's voice registry and replace the two example rows with a representative workload before making performance decisions. Use the same approved dictionary and digest at measurement and launch if applicable.

```bash
umask 077
WORK="$(mktemp -d "$HOME/tts-trial.XXXXXX")"
cat > "$WORK/online.jsonl" <<'EOF'
{"text":"Please collect your order in Accra.","voice":"accra","mode":"cross_lingual","stream":true,"text_language":"en","seed":11}
{"text":"Your parcel arrived in Lagos.","voice":"lagos","mode":"cross_lingual","stream":true,"text_language":"en","seed":12}
EOF
bash start.sh --backend native --cli optimize --source /srv/tts/model \
  --voices /srv/tts/voices/voices.json --requests "$WORK/online.jsonl" \
  --device npu:0 --npu-base-format --workers 2 --quick --warmup 1 --repeat 3 \
  --output "$WORK/online"
```

If you already deploy standard Ascend graph decoding in BF16 or FP16, add `--graph-reference` alongside `--quick` to use single-lane graph decoding for the control. Prefill stays direct. Acoustics use ten FP32 steps without graph acceleration. The target in `tuning.json` records `baseline: graph`. Fixed seed audio can change between graph and fused decoding. Listen to the reference before relying on its comparisons.

After a successful selection, review the report and reserve separate sentences for listening. Set `OPT_SHA256` to the approved final `sha256` from the measurement. The server restores the voice pack, precision, device format, worker count and measured plan. Keep the directory private and use the original model, device and environment. Omit `--reference`, `--voices` and `--preset`.

```bash
bash start.sh --backend native --model /srv/tts/model --card 0 \
  --optimization "$WORK/online" --optimization-sha256 "$OPT_SHA256" --voice accra
```

A Docker plan must come from the same image and hardware. Use the image launcher's `optimize` command for that measurement. If no candidate meets the requested limits the report explains the rejection. Use the standard preset with the original voices while reviewing the cause. Keep offline measurements for `--cli batch`.

## CPU reference

On an ARM64 Linux host with the full kit, use the same private wheels to test a local model without initialising Ascend. This disables automatic PyTorch device plugins for the CPU subprocess. Leave out `--once` to check the service and client. Allow extra time and memory for CPU inference.

```bash
bash start.sh --backend arm-cpu --model "$HOME/cv2-model" --reference "$HOME/approved.wav" --once
```

For a functional test on Linux x86-64, create a Python 3.11 or 3.12 virtual environment outside the kit. The following commands need network access to install CPU packages. They leave the system Python unchanged. With an existing model and a working environment the synthesis itself works offline.

```bash
python3.11 -m venv "$HOME/cv2-cpu"
PY="$HOME/cv2-cpu/bin/python"
"$PY" -IB -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu
"$PY" -IB -m pip install numpy==1.26.4 PyYAML==6.0.3 safetensors==0.7.0 tokenizers==0.21.4 \
  onnxruntime==1.22.1 soundfile==0.13.1
"$PY" -IB run.py --backend cpu --model "$HOME/cv2-model" --reference "$HOME/approved.wav" --once
```

Use CPU runs for integration checks. Measure service capacity and audio quality on the actual target.

## Streaming and telephone audio

Install the client as shown in the quick guide. The example saves a private local G.711 μ-law stream at 8 kHz. Change the codec to `alaw` for A-law. The stream contains raw audio with no WAV header. For normal 24 kHz signed little-endian PCM use `client.synthesize(...)`. Close the context to cancel early.

```python
from pathlib import Path
from ascendvox_tts import TTSClient

state = Path.home() / ".local/share/ascendvox/cv2"
client = TTSClient("http://127.0.0.1:8787", token_file=state / "token")
with (state / "test.ulaw").open("xb") as out, client.telephony(
    "Please hold while we check.", voice="demo", codec="mulaw",
    mode="cross_lingual", text_language="en", seed=21
) as audio:
    for block in audio:
        out.write(block)
```

For spoken prompts, use natural complete sentences. A single isolated word can hit the decoder limit. For a greeting, compare “Hello!” and “Hello, how may I help you?” with local listeners. Never replay a failed response automatically after any audio has reached the caller.

For incremental text, use `client.duplex` with a registered voice. Preserve spaces in your input. Set `text_language="en"` or `"zh"` for spoken amounts and names, or send already normalised phrases at word boundaries in the default mode. Finish the text input and keep reading audio to completion. For externally accessible services use a trusted HTTPS gateway, bounded queues and unbuffered streaming. Keep the token out of the URL. Limit access to Studio. The static page needs no token to load. The API, including health and voice discovery, always uses the token with this launcher.

## Review and export telephone prompts

For a menu that repeats on many calls, render the line once, listen and play the approved file directly from your phone system. Keep the live TTS endpoint for changing content. Use a complete sentence for a name or greeting when possible. For an isolated word, try `zero_shot` with an accurate transcript and check every take before use. Short cross-lingual prompts can fail to end or produce extra syllables.

With a running service and the default demo voice, prepare three English menu choices. Open the resulting private HTML in a local browser. Choose **Original**, **8 kHz WAV**, **A-law** or **μ-law** to hear the same take. Select **Approve** for the exact audio you want. Choose **Download approved ZIP** before reloading the page. The review page contains the recordings and scripts. Keep it private.

```bash
bash start.sh --evaluate prompts --port 8787 --requests examples/ivr.jsonl \
  --output "$HOME/phone-review.html"
```

For a custom service state add `--token-file /private/path/token`. The command uses loopback. Each line of the UTF-8 file is a complete TTS request, optionally including a unique `id` for the filename. Use simple internal IDs like `payments` or `agent-2`. Avoid customer data in filenames. The export leaves out the scripts, service credentials and voice names. Audio still contains the spoken words.

To review existing WAVs without using a device or contacting a service, point to a directory containing `id.wav` files (24 kHz, mono PCM16). The corresponding rows need just `id` and `text`. For outputs of `--cli batch`, reuse the original order file without IDs. Row 1 uses `000000.wav`. Keep each review page to at most 256 rows, 60 seconds per prompt and ten minutes of total audio. A missing or failed take appears as unavailable. Exit code 1 indicates a partial page and 2 indicates a setup error.

```bash
bash start.sh --evaluate prompts --audio-dir "$WORK/audio" --requests "$WORK/order.jsonl" \
  --output "$WORK/offline-review.html"
```

The ZIP contains `source/ID.wav` at 24 kHz, `phone/ID.wav` at 8 kHz and raw `phone/ID.alaw` and `phone/ID.ulaw`. The phone files share the service resampler. Only the final 20 ms frame is padded if necessary. Check `manifest.json` for lengths and `SHA256SUMS` for each recording. Verify on the target phone system before routing live calls.

中文使用时在命令末尾加 `--lang zh`。运行中的服务用第一条命令直接生成三句菜单，已有 WAV 用第二条命令离线处理。对比原音和电话试听，确认内容后点“选用”，下载已选 ZIP。关闭前请保存结果。导出的录音可直接交给支持相应格式的电话系统。

### Match levels across a voice menu

Select **Also prepare a phone menu with matched loudness** in the offline batch section of [START.html](START.html) to prepare an extra copy under `phone-menu/` after a successful order.

When prompts from different voices play at different volumes, prepare copies before the review. Use a folder of mono 24 kHz PCM16 WAVs. The output directory must be new.

```bash
bash start.sh --evaluate levels "$WORK/audio" --output "$WORK/even"
bash start.sh --evaluate prompts --audio-dir "$WORK/even/wav" --requests "$WORK/order.jsonl" \
  --output "$WORK/even-review.html"
```

Open `even/index.html` to play the copies. The tool applies a fixed gain per file, keeps the timing and chooses one target for the whole folder. The default is −23 LUFS. The requested level may be lowered to limit a boost to 12 dB and keep WAV sample peaks at or below −1 dBFS. Check the actual target and individual gains in `levels.json`.

The `alaw`, `mulaw` and `pcm_s16le` directories contain headerless mono 8 kHz telephone files without end padding. Use `--format wav` for playback copies alone. The review page exports selected phone files on 20 ms boundaries. Listen through your telephone system before rollout.

## Capacity and local language checks

Use the running service on an idle test system. Start at low pressure. The bundled HTTP capacity tool uses the Python standard library. The examples below use the single reference voice `demo`, the default state path and invented cases. For a different model or voice set use a different fixture ID. Keep scheduling and inputs identical for comparisons.

```bash
umask 077
WORK="$(mktemp -d "$HOME/tts-measure.XXXXXX")"
cat > "$WORK/online.jsonl" <<'EOF'
{"text":"Chidi, please meet me in Yaba.","voice":"demo","mode":"cross_lingual","stream":true,"text_language":"en","seed":41}
{"text":"Ama, your refund is GH₵35.50.","voice":"demo","mode":"cross_lingual","stream":true,"text_language":"en","seed":42}
EOF
bash start.sh --evaluate capacity run "$WORK/online.jsonl" \
  --url http://127.0.0.1:8787/v1/tts --fixture-id local-voice-v1 \
  --token-file "$HOME/.local/share/ascendvox/cv2/token" \
  --concurrency 1 --rounds 1 --repeat 1 --warmup 1 --buffer-ms 120 > "$WORK/report.json"
```

Exit 0 means the configured screening criteria were met. Exit 1 retains the report when there is insufficient evidence or a criterion was missed. Exit 2 indicates an input or measurement failure. Two rows demonstrate the protocol only. For a real test, use enough independent scripts, voices and repeated windows to observe tail latency and stalls. Keep first bytes, first audible signal, playback buffer, leading silence, client queueing and complete request time distinct. Use `--rates` with `--workers` for an arrival-rate test. Pass the complete deployment hourly price with `--hourly-cost` for cost estimates.

Use `python3.11 -IB evaluate.py COMMAND --help` for local review tools. `listen` prepares blind offline forms, `prosody` checks pauses and discontinuities, `speaker_check` compares an independent voice embedding and `asr_check` checks the spoken content. `accept` freezes a paired plan and reviews the evidence against an explicit policy. The optional recognisers and speaker checks require separately obtained models and their Python dependencies. No customer audio is sent to a public service.

### Check amounts, dates and leading zeros in the two regional examples

To compare readings, synthesise all eight lines of `examples/markets.jsonl` in order. Use a separate review computer with PyTorch 2.6+, Transformers 4.51.3, NumPy and SciPy. Put the unmodified `config.json`, `model.safetensors` and `vocab.json` files from [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) in a local folder.

```bash
python3 -IB evaluate.py market_values "$WORK/order/audio" --model-dir "$WORK/wav2vec2" \
  > "$WORK/market-values.json"
```

For each clip, compare the expected phrase against three specific changes such as swapping day and month or dropping the first zero. The report covers original, A-law and μ-law audio. Listen to `foil` or `ambiguous` results first. A match only ranks the four alternatives. Local listeners should check the actual words and pronunciation over the intended line.

### Compare predicted naturalness on a review computer

Use a separate Python 3.11+ environment with NumPy, SciPy and ONNX Runtime CPU. Save one JSON object per line in `pairs.jsonl`. Use the same text, reference voice and seed on both sides. Paths are relative to the manifest. WAVs must be 24 kHz mono PCM16.

```json
{"id":"one","language":"en-GH","baseline":{"wav":"old/000000.wav"},"candidate":{"wav":"new/000000.wav"}}
```

```bash
python3.11 -IB evaluate.py naturalness "$WORK/pairs.jsonl" --model-dir "$WORK/utmos" --fetch > "$WORK/naturalness.json"
```

The optional first download fetches the [pinned 411 MB UTMOS22 model](https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx/tree/417c324a2fbdaea0ed5db3c719ff108e18b8f019). Omit `--fetch` for offline use with a verified copy. Audio stays local. Compare `whole` pairs of 1–10 seconds per language. Treat `windowed` longer pairs as exploratory. Listen separately to the omitted subsecond prompts and the manifest line numbers in `listen_first`. A negative delta predicts a lower rating for the candidate. Language and accent biases are possible. Verify names, amounts, speaker similarity and intelligibility independently with local listeners.

### Measure live text input

When your client receives a sentence over time, replace a line of `online.jsonl` with an array of 2–256 text fragments and the interval between fragments in milliseconds. Keep spaces at fragment boundaries.

```json
{"text":["Your parcel is ready in Accra. Your refund is GH","₵35.","50."],"interval_ms":20,"voice":"demo","mode":"cross_lingual","stream":true,"text_language":"en","seed":1111}
```

Use the same capacity command and URL. The client starts reading audio as it posts the remaining fragments. Time to first audio starts with the first fragment. When an acknowledgement arrives late, the sender catches up to the original schedule. Mixed files report combined results. For a direct comparison, keep the same voices, fragments, interval and playback buffer across runs. Start with one stream and stay within the server's live-session limit.

### Read a capacity report offline

Open a bilingual HTML report on an offline laptop. The JSON above is sufficient. No speech service, inference libraries or JavaScript downloads are required. Set `--lang zh` to open in Chinese. Use `--label` only for a public description of the setup. The label is supplied by the operator and sits outside the measurement digest.

```bash
bash start.sh --evaluate report "$WORK/report.json" --output "$WORK/report.html"
```

Choose a load, percentile and round. The time bars show the largest round percentile at that load. **Playback** includes the configured buffer. **First signal** also accounts for leading silence during simulated playback. The price calculator uses the total server cost per hour divided by the measured throughput after trimming and the fraction of time spent at that load. Enter the price locally if you plan to share the report. A price saved with the measurement will be embedded in the file.

To compare a second measurement, run the same command with `--compare PATH_TO_BASELINE_JSON`. Both measurements need the same input and scheduling conditions. The tool reassesses both under the new report’s criteria and only gives ratios at loads that passed in both runs. Report generation can succeed even if a short test gave insufficient evidence. The result describes the tested workload. Confirm quality separately.

### Nigeria and Ghana

Generate 32 fictional English requests with local names, amounts, dates, directions and repeated digits. This command works without a model or a network. The two markets alternate in the same order across runs. Repeat `--voice` with each authorised ID to distribute the scripts across more speakers.

```bash
umask 077
WORK="$(mktemp -d "$HOME/tts-region.XXXXXX")"
bash start.sh --evaluate transactions traffic --voice demo --output "$WORK/markets"
```

Use `$WORK/markets/stream.jsonl` as the capacity or tuning input and `$WORK/markets/offline.jsonl` with the batch command. The schedule gives the market and script for each output. For private listening exercises use `cases generate --profile west-africa` or `transactions generate --short-codes` after `evaluate.py`. The optional `west_africa` and `market` tools prepare public datasets on a separate machine. Review the source terms, keep reference recordings separate from the voice registry and explicitly select `--fetch` only when downloading. `--recognizer naijavox` and `--recognizer khaya` select optional local ASR models for `asr_check`. They require separate model downloads, PyTorch, torchaudio and Transformers.

For Nigeria and Ghana, ask local reviewers to write down names, amounts, signs, negations and every repeated digit without seeing the script. Review 24 kHz audio and an actual phone call separately. Preserve tone marks. Check a proposed pronunciation spelling with listeners before enabling it. An English recogniser can miss local spellings even on natural speech. Automatic scores alone cannot establish accent quality or language support. Keep Hausa, Igbo, Nigerian Pidgin, Yoruba, Ewe, Fante and Twi in supervised evaluation until the target variety has been reviewed.

### Check one refund recording

To check the supplied refund examples, run the following command on a separate evaluation machine with the [local Wav2Vec2 snapshot](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156), PyTorch, NumPy, SciPy, Transformers and safetensors. Use the original `examples/ng.json` script for this command. For `examples/gh.json`, replace `ng` with `gh`. Set `FIRST_WAV` to the recording printed as “First reply” and `WAV2VEC` to the local model directory. No accelerator is needed.

```bash
python3 -IB evaluate.py market_values "$FIRST_WAV" --first-reply ng --model-dir "$WAV2VEC"
```

The JSON separates the amount, name, major unit and minor unit on the original and both G.711 recordings. A target win only compares the supplied choices. Review `other_amount`, `omitted`, `other_market` and `ambiguous` entries first. Listen on the intended phone or speaker and ask a local reviewer to transcribe the message before using it.
