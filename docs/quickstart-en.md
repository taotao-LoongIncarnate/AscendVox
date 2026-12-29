# AscendVox Whisper on one Ascend 910B3

This page assumes a separately generated Whisper native kit. To build the launcher and both archives use [the matching assembly procedure](customer-build.md). For a wheel installation use [the five-family guide](start.md).

Put `ascendvox.sh` and one matching archive in a private directory. Open Bash there. Compare the launcher digest with a trusted release record before running it. Extraction is automatic.

```bash
umask 077
sha256sum ascendvox.sh
```

Use Linux ARM64, an idle 910B3, `npu-smi` and a CANN 8.5.1-compatible driver. Start with the launcher. This first command only checks local prerequisites. It installs nothing and makes no network requests.

```bash
bash ascendvox.sh plan
bash ascendvox.sh transcribe /srv/models/whisper /srv/audio/call.wav --word-timestamps
```

Use absolute paths for a local model and one local recording. Add `--language en` to select English, or omit it to detect the language. Find the JSON and subtitle paths under `files` in the receipt on stdout. The launcher prints its choice on stderr. It prefers Direct on a compatible single-card machine and considers Docker on a multi-card host. You need the matching archive or a previously extracted kit. If the command fails, it leaves the other mode alone.

For scripts use `plan --json` and check `suggested_mode`. A null value means neither mode looks suitable. See `missing` for details. Actual execution checks the kit and device. Use an explicit mode below to override the suggestion or run the built-in Direct demo.

The standalone launcher ships beside the archives. If you have only a tar file, verify its digest independently and extract it into a new private directory. From the extracted `DirectKit` directory replace `bash ascendvox.sh direct` with `bash start.sh`. From `DockerKit` replace `bash ascendvox.sh docker` with `bash docker.sh`.

## DirectKit.tar · First transcript with bundled English audio

Use CPython 3.11 with venv and the CANN 8.5.1 toolchain. Expose exactly one card. If Python 3.11 is outside your PATH, export its absolute path before running any commands, including the tuning example. On images with the standard 3.11.14 installation, use `export ASCENDVOX_PYTHON=/usr/local/python3.11.14/bin/python3`.

```bash
bash ascendvox.sh direct verify
bash ascendvox.sh direct up --demo
bash ascendvox.sh direct request
bash ascendvox.sh direct stop
```

Check `ok` and `text`. For your own audio, replace both paths. The `files` field lists the transcript and subtitles.

```bash
bash ascendvox.sh direct transcribe --model /srv/models/whisper /srv/audio/interview.wav --language en
```

**Migrating from faster-whisper.** Try `--feature-padding faster_whisper` for the original feature padding. The default pads the waveform. For independent segments in a long recording, try `--no-context --batch-size 4`. Keep batch size one if later segments need earlier text. Use `--task translate` only with a model trained to translate speech into English. Check both terminology and timestamps on your recordings.

## DockerKit.tar · One file and subtitles

Use Python 3.10+, local Docker, Ascend device nodes and a local model. Use a separate directory for recordings.

```bash
bash ascendvox.sh docker verify
bash ascendvox.sh docker transcribe /srv/models/whisper-small /srv/audio/call.wav \
  --language en --word-timestamps
```

The command selects an idle card and runs without a service. Open the JSON, SRT and VTT files listed in the receipt's `files` object. Omit `--language` for automatic detection. The default settings use speech detection, prior text and a beam size of one. Try `--no-vad` if the first transcript is empty. Use `--subtitles none` for JSON alone. Each call stores a separate registration and results on the host. Allow space for the model and a temporary copy of the audio. For many independent clips, use the service below.

## DockerKit.tar · First transcript over local HTTP

Use Python 3.10+, local Docker, Ascend device nodes and your own Whisper export. FFmpeg converts your English clip (≤30 seconds) to raw 16 kHz mono PCM16 for curl.

```bash
bash ascendvox.sh docker up /srv/models/whisper
bash ascendvox.sh docker status
set -o pipefail
ffmpeg -nostdin -v error -i /srv/audio/english.wav -ac 1 -ar 16000 -f s16le - |
  curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/transcribe \
    -H 'Content-Type: application/octet-stream' -H 'X-Language: en' \
    -H 'X-Request-Id: first-clip' --data-binary @-
```

Check `ok`, `eos` and `text`. Keep both ports on loopback. Stop your service from the same account, release and data directory.

```bash
bash ascendvox.sh docker stop
```

For multiple services, add `--card N` to status and stop. Use the physical card printed by up.

## Choose a model and language

- **Nigeria** — English `en`, Hausa `ha`, Yoruba `yo`. Igbo `ig` and Nigerian Pidgin `pcm` need matching model and tokenizer support, as in NaijaVox-2.0.
- **Ghana** — Use `en` for English. Whisper has no standard Twi or Akan token. Use `yo` as a proxy only when the fine-tune explicitly requires it. Label and score English–Twi speech separately.

Keep each export’s tokenizer, configuration, weights and any shard index together without symlinks. For a five-language Direct registration, use your local NaijaVox-2.0 export.

```bash
MODEL=/srv/models/NaijaVox-2.0
RECEIPT=$(bash ascendvox.sh direct register --model "$MODEL" --languages en ha ig pcm yo)
REG=$(python3 -IBS -c 'import json,sys; print(json.load(sys.stdin)["registered"])' <<<"$RECEIPT")
ID=$(python3 -IBS -c 'import json,sys; print(json.load(sys.stdin)["model_id"])' <<<"$RECEIPT")
bash ascendvox.sh direct transcribe --registered "$REG" --expect-id "$ID" /srv/audio/pidgin.wav --language pcm
```

Omit `--languages` for all available languages on either route. Language selection affects the model ID. To serve that five-language export with Docker, run `bash ascendvox.sh docker up "$MODEL" --languages en ha ig pcm yo --expect-id "$ID"` on a free card. Use the same language set for `docker prepare-short` to keep a fitted profile reusable. To verify one original weight file, add `--expect-sha256 "$SOURCE_SHA256"` to Direct register or Docker up. Verify metadata and shards separately.

## Compare normal and short batches by group

Use an English-capable Direct registration. Replace the example paths and transcripts with held-out 16 kHz mono PCM16 WAVs and their references. Match unique IDs across files.

```bash
WORK=$(mktemp -d)
cat > "$WORK/jobs.jsonl" <<'EOF'
{"request_id":"ng1","language":"en","path":"/srv/audio/nigeria.wav"}
{"request_id":"gh1","language":"en","path":"/srv/audio/ghana.wav"}
EOF
cat > "$WORK/refs.jsonl" <<'EOF'
{"request_id":"ng1","group":"Nigeria-English","reference":"Please call me tomorrow."}
{"request_id":"gh1","group":"Ghana-English","reference":"The shop opens at nine."}
EOF
score_ascendvox_batch() {
  local report output
  report=$(bash ascendvox.sh direct batch --registered "$REG" --expect-id "$ID" \
    --manifest "$WORK/jobs.jsonl" "$@") || return
  printf '%s\n' "$report"
  output=$(python3 -IBS -c 'import json,sys; print(json.load(sys.stdin)["output"])' <<<"$report") || return
  bash ascendvox.sh direct score --references "$WORK/refs.jsonl" --output "$output"
}
score_ascendvox_batch
score_ascendvox_batch --short-window
```

Normal batches allow 30 seconds per clip. Experimental `--short-window` requires **1–4 seconds**, a registered language per row and no acceptance receipt. Use `--short-batch-size 1` through `--short-batch-size 32` for an explicit offline width. Check `physical_widths` for actual widths, including the tail. The default limit is eight. If decoding fails or quality drops, rerun without short options.

Review word and character error rates by group. Accents are preserved. Failed or missing clips count as empty predictions. Exit 1 flags failures or empty text. Exit 2 means invalid inputs. Set your own quality thresholds.

### Check amounts, dates and phone numbers

In the Direct batch example, add `critical_phrases` to the relevant rows of `refs.jsonl`. These two lines use fictitious data. Replace them with labels for your held-out audio, and keep the same labels for every candidate. Keep reference files private and use public group names.

```jsonl
{"request_id":"ng1","group":"Nigeria-English","reference":"Pay ₦1,250.50 on 13/06/2026.","critical_phrases":[["₦1,250.50","1250.50 naira"],"13/06/2026"]}
{"request_id":"gh1","group":"Ghana-English","reference":"Call +233 00 000 0000?","critical_phrases":[["+233 00 000 0000","+233000000000"]]}
```

Run `score_ascendvox_batch` again. For a saved Direct batch, set `output` to the receipt’s `output` path and run the scorer alone.

```bash
bash ascendvox.sh direct score --references "$WORK/refs.jsonl" --output "$output"
```

Each item counts once. List acceptable spellings together, with the reference spelling first. Mark complete values including currency and prefixes. The scorer finds the most matches in order, without reusing text. It normalizes Unicode NFC, case and whitespace. It keeps internal punctuation, signs and leading zeros. A final period or question mark is fine. `₦1.250,50` misses even if WER is zero. Adjacent numeric fragments can be ambiguous. Label the entire span or include connecting words.

For each labelled group, check `critical_matched` and `critical_missed` against `critical_phrases`, then `critical_all_matched` against `critical_clips`. Their percentages are `critical_recall_percent` and `critical_all_matched_percent`. Missing, failed or empty clips miss every labelled item. The scorer exits 1 on any miss, failure or empty output, and 2 on invalid input. Unlabelled clips still count toward WER and CER. Compare each candidate on every group. Review extra or contradictory values separately. Coverage alone cannot certify a transaction.

The same optional field works in `direct tune-short`. A route must match all labelled values to be selected. When ordinary transcripts are complete but miss a value, they can still supply the WER baseline. The report contains group counts and omits reference phrases. Keep the original references for human review.

### Choose a short-speech batch route locally

Use a verified DirectKit, the same data directory as registration and an idle 910B3. Set `REG` and `ID` from the registration receipt. Supply three private JSONL files.

- `TRAIN` provides four representative recordings. Only its first four rows are used.
- `VALID` is an independent comparison order. Each manifest row needs `request_id`, a registered `language` and a local `path`. Use 1–4 second mono 16 kHz PCM16 WAVs. Relative paths start at the manifest directory.
- `LABELS` needs exactly one reference per validation ID. For example, `{"request_id":"gh1","reference":"The shop opens at nine.","group":"Ghana-English"}`. Omitted groups default to `all`. Use stable public group labels, as these appear in the report.

Choose a new output directory outside the kit and model. Run from the folder containing the matching launcher.

```bash
OUT="$HOME/short-check-01"
bash ascendvox.sh direct tune-short \
  --registered "$REG" --expect-id "$ID" \
  --calibration-manifest "$TRAIN" --manifest "$VALID" --references "$LABELS" \
  --max-wer-increase-pp 0.5 --output "$OUT"
```

The tool rejects duplicate calibration audio or any exact PCM overlap with validation. Split by speaker and recording session yourself. It fits once and runs the same order once each through ordinary inference, graded short windows and fitted short windows. A candidate needs no missing, failed or empty responses. Its WER in **every group** may rise by at most 0.5 percentage points by default. Missing and failed predictions count as deletions. Inspect `missing`, `failed_received` and `empty_success` separately.

The default, `--objective hot`, picks the fastest eligible `hot_order_s`. It times the order from readiness and can include first graph capture. It does not measure sustained throughput. For a fresh process each time, use `--objective call`. Use `--objective first-use` to include one-time profile preparation with the call. Check `selection_metric` and the separate cost of the whole search, `total_wall_s`, in `report.json`. `wall_s` includes the full Direct invocation. `hot_orders` and `direct_calls` estimate how many similar orders or fresh invocations repay fitting or the entire search versus ordinary inference. Null means no measured saving. Startup, caching and order size can change the result. Check the winner on new speech before deployment. This test establishes no online capacity.

Exit 0 means a route was selected, possibly ordinary. Exit 1 indicates an unusable baseline or no eligible route. Exit 2 indicates an input or setup error. Keep the private logs, paths and transcripts local.

### Apply the choice to new recordings

Review the scores by group. Save `report` as `REPORT` and `report_sha256` as `PIN` from the original tuning receipt. Retain the fit directory. Set `NEW` to a new manifest with comparable languages, audio and order sizes.

```bash
bash ascendvox.sh direct batch --registered "$REG" --expect-id "$ID" \
  --manifest "$NEW" --tuning-report "$REPORT" --tuning-sha256 "$PIN"
```

Read `tuning_choice` in the batch receipt. The ordinary route keeps automatic batching. Short routes reuse the selected width and position policy for 1–4 second clips and shrink the final batch as needed. Direct reads only the settings and never executes the command text in the report. Keep the same release and model ID. Omit manual short-window settings and `--acceptance`. Rerun tuning when the device, release, model or workload changes. This selection covers offline batches.

### Compare short batch sizes

Use a representative validation order, four separate calibration recordings and a new output directory. Choose widths from 1 to 32. Start with smaller values if device memory is tight.

```bash
bash ascendvox.sh direct tune-short \
  --registered "$REG" --expect-id "$ID" \
  --calibration-manifest "$TRAIN" --manifest "$VALID" --references "$LABELS" \
  --widths 8 16 32 --objective hot --output "$HOME/short-width-check-01"
```

The tool prepares one fit and runs the ordinary baseline once. Each distinct width gets a graded and a fitted trial. Widths are capped at the number of complete recordings, even with `--check-prefixes`. For ten recordings this example tests 8 and 10. Every declared group and each manifest language must meet the WER limit.

Use `hot` for the measured order, `call` for an entire Direct invocation or `first-use` to include fitting when needed. Inspect `arms` in `report.json`. A name such as `fitted-b16` identifies the route and requested batch size. `physical_widths` includes the unpadded tail. `reuse_command` includes the selected short batch size when applicable. It submits only complete recordings. Omitting `--widths` keeps the standard three-way comparison. This offline result gives no online capacity guarantee.

### Check partial speech before serving

Add `--check-prefixes` to the Direct tuning command. Use the same inputs and a new private output directory.

```bash
bash ascendvox.sh direct tune-short \
  --registered "$REG" --expect-id "$ID" \
  --calibration-manifest "$TRAIN" --manifest "$VALID" --references "$LABELS" \
  --check-prefixes --output "$HOME/short-prefix-check-01"
```

Each route sees one mixed order. This diagnostic checks every shorter full second. The live client folds the last 200 ms into the final response, so the offline check may add a preview. A 3.4-second clip contributes 1, 2 and 3 seconds of audio followed by the complete recording. A 3-second clip contributes 1, 2 and 3 seconds exactly once. Short routes use batches of up to eight by default. Partial PCM files stay local and are removed after the comparison.

In `report.json`, `records`, `audio_s` and each route’s `groups` describe finals only. Every final needs a nonempty, completed transcript. Under `prefixes`, `failed` includes missing or unfinished previews. Any failure rules out that route. A completed blank preview counts under `empty` and can be legitimate. An ID such as `77-32000` means validation row 78, first 32,000 samples (2 seconds).

`prefix_check` shows the submitted workload. Raw outputs, timings, speed and payback estimates cover the mixed order. `reuse_command` runs only the frozen finals. This offline check can reveal stalls. Test live concurrency and queue deadlines separately.

## Serve only short clips

After a normal batch comparison, try the optional short-window server for complete, independent clips of 1–4 seconds. Pick a language from the same registered model. Start without `--short-window` for longer audio up to 30 seconds.

```bash
bash ascendvox.sh direct up --registered "$REG" --expect-id "$ID" --short-window --batch-size 4 --batch-wait-ms 1
bash ascendvox.sh direct request /srv/audio/three-seconds.wav --language en
bash ascendvox.sh direct status
bash ascendvox.sh direct stop
```

**Tuning and capacity.** The launcher defaults to graded positions when you opt in to short windows. You can fit the positions on four distinct 1–4 second recordings with `direct prepare-short`. Check both choices against ordinary inference on different, labelled clips. Keep the fitted file and its digest with this model. For more traffic, try `direct up ... --workers 2` with automatic ports. Two workers load the model twice. Distribute requests across listeners 0–3. The batch size is per worker. See the [Direct instructions](customer-direct.md) for working commands, recovery and calibration, or [Docker instructions](customer-docker.md) for the container.

To distribute work from a private manifest over the current local listeners, run `bash ascendvox.sh direct short-pool --expect-id "$ID" --manifest "$VALID" --jobs 4 --preview` **before** stopping. The output is JSONL. Include `--show-text` only when local output may contain speech.

See [the short-speech Python client](customer-pool.md) for per-session connection reuse and distribution across two or four listeners. It uses only the standard library.

If short previews loop until the token limit, compare ordinary and fitted inference first. Direct short `batch` and both short `up` commands also accept `--short-repeat-guard`. From token 20, it checks every four steps and blocks a repeating continuation for one step on the affected request only. It still requires a real end token. Earlier repetitions remain in the text. Compare with human references, particularly for numbers and deliberate repetition. This option is off by default.

## Measure active speakers on a free card

Use a Direct registration and a private order `JOBS` of unique **2–4 second** mono 16 kHz PCM16 WAVs. Include an explicit language and a unique request ID per clip. Supply `LABELS` with one reference and request ID per row, or omit `--references` for a run without WER. Start with no running service.

```bash
bash ascendvox.sh direct benchmark-short --registered "$REG" --expect-id "$ID" \
  --manifest "$JOBS" --references "$LABELS" --lanes 8 --seconds 30
```

This builds a serial reference and starts dedicated local workers. A persistent HTTP connection replays each speaker in real time, including previews. Workers drain at the end. The launcher checks the event times and counts. Protect the run directory, particularly the serial transcripts. Check labelled critical values separately with `direct score`.

For a larger experiment on a card with room for two copies, replace the load options with `--workers 2 --batch-size 8 --lanes 144 --seconds 300 --seed 1217`. Split lanes evenly across two ports per worker, up to 64 per port by default. For two short-window workers, see the [128-connection option and thread budget](customer-direct.md) before increasing the load. Use multiples of 30 seconds through 1800. The same two profile options as `up` select fitted positions. Repetition suppression is optional.

Inspect `benchmark.json` in `run`. Latency includes the local client and queue. First response and first visible text start at one second of available audio. Final latency starts at the final sample. The `window_targets_met` flag covers 30-second windows. Check `per_lane` separately. Exit 0 requires those windows to pass, all requests to succeed and every lane to meet P95 targets of 120 ms for first response and first visible text and 200 ms for final text. Exit 1 reports a completed run with missed targets. Exit 2 indicates setup, execution or verification failure. A passing P95 allows individual delays. Review WER and repeated trials before sizing a service.

### Return finished rows earlier

With a short-window batch size of 2–20, add `--early-eos shadow` to `direct benchmark-short` to record eligible results while keeping the default batch completion order. Use `--early-eos dispatch` to return a finished row early. Both options also work with `direct up --short-window` and `docker up --short-window`.

A row qualifies if it waited at least 40 ms before assignment, has nonempty text and an end token by decoder step 8, and another row in the batch still needs decoding. The remaining rows keep the same token budget. Compare the same order and seed with this option omitted. A shorter response can help a speaker without making the physical batch finish sooner. Review the `early_eos` section of `benchmark.json`. The `early_sent` count refers to internal deliveries to handlers. Check the client’s successful responses separately. The service compares every early result with the final row. A later fault stops admission and cannot retract replies already delivered.

### Pick a configuration from measured runs

Save the full `run` directory for each `benchmark-short` invocation. Set `RUN_A` and `RUN_B` to the two paths. Pick a word error rate (WER) budget that suits your application. This example allows 8% and limits the increase over the matched serial reference to 0.5 percentage points.

```bash
bash ascendvox.sh direct recommend-short --max-wer 8 --max-wer-rise-pp 0.5 "$RUN_A" "$RUN_B"
```

The command groups comparable recordings, labels, builds and schedules. It displays a service command only for a tested configuration that meets the quality and timing limits. It never starts the service. Omit `--max-wer` for a report only. Use `--all-on-time` to require every first response and final to meet their deadlines. See [collecting and comparing runs](customer-direct.md) for the full example, including the minimum of 20 observations per stream metric.

## Repeated orders and word timing

For repeated work, add `--widths 8 16 31 32 --objective steady` to `direct tune-short`. Each candidate processes the same order four times. The median of orders 2–4 estimates throughput while the process stays loaded. The first order also includes graph preparation. Run a fixed configuration with `direct batch ... --repeat-orders 4` to see the same split. All four outputs must agree. Each new launcher call starts a separate process.

Steady tuning prefers fewer word errors on finals when eligible times are within 1% of the fastest. Equal error counts favor the shorter time. The report lists `fastest`, `selected` and `quality_tie_percent`. Use `--quality-tie-percent 0` to select strictly by time, the default for other objectives. Quality limits still apply.

For Nigerian Pidgin with a compatible five-language export, set `SOURCE_SHA256` to the trusted digest of the single source weight file. Keep the original tokenizer and configuration. This fixes the utterance language and limits the registration to the selected codes.

```bash
bash ascendvox.sh transcribe /srv/models/naijavox /srv/audio/call.wav \
  --languages en ha ig pcm yo --language pcm --expect-sha256 "$SOURCE_SHA256"
```

For telephone calls with long silences, see the [word-timestamp example](customer-migration.md).

## If something fails

- **Digest or path error** — Check versions, avoid symlinks and use private directories with mode 700.
- **Card busy or service unavailable** — Check `npu-smi info` and `direct status` or `docker status`. Keep logs and stop only your own service.
- **Unknown language or ID** — Check the tokenizer. Reuse `registered` and `model_id` from the same receipt.

Direct stores data in `~/.local/share/ascendvox`, Docker in `~/.local/state/ascendvox`. If you set `ASCENDVOX_HOME`, reuse that private absolute path.
