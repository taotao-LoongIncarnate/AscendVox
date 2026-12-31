# Single-card deployment and benchmarks

[Whisper](#whisper) · [CosyVoice 2](#cosyvoice-2) · [Parakeet](#parakeet) · [Nemotron](#nemotron-speech) · [Canary](#canary) · [FAQ](#faq)

Use the [SDK](start.md) for a portable API. For a dedicated Ascend 910B3, the [dev2 downloads](https://github.com/taotao-LoongIncarnate/AscendVox/releases/tag/v0.1.0.dev2) also include standalone runtimes. Each uses its own source tree and launch settings. Run one at a time on an idle 64 GB card. The measurements below predate packaging. They describe the specific implementations, checkpoints and loads shown, with no new hardware run of these archives.

## Get the runtime

Use Linux ARM64 with the Ascend driver, CANN 8.5.1, Bash and CPython 3.11. Start from a fresh checkout of `main` for the compatibility tools. Keep the release downloads pinned to `v0.1.0.dev2`. That tag predates these tools.

```bash
git clone --depth 1 --branch main https://github.com/taotao-LoongIncarnate/AscendVox.git AscendVox-tools
cd AscendVox-tools
git rev-parse HEAD
```

Use absolute paths for local files. Choose `direct` for Whisper, `voice` for CosyVoice 2 or `nvidia-speech` for any of the three NeMo families. This helper checks the [published file digests](../deployment/releases/v0.1.0.dev2.json).

```bash
export SRC="$PWD" RUN="$(mktemp -d)" KIT=direct
python3.11 -IBS tools/get_release.py --tag v0.1.0.dev2 "$KIT" sdk --directory "$RUN"
for f in "$RUN"/*.tar.gz; do tar -C "$RUN" -xzf "$f"; done
python3.11 -m venv "$RUN/env"
. "$RUN/env/bin/activate"
```

For `voice` or `nvidia-speech` set `FAMILY` to `cosyvoice2`, `parakeet`, `nemotron` or `canary`. Install only the dependencies into the new environment. The commands below use the extracted source directly. The measured stack used PyTorch 2.9.0 and torch_npu 2.9.0. Check the [weight terms](start.md#choose-one-checkpoint) before downloading.

```bash
export FAMILY=parakeet
python -m pip install --only-binary=:all: --require-hashes -r "$RUN/sdk/locks/dependencies/$FAMILY-ascend.lock"
```

## Whisper

Inspect any preset without installing torch or obtaining weights. `single` removes batching delay, `live` serves concurrent streams, `endurance` selects a recorded long run, `short` handles short orders and `bulk` runs a resident batch worker. Use `--key` with a table key for inspection.

```bash
cd "$RUN/whisper"
python -BS compare/deploy.py live --key medium --plan
python -BS compare/deploy.py bulk --key medium --plan
```

To run inference, review the [Tiny.en diagnostic model](https://huggingface.co/Systran/faster-whisper-tiny.en) and individual wheel licenses. The verified installer requires this separate MIT download even for other models. Use standard zlib 1.2.13 for byte-identical compression. The installer checks all 38 ARM64 wheels and the final SHA256 before use. Reserve several GB for the cache, plus weights and tuning outputs.

```bash
python -m pip install packaging==24.2
python prepare.py "$RUN/cache" --fetch
bash kit/start.sh check direct
```

### Check Whisper native libraries

After preparing Direct, run the following from the extracted Whisper directory.
Use the same CPython executable and CANN environment that will start the service.

```bash
export ASCENDVOX_PYTHON="$(command -v python3.11)"
python3.11 -BS "$SRC/tools/check_dhi_abi.py" --kit "$PWD/kit" --check-compiler "$PWD/kit"
```

The original dev2 Large-v3 DHI worker ships `bucket8.so`, `sa.so` and
`libsmallln.so`. All three require **GLIBC_2.34 and GLIBCXX_3.4.29**.
A successful `check direct` alone does not confirm these symbols. The additional
compiler check builds and loads the fixed decoder locally. Neither test runs inference.
For older images use a matched ARM64 build and runtime with the required symbols.
Do not replace the operating system loader or globally export another libc.
If a run selects a different worker, inspect `batch/report.json` and
`batch/dhi/inference.log` under the local tuning directory. Keep the alternate
route and its measured rate separate. Rerun with a fresh `--work` after a change.

### Stage the dev2 deployment guards

Keep the downloaded archive and Direct installer. From the prepared Whisper
directory, use a new output path for each deployment.

```bash
python3.11 -BS "$SRC/tools/install_whisper_dev2.py" \
  --archive "$RUN/AscendVox-whisper-0.1.0.dev2.tar.gz" \
  --installer "$PWD/kit/Direct/AscendVox-Direct-2026.12.27-rc3.run" \
  --out "$RUN/checked" --diagnostics-only
cd "$RUN/checked"
python3.11 -BS compare/deploy.py bulk --key large --plan
```

This keeps the original binaries. The dev2 archive does not ship an ABI update.
If you separately received the pinned ARM64 extension, use a different output
folder and replace `--diagnostics-only` with `--runtime "$UPDATE/runtime"`.
Check it inside that folder with
`python3.11 -BS compare/check_dhi_abi.py --portable compare/dhi/arm64 --check-compiler "$PWD/kit"`.
The guarded DHI route stops on load failure by default. A caller who can accept
a slower worker may explicitly request `--allow-full-graph` for the bulk command.
It must still be eligible and selected by local tuning. A plan alone never
certifies the target device. Keep the fallback's measured rate separate.

With `--runtime`, the compatible DHI host also handles NaijaVox bulk work. Remeasure it locally.
To run the original NaijaVox bulk worker, explicitly add `--stock-dhi` to that bulk command.
The loader check follows the actual host, including when using a customer tuning directory.
If a saved selection requires DHI, a fallback flag cannot rewrite it. Repair the loader
or start a new tuning directory. `DEPLOYMENT.json` records the installed module hashes.

### Reproduce a preset

Review `compare/models.json` for the expected Hugging Face revisions. The example below downloads OpenAI Medium and reconstructs the English tracks from [LibriSpeech](https://www.openslr.org/12/) by Panayotov et al. (2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PCM is repackaged as mono 16 kHz WAV. Omit `--fetch` for an existing cache. Use an empty output directory for each new experiment.

```bash
python -m pip install numpy==1.26.4 pyarrow==19.0.1 soundfile==0.13.1
python -B compare/english.py "$RUN/audio-cache" "$RUN/inputs" --fetch
python -BS compare/weights.py medium "$RUN/medium" --fetch
args=(--weights "$RUN/medium" --inputs "$RUN/inputs" --work "$RUN/medium-work")
python -BS compare/deploy.py live "${args[@]}" --prepare-only
python -BS compare/deploy.py live "${args[@]}"
```

Stop the service before running a batch job. The first order includes startup. Supply additional order paths on stdin to reuse the worker.

```bash
printf '%s\n' "$RUN/inputs/bulk.csv" | python -BS compare/deploy.py bulk "${args[@]}" --language en --first-order "$RUN/inputs/bulk.csv" --out "$RUN/delivery"
```

For other exports, set `MODEL` to your local checkpoint and `SAMPLES` to a representative WAV directory or labeled CSV. Search locally and lower the stream count if the selected profile misses the latency or quality threshold. Local tuning can select different batches.

```bash
python -BS compare/deploy.py live --weights "$MODEL" --samples "$SAMPLES" --language en --work "$RUN/local" --prepare-only
python -BS compare/deploy.py live --reuse "$RUN/local"
```

### Streaming results

Treat the recorded stream count as a local selection. In particular a single
connection can miss the preset while every request succeeds. For comparisons,
fix the client schedule and duration, report achieved requests per second over
the entire replay including drain, and compare first, first nonempty and final
percentiles, failures and WER. The selector’s 120 ms setting does not measure
the throughput limit of a card.

One 910B3, English, two paced replays per checkpoint, 155 short test-other clips (476.81 s, 1,328 words) repeated under load. Each stream sends at one-second boundaries. First text starts when the first second is available. Final latency starts at the last frame. Values are the slower overall P95 and the worst individual stream or 30-second window P95 across the two runs, in ms. The checks require first response and first text ≤120 ms, final ≤200 ms and WER within 0.5 percentage points of the per-model reference. No failed requests at these loads. WER is the worse replay. These are tested loads with reused audio. Network and endpoint detection are excluded.

| Key | Streams | Seconds × runs | Workers × batch | First / final | Worst first / final | WER |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| tiny | 2496 | 120 × 2 | 2 × 32 | 55.8 / 77.8 | 76.3 / 102.5 | 15.36% |
| base | 1472 | 1800 × 2 | 2 × 32 | 86.8 / 122.8 | 91.1 / 130.0 | 13.55% |
| distil | 640 | 120 × 2 | 2 × 12 | 78.5 / 109.3 | 107.9 / 139.2 | 10.60% |
| small | 368 | 1800 × 2 | 2 × 16 | 98.7 / 117.2 | 101.8 / 127.3 | 9.50% |
| medium | 192 | 120 × 2 | 1 × 16 | 98.4 / 111.1 | 110.7 / 181.8 | 8.55% |
| turbo | 200 | 300 × 2 | 2 × 10 | 109.8 / 123.2 | 119.5 / 140.1 | 6.06% |
| large | 136 | 300 × 2 | native | 99.0 / 115.5 | 115.0 / 136.2 | 5.91% |
| naija | 176 | 1800 × 2 | native | 110.9 / 128.9 | 118.6 / 139.1 | 11.61% |

`naija` is NaijaVox-2.0, `large` is OpenAI Large-v3, `turbo` is Large-v3 Turbo, `distil` is Distil-small.en and `base` and `tiny` are English-only exports. The two native Large-v3 paths use a pipelined scheduler. Other paths use fitted or graded short windows. Medium uses a 256-frame fitted window, one worker, a queue of 64 and no batch delay. Its latencies are measured under load. Two minutes per run gives limited evidence of endurance.

### Check a live run at a fixed load

Use the prepared English inputs above and the same Direct kit on the same machine.
Run in a fresh directory. The first pass uses seed 1579 and schedules 44,929 requests.
The tuner may run a second seed for confirmation.

```bash
python3.11 -BS compare/weights.py large "$RUN/large" --fetch
out="$RUN/live-136"
rc=0
python3.11 -BS compare/npu.py large tune-live --model "$RUN/large" \
  --kit "$PWD/kit" --inputs "$RUN/inputs" --out "$out" --wait-idle 120 \
  --lanes 136 --seconds 300 || rc=$?
printf 'tuning exit %s\n' "$rc"
test -s "$out/tune-live/report.json"
python3.11 -BS compare/deploy.py live --key large --kit "$PWD/kit" \
  --tuning "$out/tune-live" --plan
```

Keep the stage log and the `native` or `short` report. A `stream_miss` flags a per-connection
check. Inspect counts for that connection, global and per-window percentiles, rejected
requests, missing finals and WER independently. Sweep loads with the same duration and
seeds and report delivered throughput. A ratio of selected presets cannot establish a
capacity difference. A successful plan does not start a service.

### Single stream

One paced pass of the same 155 clips, 525 requests. Latencies start at audio availability, with no mobile network or endpoint detector. Service readiness is timed separately. The first second of recording precedes the first text latency.

| Key | Ready (s) | First text P95 (ms) | Final P95 (ms) | WER |
| --- | ---: | ---: | ---: | ---: |
| tiny | 47.49 | 6.63 | 9.59 | 15.36% |
| base | 45.67 | 10.14 | 15.11 | 13.55% |
| distil | 45.04 | 10.79 | 14.76 | 10.62% |
| small | 48.70 | 16.10 | 25.93 | 9.49% |
| medium | 49.30 | 31.40 | 51.36 | 8.73% |
| turbo | 46.68 | 20.46 | 26.49 | 6.17% |
| large | 314.52 | 25.40 | 41.75 | 5.72% |
| naija | 289.82 | 24.10 | 40.02 | 11.60% |


### Precision and quality

The checkpoint ID verifies the original weights. Execution can use shorter acoustic windows, calibrated projections, early termination and compressed attention caches. The 192-stream Medium profile mixes FP16 and INT8 projections. Its 50,748 requests included 17 late first replies and four late finals. The next load at 200 streams missed the per-stream target. For a different language or channel, validate locally with transcribed samples. A quality failure during local Medium tuning can trigger an FP16 retry.

Large-v3 and NaijaVox use mixed-precision incremental decoding online. Their resident batch path uses an internal width of 200, W8A8 encoder projections, INT8 key/value projections and reduced cross-attention rank in eight layers. The other batch profiles use duration buckets. PCM16 describes input encoding. Use word errors alongside throughput when comparing these paths with full-context inference.

### Offline results

A single resident process receives three 1,200-clip orders, each with 10,034.53 s of speech and 27,970 reference words. The pool excludes the 200 tuning clips. Warm throughput divides 30,103.59 s by summed delivery time, including input checks, feature extraction, inference, writing and client readback. The first 200-clip delivery includes service startup. Registration, compilation and tuning are separate. WER uses the first measured order. The two Large-v3 profiles use a separate single-row fallback.

| Key | Batch | Ready (s) | First delivery (s) | Three warm orders (s) | Warm × real time | WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 32 | 33.08 | 42.24 | 7.51 | 4009.64 | 13.61% |
| base | 50 | 33.89 | 43.93 | 9.59 | 3139.68 | 9.89% |
| distil | 32 | 33.46 | 44.05 | 13.05 | 2307.01 | 7.51% |
| small | 50 | 33.30 | 45.50 | 18.45 | 1631.37 | 7.33% |
| medium | 50 | 35.45 | 53.21 | 40.27 | 747.61 | 5.47% |
| turbo | 25 | 34.75 | 50.77 | 31.21 | 964.70 | 3.90% |
| large | 200 | 63.25 | 73.01 | 46.47 | 647.85 | 3.49% |
| naija | 200 | 67.31 | 78.68 | 47.23 | 637.34 | 8.43% |

## CosyVoice 2

Use the official 0.5B checkpoint. Set `MODEL` to its local directory. Place a consented reference `voice.wav` next to `voices.json` and replace the example transcript with the exact words spoken. The output directory must be new and outside the runtime tree.

```bash
cd "$RUN/cosyvoice2"
echo '{"reader":{"prompt_wav":"voice.wav","prompt_text":"This is my reference."}}' > "$RUN/voices.json"
echo '{"voice":"reader","text":"Your order is ready.","mode":"zero_shot"}' > "$RUN/order.jsonl"
python -B -m tools.cv2_card.deploy recipes/offline-2048-fit2.json --model-dir "$MODEL" --voices "$RUN/voices.json" --orders "$RUN/order.jsonl" --out "$RUN/wavs"
```

For streaming, supply a private token file and replace the recipe and order arguments with a service command. Remove `--check` to keep the local replicas running.

```bash
python -B -m tools.cv2_card.deploy recipes/http-18.json --model-dir "$MODEL" --voices "$RUN/voices.json" --token-file "$TOKEN_FILE" --check
```

Two prompts, separate 910B3 runs, three replicas. Offline used 120 workers, maximum batch 32 and flow batch 2. HTTP used eight slots per replica. UTMOS22 is a naturalness prediction. Listen to your own speakers before choosing the conditional solver.

| Recipe | Workload | Measured seconds | Warm result |
| --- | --- | --- | --- |
| `offline-2048-fit2` | 2 × 2,048 | 61.03 / 60.98 | 132.36× real time, UTMOS22 4.2230 |
| `offline-2048-cond2` | 2 × 2,048 | 58.35 / 58.33 | 138.41× real time, UTMOS22 4.0692 |
| `http-18` | 18 clients, 2 × 512 | 48.16 / 47.91 | All completed in real time, no playback underrun |
| `http-8-h20` | 8 clients, 2 × 256 | 31.43 / 31.38 | All reached −45 dBFS within one second |

Startup was 69.80 s for fit2 and 66.83 s for cond2, followed by 4.68 and 4.77 s of warm-up. Small orders can be dominated by startup. The above timings exclude both. The single-client configuration in `recipes/single-6-fit2-enc.json` measured the first 80 ms of PCM at P95 67.8 ms in-process over 3 × 64 requests. This is a configuration reference for Python. The HTTP wrapper adds serving overhead.

## Build the speech kernels

The `nvidia-speech` archive contains the three independent model paths, a shared FastConformer runtime and 77 pinned sources. Run from the extracted directory with the matching model environment. Parakeet and Nemotron require the CANN compiler for these profiles. Canary can skip the build. Use `python run_profile.py --plan parakeet` in the new directory to inspect arguments.

The dev2 archive has a top-level `profile.py` launcher. On import, torch_npu can
load TorchDynamo and `cProfile`, which then imports that launcher in place of
Python’s standard library and runs a second argument parser. Stage a fresh
copy from the pinned archive. This renames only the launcher, checks the
77 source hashes, and verifies that the interpreter resolves the standard module.

```bash
python3.11 -IBS "$SRC/tools/stage_speech.py" \
  "$RUN/AscendVox-nvidia-speech-0.1.0.dev2.tar.gz" "$RUN/speech-fixed"
cd "$RUN/speech-fixed"
sha256sum -c --quiet sources.sha256
export KERNELS="$RUN/kernels"
KERNEL_ID=$(python -BS -m kernels.temporal --output "$KERNELS")
export KERNEL_ID
```

## Parakeet

```bash
python run_profile.py parakeet "$MODEL" "$WAV_DIR"/*.wav
```

TDT 0.6B v3, FP16 graph, DFT, eight-frame buckets, 12 graph slots, batch 48, `head_pipeline` with a 64 MiB buffer. Two measured processes, each 16 passes of 366 clips (3,757.445 s per pass). Load took 13.23 / 13.12 s. First pass with graph capture reached 807.59× pooled, the following 15 passes 5,294.13×, and the full processes 1,756.01×. WER was 823/6,978. Text and tokens matched NeMo on 361/366 clips. Use `--order pipeline` to preserve the earlier timing behavior. Six recordings shifted an emission by one frame and seven changed duration predictions. The newer tail limit stays disabled. The measured 77-file source inventory starts with `31f018a1f947`. The shipped revision (`dadea42d7043`) adds opt-in tail controls and includes the same schedule.

## Nemotron Speech

```bash
python run_profile.py nemotron "$MODEL"
```

Streaming EN 0.6B, FP16 graph, context 70/1, fixed batch 16, 72 session slots. Send 100 ms first, then 160 ms packets in real time. The test reused 77 recordings (569.16 s) eleven times per run, two runs, 1,694 finals, about 60.2 active streams on average. Graph warm-up took 0.971 s. Packet P95 was 105.23 / 131.15 ms and final P95 144.76 / 159.95 ms from the audio clock. First text from session start took 1,447.91 / 1,443.26 ms at P95. Each group had 45 errors in 1,497 words and stable final tokens. The measurement excludes startup.

## Canary

```bash
cd "$RUN/speech-fixed"
python run_profile.py canary "$MODEL" "$WAV_DIR"/*.wav --source-lang en --target-lang en
```

180M Flash, FP16 packed execution, contiguous cross-attention cache. Use a different supported target for translation. The mixed-task test processed four recordings twice (ASR and translation, 61.06 s total per round), batch 4, two warm rounds after priming both orders. FIFO took 0.947 / 0.952 s, 64.29×, with 8/8 matching NeMo CPU FP32. Duration sorting reached 64.52× with 7/8 matches. Use `--order duration` only after checking your own outputs. The single-task CLI example does not recreate the mixed order. Separate batch-1 tests included the first call, excluded 21.86 s of loading and measured ASR WER 28/595 on 24 clips. Translation chrF2 was 55.564 on 16 referenced clips.

## FAQ

**Which package should I install?** Choose one standalone wheel for a single model or [components](start.md#install-components) for several. Keep different inference stacks in separate environments. Use the dedicated archives above to control scheduling and graph settings.

**Why is my first request slower?** Model loading, graph capture, compilation and tuning can dominate small jobs. Reuse a resident worker. Compare identical audio, prompt, precision, batch size, warm-up and output requirements.

**Can I run these commands on CPU or CUDA?** Use [CPU examples](start.md) for functional checks. These profiles require a 910B3. No CUDA or multi-card throughput is claimed. Keep services on trusted local networks and check [installation](installation.md) if the driver or compiler is unavailable.
