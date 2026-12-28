# CosyVoice 2 pilot guide for Nigeria and Ghana

If you have a running service and an authorised voice ID, start in [Studio](#listen-in-studio) or [Python](#try-the-python-client).

Applications that already call `audio.speech.create` can use the optional [local speech adapter](cosyvoice2-speech.md). Both services stay on loopback. Use the local service token and select an explicit audio format.

This research build targets CosyVoice2-0.5B. Local accents, sustained call capacity and commercial readiness remain unverified. Confirm [model and software rights](../licenses/CosyVoice-NOTICE.md) and the speaker’s permission to reproduce their voice for this use. Use fictional transactions. Keep recordings, voice packs, tokens and output private and outside the software directory.

## Choose your installation

If you received an approved single-file 910B3 offline bundle, verify its digest through your delivery channel, extract it in a private directory and follow `FIRST-RUN.md`. Keep the included `launch.sh`, Python, wheels and model together. For a Python SDK installation, follow [the build guide](python-builds.md). The steps below are for the separate r4 preview.

## Try the r4 native preview

The optional [short-block trial](cosyvoice2-mobile.md#test-shorter-blocks-before-a-gap) is off by default. Run the same file and link twice on the intended phone. Record any gaps and how many blocks were scheduled. Compare with listeners in the target market before changing playback defaults.

If you have received a separately approved r4 TAR, use it on Linux ARM64 with CANN 8.5.1, Python 3.11 and an idle 910B3. Check the independently supplied SHA-256 before extraction. Follow `START-HERE.md` in the kit. For a disconnected host, run `bash start.sh --prepare-assets "$HOME/cv2-assets"` in the same kit on a connected Linux computer with Python 3.11 or later. Transfer the verified assets and archive privately, subject to their licences. In an empty installation on the NPU host run the following inside the kit. Use the assigned logical card and your own authorised reference recording.

```bash
set -e
umask 077
sha256sum --quiet -c SHA256SUMS
bash start.sh --verify-assets "$HOME/cv2-assets"
bash start.sh --local-assets "$HOME/cv2-assets" --card 0 --reference "$HOME/approved.wav" \
  --first-request examples/ng.json --once
```

Listen for 20 naira and 5 kobo. For Ghana change the input to `examples/gh.json` and check 35 cedis and 50 pesewas. To compare voices, open the separate [Voice Audition](cosyvoice2-audition.md) page. It prepares a multi-voice order for the server. After synthesis you can choose a different voice for each line and export the selected WAVs without regenerating them.

The preview is distributed separately from this source tree and the Python SDK. The model team tested the original r4 archive on three 910B3 cards using empty state directories, local dependencies and the official weights. Each run produced a complete 24 kHz WAV. Test any new build separately. Handset playback and listening tests in the target market are still pending. The earlier fixed RC5.1 bundle uses a different installation procedure. The source-tree commands below are an alternative for a configured development environment.

## Start one service

Adapt the paths and voice ID `demo`. Keep the full model, tokenizer and both ONNX files in `/srv/tts/model`. Put only the token in `/srv/tts/secrets/token` (mode `0600`, printable ASCII without spaces).

Choose **one** voice source. Use `/srv/tts/voices` for external recordings or a pack.

- **Recording** — Place a clear WAV beside `voices.json`. Replace the transcript below with the exact words spoken. Zero-shot mode requires a transcript.

  ```json
  {"demo":{"prompt_wav":"prompt.wav","prompt_text":"Thank you for calling today."}}
  ```

- **[Voice pack](cosyvoice2-voices.md)** — Use `voices.safetensors` (mode `0600`) with an independently confirmed `VOICE_SHA256`. Rebuild from authorised originals and update the digest when the model or text frontend changes.

- **Trained voice** — If your fine-tuned CosyVoice 2 model already includes a reviewed `spk2info.pt` table, you can use an empty directory at `/srv/tts/voices` for Docker. For the CPU command below, remove the `--voices` argument and its path. Choose the trained speaker ID and SFT mode for synthesis. The bundled launcher also accepts `--model /srv/tts/model --model-speaker NAME`.

### Prebuilt Ascend image

Use Linux ARM64, Docker, Python 3, a driver compatible with CANN 8.5.1 and one available Ascend 910B3. Replace physical card `0` with your assigned card. Use a trusted verifier and set `RELEASE_SHA256` to the publisher’s independently supplied SHA-256 of the image release’s `SHA256SUMS`.

```bash
cd /srv/out/image &&
python3 -I -B -S /srv/trusted/verify.py . --expect "$RELEASE_SHA256" &&
bash deploy.sh up /srv/tts/model /srv/tts/voices /srv/tts/secrets/token 0 8000 -- --studio
```

For a pack, append `--voice-pack-sha256 "$VOICE_SHA256"` to the last line. The [launcher](../deployment/cosyvoice2/README.md) loads the image if needed. Press Ctrl+C to drain the service.

### CPU reference

Run from the source root with [inference dependencies](cosyvoice2.md) installed.

```bash
python3 -B -m sdk.cosyvoice2 inspect --model-dir /srv/tts/model --analyze &&
python3 -B -m sdk.cosyvoice2 serve --device cpu --model-dir /srv/tts/model \
  --voices /srv/tts/voices/voices.json --token-file /srv/tts/secrets/token --studio
```

For a pack, replace `--voices /srv/tts/voices/voices.json` with `--voice-pack /srv/tts/voices/voices.safetensors --voice-pack-sha256 "$VOICE_SHA256"`.

## Listen in Studio

1. On the host, open [Studio](http://127.0.0.1:8000/studio). The optional `--studio` flag exposes the static page without authentication. Both examples protect the [API](cosyvoice2-http.md). Enter the token without the `Bearer` prefix and select **Connect**.
2. Choose your **Registered voice**, **Cross-lingual** and **Stream audio**. Try **Nigeria** or **Ghana**, or paste a line below. Set **Read numbers and dates in** to **English** and click **Generate speech**.
3. Once the recording is complete, switch between **Original · 24 kHz**, **Call · 8 kHz μ-law** and **Call · 8 kHz A-law**. Replay the name and the amount. Studio keeps your position and converts the same samples in the browser without another synthesis request.
4. **Download WAV** saves the selected version as mono PCM16. In either call mode, use **Save .ulaw** or **Save .alaw** for the raw 8 kHz payload. These previews simulate encoding only. Check actual calls for network effects and additional transcoding. Select **Forget token** when finished.

| Test script | What the listener should hear |
| --- | --- |
| Adé, we refunded ₦20.05. Please do not pay again. | Twenty naira and five kobo. A refund, with a clear “do not”. |
| Ama, your mobile money refund is GH₵35.50. | Thirty-five cedis and fifty pesewas. The money goes back to Ama. |

For remote access, use a trusted HTTPS gateway. Forward `/studio` and `/v1/` on the same origin. Preserve authorisation, audio headers and HTTP/1.1 chunking. Disable buffering, compression, automatic retries and logging of tokens, scripts and audio.

## Read local amounts, dates and numbers

Use `text_language="en-GH"` for Ghana or `text_language="en-NG"` for Nigeria with client 0.15.0 and the matching server. The same codes work in JSONL, Studio and incremental text. Keep the code fixed for one utterance. These options choose how to read text. The reference recording and the model determine the voice and accent.

- Both read `02/03/2027` as the second of March. Use a four-digit year. Send ISO dates if your source mixes date conventions.
- `GHc 20.05` reads as twenty cedis and five pesewas. `NGN 2.5k` reads as two thousand, five hundred naira. The multiplier applies only to explicit local currency prefixes. Use `GHS` for the current Ghana cedi. Convert old currency amounts upstream.
- Use labels like `Account No.` and `Ref:` for identifiers. After a contact cue such as `to`, local mobile formats follow the selected country. Keep leading zeroes and group long identifiers for clarity.

Try `--batch examples/markets.jsonl` with the bundled launcher, a reference WAV and an output directory. Have local listeners verify names, fees and dates. For transaction-critical digits use reviewed recordings.

## Check readings before synthesis

Use Python 3.11 or later in the `client` directory. Keep `say.py` next to the wheel. Both previews run locally with the standard library. No installation, server, credentials or model required.

```bash
printf '%s\n' 'Pay NGN 2.5k by 02/03/2027.' |
  python3 -IBS say.py --preview --text-language en-NG
python3 -IBS say.py --preview-order ../examples/markets.jsonl
```

The first line reads “Pay two thousand, five hundred naira by the second of March, two thousand and twenty-seven.” The order preview prints one JSON object per line with the source line number, reading convention and text. Keep previews private when reviewing sensitive orders. In a Python application with the wheel installed, call `ascendvox_tts.preview_text("GHc 20.05", text_language="en-GH")`.

This shows the standard text before any server pronunciation dictionary, sentence splitting or model processing. Listen to the audio to check actual pronunciation.

### Check the service's actual text segments

In Studio, choose **Ghana** or **Nigeria** and select **Check reading**. The page shows one row per model input segment, with its target token count. A local pronunciation dictionary can change the wording. Changing the script or reading convention clears the preview. The service receives the script and the reading convention only. The recording stays in the browser until you generate speech.

For the same check with a configured 0.15.0 client and matching server, call the following method.

```python
reading = client.preview_text("Ama, collect GHc 20.05 on 02/03/2027.", text_language="en-GH")
for part in reading["segments"]:
    print(part["tokens"], part["text"])  # use synthetic examples only
```

Expect twenty cedis and five pesewas on 2 March 2027. The server uses its own tokenizer and any loaded pronunciation dictionary. The local `preview_text` function works offline and covers the reading rules alone. Both checks are for complete scripts. Listen to the actual audio to assess names, accent, stress and omissions.

## Try the Python client

On Linux, activate a fresh Python 3.11 or 3.12 virtual environment. From the wheel directory, install using the independently confirmed **wheel** digest in `WHEEL_SHA256`.

```bash
printf './ascendvox_tts-0.15.0-py3-none-any.whl --hash=sha256:%s\n' "$WHEEL_SHA256" |
  python3 -I -B -m pip --isolated --disable-pip-version-check install \
    --no-index --no-deps --only-binary=:all: --require-hashes -r /dev/stdin
```

Use a new WAV filename in a private directory supporting hard links. From the source root, skip installation and change the import below to `from sdk.tts_client import TTSClient, telephony_frames`.

```python
from ascendvox_tts import TTSClient, telephony_frames

client = TTSClient("http://127.0.0.1:8000", token_file="/srv/tts/secrets/token")
text = "Adé, we refunded ₦20.05. Please do not pay again."
options = dict(voice="demo", mode="cross_lingual", text_language="en", stream=True)
frames = client.save_wav(text, "/srv/tts/refund.wav", **options)
print(frames / client.sample_rate, "seconds")
```

Since [client 0.3.0](cosyvoice2-client.md), `save_wav`, `synthesize` and `telephony` accept `text_language`. Choose `"en"` for English numbers, dates and amounts alongside accented names. Alternatives are `"auto"` (default) and `"zh"`. This setting neither translates nor selects an accent. With client 0.11.0 and this server, `duplex` accepts `"en"` or `"zh"` for split numbers and names. In the default incremental mode, spell out numbers yourself. The default output is 24 kHz. Select a telephone codec for 8 kHz.

### Send Ogg Opus to a mobile player

Use client 0.15.0 with the matching server when the destination accepts Ogg Opus. The runtime encodes the full 24 kHz mono input with a 20 kbit/s target. Leave headroom for variable bitrate, page headers and the network. Use a new destination path.

```python
frames = client.save_opus(text, "/srv/tts/refund.opus", **options)
print(frames / 24000, "seconds")
```

For live playback, feed every page from `client.opus(text, **options)` to the same decoder. The first two pages carry metadata. With incremental text, use `codec="opus"` in the duplex session. Measure the time until the decoder has enough audio to start playout. A telephone trunk that negotiates μ-law or A-law needs the matching G.711 format below.

### Check G.711 payloads

The WAV contains 24 kHz mono PCM16. In the same session, check 8 kHz mono G.711 framing without placing a call.

```python
with client.telephony(text, codec="mulaw", **options) as chunks:
    for frame in telephony_frames(chunks):
        assert len(frame) == 160
    print(chunks.complete, chunks.sample_rate, chunks.frames)
```

Match `mulaw` or `alaw` to your gateway (`X-Audio-Format` on `POST /v1/tts`). The [0.4.0 framing helper](cosyvoice2-frames.md) groups variable HTTP chunks into 20 ms payloads and pads a short final frame with silence on normal completion. The gateway handles RTP headers, timestamps, pacing and call signalling. Treat interrupted streams as failures and avoid replaying speech already heard.

### Read digits locally

For numbers with repeated digits or leading zeros, the client can play a sequence of recorded keys. The sequence stays on the client. A local speaker can record the digits in the variety used by callers. You can also synthesize individual keys in a registered voice. Listen to each clip and match its volume before using it. Each file must contain one key in mono 24 kHz PCM16 WAV, up to five seconds.

```python
from pathlib import Path
from ascendvox_tts import SpokenKeypad, telephony_frames

folder = Path("spoken-keys")
labels = "zero one two three four five six seven eight nine star hash plus".split()
files = {k: folder / (word + ".wav") for k, word in zip("0123456789*#+", labels)}
bank = SpokenKeypad.from_wavs(files, codec="mulaw")
for frame in telephony_frames(bank.telephony("*000*02#")):
    assert len(frame) == 160
```

Use strings to preserve zeros. Separate groups with a single space or hyphen. The default gaps are 80 ms between keys and 220 ms between groups. Use `bank.pcm(sequence)` for a 24 kHz copy. No call is placed. Use invented test numbers. Verify the first and last keys, repeated zeros and both symbols through the real gateway.

For a full sentence, write explicit labels such as “Dial”, “Phone number”, “Transaction ID” and “Account number”. The updated English server frontend reads labelled USSD codes and phone numbers aloud. Listen for substitutions and missing symbols before using a new voice.

### Speak an amount locally

Client 0.7.0 adds `SpokenAmount` for English readbacks of balances and payments. Use a single approved voice and bind the bank to one currency. Pass an integer count of **kobo** (NGN) or **pesewas** (GHS), from 0 through 99,999,999,999. For example, 120540 means GH₵1,205.40. Get this value directly from the transaction record to avoid rounding errors.

Put the recordings in `voices/` as 24 kHz mono PCM16 WAV files of up to five seconds each. This example writes raw 8 kHz G.711 μ-law frames.

```python
from pathlib import Path
from ascendvox_tts import SpokenAmount, telephony_frames

currency = "GHS"
paths = {key: Path("voices") / f"{key}.wav"
         for key in SpokenAmount.vocabulary(currency)}
bank = SpokenAmount.from_wavs(paths, currency=currency, codec="mulaw")
print(bank.plan(minor_units=120540))
with open("example.ulaw", "wb") as out:
    for frame in telephony_frames(bank.telephony(minor_units=120540)):
        out.write(frame)
```

`vocabulary` lists the file stems for full coverage (34 for NGN, 36 for GHS). Record “twenty” as `20.wav`. Optional files such as `205.wav` let you record an entire group in one breath. Smaller banks also work. The client checks every required clip before returning audio. It reads zero in major units and omits zero major units for fractional amounts. For 24 kHz playback use `bank.pcm(minor_units=120540)`.

The amount stays local. Before taking calls, ask local listeners to check each currency, singular and plural forms, pauses and easily confused numbers such as thirteen and thirty over the intended phone line.

### Speak while text arrives

Send the next piece of text while reading audio in the foreground. Include the spaces between words. For English calls, pass `text_language="en"` to expand amounts and apply the local pronunciation dictionary. The server can hold a possible name until a pause or the end of input to match a multiword entry.

```python
from concurrent.futures import ThreadPoolExecutor

with client.duplex("Ama, we have received ", voice="demo",
                   mode="cross_lingual", codec="alaw", text_language="en") as call:
    with ThreadPoolExecutor(max_workers=1) as pool:
        sent = pool.submit(call.send, "your payment of GH₵10.", final=True)
        frames = sum(1 for _ in telephony_frames(call.audio()))
        sent.result()
        print(frames, "telephone packets")
```

Select the format when opening a session. To interrupt a call, close the session and discard unsent packets at the gateway. The [duplex guide](cosyvoice2-duplex.md) explains how to handle timeouts.

## Make several voices read the same script

Use the source CLI on your inference machine. For example, save the following two lines as `/srv/tts/orders.jsonl`. Replace the voice IDs with two authorised voices in your registration file.

```jsonl
{"mode":"cross_lingual","voice":"a","text":"Welcome to Accra.","text_language":"en","seed":1111}
{"mode":"cross_lingual","voice":"b","text":"Welcome to Accra.","text_language":"en","seed":1111}
```

```bash
python3 -B -m sdk.cosyvoice2 batch --model-dir /srv/tts/model --device npu:0 \
  --voices /srv/tts/voices/voices.json --requests /srv/tts/orders.jsonl \
  --output-dir /srv/tts/readings-01 --workers 2 --reuse-speech-tokens
```

Use a fresh output directory. Input line one maps to `000000.wav`. The optional flag lets workers share one speech-token decode when the tokenised text, instruction, mode and seed match within this order. Each voice still has its own acoustic processing. With multiple workers, the scheduler starts distinct scripts first to keep the decoder busy. File indices still follow the input lines. Look for `speech_tokens.reused` in the report. For comparison, repeat with the flag removed and another output path. Compare `completed`, `audio_s_per_s` and both recordings. Scheduling can change the samples. Distinct scripts may see little benefit. Zero-shot prompts, unseeded orders and live calls do not use this option.

## Check local names and delivery locations

From the source checkout, choose `ng` or `gh`. Each set contains eight locations and four given names. Each one occurs at the end of a sentence and inside a second sentence. Use the same registered voice for both spellings and leave service spelling overrides off.

```bash
D=/srv/tts/ng-names-01
python3 -B tools/cv2_names.py --market ng --voice a --output "$D"
python3 -B -m sdk.cosyvoice2 batch --model-dir /srv/tts/model --device npu:0 \
  --voices /srv/tts/voices/voices.json --requests "$D/offline.jsonl" --output-dir "$D/audio"
python3 -B tools/cv2_listen.py prepare "$D/pairs.jsonl" --raters 4 \
  --ui-language en --review-page --output "$D/panel"
```

The first 24 orders use the original spellings. The next 24 test alternative spellings with matching seeds. The listener sees the original words. Ask local reviewers to flag any change that could send a parcel to the wrong place. A name may have several accepted pronunciations. Respect the person's preference.

To run a smaller follow-up, copy `hints.json` to a private file, keep just the names to check and edit the readings. Pass that file to `cv2_names.py --lexicon` with a fresh output directory. The supplied spellings are experimental. Keep them out of live traffic until reviewed.

## Listen for transaction details

For Nigeria, prepare the 30 [SautiLedger](https://huggingface.co/datasets/dagbolade/sautiledger-market-speech/tree/652ce3efc538f117ee80803479412f07f57c4cb3) market scripts by D. Agbolade (2026, CC BY 4.0). For Ghana, use the [financial inclusion and code-switching controls](cosyvoice2-west-africa.md#加纳移动支付与英语特威语混说). The commands below use the research checkout. Use an enrolled, authorised voice for synthesis. Keep source recordings for evaluation only.

```bash
umask 077
WORK=$(mktemp -d)
python3 -B tools/cv2_market.py --fetch --voice a --cache "$WORK/cache" --output "$WORK/ng-market"
python3 -B tools/cv2_ghana.py --fetch --voice a --cache "$WORK/ghana-cache" \
  --output "$WORK/gh-payments" --groups fisd_akuapem fisd_asante
```

Use each folder's `offline.jsonl` as the batch input. In Nigeria, check quantities, units, price per item and total price. Ask when a price is missing. Only the first 15 Pidgin transcripts were verified word for word. The other 15 are Yoruba–English scripts. The speaker changed some lines, including prices in yo04 and yo10. Compare these outputs to the script only. The Ghana example uses eight Twi clips. Omit `--groups fisd_akuapem fisd_asante` for another 16 Twi–English scripts. Listen for the direction of a transfer, deducted funds and negative instructions.

## Decide what is safe to pilot

- For an offline check of [amounts and codes](cosyvoice2-transactions.md#请当地听者直接听写), give each listener one of the four Listen pages. Collect the downloaded answers privately. Open Review.html and select the response files for a single round together. Keep the review page and its answer key with the coordinator.
- For a new paired listening study, use [`cv2_listen.py prepare`](cosyvoice2-listening.md) with `--ui-language en --review-page`. Send only one file from `forms` to each listener. The coordinator keeps `keeper/Review.html` private. Open it offline after scoring ends and load the final ballots together. Filter by market, voice or issue to find names, places or amounts that need another listen.
- Ask **local listeners** in each market to repeat what they heard before showing the script. Compare WAV and handset playback. Check names, places, amounts, payment direction, negation and every digit of a test code. Flag repetition, odd pauses and clipped words. Hold messages whose meaning changes.
- **Hausa, Igbo, Nigerian Pidgin, Yoruba, Ewe, Fante and Twi** remain [experimental](cosyvoice2-west-africa.md). Preserve tone marks and ask native speakers to review each variety.
- Authenticated `GET /health` checks readiness only. Use `GET /v1/voices` to confirm IDs. Studio’s **First PCM** measures arrival of the first complete sample. Buffering and leading silence can delay the first audible word. Measure cold starts separately from warmed requests.
- Start with **one worker**. Server `--concurrency` limits active requests, `--queue-size` limits waiting requests and `--max-batch` caps language model batch size. Back off on 429 or 503. [Test sustained load](cosyvoice2-capacity.md) on target hardware. Track failures, queue growth, stalls and P95 time to playable audio. Repeat listening checks under load.
