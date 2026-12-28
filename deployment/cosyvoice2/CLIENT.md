# Connect your application

Use [openapi.json](openapi.json) for the eight standard HTTP operations and five optional CosyVoice forms. The kit serves on `http://127.0.0.1:8787` by default. Use a trusted HTTPS gateway from another machine. Load the service token from a private file. Keep tokens, session headers, text and audio out of logs.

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

## Submit orders to a running service

Leave the server running with a registered voice named `demo`. From the client directory, use a new folder for each job. The example assumes a local server on port 8787 and the default token file. For a remote service add `--url https://your-host` and `--token-file /private/path` as for one sentence.

```bash
python3 -IBS say.py --batch ../examples/markets.jsonl \
  --batch ../examples/batch.jsonl --workers 2 --output-dir "$HOME/voice-job"
```

Open `$HOME/voice-job/index.html` to play the results. Keep the `audio` folder beside it. The client sends one nonstreaming request per valid row, using the registered voice in that row. No files or paths from the order are uploaded. Use one to 32 workers within your service's available capacity. Start with two. Use a dedicated service for high-volume work to avoid delaying live calls.

In Python, call `client.save_batch(["morning.jsonl", "evening.jsonl"], "result", workers=2)` on a configured `TTSClient`. A single path also works. The return value and `report.json` contain a row per input, in order, with zero-based WAV numbers. `summary.json` lists per-file totals for multiple inputs. Only the CLI with the supplied `ORDER.html` creates a playback page. Failed rows keep their original positions and have no WAV. The CLI exits with an error on a partial job. Retry just those rows in a new folder.

Timings cover local preflight, HTTP calls, audio transfer and writing WAVs. Server startup and idle time are excluded. Use `--price-per-hour` or `price_per_hour` only to estimate costs on a dedicated service.

## Try one sentence

From the client directory, use `say.py` directly with Python 3.11 or newer. Keep the wheel in the same folder. The service must be running. Output paths must be new.

```bash
printf '%s\n' 'Ama, your refund is GH₵35.50.' |
  python3 -IBS say.py --voice demo --text-language en --output "$HOME/first-refund.wav"
```

For Python applications, install into your application's virtual environment. The client needs only the Python standard library.

```bash
python3 -m pip install --no-index --no-deps ./ascendvox_tts-*.whl
```

```python
from pathlib import Path
from ascendvox_tts import TTSClient

state = Path.home() / ".local/share/ascendvox/cv2"
client = TTSClient("http://127.0.0.1:8787", token_file=state / "token")
frames = client.save_wav(
    "Adé, your refund is ₦20.05.", Path.home() / "refund-ng.wav",
    voice="demo", mode="cross_lingual", stream=True, text_language="en", seed=1111,
)
print(round(frames / 24000, 2))
```

Choose the registered voice explicitly. Use `zero_shot` with a matching reference transcript, `cross_lingual` for a voice without a transcript, `instruct2` with `instruct_text` for a direction or `sft` for a supported trained speaker. Check the model's language and speaker capabilities. A seed aids repeatability on a fixed deployment. Different devices and precision settings may produce different samples.

## Use a new voice for one request

Enable `--cosyvoice-api` when starting the service. Keep the default registered voices for frequent callers. The following command sends an approved WAV with each request. The service holds the reference in memory and does not add it to the registry. Use a trusted endpoint and keep file and body logging disabled. Each reference must fit within 4 MiB and 30 seconds.

```bash
printf '%s\n' 'Your order is ready in Accra.' |
  python3 -IBS say.py --mode zero_shot --text-language en \
    --reference "$HOME/approved.wav" --transcript-file "$HOME/approved.txt" \
    --output "$HOME/accra.wav"
```

In Python pass the WAV bytes to `client.synthesize_reference(text, wav=raw, prompt_text=transcript)` or `client.save_reference_wav(text, path, wav=raw, prompt_text=transcript)`. For `mode="cross_lingual"` omit the transcript. For `mode="instruct2"` supply `instruct_text` instead. The default is 24 kHz mono. Incremental text still uses a registered voice.

## Convert a recording to a target voice

With `--cosyvoice-api` enabled, supply two authorized WAVs. The source provides the words. The reference provides the target voice. The same limits apply to each file. No text is needed.

```bash
python3 -IBS say.py --mode vc --source-wav "$HOME/source.wav" \
  --reference "$HOME/approved.wav" --output "$HOME/converted.wav"
```

In client 0.9.0 or later, use `client.save_converted_wav(source_bytes, reference_bytes, path)` to create a WAV. To play chunks as they arrive, iterate over the response inside `with client.convert_voice(source_bytes, reference_bytes) as audio:`. Both files are sent before streaming starts.

## Use temporary recordings on a phone call

With client 0.10.0 and a matching server, pass `codec="alaw"`, `"mulaw"` or `"pcm_s16le"` to `synthesize_reference` or `convert_voice` for 8 kHz audio. The two WAV export methods always produce 24 kHz audio. Keep the original high-quality WAVs for input.

```bash
python3 -IBS say.py --mode vc --source-wav "$HOME/source.wav" \
  --reference "$HOME/approved.wav" --codec alaw --output "$HOME/converted.alaw"
```

## Use less bandwidth on a mobile link

With client 0.15.0 and a matching server, request Ogg Opus for an app or media player. The server encodes the original 24 kHz mono audio. The target audio payload is 20 kbit/s. Budget extra capacity for variable bitrate, Ogg pages and HTTP. Use the gateway's negotiated G.711 format for a telephone trunk.

```bash
printf '%s\n' 'Your parcel has arrived in Accra.' |
  python3 -IBS say.py --voice demo --codec opus --output "$HOME/parcel.opus"
```

```python
frames = client.save_opus("Your parcel has arrived in Accra.",
                          Path.home() / "delivery.opus", voice="demo", mode="cross_lingual")
print(frames / 24000)
```

For immediate playback, pass every page from `client.opus(...)` to the same Ogg decoder, in order. The first two pages carry metadata. Measure playback latency after the decoder has enough samples. `synthesize_reference`, `convert_voice` and `duplex` accept `codec="opus"`. The SDK counts frames on the original 24 kHz clock. A player may decode at 48 kHz. A complete file requires both the Ogg end page and a clean HTTP finish. Keep the matching server wheel set for Opus encoding. A server without the encoder returns HTTP 501.

## Play audio as it arrives

Use `client.synthesize` as a context manager for 24 kHz mono PCM16LE. For a telephone gateway use the same client with one of the following codecs.

| Codec | HTTP media type | Mono format | Bytes per 20 ms |
| --- | --- | --- | ---: |
| Omit | audio/pcm | 24 kHz PCM16LE | 960 |
| pcm_s16le | audio/pcm | 8 kHz PCM16LE | 320 |
| mulaw | audio/basic | 8 kHz G.711 μ-law | 160 |
| alaw | audio/pcma | 8 kHz G.711 A-law | 160 |

```python
from ascendvox_tts import telephony_frames

def answer(client, enqueue):
    with client.telephony("Your parcel is ready in Accra.", voice="demo",
                          mode="cross_lingual", text_language="en", codec="alaw") as call:
        for packet in telephony_frames(call, frame_ms=20):
            enqueue(packet)
```

Your gateway handles buffering, pacing and RTP. Network reads may split a sample or contain several frames. The helper pads a short final frame only after a normal finish. On interruption, cancel the stream and discard queued audio. Do not replay words the caller already heard.

## Send text while receiving audio

Use one session per sentence and preserve spaces between fragments. With client 0.11.0 or later and a matching server, choose `text_language="en"` for English payments, dates and reference codes, or `"zh"` for Mandarin. For example, send `["Ama, your refund is GH", "₵35.", "50."]`. English words can be released before the number is complete. The number may wait for the next word, punctuation or final signal. Mandarin uses clause boundaries. If the server has a pronunciation dictionary, both settings let it match a name across fragments. A possible match waits for a pause or the end of input. The default `"auto"` passes through your fragments directly, so spell out numbers yourself in that mode. The initial fragment must contain speech. The client uses separate connections for input and output. Continue consuming output after you finish sending.

```python
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

def speak_parts(client, fragments, play):
    parts = iter(fragments)
    with client.duplex(next(parts), voice="demo", mode="cross_lingual",
                       seed=1111, text_language="en") as session:
        def receive():
            with closing(session.audio()) as packets:
                for pcm in packets:
                    play(pcm)

        with ThreadPoolExecutor(max_workers=1) as workers:
            reader = workers.submit(receive)
            try:
                for text in parts:
                    if reader.done():
                        reader.result()
                    session.send(text)
                session.send(final=True)
                reader.result()
            finally:
                session.cancel()
```

## HTTP details

Use HTTP/1.1 with one connection per request. Send one Bearer authorization header. Supply an exact Content-Length for uncompressed UTF-8 JSON. The default body limit is 65,536 bytes. GET and DELETE have no body. Do not put the token, session ID or request arguments in the URL.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | /health | Check readiness without scheduling inference |
| GET | /v1/voices | Get registered speaker IDs |
| POST | /v1/tts | Send complete text and receive audio |
| POST | /v1/tts/stream | Submit the first fragment and receive a private stream ID |
| GET | /v1/tts/stream | Start the only reader with X-Stream-ID |
| POST | /v1/tts/stream/text | Send the next fragment with X-Stream-ID and a sequence starting at 1 |
| DELETE | /v1/tts/stream | Cancel using X-Stream-ID |

Use `X-Audio-Format` only on the two routes returning audio. Read `X-Sample-Rate` from the response. Direct HTTP requests default to `stream=false` for complete texts. The Python client defaults to `stream=True`. Streaming requires speed 1. HTTP 200 indicates that the first block is ready. Confirm a nonempty, sample-aligned stream and the final HTTP chunk before saving. A truncated stream is a failure. Acknowledge the last text fragment as well for duplex sessions.

On 401 check the active service token. On 409 check the reader and fragment sequence. On 429 or 503 apply backpressure and use Retry-After when provided. Never resend an uncertain fragment. Disable gateway buffering, caching, automatic retries and compression. Keep a session's connections on the same service instance.

## 中文接入要点

在服务运行时，可直接运行本目录的 `say.py`，或将随包 wheel 安装到业务虚拟环境。接口定义见 [OpenAPI](openapi.json)。请求用受保护的文件提供令牌，远程访问经可信 HTTPS 网关。完整输入用 `save_wav` 或 `synthesize`，电话网关用 `telephony` 和 `telephony_frames`。临时参考音与声音转换可向 `synthesize_reference` 或 `convert_voice` 传入 `codec="alaw"` 等格式，直接接收 8 kHz 音频。双向流用 `duplex`，逐句创建会话。指定 `text_language="en"` 或 `"zh"` 可以处理分开发送的金额和客户词典中的名字。采用默认模式时请自行展开金额和数字。保持独立的音频读取连接，结束输入后继续读到完整结束标记。中断后不要自动重放已经听到的片段。

## Ghana and Nigeria

Use `text_language="en-GH"` for Ghana or `text_language="en-NG"` for Nigeria with client 0.15.0 and the matching server. The same codes work in JSONL, Studio and incremental text. Keep the code fixed for one utterance. These options choose how to read text. The reference recording and the model determine the voice and accent.

- Both read `02/03/2027` as the second of March. Use a four-digit year. Send ISO dates if your source mixes date conventions.
- `GHc 20.05` reads as twenty cedis and five pesewas. `NGN 2.5k` reads as two thousand, five hundred naira. The multiplier applies only to explicit local currency prefixes. Use `GHS` for the current Ghana cedi. Convert old currency amounts upstream.
- Use labels like `Account No.` and `Ref:` for identifiers. After a contact cue such as `to`, local mobile formats follow the selected country. Keep leading zeroes and group long identifiers for clarity.

Try `--batch examples/markets.jsonl` with the bundled launcher, a reference WAV and an output directory. Have local listeners verify names, fees and dates. For transaction-critical digits use reviewed recordings.

### 用常驻服务处理多份订单

保持服务运行并注册好订单内的音色。参照上方 `--batch` 示例，客户端可将多份 JSONL 交给常驻服务，沿用每行的语言、音色和种子。请使用非流式行和新的输出目录。只发送各有效行的合成参数，WAV 和报告保存在客户端。默认两路并发。大量离线合成建议安排专用服务，避免占用通话容量。

Python 调用 `client.save_batch(["morning.jsonl", "evening.jsonl"], "result", workers=2)`，也可只传一个路径。返回值和 `report.json` 按输入顺序列出结果，多文件合计见 `summary.json`。附带模板的命令行还会生成 `index.html` 试听页。失败行保留原序号，命令返回非零，可换新目录单独重试。耗时包含网络和写盘，不含服务启动和闲置。

### 在发起请求前预览读法

在 `client` 目录用 Python 3.11 或更高版本执行。脚本和 wheel 放在一起即可，不需要安装依赖、模型、服务或密钥。

```bash
printf '%s\n' 'Pay NGN 2.5k by 02/03/2027.' |
  python3 -IBS say.py --preview --text-language en-NG
python3 -IBS say.py --preview-order ../examples/markets.jsonl
```

第一条命令显示 2500 奈拉和 3 月 2 日的英文读法。第二条按输入顺序输出 JSONL，每条含从一开始的行号、读法选项和预览文本。已安装 wheel 时也可调用 `ascendvox_tts.preview_text("GHc 20.05", text_language="en-GH")`。预览内容包含订单正文，注意保密。服务端自定义词典、分句和模型处理在此之后才执行。实际发音请核听成品。

### 加纳与尼日利亚

## 按当前模型预览读法和分句

Studio 中选择 **Ghana** 或 **Nigeria**，输入完整文本，点击 **Check reading**。服务只收到正文与读法选项，用当前分词器和已加载的发音词典返回各段文字及词元数。检查读法不需要提交参考录音，也不会启动语音合成。修改正文或语言后重新检查。

```python
reading = client.preview_text("Ama, collect GHc 20.05 on 02/03/2027.", text_language="en-GH")
for part in reading["segments"]:
    print(part["tokens"], part["text"])  # 只对虚构样例打印
```

上述金额应为 20 塞地 5 比塞瓦，日期为 2027 年 3 月 2 日。返回的 `lexicon` 表示是否加载了词典。该方法需要 0.15.0 客户端和配套服务，本地模型 `CosyVoice2.preview_text` 也返回相同结构。离线的模块函数 `ascendvox_tts.preview_text` 只做规则展开。增量文本的处理时机不同。实际发音、漏读和口音仍需听取音频确认。

配套客户端 0.15.0 和服务可用 `text_language="en-GH"`（加纳）或 `"en-NG"`（尼日利亚）。SDK、表单、JSONL、Studio 和双向流共用读法。两者都把 `02/03/2027` 读作 3 月 2 日，须用四位年份。不同日期习惯混合时，请先转为 ISO 日期。两种模式只改变文字读法，音色与口音取决于模型和参考音。

`GHc 20.05` 表示 20 塞地 5 比塞瓦，`NGN 2.5k` 表示 2500 奈拉。千位简写须带明确货币前缀。当前加纳塞地建议使用 `GHS`。历史金额请在业务侧完成换算。带有 `Account No.`、`Ref:` 等标签的号码按位读，保留开头的零。`to` 等提示词之后的本地电话按所选国家处理。

在部署包用 `--batch examples/markets.jsonl` 配合参考录音和输出目录，可生成八条试听。交给当地听者复核姓名、日期和费用。关键交易数字可用已核听的固定录音。
