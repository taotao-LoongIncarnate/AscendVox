# Local speech endpoint for Python applications

The [Node.js example](../examples/cosyvoice2-speech.mjs) adapts the [speech creation method](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create) to a local AscendVox server. It implements a subset of `POST /v1/audio/speech`. Both endpoints listen on IPv4 loopback. All inference uses your local model. Use only your local AscendVox token and a voice you have permission to reproduce.

## Start on the same host

1. [Start the native service](cosyvoice2-field-guide.en.md) with an authorised reference recording, default voice `demo` and port 8787. Leave out `--once`. Note the state directory.
2. In a second terminal, switch to the directory containing [cosyvoice2-speech.mjs](../examples/cosyvoice2-speech.mjs) and run the command below with Node.js 20 or newer. The adapter needs only Node's built-in modules. It can be updated independently of the model and client packages.
3. Run the Python example in a separate application environment with the `openai` package installed. Stop the adapter with Ctrl+C when finished. Keep the adapter and native service on separate ports.

```bash
node cosyvoice2-speech.mjs 8788 8787
```

```python
from pathlib import Path
from openai import DefaultHttpxClient, OpenAI

state = Path.home() / ".local/share/ascendvox/cv2"  # Match --state
with OpenAI(base_url="http://127.0.0.1:8788/v1",
            api_key=(state / "token").read_text().strip(),
            http_client=DefaultHttpxClient(trust_env=False, timeout=120),
            max_retries=0) as client:
    speech = client.audio.speech
    # Save a complete WAV in a new file.
    clip = speech.create(model="cosyvoice2", voice="demo",
                         input="Your order is ready for collection in Accra.",
                         response_format="wav", extra_body={"text_language": "en-GH"})
    with open("accra.wav", "xb") as f:
        f.write(clip.content)
    # Feed the chunks to a 24 kHz PCM player or save them for a repeatable check.
    with speech.with_streaming_response.create(
        model="cosyvoice2", voice="demo", input="Your booking in Lagos is confirmed.",
        response_format="pcm", extra_body={"text_language": "en-NG", "seed": 1111}
    ) as audio, open("lagos.s16le", "xb") as out:
        for chunk in audio.iter_bytes():
            out.write(chunk)
```

Use a private output directory. For a custom `--token-file`, replace the path in the example. A raw PCM chunk may end midway through a sample. Retain an unmatched byte until the next chunk. Discard partial output after any transport error. Live applications should keep a small playback buffer and consume audio as it arrives.

| Option | Behaviour |
| --- | --- |
| `model`, `voice`, `input` | Use `cosyvoice2`, a registered local ID and up to 4,096 characters subject to the service limit. |
| `response_format` | Explicitly select `pcm` (24 kHz mono s16le), `opus` (Ogg, if enabled) or `wav` (buffered up to 64 MiB of PCM). No MP3 default, AAC, FLAC or SSE. |
| `instructions` | Up to 1,024 characters. Selects `instruct2`. Without instructions the default is `cross_lingual`. |
| `speed` | 0.5 to 2. WAV or a non-unit speed asks the backend to generate the complete utterance. |
| `extra_body` | Optional `text_language` (`auto`, `en`, `zh`, `en-GH`, `en-NG`), nonnegative JS-safe integer `seed` or `mode`. Use `zero_shot` with a matching transcript or `sft` with a trained voice. |

HTTP 400 usually means an unsupported option or voice. Check the local credential for 401. On 429 wait for capacity. On 501 choose PCM. Do not automatically replay a live utterance. For uploaded recordings, voice conversion or incremental text use the [native Python client](cosyvoice2-client.md).

## 本机接入

启动原生服务时指定授权参考音，保留默认端口 8787，去掉 `--once`。在同一台主机另开终端运行上方 Node 命令，再运行示例。使用自定义状态路径时，按 `--state` 或 `--token-file` 更新读取位置。只传本机 AscendVox 的凭据，勿使用外部平台密钥。无需外部语音账号。不要将本机端口暴露到公网。

语音由本地 CosyVoice 2 生成。默认跨语言合成，`instructions` 触发指令模式。须显式指定音频格式。流式播放使用 PCM 或可用时使用 Ogg Opus。需要完整文件选 WAV。地区选项决定金额、日期的英文展开方式。人名、币名和口音仍需当地听者确认。

## Verification

Run `node tests/test_cv2_speech.mjs --loopback` from a source checkout. With the optional Python dependency installed, run `python -B tests/test_cv2_speech_sdk.py` to exercise the SDK through the Node process and the native HTTP handler with synthetic PCM. No external calls or voice model are needed. The same test also accepted 222,720 bytes of 910B3 PCM replayed through the extracted r4 HTTP handler, with Python 3.11.18, OpenAI SDK 3.76.1 and Node.js 24.22.3. Both PCM and WAV matched, including instruction and regional option mapping. This check measured transport fidelity only.
