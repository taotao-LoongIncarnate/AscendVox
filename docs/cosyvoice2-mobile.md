# Mobile speech playback · 移动端语音播放

[Player module](../examples/cosyvoice2-mobile.mjs) · [Local listening page](../examples/cosyvoice2-mobile.html) · [电话网关](cosyvoice2-gateway.md) · [Audio checks](tts-evaluation.md)

Use this browser example for a **mobile data connection**. A supported phone receives mono Ogg Opus over HTTP. The player starts before the entire recording is available. For an established phone call use the G.711 gateway example.

## Try your own file

On a maintainer laptop, copy just the two example files into a new folder. Serve that folder on localhost, or put those two files behind your application’s approved HTTPS origin for phone tests. Do not serve a checkout, service directory or audio folder. Make sure the server returns a JavaScript MIME type for `.mjs`.

```bash
preview=$(mktemp -d)
cp examples/cosyvoice2-mobile.{html,mjs} "$preview/"
python3 -IBS -m http.server 8081 --bind 127.0.0.1 --directory "$preview"
```

Open `http://127.0.0.1:8081/cosyvoice2-mobile.html` on that laptop. No npm installation or login is needed for the local page. Direct file URLs may block JavaScript modules. On the phone, use the approved HTTPS copy.

Generate two clips in the kit's `client/` directory with the service already running on port 8787 and an authorised `demo` voice. Use new output paths. Only use content approved for local review.

```bash
for codec in opus wav; do
  printf '%s\n' 'Ama, your refund is GH₵35.50.' |
    python3 -IBS say.py --voice demo --seed 1111 --text-language en-GH \
      --codec "$codec" --output "$HOME/ghana.$codec"
  printf '%s\n' 'Adé, your refund is ₦20.05.' |
    python3 -IBS say.py --voice demo --seed 1111 --text-language en-NG \
      --codec "$codec" --output "$HOME/nigeria.$codec"
done
```

These commands issue four synthesis requests. Identical seeds do not guarantee identical waveforms across batches. Select a clip in the local page, play on **Local**, then try 96 kbps and 32 kbps with 120 ms of initial audio. Try 240 ms when the 80 kbps interruption profile produces gaps. The 24 kHz WAV needs 384 kbps of payload for continuous real-time delivery. A larger initial buffer cannot make a persistently slower link sustain long WAV playback.

The page reads only the selected file. The link model paces payload in roughly 20 ms transmission steps. It adds the selected one-way delay once. The 80 kbps profile holds data arriving between 480 and 680 ms of transmission, then releases the backlog. No microphone, model, remote file read or audio upload is needed. The table disappears on refresh.

## Integrate with a mobile app

Call from a tap. Keep one AudioContext and cancel outstanding playback before starting a new utterance. Replace `/api/speech` with a route in your authenticated application. Implement this application route separately. It must send the JSON request to the service's `POST /v1/tts`, add the server-side credential, relay the selected audio header, stream the body immediately and end the upstream request on disconnect. Preserve `Content-Type`, `X-Sample-Rate` and any `X-Audio-Format`. Never ship the service token in mobile code.

```js
import { playMobile } from "./cosyvoice2-mobile.mjs";

let context, active;
export async function playRefund(text, language) {
  if (active) throw new Error("Stop the current playback first.");
  context ??= new AudioContext();
  active = new AbortController();
  try {
    return await playMobile({
      context, signal: active.signal, bufferMs: 120,
      request(format, signal) {
        const headers = { "Content-Type": "application/json" };
        if (format === "opus") headers["X-Audio-Format"] = "opus";
        return fetch("/api/speech", {
          method: "POST", signal, headers, cache: "no-store", redirect: "error",
          body: JSON.stringify({ voice: "demo", text, text_language: language,
                                 mode: "cross_lingual", stream: true }),
        });
      },
    });
  } finally {
    active = undefined;
  }
}
export function stopPlayback() { active?.abort(); }
```

The default `format: "auto"` chooses Opus only if the browser advertises raw Opus decoding through WebCodecs. Otherwise the request uses the default 24 kHz PCM16LE. Choose `"opus"` explicitly to avoid requesting PCM on metered links. A midstream error or timeout stops playback. There is no automatic replay or second request. Handle stop, screen lock and interruption in your own application. A browser can suspend audio in the background.

| Report field | Meaning |
| --- | --- |
| `bytes`, `seconds` | Received audio payload including Ogg headers, and retained audio duration |
| `samples`, `rate` | Output samples before device resampling, 48 kHz after Opus decoding or 24 kHz for PCM |
| `firstByteMs`, `firstDecodedMs` | First body data and first retained audio samples |
| `scheduledMs` | First sample scheduled on the device clock, including a 20 ms scheduling lead |
| `onsetMs` | Position in decoded audio of the first window at or above −45 dBFS RMS |
| `firstEnergyMs` | Scheduled start of that window including setup, buffering and earlier gaps |
| `gaps`, `maxGapMs`, `totalGapMs` | Count, largest break and sum of all breaks on the audio clock |

Times begin after capability selection, just before the audio request. Measure energy over non-overlapping 20 ms windows and a final partial window. Both energy times are null when no window qualifies. A scheduled sample may be silence. Hardware latency, interruptions after the audio leaves the browser and word intelligibility require a real listening test.

### Test shorter blocks before a gap

By default the player starts after `bufferMs` (120 ms) and coalesces subsequent decoded audio until it has at least 80 ms or reaches the end. For a foreground trial set `flushAheadMs: 25` in `playMobile` or tick the experimental checkbox on the local page. This preserves the initial buffer and schedules at least 20 ms of already decoded audio when the player has about 25 ms left. Only one timer can be active. Use an integer from 0 through 80 ms. Zero keeps normal scheduling.

Compare the same file, link and buffer with the option off and on. Inspect `totalGapMs`, `gaps`, `scheduledBuffers` (all Web Audio sources) and `earlyBuffers` (the subset scheduled early). If the timer wakes after the audio runs out or the player detects over 20 ms of starvation while collecting a short block, `earlyDisabled` becomes true and normal scheduling resumes for the rest of that stream. Playback stays in order. No samples are padded or repeated. A slow sender can still starve the player and short buffers can increase scheduling work. Check the real handset before enabling the option.

## Stream new words while the phone plays

Use the service's duplex preset with a registered voice. Keep the three modules `cosyvoice2-mobile.mjs`, `cosyvoice2-live.mjs` and `cosyvoice2-gateway.mjs` together for this example. The live module also exports the phone gateway adapter. The modules do not need npm packages.

The app supplies an authenticated, same-origin `/api/speech` gateway. Route only session creation, audio GET, text append and DELETE to the matching upstream endpoints. Do not forward arbitrary client paths. Bind a session to the signed-in user, check request origin and quotas, and send all its operations to the same service process. Keep the service credential on the server. Preserve the JSON responses, status codes, streaming audio headers and `X-Stream-ID` session header without logging them. Permit a text POST while audio is being read.

```js
import { speakDuplex } from "./cosyvoice2-live.mjs";
import { playMobile } from "./cosyvoice2-mobile.mjs";

export function speakReply(context, country, first, more, signal) {
  if (!["GH", "NG"].includes(country)) throw new Error("Choose GH or NG.");
  return speakDuplex({
    signal, coalesce: true, more,
    initial: {
      voice: "demo", mode: "cross_lingual", text_language: "en-" + country, text: first,
    },
    request: (path, options) => fetch("/api/speech" + path, {
      ...options, credentials: "same-origin", cache: "no-store",
    }),
    play: media => playMobile({ ...media, context, bufferMs: 120, format: "opus" }),
  });
}
```

Call from a tap. Pass the opening words in `first`. For a Ghana test, use `"Ama, your refund is GH"` and the function below. Each new fragment must contain its own leading spaces. For Nigeria, try `"Adé, your refund is ₦"` with `"20."` and `"05."`. These short examples exercise the text boundary. Longer replies may play before the text source finishes.

```js
async function* more(signal) {
  for (const piece of ["₵", "35.", "50."]) {
    signal.throwIfAborted();
    yield piece;
  }
}
```

Use one AbortController per utterance. Pass the source's signal into any upstream reader and stop on interruption. The player checks Opus availability before creating a session. Change to `format: "auto"` only if 24 kHz PCM fallback is acceptable. Session setup counts toward first audio. The result includes `pieces` for source fragments after the opening words and `fragments` for acknowledged appends including the final marker. Never replay a partially delivered confirmation automatically. Keep attachments and session identifiers out of URLs, analytics and error reports.

## 手机听测与交付

将示例页和同目录的播放器模块部署到客户已批准的 HTTPS 站点。用本地文件听测时只需选择套件生成的单声道 Ogg Opus 文件或带标准 44 字节头的 24 kHz PCM16 WAV。页面不上传文件。先选择本机链路验证格式，再切换带宽，比较 120 和 240 毫秒缓冲。请分别复核加纳与尼日利亚的姓名、币种、小数和前导零。对关键交易播报，任何中断都应留作未完成。

应用接入时，业务服务端保管凭证、校验用户权限并限制合成额度。浏览器默认在发请求之前选择格式，支持 WebCodecs 的设备优先 Opus。若不允许弱网下传输 PCM，显式传 `format: "opus"`。播放器只处理 AscendVox 的单声道流，检查页顺序、校验和与结尾。按 48 kHz 颗粒位置扣除前导样本和尾部补齐，整句使用同一个解码器。起播时间只到计划播放的首个样点，首字是否听清仍需听者确认。

### 移动端增量文本

在用户点击时调用上方的 `speakReply`。服务端启用[双向流](cosyvoice2-duplex.md)，浏览器通过已认证的同源网关连接，允许取音频和追加文本并行。初始文本、后续片段中的空格都按原样保留。网关验证会话归属，禁止跨用户读写。指定 Opus 时先检查解码能力，不满足时不会创建会话。用 AbortController 同时取消播放和后续输入，收到最后一次追加确认并且播放完成后才算成功。

`onsetMs` 按实际保留的采样点计算首个达阈窗的音频内位置。`firstEnergyMs` 另计起播耗时与该窗之前的间断。整句无达阈窗时两项均为空。排查时先确认首个数据块、计划播放、达阈时间和累计间断，再回听是否漏读开头。

### 提前调度短块

用同一个文件、模拟链路和起播缓冲，对比勾选实验选项前后的间断次数、累计间断和总块数。默认不勾选。启用后起播缓冲保持不变，播放余量约 25 毫秒时，可先调度已经解码的至少 20 毫秒音频，减少等待凑满 80 毫秒造成的空档。应用里用 `flushAheadMs: 25`，允许 0 至 80 的整数，0 关闭此项。每条流最多挂一个定时器。定时器错过播放结束时间，或凑短块时发现已经断流超过 20 毫秒，将在本次播放内退回常规策略。持续慢于实时的链路需先调整编码或恢复供给，短块可能显著增加调度工作量。

### 验证范围

在同一目录运行 `node tests/test_cv2_playout.mjs` 可复现短块调度模拟。

在仓库根目录运行 `node tests/test_cv2_mobile.mjs`，可用合成页、模拟解码器和模拟音频时钟检查 30 种分块和长度组合，另用 20 组双向会话核对分段输入、打断、拒绝、追加失败、跨包能量和播放间断。这些检查不涉及手机硬件。交付前请用目标浏览器和移动网络回听，核对起播、间断与打断行为。示例从源码单独取用。

[WebCodecs 对 Opus 原始包和预跳过的定义](https://www.w3.org/TR/webcodecs-opus-codec-registration/) · [Ogg Opus 时钟与尾裁剪](https://www.rfc-editor.org/rfc/rfc7845.html#section-4) · [Opus 帧长度](https://www.rfc-editor.org/rfc/rfc6716.html#section-3.1)
