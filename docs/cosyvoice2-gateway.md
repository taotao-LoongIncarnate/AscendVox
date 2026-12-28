# G.711 streaming for a phone gateway · 电话网关实时接入

Use [cosyvoice2-gateway.mjs](../examples/cosyvoice2-gateway.mjs) with Node.js 20 or newer. No npm dependencies are needed. The gateway must already have an established call. This example handles **outbound audio**. Your existing phone application remains responsible for SIP negotiation, network security, media transport and caller interruption events.

## Send a prompt

Download the module next to your Node application. The service must have an authorised voice called `demo`. Use the same server account that can read the protected token file. The examples use the kit’s default loopback port 8787. If you start the kit with `--port`, update both URLs below. For a remote service, configure your approved HTTPS endpoint in server code. Keep the token out of URLs, browsers and logs.

```js
import { readFile } from "node:fs/promises";
import { playG711 } from "./cosyvoice2-gateway.mjs";

export async function announce({ tokenFile, send, signal, country = "GH", codec = "alaw" }) {
  if (!["GH", "NG"].includes(country)) throw new Error("Choose GH or NG.");
  const prompt = {
    GH: { text: "Ama, your refund is GH₵35.50.", text_language: "en-GH" },
    NG: { text: "Adé, your refund is ₦20.05.", text_language: "en-NG" },
  }[country];
  if (!["alaw", "mulaw"].includes(codec)) throw new Error("Choose a G.711 codec.");
  const token = (await readFile(tokenFile, "utf8")).trim();
  const startMs = performance.now();
  const response = await fetch("http://127.0.0.1:8787/v1/tts", {
    method: "POST", redirect: "error", signal,
    headers: {
      "Authorization": "Bearer " + token,
      "Content-Type": "application/json",
      "X-Audio-Format": codec,
    },
    body: JSON.stringify({
      ...prompt, voice: "demo", mode: "cross_lingual", stream: true, seed: 1111,
    }),
  });
  return playG711(response, send, { codec, signal, startMs, bufferMs: 120 });
}
```

Use one `AbortController` per announcement. Pass its signal to `announce`. When the caller starts talking or hangs up, call `abort()` and stop or clear playback at the gateway. Already delivered frames cannot be withdrawn by the TTS client. If the transport is blocked, its send operation should honour the same signal.

The callback `send(frame, meta)` receives a fresh 160-byte Uint8Array and a zero-based `meta.index`. Return a promise for the write or for admission to a short outbound queue. Waiting for the recipient to finish hearing each frame can add delay. If your gateway already has a media clock and expects an unpaced stream, use the [Python frame iterator](cosyvoice2-frames.md) instead.

## Serve approved IVR lines without another inference

Fixed menu prompts such as “For payments, press one” can be reviewed before serving calls. Keep the original speaker's permission and expiry terms with the release. Do not put names, account details, one-time codes, balances, transaction outcomes or other caller-specific material in a shared menu. Use a complete pre-approved line for each action. Stop it on barge-in. Generate changing text separately.

With the server running on its standard loopback port and the authorised `demo` voice registered, run this in the kit directory. Add `--token-file PATH` for a non-default private state.

```bash
umask 077
bash start.sh --evaluate prompts --port 8787 --requests examples/ivr.jsonl \
  --output "$HOME/phone-review.html"
```

Open the resulting private page locally. Listen to the telephone encodings, approve the selected takes and download `approved-prompts.zip`. Extract your own approved ZIP into a new, protected directory. Confirm `sha256sum -c SHA256SUMS` there. Do not use the levels export or a directory of unreviewed WAVs. The menu loader reads the manifest, the checksum list and just the requested G.711 files. It never consults the speech service. Trust the archive source and keep the deployment directory writable only by your release account.

Place [cosyvoice2-menu.mjs](../examples/cosyvoice2-menu.mjs) next to [cosyvoice2-gateway.mjs](../examples/cosyvoice2-gateway.mjs) on the Node server. Use Node.js 20+.

```js
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { loadApprovedMenu } from "./cosyvoice2-menu.mjs";

export async function loadPhonePrompts(directory, codec) {
  return loadApprovedMenu({
    codec, read: name => readFile(join(directory, name)),
  });
}

export async function offerSupport(menu, send, signal) {
  return menu.play("support", send, { signal });
}
```

Call `loadPhonePrompts` once at startup for each negotiated codec (`alaw` or `mulaw`). Check `menu.ids` against the actions you need. Missing IDs fail without a retry or fallback announcement. For each call, pass its own callback and AbortSignal. Use the same per-call RTP writer across live and fixed lines, and allow only one sender at a time. Release an obsolete menu by replacing the application reference after loading a new approved version. Calls already playing keep their own reader.

The clip bytes are shared, but the reader, frame buffer and pacing state are private to each call. The adapter sends approved 160-byte frames without a network prebuffer. `menu.bytes` counts G.711 bytes retained for the selected codec. Playback reports use `source: "approved"`. Time starts at `play`. It excludes synthesis, review and menu loading. Report these calls separately from NPU request throughput.

## When the gateway expects RTP

Use this helper only for a negotiated RTP/AVP payload of 8 (PCMA, A-law) or 0 (PCMU, μ-law). Supply the initial random counters and SSRC from the call's RTP session. The packet writer keeps them across frames. Set up one writer per outgoing stream and do not share it between calls.

```js
import { rtpWriter } from "./cosyvoice2-gateway.mjs";

function rtpSink(call, codec) {
  const wrap = rtpWriter({
    codec, sequence: call.initialSequence,
    timestamp: call.initialTimestamp, ssrc: call.ssrc,
  });
  return (frame, info) => call.writeMedia(wrap(frame, {
    marker: info.first,
    skipSamples: info.first ? call.takeIdleSamples() : 0,
  }));
}
```

Here `call` describes your own transport. Implement `takeIdleSamples()` with the 8 kHz media clock. Return zero for continuous audio or the number of missing sample periods between announcements. Each 20 ms packet advances the timestamp by 160. Feed the packets into the existing media security and transport stack. If your gateway adds headers or accepts raw G.711, pass the raw frames directly. For dynamic payloads, use the negotiated mapping in your own packetiser.

## Start speaking while the text is still arriving

Use [cosyvoice2-live.mjs](../examples/cosyvoice2-live.mjs) next to the frame module. Keep the first part in `initial.text`. Yield the remaining parts from `more(signal)` as the language model produces them. Preserve spaces and punctuation. The example below deliberately splits a cedi amount. The service receives one utterance, so it can read the whole amount in context.

```js
import { readFile } from "node:fs/promises";
import { speakLive } from "./cosyvoice2-live.mjs";

export async function liveRefund({ tokenFile, send, signal }) {
  const token = (await readFile(tokenFile, "utf8")).trim();
  return speakLive({
    request(path, options) {
      return fetch("http://127.0.0.1:8787" + path, {
        ...options,
        headers: { ...options.headers, Authorization: "Bearer " + token },
      });
    },
    initial: {
      voice: "demo", mode: "cross_lingual", text_language: "en-GH",
      text: "Ama, your refund is GH", seed: 1111,
    },
    async *more(stop) {
      for (const part of ["₵3", "5.", "50."]) {
        stop.throwIfAborted();
        yield part;
      }
    },
    send, signal, codec: "alaw", bufferMs: 120, coalesce: true,
  });
}
```

Use a trusted HTTP client that permits two concurrent connections per call and does not retry POSTs. Route the session to one service process. The audio reader and the text sender start together. Keep sending text without waiting for audio. The service may need more words before producing speech. Completion requires a normal audio end and a positive acknowledgement of the final text message. On failure the client cancels the session. The gateway must clear outstanding playback when appropriate.

For a fast text producer, `coalesce: true` sends the first available fragment immediately and joins pieces arriving while the previous POST awaits confirmation. Only one text POST is in flight. There is no batching timer. The producer pauses at 128 queued UTF-16 units, with room for a single incoming piece. Large pieces stay intact. The default is `false`, which preserves each input boundary. `pieces` counts what the producer yielded, while `fragments` counts successful text POSTs including the empty final confirmation. The server allows 256 nonempty pieces counting the initial text. Use sentence-sized sessions for longer material.

In your application, bound the duration of the call and pass the caller's interrupt signal. The implementation hands a stop signal to the fragment producer. Use it when waiting on your language model or queue. Never log HTTP headers, audio or the session ID. Run `node tests/test_cv2_live_gateway.mjs` to exercise the local protocol simulation.

**实时文本输入。** 把 [增量模块](../examples/cosyvoice2-live.mjs)与分包模块放在同一目录。首段放在 `initial.text`，后续文字由 `more` 依次返回，保留空格与标点。加纳用 `en-GH`，尼日利亚用 `en-NG`。服务按整句处理分开的金额和日期。若上游逐字输出，设置 `coalesce: true` 可让客户端在等上次提交确认时合并新到的字串，首段无需等待计时器。`pieces` 统计上游实际给出的片段，`fragments` 统计追加请求，包含最后一次空确认。保留原分片边界时采用默认值 `false`。不要等待每一段都先有声音才送下一段。每路至少允许两个并发 HTTP 连接，全部请求固定到同一服务进程。收到正常音频结尾和最后一次追加确认后才算完成。上游停顿或呼叫中断时注意取消信号和网关中未播放的音频。每个会话的文本长度、队列和超时规则见[协议说明](cosyvoice2-duplex.md)。

## Read the report

| Field | Interpretation |
| --- | --- |
| `firstByteMs` | Time until the first body bytes are read |
| `firstFrameMs` | Time until the first frame reaches your send callback, including the startup buffer |
| `firstEnergyMs` | Time until dispatch of the first frame reaching −45 dBFS, or `null` |
| `onsetMs` | Start of that frame in the audio itself, independent of network and service delays, or `null` |
| `maxGapMs`, `totalGapMs` | Largest and cumulative depletion of a virtual 8 kHz sink at the send callback |
| `samples` | Original 8 kHz samples, excluding padding |
| `frames`, `paddedSamples` | Sent 20 ms frames and final silence added on a clean end |
| `peakQueueFrames` | Highest number of complete frames waiting to be sent |
| `lateFrames`, `maxLateMs` | Frames at least 20 ms behind the local schedule and the largest scheduling delay |

The first-byte, first-frame and first-energy times use the monotonic `startMs` supplied above. Each frame is measured using the RMS of its decoded G.711 samples, excluding any padding. A beep, click or background noise may cross the threshold. A `null` onset means no frame crossed it. Do not count a silent refund prompt as a completed announcement.

The virtual sink starts immediately on the first frame and uses one packet per 20 ms. A 110 ms pause after the first dispatch creates 90 ms of missing coverage. Early frames carry credit forward. This local estimate includes application delays and timer jitter. It does not model the receiver's jitter buffer or packet loss. None of these measurements establishes when speech becomes intelligible at the handset. Use the [capacity test](cosyvoice2-capacity.md) and real calls to assess audible onset and playback gaps. The queue holds the startup buffer plus at most two extra complete frames. The HTTP reader may hold a larger network chunk. A short response starts as soon as the stream ends. An incomplete final frame on normal completion receives A-law silence `D5` or μ-law silence `FF`. On transfer failure, do not treat the partial announcement as a completed payment confirmation.

## 中文接入要点

对“查询付款请按一”之类的不变菜单，可让服务预先生成，电话运营人员分别试听电话信道并批准。把审听页导出的 `approved-prompts.zip` 解压到私有目录，在网关启动时用上方 `loadPhonePrompts` 加载指定编码。确认所需编号都在 `menu.ids` 内。之后每通电话用独立的发送器和取消信号播放完整句子，不重复占用昇腾卡。不要把客户姓名、余额、交易状态或验证码放到共享菜单。更换音色或话术后重新核听并替换菜单。固定播报单独统计，不与推理吞吐相加。

1. 使用 Node.js 20 或以上版本，将 [JS 模块](../examples/cosyvoice2-gateway.mjs)保存到业务应用旁。先在本机运行 AscendVox 服务并注册授权音色。示例连接套件默认端口 `8787`，修改 `--port` 后须同步调整两处地址。上面的 `announce` 示例使用 `demo`，请求加纳或尼日利亚退款话术。令牌文件仅交给服务端程序读取。
2. 按已协商的线路选择 `alaw` 或 `mulaw`，每包 160 字节，单声道 8 kHz。每次通话独立创建发送器。若网关已自行添加 RTP 头，直接传入原始帧。自设包头时由网关提供初始序号、时间戳、SSRC 和通话间隙对应的采样数，保持同一路的时钟连续。
3. 默认缓冲 120 毫秒，即 6 包，最多再暂存 2 个完整帧。将 `bufferMs` 设为 20 的整数倍可调整，范围 0 到 1000。短音频正常结束后立即开始发送，仅在正常结束时补齐尾包。发送端出现长延迟时，后续音频逐包发出，避免突然发送整个队列。
4. 每段播报使用一个 `AbortController`。打断时调用 `abort()` 并清理网关尚未播出的音频。若正等待发送，底层写操作也应响应同一信号。线路故障、传输截断或用户中断都不能计作完整播报。
5. `firstByteMs` 是读到首个非空媒体块的耗时，`firstFrameMs` 还包括起播缓冲。`lateFrames` 统计晚于本地发送计划至少 20 毫秒的帧数。首个 20 毫秒窗达到 −45 dBFS 时，`onsetMs` 表示这段音频内的位置，`firstEnergyMs` 表示从请求开始到发送这一帧的耗时。两者均为 `null` 时应检查是否整段低能量。末帧测量排除补齐的静音。
6. `maxGapMs` 和 `totalGapMs` 估算发送端按 8 kHz 连续消耗已有音频时，最长和累计有多少毫秒缺少数据。实际电话还有丢包和接收缓冲，交易金额与姓名仍需回听。

从源码根目录运行 `node tests/test_cv2_gateway.mjs` 可离线检查分包、序号回绕、写入延迟和中断处理。固定播报用 `node tests/test_cv2_menu.mjs` 检查。客户使用前请按[电话音频指南](cosyvoice2-telephony.md)检查已协商的编码、信令和真实线路。
