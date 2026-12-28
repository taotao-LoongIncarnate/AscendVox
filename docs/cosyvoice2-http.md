# CosyVoice 2 HTTP 合成服务

先按 [模型与声线配置](cosyvoice2.md) 准备本地模型和获准使用的声线。以下例子在源码根目录运行，使用占位路径和声线 ID。默认只监听回环地址。

```bash
python -m sdk.cosyvoice2 serve --model-dir /srv/models/cosyvoice2 \
  --voices /srv/tts/voices.json --device npu:0 --host 127.0.0.1 --port 8000
```

如需浏览器试听，在启动命令末尾加 `--studio`，打开 [本机试听页](http://127.0.0.1:8000/studio)。可用预注册声线试听尼日利亚和加纳英语示例，流式播放并下载 WAV。合成完成后可在同一段录音上[切换两种 8 kHz 电话试听](cosyvoice2-telephony.md#在浏览器中核听)，也可下载裸码流。静态页面默认关闭。开启后，页面本身无需令牌，同源的声线列表和合成接口仍执行原有鉴权。跨机器访问请在可信网关终止 HTTPS，转发 `/studio` 和 `/v1/`，关闭音频响应缓冲并保留 Authorization 请求头。避免在 URL 中填写令牌。

套件可省略启动声线。例如在线版用 `bash start.sh --card 0 --cosyvoice-api`。此时先显示就绪地址，在浏览器中选择录音后再生成首句。要在启动时自动保存 WAV，仍需指定启动声线。

同时启用服务令牌和 `--cosyvoice-api` 后，连接 Studio 可选 **Reference WAV**，支持跨语言、零样本、指令和声音转换。零样本需逐字填写参考音内容。**Voice conversion** 只上传源语音和目标音色。浏览器先在本地试听，点击生成或转换才向本服务发送录音。**Clear** 清空编辑区和录音，**Forget token** 同时退出。通过网关时还需转发下文使用的 `/inference_*` 路由，并允许相应大小的表单。

服务使用 HTTP/1.1。可在业务进程安装只依赖标准库的 [Python 客户端](cosyvoice2-client.md)，直接接收可播放采样点或保存 WAV。用另一终端确认就绪，并将请求中的 `demo` 替换成实际已注册的 ID。例子通过管道播放，音频不落盘。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/voices
set -o pipefail
curl --http1.1 -fsSN http://127.0.0.1:8000/v1/tts \
  -H 'Content-Type: application/json' \
  --data '{"voice":"demo","text":"欢迎使用语音合成。","stream":true}' |
  ffplay -v error -nodisp -autoexit -f s16le -ar 24000 -ac 1 -
```

`GET /health` 返回 `{"status":"ready","sample_rate":24000}`，用于检查服务是否接收请求。该检查不运行模型，不保证当前还有空闲容量。`GET /v1/voices` 返回启动时取得的声线列表，例如 `{"voices":["demo"]}`。更换声线或权重后应重启服务。

首次调用可能触发较慢的算子编译。启动时可追加 `--warmup-requests /srv/tts/warmup.jsonl`。每个非空行写一条下述合成请求，单条正文最多 1024 个字符，文件至多 1 MiB，共 1 至 64 条。建议覆盖实际音色、长短句、所需模式和合批宽度。预热在开始监听之前执行，未指定种子的请求使用 0，输出丢弃，仅报告条数、音频秒数和总墙钟时间。校验失败、超时和空音频会终止启动。尚未出现过的形状或算子仍可能在业务期间编译。

如果上游逐段提供文字，见[双向流接口与 Python 客户端](cosyvoice2-duplex.md)。可在文本输入完成前接收音频。普通 `/v1/tts` 请求和双向会话共用已加载的模型和有界合成资源。

## 在合成前检查读法

向 `POST /v1/tts/preview` 提交 `{"text":"Adé, your refund is NGN 2.5k.","text_language":"en-NG"}`，沿用合成请求的 JSON 和鉴权头。只接受完整的 `text` 与可选的 `text_language`。返回的 `segments` 数组依次包含每段 `text` 和目标词元数 `tokens`，另有 `text_language` 和是否启用词典的布尔字段 `lexicon`。该接口使用当前模型的文字前端，不访问设备或占用合成队列。接入第三方后端时，如后端没有实现 `preview_text` 则返回 404。

## 请求与流式响应

`POST /v1/tts` 每次传入一个 UTF-8 JSON 对象，须有单个 `Content-Length` 和 `Content-Type: application/json`。拒绝重复键、未知字段、请求压缩、分块上传和 `Expect: 100-continue`。本端点一次接收完整文本，`stream` 控制音频输出。客户端不能提交音频路径或远程资源。

| 字段 | 取值和默认行为 |
| --- | --- |
| `text` | 必填非空字符串，默认最多 4096 个 Unicode 字符 |
| `voice` | 必填已注册声线 ID。可用模式取决于声线和模型能力 |
| `mode` | 默认 `zero_shot`，另有 `cross_lingual`、`instruct2`、`sft` |
| `instruct_text` | 仅 `instruct2` 必填非空指令，最多 1024 个字符。服务自动为普通指令补上结束标记。其余模式省略 |
| `stream` | 布尔值，默认 `false` |
| `speed` | 数值 0.5 至 2，默认 1。流式仅支持 1 |
| `text_language` | 可选，`auto`、`en`、`zh`。指定数字、日期和金额读法。默认 `auto`。[增量会话](cosyvoice2-duplex.md)默认按原分块送入，创建时可选 `en` 或 `zh` |
| `seed` | 可选，整数 0 至 2⁶³−1，默认 `null` |

两种输出模式均用 HTTP 分块传输，服务准备好首个媒体块时发送 `200` 响应头。默认格式为 `Content-Type: audio/pcm` 和 `X-Sample-Rate: 24000`，单声道有符号 16 位小端 PCM，每秒 48000 字节，无 WAV 头。网络分片可能拆开采样点，客户端应拼接剩余单字节并按实际可播放样本计时。服务端每条连接只处理一次请求。请保持双向连接至响应完成。

**只在读到完整分块结束标志后确认成功。** 首包后出现推理错误、超时或断线，服务直接关闭连接。客户端应将缺少结束标志的流视为失败，丢弃未完成文件，避免自动重播已播放的片段。首包前的错误通常以 `{"error":"固定错误码"}` 返回。

| HTTP 状态 | 建议处理 |
| --- | --- |
| 400、411、413、415、417、505 | 检查字段、编码、长度及 HTTP 版本 |
| 401 | 核对服务端令牌与请求头 |
| 408 | 请求接收超时，检查上行链路 |
| 429、503 | 达到容量、后端忙、服务排空或连接过多。限制并发，按 `Retry-After` 和退避策略重试 |
| 500、502、504 | 推理失败、音频无效或超时。检查后端与排队时长，避免密集重试 |
| 501 | 请求 Opus 时编码器不可用，检查服务端套件或显式选择其他输出格式 |

### 移动端 Ogg Opus

`POST /v1/tts`、原版表单和双流的 `GET /v1/tts/stream` 接受 `X-Audio-Format: opus`。响应为 `Content-Type: audio/ogg`、`X-Audio-Format: opus`、`X-Sample-Rate: 24000`，采样率指原始单声道源。使用一个持续的 Ogg 解码器按顺序消费整条响应。HTTP 分块和 Ogg 页边界可以不同。前两页仅含标识与注释，计首包时延时请以可解码出足够音频为准。Opus 采用 48 kHz 位置时钟，播放器可能输出 48 kHz。文件完成需要 Ogg 结束页和正常 HTTP 结尾。

```sh
curl -fsSN --http1.1 http://127.0.0.1:8000/v1/tts \
  -H 'Content-Type: application/json' -H 'X-Audio-Format: opus' \
  --data '{"text":"Your delivery is in Accra.","voice":"demo","mode":"cross_lingual","stream":true}' \
  | ffplay -nodisp -autoexit -f ogg -i -
```

以上为本机示例。认证方式与默认输出相同。Python 下载与增量输入见[客户端](cosyvoice2-client.md#移动网络上的-ogg-opus)。

### 8 kHz 电话码流

`POST /v1/tts`、已启用的[原版表单](#原版表单接口)和[增量会话](cosyvoice2-duplex.md)的 `GET /v1/tts/stream` 均支持请求头 `X-Audio-Format`。不传时保留上述默认格式。选择下表之一，可将滤波、降采样和编码移到服务端。响应额外返回 `X-Sample-Rate: 8000` 和原样的 `X-Audio-Format`。普通合成的请求体不变，两种 `stream` 设置均可。增量会话只在领取音频时传格式头。重复或未知格式返回 400。详情见[电话接入](cosyvoice2-telephony.md)。

| 请求头值 | Content-Type | 单声道数据 | 每秒净载荷 |
| --- | --- | --- | ---: |
| `mulaw` | `audio/basic` | G.711 μ-law | 8,000 字节 |
| `alaw` | `audio/pcma` | G.711 A-law | 8,000 字节 |
| `pcm_s16le` | `audio/pcm` | 有符号 16 位小端 | 16,000 字节 |

仅在合成完整结束时补齐滤波器尾部。未收到终止块时不应将部分音频当作成功。此接口不产生 WAV 文件头、RTP 包、通话信令或时间戳。

## 原版表单接口

需要接入 [CosyVoice 原版 HTTP 客户端](https://github.com/FunAudioLLM/CosyVoice/blob/06becc8/runtime/python/fastapi/client.py) 时，在 `serve`、套件 `start.sh` 或 `launch.sh` 的启动参数中加入 `--cosyvoice-api`。默认关闭，关闭时这些地址返回 404。下表采用 POST，保留原版脚本携带同样表单体的 GET。网关可能丢弃 GET 正文，推荐改用 POST。使用路由原名，不添加查询字符串。开启鉴权时需给原版请求添加 Bearer 头。积累较多请求的服务建议直接使用上文的预注册接口。

| 路径 | 必填字段 | 请求格式 |
| --- | --- | --- |
| `/inference_sft` | `tts_text`、`spk_id` | URL 编码表单，需模型包含该预设音色 |
| `/inference_zero_shot` | `tts_text`、`prompt_wav`、`prompt_text` | multipart，提示文字需与录音逐字相符 |
| `/inference_cross_lingual` | `tts_text`、`prompt_wav` | multipart |
| `/inference_instruct2` | `tts_text`、`prompt_wav`、`instruct_text` | multipart |
| `/inference_vc` | `source_wav`、`prompt_wav` | multipart，源语音和目标音色，均为 WAV 文件内容 |

声音转换接口 `/inference_vc` 使用两份分别获授权的录音，各自遵守下文的单文件限制，整个表单限 8 MiB 加 64 KiB。仅支持附加 `stream`、`speed`、`seed`，不传文字。示例见[客户端声音转换](cosyvoice2-client.md#把一段语音转换到另一种音色)。

910B3 上的逐次上传可选 `--cosyvoice-api --npu-prompts`。启动时载入官方 FP32 语音分词器和 CAMPPlus 声纹编码器，逐份分析录音，用户请求之间不共享语音特征。已核准的自定义声纹编码器仍走主机路径。登记已有声线和仅按名称发起的合成不受影响。使用 CPU、自定义语音分词器或已保存的寻优方案时，省略 `--npu-prompts`。测量方法和限制见[上传对照方法](engineering-notes.md#cosyvoice-service)。

以标准表单字段传 `stream`（默认 false）、`speed`（0.5 到 2，流式固定为 1）、`seed` 和 `text_language`。可接受公开测试工具设置的 `temperature=1`，零样本中的兼容字段 `spk_id` 不参与声线选择。未选择电话格式时，响应为 `audio/raw`，`X-Format` 为 `pcm-int16`，无 WAV 头的 24 kHz 单声道小端 PCM16。检查分块响应完整结束。原版客户端写入 WAV 时请设置正确采样率。自有网关可在表单请求加入 `X-Audio-Format`，服务端直接按上表返回 8 kHz 对应媒体类型，此时不返回 `X-Format`。

参考音须取得授权，16 至 192 kHz，1 至 8 声道，0.1 至 30 秒，最多 4 MiB，单录音表单总长最多 4 MiB 加 64 KiB。每次通过 `prompt_wav` 发送 WAV 文件内容，服务器只在本次请求内使用。不会打开客户端指定的路径、下载网址、创建录音文件或把新声线写入注册表。与 JSON 服务共用合成队列和时限。网关应禁用请求体日志与落盘缓存，保留 `Content-Length`，禁用自动重试和 `Expect: 100-continue`。远程使用带鉴权的 HTTPS。见[客户端示例](cosyvoice2-client.md#用一段录音合成一次)。

## 容量、退出与鉴权

Python 可注入已加载的 SDK 模型。以下为默认参数，`serve` 在主线程阻塞直到收到 SIGINT 或 SIGTERM。调用者负责最终释放模型。

```python
from serving.tts import serve

serve(model, host="127.0.0.1", port=8000, token_file=None,
      concurrency=1, queue_size=8, queue_timeout=30.0,
      timeout=300.0, io_timeout=10.0, max_body=65536, max_chars=4096)
```

- 合成线程数为 `concurrency`，待执行名额为 `queue_size`。二者之和限制准入数，另留 8 个连接名额供接收请求或查询状态。提高并发前应确认后端允许同一模型并发调用，并通过基准与音质对照验证。
- 请求体最多 `max_body` 字节。`io_timeout` 限制请求接收与每次写入，`queue_timeout` 限制排队时间，`timeout` 从工作线程领取请求开始计时，包含推理与流式发送。时间单位均为秒。每个请求使用单槽音频队列，慢接收端会阻塞后续生成。
- 关闭时拒绝新请求、取消等待项，允许正在合成的普通请求和输入已结束的双向流完成。主线程运行 `serve` 时，排空期间再收到 SIGINT 或 SIGTERM 也会继续等待，退出后恢复原信号处理器。部署时为停机预留足够时间，强制终止进程会截断音频。
- 断线及超时由工作线程在生成器返回控制权后执行清理。同步后端调用不能由 HTTP 层强制中断，未返回时仍占工作槽，也可能延长停机。嵌入应用可用 `with TTSHTTPServer(model, port=0) as srv`，在另一线程调用 `srv.shutdown()` 停止 `srv.serve_forever()`。
- 配置 `--token-file` 后，**所有路由**都需要 `Authorization: Bearer <token>`。使用仓库外只读文件，建议权限 0600，内容为非空可打印 ASCII 令牌，不含内部空白，文件至多 4096 字节。不要将令牌放在 URL、命令行或日志里。
- 非回环监听必须设置令牌。服务自身提供明文 HTTP，推荐部署在受控网络内的 TLS 反向代理后。代理应限制请求速率、关闭响应缓冲和压缩，保留完整流结束语义，避免记录鉴权头、合成内容和音频。跨机评测客户端要求 HTTPS。

## 验证

```bash
python -B -S tests/test_cv2_http.py
python -I -B -S tests/test_cv2_lifecycle.py
python -m benchmarks.tts /srv/tts/eval.jsonl --url http://127.0.0.1:8000/v1/tts \
  --concurrency 1 --timeout 340 --buffer-ms 80
```

回环测试仅依赖标准库和模拟 PCM，覆盖真实套接字、错误截断、背压、排队和退出语义。模型实测使用单独准备的 JSONL，每行与 POST 请求相同，显式填写相同的 `stream`，两种模式分开运行。启用鉴权时基准程序也需指定 `--token-file`。回环测试不能证明设备性能、模型能力或语音质量。
