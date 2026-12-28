# CosyVoice 2 增量文本和流式音频

适合语言模型逐段生成文本、边说边播的场景。每个会话合成一句话。服务将收到的文本片段直接送入同一条 `model.synthesize` 迭代器，保留解码上下文、随机状态和声码器衔接。若已有完整文本，使用 [POST /v1/tts](cosyvoice2-http.md)，省去创建会话的往返。

[移动端 Web Audio 双流](cosyvoice2-mobile.md#移动端增量文本) · [Node.js 电话网关](cosyvoice2-gateway.md#start-speaking-while-the-text-is-still-arriving)

移动数据链路可在领取音频的 GET 上用 `X-Audio-Format: opus`，返回单声道 Ogg Opus。默认 24 kHz PCM 无需音频格式头。创建、追加和取消请求均省略音频格式。必须用能持续处理同一条 Ogg 逻辑流的播放器。每个 HTTP 数据块单独解码会破坏预跳过、粒度位置和末尾裁剪。

## 在安装套件启动边写边播服务

```bash
bash start.sh --backend native --card 0 --model "$HOME/cv2-model" \
  --reference "$HOME/approved.wav" --preset duplex
```

在空闲 910B3 上使用。该预设为普通合成保留一个工作线程，另外允许最多八条双向流接入，解码图仍为八槽。允许接入的上限与稳定播放容量分开评估。先从四条流开始，按实际文字到达间隔、电话链路和音色分布测量首包与欠载。普通合成和语音转换不额外切块。客户端 0.12.1 起，如果音频连接已被限流，后续发送也会保留 `http_429`。不要重发已经提交的片段。

在同一命令上将 `--preset duplex` 换成 `--preset duplex-10` 可允许最多十路增量输入。这个配置把首段从 32 个语音词元加长到 40，去掉声码器重叠部分后首包约 1.44 秒音频。接下来的三段生成 28、36、36 个词元，随后使用 50、100。并发上限为 11，其中 1 路留给普通请求，整句的首段仍为 22。首包通常需要等得更久。先以相同片段和到达时间[复测容量](cosyvoice2-capacity.md#模拟文字逐段到达)，并核对当地姓名和金额的读音。

`--preset duplex-12` 使用相同的首段和中段节奏，HTTP 并发上限为 13，其中 1 路留给普通请求。优先为 44、64、80、108 帧建立声码器图，额外覆盖增量早期的 64、80 帧两行和三行。长句可回到常规声码器，仍按实际长度计算。接入名额只限制同时提交的会话数，实际能否连续播放取决于业务负载和客户端网络。

SDK 构造参数 `duplex_hops` 或命令行 `--duplex-hops` 指定首段之后额外插入的语音词元步长，最多八项，每项 5–100。省略时沿用模型默认递增步长。它只改变增量文本、流式输出的声学渲染边界。首段默认沿用 `first_hop`。用 `duplex_first_hop` 或 `--duplex-first-hop` 可以单独指定增量流的首段，范围为 5–100。不要与已保存的选型方案混用。多个请求同时等待下一个语音词元时，BF16 连续快速解码可以合并已就绪的短上下文步骤，文本输入不需要对齐。

若启用 `--trim-leading-ms 750`，增量短段配置会在已生成的首段中至少保留 960 ms。首段较短时不裁剪。裁剪可能让第一声更早出现，也会减少等待下一段的时间。实际部署应同时测量首个有效声音和播放中断，参见[设备记录](engineering-notes.md#cosyvoice-onset)。

套件的 `duplex` 预设先取 32 个语音词元，再取 18、28，之后恢复常规增长。首段去掉衔接部分后通常得到 1.12 秒，下一段约 0.72 秒。对完整文本仍先取 22 个词元。首段越长，等下一段的余量越多，等待开播的时间也可能增加。文本预填充只在当前上下文和本次输入都匹配已验证的形状时回放，其他长度按原模型执行。

## 先跑本机示例

服务沿用现有 SDK 命令。先准备[本地权重与声线](cosyvoice2.md)，换成实际路径与已授权的声线名。共享普通合成和增量会话时，建议至少两个工作线程。

```bash
python -m sdk.cosyvoice2 serve --model-dir /srv/models/cosyvoice2 \
  --voices /srv/tts/voices.json --device npu:0 --concurrency 2 \
  --host 127.0.0.1 --port 8000
```

客户端只依赖 Python 标准库。用另一个终端在源码根目录运行，或单独复制 [客户端脚本](../tools/cv2_duplex_client.py)。无需把模型、仓库或录音复制到客户端。

```bash
set -o pipefail
printf '%s\n' '欢迎收听' '今天的天气预报，' '早晨有阳光，' '下午可能下雨，' \
  '请大家出门的时候' '记得带上一把雨伞。' |
  python -I -B -S tools/cv2_duplex_client.py --voice demo --seed 1111 |
  ffplay -v error -nodisp -autoexit -f s16le -ar 24000 -ac 1 -
```

把 `printf` 换成能实时刷新标准输出的上游进程即可接收实时输入。命令行按 UTF-8 逐行发送，跳过空行，保留行内空格。换行本身不会发送。文件结束后提交结束标志。不要把二进制音频写到终端。

默认输出 24 kHz PCM16LE。用 `--codec mulaw`、`--codec alaw` 或 `--codec pcm_s16le` 可让服务端先转成 [8 kHz 电话音频](cosyvoice2-telephony.md)。例如下面的英文片段在第二行开头保留了词间空格。

```bash
set -o pipefail
printf '%s\n' 'Good morning.' ' Your parcel is ready for collection in Lagos.' |
  python -I -B -S tools/cv2_duplex_client.py --voice demo --mode cross_lingual --codec mulaw |
  ffplay -v error -nodisp -autoexit -f mulaw -ar 8000 -i -
```

每行最多 16384 字节，不计 LF 或 CRLF。服务还会限制累计字符数和片段数。合成中途失败时，命令行以非零状态退出，标准错误保留最先检测到的错误码。例如，输入不是有效 UTF-8 时返回 `invalid_utf8`，单行过长返回 `fragment_too_long`，服务拒绝过长的追加请求时返回 `http_413`。即使已经播出部分音频，也应检查退出状态，避免重复播放。

若服务要求鉴权，在客户端使用 `--token-file` 指定仓库外的受保护令牌文件。非回环地址使用 `--url https://tts.example.org/v1/tts/stream`，客户端校验证书且不跟随重定向。指令模式用 `--mode instruct2 --instruction-file` 传本地 UTF-8 文本文件，服务只收到指令文字。

## Python 实时输入

一条线程持续接收音频，另一条线程依序发送。读取与发送应同时进行。模型需要先累积足够的文本词元，短句有时要收到结束标志才开始发声，逐块等待音频再发送下一段可能彼此卡住。

```python
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from tools.cv2_duplex_client import Session


def say(fragments, play):
    parts = iter(fragments)
    first = next(parts)
    with Session("http://127.0.0.1:8000", first, voice="demo", seed=1111) as session:
        def receive():
            with closing(session.audio()) as packets:
                for pcm in packets:
                    play(pcm)

        with ThreadPoolExecutor(max_workers=1) as pool:
            reader = pool.submit(receive)
            try:
                for part in parts:
                    if reader.done():
                        reader.result()
                    session.send(part)
                session.send(final=True)
                reader.result()
            finally:
                session.cancel()
```

默认情况下，`play` 接收完整采样点的单声道有符号 PCM16LE 字节，采样率 24000 Hz。给 `Session` 传入 `codec="alaw"` 等电话编码时，`session.audio()` 返回 8 kHz 字节流。可从读取器查看 `codec`、`sample_rate` 和 `sample_width`。请让下游按对应格式播放。需要 20 ms 一包时可用[独立客户端示例](cosyvoice2-client.md#文字尚未生成完)。

`reader.result()` 会传回响应截断等异常。即使先读到音频结束标志，客户端也会等待正在发送的最后一段得到有效确认。两端都成功后再发布完整音频。

客户端从创建会话请求开始计时，默认预算 340 秒，可用 `timeout` 或 `--timeout` 调整。超时或主动取消时会中断已建立的会话连接。清理会话的 DELETE 另有 2 秒套接字超时。命令行等待 POSIX 播放管道腾出空间时也检查预算。首次输入、域名解析、正在建立的连接以及 Python 调用方的阻塞迭代或播放函数不能由会话计时器强制中断，请为上下游分别设置超时。

## 分片中的金额、电话和日期

客户端 0.13.0 新增[加纳和尼日利亚的英语读法](cosyvoice2-west-africa.md#自选当地读法)，可传 `en-GH` 和 `en-NG`。客户端 0.11.0 和本版服务可在创建会话时设置 `text_language="en"` 或 `"zh"`，命令行使用 `--text-language en` 或 `--text-language zh`。同样适用于 SDK 的文本迭代器。后续片段保持原样，空格也需保留。追加时无需再传语言。

```bash
printf '%s\n' 'Ama, your refund is GH' '₵35.' '50.' |
  python -I -B -S tools/cv2_duplex_client.py --voice demo --mode cross_lingual \
    --text-language en --codec alaw > refund.alaw
```

此例的完整金额读作 thirty-five cedis and fifty pesewas。英文先提交已收齐的普通词，留住金额、带分隔符的电话号码、单位和上下文。中文先等到停顿或句末。及时发送结束标志，确保最后一组数字得到处理。展开后的输入仍受 256 个文本词元限制。需要上游精确控制分词或传入 `<|…|>` 标记时，使用默认的 `auto`。支持范围见[文本处理](cosyvoice2-text.md)。启用了[读音词典](cosyvoice2-pronunciation.md)的服务也会处理拆成多段的人名和地名。从疑似词条开始，服务会保留到本分句的停顿或结束标记再提交。默认 `auto` 的增量输入不使用词典。实际商业交易仍需核听金额、主辅币和否定词。

## HTTP/1.1 接口

所有操作均使用同一套 [Bearer 鉴权](cosyvoice2-http.md#容量退出与鉴权)。POST 采用 UTF-8 JSON，明确 `Content-Length`，不接受分块上传、重复字段或内容压缩。GET 和 DELETE 不带正文。每次请求使用独立连接。

| 动作 | 方法与路径 | 请求 | 成功响应 |
| --- | --- | --- | --- |
| 创建 | `POST /v1/tts/stream` | 首段 `text` 和已注册的 `voice`，可附 `mode`、`seed`、`instruct_text` 和 `text_language` | 201，JSON 内的 `stream_id` 用于后续请求 |
| 读音频 | `GET /v1/tts/stream` | 带会话头，可附 `X-Audio-Format`，每个会话只允许一次 | 200，分块音频，首块就绪才发响应头 |
| 追加 | `POST /v1/tts/stream/text` | 带会话头，正文严格包含 `seq`、`text`、`final` | 200，`accepted` 为真 |
| 取消 | `DELETE /v1/tts/stream` | 带会话头 | 200，`cancelled` 为真 |

- 会话头为 `X-Stream-ID`，其值为创建时收到的随机标识。它不能取代服务鉴权。每个请求只能传一次，禁止放入 URL 或日志。
- 仅在领取音频的 GET 请求上选择编码。创建、追加、取消均不带 `X-Audio-Format`。编码错误或重复的格式头返回 400，不占用本次读取机会。选择电话格式后，声学模型仍生成 24 kHz PCM，服务用同一个流式编码器跨片段转换，正常结束时排出滤波器尾部。见[请求格式与响应头](cosyvoice2-telephony.md#选择格式)。
- 创建首段必须非空。若传 `stream`，只接受 `true`。速度只能为 1。音色和模式在创建时固定，不接受任何录音位置或模型路径。
- 追加示例为 `{"seq":1,"text":"下午请带伞。","final":false}`。首段已随创建送入，后续序号从 1 开始，每次严格递增 1。只有最后一次可以用空字符串，示例为 `{"seq":2,"text":"","final":true}`。最后一个有内容片段也可直接设置 `final` 为 `true`。
- 收到重复、跳号、结束后继续发送或试图重复读取时返回 409。会话不存在或过期返回 404。等待首包期间取消时原读取连接返回 410。收到 429 表示资源不足，503 表示正在排空或连接已满，504 表示时限用尽。发送确认丢失时无法确认是否已被消费，客户端取消会话，避免重播。
- 音频连接返回 200 时首块已经就绪。音频途中失败时连接直接断开。收到完整 HTTP 分块结束标志、非空且采样对齐的音频，并确认最后一次发送成功，才可认定会话完成。PCM16 总字节数必须为偶数，G.711 每字节一个采样。播放器可用短预缓冲平滑网络抖动，不能仅用首包到达时间评价可听起声。

## 上限与部署

- 输入每句最多 `min(max_chars, 4096)` 个 Unicode 字符和 256 个非空片段，计入首段。另受 SDK 的 256 个文本词元上限约束。默认 `auto` 时按自然词组断开并在上游完成数字、日期等规范化。分片改变 BPE 边界，可能影响内容和韵律。多句长文本按句创建会话。
- 只有读音频才占用推理准入名额。每进程会话总数最多 `concurrency + queue_size`。未领取的会话在 `io_timeout` 后过期，追加不能续期。模型等待下一片段最长 `io_timeout`，默认 10 秒。排队和生成的总时限分别由 `queue_timeout` 与 `timeout` 控制，片段不能续期。
- 同时进入队列和运行中的双向流最多 `max(1, concurrency - 1)` 个。多线程时为普通合成保留至少一个推理名额。单工作线程同一时刻只能执行一条请求。慢读端受单槽输出队列和写入超时约束。断开接收连接时取消对应请求。已经进入的同步运算仍须等后端交还控制权。
- 每个读取音频的会话还需要一条连接提交文字。服务按已领取的会话数为原有 `concurrency + queue_size + 8` 连接上限增加临时名额，最多增加 `max(1, concurrency - 1)` 个。网关的并发连接限制也要覆盖两条链路。
- 排空期间拒绝新请求，取消未结束的输入和排队项，允许已提交结束标志并正在合成的请求完成。进程重启后会话失效，不支持断点续播。
- 网关使用 HTTPS，限制连接和请求速率，关闭缓存、压缩、自动重试与响应缓冲。上游使用 HTTP/1.1，保留鉴权头、会话头、音频格式及采样率响应头和中途截断语义。请转发 GET 请求的 `X-Audio-Format`。网关不得记录请求体、响应体或敏感头。所有相关请求须送到同一服务进程。脚本每次新建连接，不依赖 Cookie，建议先用单后端或由网关按稳定租户标识路由。
- 客户端脚本只面向可信服务。对外提供多租户服务时，由网关落实租户身份、可用声线、会话归属和用量配额。服务内置的共享令牌仅用于服务访问控制。

## 复核

```bash
python -I -B -S tests/test_cv2_duplex.py
python -I -B -S tests/test_cv2_http.py
python -I -B -S tests/test_cv2_lifecycle.py
```

三组均支持 `--stage` 指向已装配目录。回环测试用模拟 PCM，覆盖双音色交错、普通请求保留名额、序号冲突、输入停顿、断线、排空、截断拒绝和客户端实时管道。生命周期测试还覆盖长文本排队、重复停机信号、播放管道阻塞、迟到的发送确认与失败归因。

电话模式在本地 HTTP 回环中用两段英文驱动合成 PCM 测试替身。三种编码都能在追加末段前读到完整的第一个 20 ms 包。输入共 554 个 24 kHz 采样，输出 185 个 8 kHz 采样，均与整段一次编码的结果逐字节相同。另测了脚本输入、限额和会话领取。该测试验证数据链路，没有测量模型生成速度或运营商接入质量。

另一个测试将并发设置为 11、排队名额设置为 0，先建立 10 条音频连接，再让 10 条追加上传同时停留在请求头阶段。第 11 路合成使用普通端点，原先会收到 503。补入控制连接名额后，普通请求成功，10 条音频也逐一按预期结束。这项测试只验证准入和连接管理。

## 同一模型的 HTTP 与 SDK 对照

测试机上另备本地 `case.json`。三个字段分别是已注册零样本声线、固定随机种子和按发送顺序拆开的文本。使用获准的提示音及其准确转写。测试程序先发除末段外的所有文字，等 HTTP 读到首批完整采样点才发末段，再以同一模型、声线、种子及片段边界直接调用 SDK。因此前几段必须足以触发模型出声。太短的样本会在等待补充输入时超时，不适合这项核对。

```json
{
  "voice": "demo",
  "seed": 1111,
  "parts": ["欢迎收听", "今天的天气预报，", "早晨有阳光，", "下午可能下雨，", "请大家出门的时候", "记得带上一把雨伞。"]
}
```

此模式需要本地模型和推理依赖。下例只读本地输入、在内存比较音频，只向终端输出统计。

```bash
python -B tests/test_cv2_duplex.py --model-dir /srv/models/cosyvoice2 \
  --voices /srv/tts/voices.json --case /srv/tts/case.json --device cpu
```

在已获准使用的空闲昇腾设备上，把 `--device cpu` 换为 `--device npu:0 --profile graph --flow-graph-frames 256 512 --threads 4`。装配验证时从源码侧执行 `tests/test_cv2_duplex.py`，追加 `--stage` 并指定装配目录。测试会使用运行包内的 `app/tools/cv2_duplex_client.py`。需要同一客户端处理整段文字、增量文字和 WAV 下载时，见 [Python HTTP 客户端](cosyvoice2-client.md)。

- `first_before_last` 表示末段输入前已跨套接字收到 PCM。`http_first_s` 从会话创建前开始，包含控制请求和首包生成。每次 TCP 读取的字节数可能不同。只能从中判断首批样本可用，还须结合[可听起声和欠载评估](tts-evaluation.md)检查播放体验。
- `playback` 复用 HTTP 基准的播放模拟。默认预缓冲 120 毫秒，可通过 `--buffer-ms` 调整。`ttfa_ms` 为达到预缓冲要求的时延，`first_signal_play_ms` 为首个达到阈值的音频窗预计播放时刻，`stalls` 和 `stall_ms` 为欠载次数和累计时长。读完首批 PCM 后客户端先提交末段再继续读取，此次控制往返也计入测量。
- `http_s` 包括实际回环传输。`sdk_s` 对应紧随其后的同进程 SDK 调用。默认没有预热，首轮可能包括算子编译和缓存准备。显式加 `--warmup` 会在 HTTP 之前用相同输入多做一次完整 SDK 合成，预热用时单列为 `warmup_s`。两个时间不能用来估算网络开销或宣称加速。
- `wire_exact` 比较本次服务端生成的 PCM 总字节数及 SHA-256 与客户端实收数据。分片边界可不同，字节内容必须相同。另报 `server_packets`。追加 `--repeat-reference` 在同进程连续调用两次 SDK，以 `sdk_repeat` 报告独立合成的变动。独立重复也须等长且满足同一峰值门限。
- 同时报告两路帧数、`exact_pcm`、共同长度内的 `max_abs_lsb` 和 `rms_lsb`。两路必须等长。默认 CPU 要求逐字节一致，指定 NPU 时允许最多 2 个 PCM16 整数量化级的峰值差。可用 `--max-abs-lsb 0` 强制精确一致。该容差只用于发现传输或执行差异，听感须另行验收。默认 HTTP 生成时限为 600 秒，可通过 `--timeout` 修改。

### 一次本机复核

2026-12-26，使用官方 `cv2-69953e5d` 权重、官方零样本示例声线、上例六段文字及种子 1111。共享 CPU，PyTorch FP32，两个计算线程，10 步声学求解，单会话，无预热。首次试验收到开头音频后，约在 120 秒生成时限处发生截断，客户端判失败。第二次把生成时限设为 600 秒，模型加载和注册声线用时 23.945 秒。第六段尚未提交时已经收到 8048 字节 PCM，从创建会话起耗时 10.966 秒。HTTP 全程耗时 199.851 秒，随后直连 SDK 耗时 233.122 秒。两次完整输出均为 214080 个采样点，共 8.92 秒，428160 字节逐一相同。

另从装配目录运行真模型入口，沿用相同样本，显式指定 `--flow-steps 1` 检查非默认参数传递。HTTP 在末段输入前收到首批样本，用时 28.523 秒。全程用时 107.741 秒，直连 SDK 用时 89.922 秒。本轮两路各有 214080 个采样点，峰值误差与 RMS 误差均为零。两种步数分别在各自配置下比较 HTTP 与 SDK，未进行跨步数的音质或速度对比。

上述两轮均在[交织解码收尾复核](engineering-notes.md#cosyvoice-parity)之前。修复后以默认 10 步重测，加载和注册用时 28.494 秒。提交最后一段前已读到 8186 字节，用时 12.885 秒。HTTP 和 SDK 分别耗时 113.187 与 99.136 秒，二者输出完全相同，均为 225600 个采样点、9.40 秒。按 120 ms 预缓冲，HTTP 观测到 3 次欠载，最长 37.313 秒。首次读取的字节数取决于网络分片。

本次只有一条独立样本，表明在该输入和运行条件下，分片协议保留了 SDK 的原始输出。共享 CPU 未实现实时播放。此处没有测量网关时延、昇腾容量或主观音质。
