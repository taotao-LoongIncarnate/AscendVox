# CosyVoice 2 端到端评测与验收

默认执行路径只用 Python 3.11+ 标准库。可选的音色自动提取使用 CosyVoice 2 前端依赖。计时在客户端进行，质量评分读取已生成的 WAV。下面的参数是演示值。正式门槛由业务场景、对照系统和盲听结果共同决定。

## 回归检查

从源码根目录运行 `python -B -S tests/test_tts_metrics.py` 和 `python -B -S tests/test_cv2_offline.py`。测试使用合成采样、可控时间戳和本机 HTTP 服务，覆盖首包缓冲、多个断流、尾部排空、异常响应、离线重排、文件保护、CER、WER、音色和接缝。通过这些测试不能证明任何模型的合成质量或设备性能。

## 原生离线订单

先按 [SDK 说明](cosyvoice2.md) 准备模型和声线。把请求放在仓库外的 UTF-8 JSONL 常规文件中，每行使用 [HTTP 接口](cosyvoice2-http.md) 的字段，省略 `stream` 或设置为 `false`。最简一行为 `{"text":"请确认明天下午的安排。","voice":"demo"}`。`text` 上限为 4096 个字符，整行 JSON 上限为 65536 字节，不计结尾 LF 或 CRLF。超大行记为一次 `body_too_large` 失败，计入订单总数，后续行继续处理。输出目录必须尚不存在。

```sh
python -m sdk.cosyvoice2 batch --model-dir "$MODEL" --device cpu \
  --voices "$WORK/voices.json" --requests "$WORK/offline.jsonl" \
  --output-dir "$WORK/out-001" --workers 2 --price-per-hour 10
```

若已在 Python 中加载 `model` 并注册声线，可以直接调用以下接口处理同一订单。两种方法各自需要全新的输出目录。

```python
from offline.tts import run_orders

result = run_orders(model, "/srv/tts/requests.jsonl", "/srv/tts/out-001",
                    workers=2, price_per_hour=10)
print(result["completed"], result["failed"], result["audio_s_per_s"])
for row in result["rows"]:
    if not row["ok"]:
        print(row["index"], row["error"])
```

- 预检逐行校验 JSON、声线和参数。空清单会中止，非法行单独计为失败。调度器按文本字符数从长到短稳定排序。默认单线程，`workers` 控制同一模型的并发请求上限。增加并发前先确认模型允许并发调用。
- 结果按输入顺序返回，编号从 0 开始。每个成功请求生成一个 `000000.wav` 形式的 24 kHz 单声道 PCM16 文件。失败项保留序号和错误码，不计入总音频时长。复跑请指定新目录。
- 在 Linux 上准备支持硬链接的本地文件系统，确保父目录存在且路径不经过符号链接或 `..`。输出目录位于代码目录之外，权限 0700，音频文件权限 0600。写完 WAV 头及数据后才发布正式文件名，拒绝覆盖已有文件。
- `preflight_s` 包含清单读取、声线检查和排序。`wall_s` 从预检前计至所有线程完成和文件关闭，包含每次失败和重试用时，不含模型加载。`audio_s_per_s` 按成功发布的音频总秒数除以 `wall_s`。可选的 `price_per_hour` 为整套部署每小时成本。单独核对失败数和质量，`quality_approved` 恒为假。

### 多声线复用同一文案的解码

批量制作同一文案的多种音色时，可在 `batch` 加 `--reuse-speech-tokens`，或给 `run_orders` 传 `reuse_speech_tokens=True`。同一份订单中每行显式给定整数种子。只有同一执行器、模式、分段种子、指令词元和前端处理后的文本词元均一致时，后续请求才共用语音词元。各声线仍独立计算声学特征和波形，并分别写出文件。支持 `cross_lingual`、`sft` 和 `instruct2`。零样本合成依赖提示音，未指定种子的请求需要独立采样，均跳过复用。在线服务不使用该池。

最多保留 128 条分段的解码结果，多个工作线程可以等待同一条正在解码的分段。解码失败时等待方改用自己的解码器，订单结束后释放全部条目。启用后报告含 `speech_tokens.decodes`（实际启动的可复用解码次数）、`reused`（复用次数）、`reused_tokens`（复用语音词元总数）。未命中的候选文案也计入解码次数。默认关闭。每行文案都不同时几乎没有收益。多线程复用时，调度器按文案、语言、种子、模式与指令预估哪些请求会用到同一次解码。每组优先启动不同文案各自的第一条，随后处理同文案的其他声线。每组最多取工作线程数与 32 中的较小值。输出文件编号和报告次序仍与输入行号一致。复用还可能改变连续合批次序和输出，需按实际声线组合对照音频和时间。

### 未生成结束标记时重试

仅原生离线订单支持此选项。默认不重试。若允许换种子重合成，可在上面的 `batch` 命令加 `--eos-retries 1`，或在 `run_orders` 调用中加 `eos_retries=1`。参数为 0 至 3 的整数，表示每行首次尝试之外最多再试几次。它作用于整份订单，不能写入 JSONL 行。

只有合成器在语音词元预算耗尽时明确抛出 `SpeechTokenLimit` 才会触发重试。先关闭合成流并撤销这一行的临时 WAV，再从整行开头合成，其他行保持独立。给定整数种子时，每次重试将上一次种子加 1 后对 `2**63` 取模。未给定种子时每次仍传 `None`。普通运行错误、超时、无效 PCM、写入或清理失败均终止该行。达到上限仍未结束也会保留失败，不发布截断音频。

每行的 `attempts` 是实际开始合成的次数，预检失败为 0。`eos_failures` 是因缺少结束标记而失败的次数，包含最后一次失败。报告顶层汇总同名计数，并记录 `eos_retries` 上限与 `recovered` 重试后成功的行数。`failed` 和 `errors` 仍按各行最终结果统计。例如先遇到一次词元上限、随后超时的行，记录两次尝试、一次未结束，最终错误为 `TimeoutError`。换种子可能改变读音、停顿和时长，建议单独听审恢复的行。做性能对照时，两端应使用相同的重试策略，分别报告首次失败和最终失败。

## 建立可复现的负载

把获准使用的请求、音频和报告放在仓库外的私有目录。使用已经注册到服务的音色。每行放一个发往 `/v1/tts` 的 JSON 对象。每次运行保持同一种 `stream`，另备一份 `stream=false` 文件测离线 HTTP 吞吐。请求的实际合法参数以部署的服务为准。

```json
{"text":"请确认明天下午的安排。","mode":"zero_shot","voice":"demo","stream":true,"speed":1.0,"seed":42}
{"text":"The next stop is Central Station.","mode":"cross_lingual","voice":"demo","stream":true,"speed":1.0,"seed":43}
```

在仓库外指定 `WORK`，令 `URL` 指向已启动的服务。明文 HTTP 只允许回环地址。远程端点使用受信任的 HTTPS。鉴权时附加 `--token-file "$TOKEN_FILE"`，只提供私有文件路径。

```sh
python -B -S -m benchmarks.tts "$WORK/online.jsonl" --url "$URL" \
  --warmup 2 --concurrency 4 --rps 2 --repeat 60 --buffer-ms 80 \
  --max-ttfa-ms 300 --max-stall-ms 0 --fixture-id cv2-test-set-01 \
  > "$WORK/online-report.json"

python -B -S -m benchmarks.tts "$WORK/offline.jsonl" --url "$URL" \
  --concurrency 4 --repeat 3 --hourly-cost 10 --fixture-id cv2-test-set-01 \
  > "$WORK/offline-report.json"
```

默认闭环，每条工作线程在上一个响应结束后发下一条。指定 `--rps` 后按固定间隔调度，积压延迟计入每个请求，所有计划均保留。每次请求新建连接。预热在正式计时前串行执行，失败直接中止。服务加载及编译时间需另记。`--timeout` 同时约束套接字阻塞时间与响应读回时的累计用时，超时计为失败。`--max-audio-s` 限制单条输出长度。基准不自动重试。

- 只计入 HTTP 200、`audio/pcm`、`X-Sample-Rate: 24000`、分块传输成功结束且样本完整的单声道 PCM16LE。传输读取可能切开一个样本。空音频、奇数字节、截断和错误响应均不计入有效时长。若服务主动提前正常结束，需由内容评分另行识别漏读。
- `first_pcm_ms` 从预定发出时刻到收到首个完整样本。`ttfa_ms` 到累积达到 `--buffer-ms` 的首个可播放时刻，短于阈值的音频在完整响应结束后可播。首部低能量段也占缓冲。计时不含声卡或操作系统播放延迟。
- `stall_ms` 是每条音频开始播放后，按采样率消耗缓存所产生的累计欠载时间。`max_stall_ms` 是单次最长欠载。`max_gap_ms` 是相邻读回事件的最大间隔。末包到响应结束单列为 `eof_tail_ms`，不会虚增欠载。
- `complete_ms` 包含排队至完整响应。分位数使用最近秩，音频时延只统计成功请求，失败仍留在 `scheduled` 中。`qualified` 统计完整且满足全部已设置门槛的请求。阈值逐条检查，`--max-stall-ms` 比较每条的累计欠载。任一失败或超限使程序返回 1。未设置门槛时，成功响应只代表传输完成。
- `audio_s_per_s` 等于成功生成的音频秒数除以总墙钟秒数，`qualified_audio_s_per_s` 只计达标音频。`rtf` 为单请求耗时除以其生成音频时长。`cost_per_audio_hour` 等于整套部署每小时成本除以 `audio_s_per_s`，未计无效内容返工损失。固定到达率时墙钟覆盖整个发包周期与末尾排空，窗口后的排空时间见 `drain_s`。闭环测量没有预定发包窗口，排空字段留空。
- `peak_in_flight` 和 `mean_in_flight` 记录客户端实际在途并发。`windows` 按预定发出时刻聚合有请求的窗口，默认每窗 30 秒。寻找稳定并发时逐档加压，在同一负载重复长跑，检查逐窗达标数、尾延迟、`client_queue_ms` 和排空趋势。闭环会随服务变慢而降低流量，单次峰值不能代表长期容量。

### 首个达到能量阈值的窗口

基准对 PCM16LE 做流式 RMS 统计，从样本 0 开始每 480 个样本取一个不重叠的 20 ms 窗口。阈值由 `--signal-dbfs` 指定，默认 −45 dBFS，范围 −120 至 0。达到或超过阈值即计入。样本跨包时以第二个字节抵达为准。最后不足 20 ms 的窗口在响应完整结束时按实际样本数计算，不补零。统计只保留一个待判定窗口，`--audio-dir` 另行缓存完整音频用于生成 WAV。

| 报告字段 | 口径 |
| --- | --- |
| `first_signal_offset_ms` | 首个达阈窗口的起始样本距音频开头的毫秒数，不含任何网络或缓冲等待 |
| `first_signal_detect_ms` | 从预定发出时刻到客户端集齐足以判定这个窗口的样本。对末尾短窗要等到完整结束 |
| `first_signal_play_ms` | 从预定发出时刻到该窗口第一个样本的模拟播放时刻。等于该请求的 TTFA 加样本偏移，再加播放此样本前的累计欠载。窗口中途及后续欠载不计入 |
| `low_energy_streams`、`low_energy_rate` | 没有任何达阈窗口的完整响应条数及其占完整响应的比例。无完整响应时比例为空。上面三项时延只统计至少一个窗口达阈的请求 |
| `trimmed_audio_s`、`trimmed_audio_s_per_s` | 从首个达阈窗口起点到最后一个达阈窗口终点的音频秒数总和，保留内部停顿。吞吐分母与 `audio_s_per_s` 相同。全程低能量或传输失败的请求贡献 0 秒 |

例如预缓冲耗时 200 ms，前导低能量 20 ms，首个达阈窗口在发出后 30 ms 已收齐。若起播后没有欠载，该窗口预计从 220 ms 开始播放。缓冲期间的 30 ms 已包含在 TTFA 中。反过来，如果播放开始后才发生断流，客户端可能在窗口开始播放后才收齐整个窗口。请按请求计算，不能直接相加报告中的分位数。

这些诊断不改变 `qualified` 和返回码。低能量段可能含轻声、辅音或呼吸，高能量也可能来自背景音或噪声。指标不能判断有无人声或有效文本是否完整。遇到长前导段时，可以用 −50、−45、−40 dBFS 分别复测并听审。请同时核对原始吞吐、去头尾吞吐、完成率、全程低能量比例和回读结果。

## 对照与复核

对同文同音色样本，另用[韵律与接缝诊断](cosyvoice2-prosody.md)检查基频变化、长停顿、有效速度和流式边界。能量和音高为定位听审片段提供线索。

对已经启动的本机服务，用[升降档容量筛选](cosyvoice2-capacity.md)做多轮固定到达率或固定并发测试。核查尾窗、队列、排空、欠载、失败及单位成本，保留聚合报告离线复算。单轮短测不足以确定持续容量。

Ascend、NVIDIA 原版和优化版使用相同语料与请求顺序、对应音色、提示及授权录音、归一化、随机种子和采样策略。固定客户端位置、协议、预热、播放缓冲与成本口径。使用 `--deployment` 标记本次设备、模型和软件版本，避免在标签中填入身份数据或凭据。分别报告权重及其派生关系、精度、设备数量及型号、版本、冷热状态、运行时间和失败。离线 HTTP 测量包含网络和协议开销。原生离线批处理应在两端分别记录独立的读入、合成和落盘时间。

复测时在相同命令中附加 `--compare "$WORK/online-report.json"` 并改用对照端点及独立输出文件。两次都要填写一致的 `--fixture-id`。程序校验请求摘要和计时条件，提示词或音色 ID 背后的内容、部署版本和采样语义仍需人工核对。基线不完整会在发包前中止，候选出现失败会保留报告并停止计算比值。吞吐与音频时长比按候选除以基线，时延差按候选减基线。固定到达率下吞吐受发包率限制。生成变慢、漏读、重复或静音都可能改变输出时长，必须结合请求速率和质量门槛判断。

HTTP 报告 `tts-http-v2` 保留 v1 的 TTFA、欠载、吞吐和达标口径，新增能量窗口诊断。旧报告仍可独立查阅，但缺少逐窗能量及到达时序，无法从汇总结果补算。在线 RMS 还会增加客户端负担。为保证两端使用相同测量流程，`--compare` 拒绝 v1 基线，请用 v2 重跑两端并保持窗口与阈值一致。

对照中 `low_energy_delta_pp` 为候选全程低能量比例减去基线的百分点差。任一侧有全程低能量响应时，`first_signal_play_p95_delta_ms` 留空，避免比较不同请求子集。基线的去头尾吞吐为零时，`trimmed_audio_s_per_s_ratio` 留空。

## 客观质量与盲听

对比两个实现时可先[冻结完整配对清单和逐语种验收要求](cosyvoice2-accept.md)，再绑定本地回读、声纹、韵律和盲听结果。遗漏订单、截断、超时、过短音频均应保留在分母中。

为避免保存音频影响性能数据，另跑一次质量负载，使用新建的私有目录。编号从 `000000.wav` 开始，按请求顺序与输入对应，失败编号不补位。核对成功数与清单全量覆盖后再评分。每一对采用同一条获授权的提示、同一目标文本和相同采样条件。按相同 ASR 模型和独立说话人编码器提取候选与基线结果，在本地填写清单，不上传原始音频。重复压测的输出不增加独立质量样本数。

```sh
python -B -S -m benchmarks.tts "$WORK/online.jsonl" --url "$URL" \
  --audio-dir "$WORK/candidate"
python -B -S -m evaluation.tts_quality "$WORK/pairs.jsonl" \
  --max-regression-pp 1 --max-clip-fraction 0.001 > "$WORK/quality.json"
```

清单每行一条，文件相对清单目录或使用绝对路径。以下向量与偏移量只是结构示例。正式验收必须替换为真实结果。

```json
{"id":"s01","language":"zh","unit":"char","reference":"请确认明天下午的安排。","prompt_embedding":[1,0],"candidate":{"wav":"candidate/000000.wav","hypothesis":"请确认明天下午的安排。","embedding":[0.96,0.28],"seams":[24000]},"baseline":{"wav":"baseline/000000.wav","hypothesis":"请确认明天下午的安排。","embedding":[1,0]}}
```

需要快速检查音色时，在安装前端依赖的环境里使用 `python -B -m evaluation.tts_quality "$WORK/pairs.jsonl" --speaker-onnx "$MODEL/campplus.onnx"`。将每行的 `prompt_embedding` 改为 `prompt_wav` 文件路径，去掉候选与基线的 `embedding`。此路径支持 0.1 至 300 秒的音频。长录音应按相同的时间区间分段复核音色漂移。工具只在本次运行内缓存最近 64 个提示向量，在报告中保留编码器文件摘要。合成与评测此时使用同源编码器，结果仅供诊断。独立验收应使用不同的说话人编码器和盲听。

每行须提供唯一 `id`、`language` 及候选 WAV。基线、转写和说话人向量独立可选，使用时需覆盖全表。缺少所选指标的证据、维度不一致、配对缺失或重复 ID 会中止评分。按语言和计分单位分组，若发现整段静音、恒定波形或超出显式门槛则返回 1。

| 项目 | 含义和限制 |
| --- | --- |
| 内容 | `char` 计 CER，`word` 计 WER。复用 `evaluation.wer`，NFC、大小写折叠并去除标点后按字符或词比较，按总编辑数除以总参考单位数。`--max-error-rate` 用比例，`--max-regression-pp` 用相对基线增加的百分点。空转写按全漏读计分。数字、专名和方言应另行核听 |
| 音色 | `--min-cosine` 检查每条与其提示向量的最低余弦相似度。固定编码器、采样率和裁切策略，长句另按时段检查漂移。不能用音色得分推断自然度 |
| 波形 | 检查峰值、直流偏移、RMS、极值样本占比和静音。20 ms 窗 RMS 低于 −45 dBFS 记为静音。首尾静音与最大内部停顿分列。`--max-clip-fraction` 和 `--max-pause-ms` 按最差样本判断 |
| 接缝 | `seams` 是真实合成片段拼接后右段首样本的零基偏移，严格递增。不能把网络读回位置当合成边界。`--max-seam-step` 检查边界两侧的最大绝对样本差除以 32768。自然瞬态也可能产生大差值，应回听异常点 |

另可使用[独立 WeSpeaker 评测](cosyvoice2-speaker.md)，同时检查正确和对照音色、基线差异，以及长句中分窗的最低得分与局部漂移。

最终使用[离线盲听制卷与统计](cosyvoice2-listening.md)组织随机化、等响度的成对试听。按语言、方言、音色、长短句、跨语言与指令分层，单独评价自然度、内容一致性、音色、韵律、情绪和接缝。保留评审分歧、样本量和置信区间，复查漏读、重复及异常停顿。自动分数只能辅助筛选，性能提升需要在同一质量门槛下复核。

## 本地 CPU 自动回读

研究工具 `tools/cv2_asr_check.py` 使用独立的 [多语种 Whisper small 快照](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d) 检查内容一致性。它只读本地文件，不下载模型或发送音频。已测试 PyTorch 和 torchaudio 2.7.1 CPU、transformers 4.51.3、safetensors 0.5.3。请在单独的 CPU 评测环境中准备这些依赖。

在仓库外准备专用目录 `ASR`，只放该快照的以下 11 个常规文件，不使用符号链接。模型加载前校验文件名和各文件的 SHA-256，包含词表与生成配置。权重文件的 SHA-256 是 `1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b`。

```text
added_tokens.json  config.json  generation_config.json  merges.txt
model.safetensors  normalizer.json  preprocessor_config.json
special_tokens_map.json  tokenizer.json  tokenizer_config.json  vocab.json
```

沿用质量清单，每行含唯一 ID、语言、待朗读文本和候选 WAV。对照时为每行同时提供 `baseline`。相对音频路径以清单目录为准。已有转写不会传入识别器。下面的示例覆盖四种语言。

```json
{"id":"c1","language":"zh","reference":"请确认明天下午的安排。","candidate":{"wav":"out-001/000000.wav"}}
{"id":"e1","language":"en","reference":"The next stop is Central Station.","candidate":{"wav":"out-001/000001.wav"}}
{"id":"j1","language":"ja","reference":"今日はとてもいい天気ですね。","candidate":{"wav":"out-001/000002.wav"}}
{"id":"k1","language":"ko","reference":"안녕하세요. 반갑습니다.","candidate":{"wav":"out-001/000003.wav"}}
```

```sh
python -B -S tests/test_cv2_asr.py
OMP_NUM_THREADS=1 python -B tests/test_cv2_asr.py --model-dir "$ASR"
OMP_NUM_THREADS=1 python -B tools/cv2_asr_check.py "$WORK/readback.jsonl" \
  --model-dir "$ASR" > "$WORK/readback-report.json"
```

第一条运行不带模型的契约测试。第二条增加合成测试波形的真实模型调用。第三条将 24 kHz WAV 重采样为 16 kHz，固定语言提示、转写任务和贪心解码，长于 30 秒时启用 Whisper 长音频时间戳模式。程序逐条读入完整音频，长录音需要预留内存。输出只含汇总和测量元数据，不保存转写或参考文本。

- `zh`、`ja`、`ko` 分别报 CER，`en` 报 WER。分母是该语言全部参考字符或词数。空转写按整条漏读处理。重复订单会重复计权，作质量验收时请按独立内容去重。
- 字符计分经 NFC 规范化后忽略空格及标点。日语保留汉字、假名、长音和大小假名的书写差异，同音异写也可能计错。韩语通常按完整的谚文音节块计数，不评价分词空格和音素正确性。数字、拉丁字母及混合书写依然按规范化后的字符计数。
- `--max-cer` 对清单中每个字符计分语种分别设限，`--max-wer` 只检查英语。不同语种需使用不同门槛时，请拆分清单。配对时可通过 `--max-regression-pp` 按语种检查候选与基线错误率之差。超限返回 1，缺少对应的计分单位或配对时报错。请另外核对预期语言及条数是否到齐。报告中的计时只包含回读工具开销，不能用作合成吞吐。
- 需要区分繁简字形差异时，在评测环境中准备 `opencc-python-reimplemented==0.1.7` 并附加 `--zh-opencc`。工具对两边规范化后的中文都执行 `t2s`，额外输出 `t2s_cer`、`t2s_units` 和 `t2s_errors`。门槛始终比较未转换的主指标。字形统一可能掩盖同形异义问题，应保留两组结果。
- Whisper 自身可能误识别、补词或选错字形。默认保留繁简差异，不自动展开数字。需进入人工复核的样本包括术语、多音字、方言、混合语言及异常静音。即使零字错，报告中 `quality_approved` 仍为假。
