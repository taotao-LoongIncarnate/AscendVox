# 在一张直通的昇腾 910B3 上运行 Whisper

[English quick start and regional evaluation](quickstart-en.md)

拿到并核对同版启动器后，运行 `bash ascendvox.sh plan` 查看适合本机的入口。可直接执行 `bash ascendvox.sh transcribe /srv/models/whisper /srv/audio/call.wav`，用绝对路径传入本地模型和音频。选择直通或 Docker 后，程序按对应入口校验设备和文件。执行失败不会切换到另一方式。

若已单独取得并核对同版 `ascendvox.sh`，将它与 `DirectKit.tar` 放在同一私有目录。执行本包命令时可将下文的 `bash start.sh` 换成 `bash ascendvox.sh direct`，首次运行自动解包。示例中的 `tools/` 和 `examples/` 仍指向解包目录。只拿到归档时，按下文手动解包并使用包内入口。

适用于没有 Docker 权限、已经映射单张空闲物理卡的 Linux ARM64 环境。需要 CPython 3.11（含 venv）、CANN 8.5.1、匹配的驱动、npu-smi 和工具链。内置的 ARM64 推理依赖无需联网。宿主机有多卡或要隔离多个用户时，见 [Docker 部署](customer-docker.md)。

安装、自检或串行基线刚退出时，驱动读数可能稍晚恢复。只在同一张健康卡仍忙时自动等待，最多再检查 5 次，间隔一秒。持续繁忙、读数不完整或映射变化都会退出。不会停止其他作业。

After setup or a serial baseline the driver can take a moment to settle. Direct rechecks the same healthy card up to five times at one-second intervals. It leaves other jobs running and stops on persistent load, incomplete readings or a changed card.

## 第一次使用

先从独立可信渠道核对下载归档的 SHA256，解压到新目录。进入包含 start.sh、avctl.py、RELEASE.json 和 SHA256SUMS 的目录。建议安装盘留出 5 GiB 以上，模型注册、录音和结果另计。请使用专属账号和私有目录。不要用管理员权限修复其他账号的目录。

```bash
umask 077
bash start.sh verify
bash start.sh demo
```

verify 仅查文件，不使用设备。demo 会检查本机、安装独立 Python 环境、在真卡上做 FP16 自检、注册包中的 Tiny.en，再用四条 Flite 合成英音运行离线识别和两个 HTTP 入口各四条识别。通过时输出单行 JSON，可见 `"ok": true`、`"offline": 4`、`"online": 8`、`model_id`、`wer`、样例 WAV 位置 `example` 和结果目录 `run`。演示仅能检查基本链路，评估自己的产品需使用有真实标注的独立录音。

运行进度写入标准错误。各次运行生成独立的本地私有目录。默认存放在 `~/.local/share/ascendvox`，可以在首条命令前设置下列变量。之后的每次使用，包括打开新终端时，均需选择同一目录。

| 变量 | 何时需要 |
| --- | --- |
| `ASCENDVOX_HOME` | 将安装、模型和日志放入用户独占目录，权限 700。使用发行目录以外的绝对路径，避免链接、冒号和换行 |
| `ASCENDVOX_PYTHON` | 系统有多个 Python 时，给出 CPython 3.11 的绝对路径，例如 `/usr/local/python3.11.14/bin/python3` |
| `ASCENDVOX_RELEASE_SHA256` | 从可信发行记录得到的本包顶层 SHA256SUMS 文件本身的 SHA256。用于每次启动校验，和下载归档的摘要不同 |

自动查找标准路径下的 CANN 环境脚本。安装位置不同的机器请在当前终端加载可信的 set_env.sh。以下命令重新核对安装并实际使用 NPU。需要先停止本目录正在运行的在线服务。

```bash
bash start.sh doctor
bash start.sh history
```

## 识别自己的录音

把下面的路径换成自己的。输入模型可用完整的本地 Whisper 导出目录。不要混用其他模型的词表或微调增量。散装权重可另给 `--metadata /srv/models/metadata`。注册器验证内容并生成稳定标识。含符号链接的路径请改用原始文件或可信的独立副本。

```bash
MODEL=/srv/models/whisper
AUDIO=/srv/audio/interview.wav
bash start.sh register --model "$MODEL"
bash start.sh transcribe --model "$MODEL" "$AUDIO" --word-timestamps
```

默认逐条贪心解码、自动语种、声学 VAD，同时写出 JSON、SRT 和 VTT，路径在 `files` 中。可按需传入 `--language zh`、`--beam-size 5`、`--no-vad` 或 `--subtitles none`。仅英文模型不支持中文。字词时间需抽样核验。需要更全面的参数请使用 `bash start.sh app -- transcribe --help`。Silero 模型和可选运行库不包含在内。

重复识别建议把 register 返回的 `registered`、`model_id` 记作 REG、ID，调用 `bash start.sh transcribe --registered "$REG" --expect-id "$ID" "$AUDIO"`。程序核验登记内容。加载其他权重需要重新评测，请按 [模型导入](whisper-import.md) 核对格式、词表和精度。量化导入时应核实实际执行精度。

从原版 faster-whisper 迁移时，建议先对齐输入音频、提示语种、解码参数和补齐方式。默认 `waveform` 先补齐波形。使用 `--feature-padding faster_whisper` 时，先求有效段的特征，再对特征补零。两者可能改变转录。以下例子明确关闭前段文本提示，让同一文件的独立分段可以拼批。语音较短或只有一段时可能没有收益。需要连续上下文时省略 `--batch-size` 与 `--no-context`。

```bash
bash start.sh transcribe --registered "$REG" --expect-id "$ID" "$AUDIO" \
  --language en --feature-padding faster_whisper --no-context --batch-size 4
```

多语模型可试 `--task translate` 翻译成英语。输入语言仍由 `--language` 指定或自动判断。需要模型预测段时间时，可选 `--timestamp-mode tokens`。请在真实口音、术语和长段音频上验证，单语和只做转写的微调模型不能据此获得翻译能力。

### 只注册指定语种 / Register selected languages

以本地 NaijaVox-2.0 完整导出为例，保留其自带词表。将 `MODEL` 设为导出目录，`SOURCE_SHA256` 设为从可信来源取得的单个原始权重文件的 SHA256。

Use the original NaijaVox-2.0 tokenizer. Set `MODEL` to the complete local export directory and `SOURCE_SHA256` to the trusted digest of its single original weight file.

```bash
bash start.sh register --model "$MODEL" --languages en ha ig pcm yo \
  --expect-sha256 "$SOURCE_SHA256"
```

`register --model` 和 `transcribe --model` 支持这两个可选参数。一次转录时请将录音路径放在 `--languages` 前面。省略 `--languages` 时启用词表的全部语种。改变语种集合会改变模型 ID。单文件摘要不覆盖词表、配置或分片集合。请另行校验这些文件。保存返回的 `registered` 和 `model_id` 为 `REG` 和 `ID`，之后按该 ID 复用。

Both options apply to `register --model` and `transcribe --model`. Put the audio path before `--languages`. Omitting `--languages` enables all available languages. A different language set produces a different model ID. Verify the tokenizer, configuration and any shards separately. Set `REG` and `ID` to the returned `registered` and `model_id` values for reuse.

```bash
bash start.sh transcribe --registered "$REG" --expect-id "$ID" "$AUDIO" --language pcm
```

已知语种时请显式传入，例如 `--language ig` 表示伊博语，`--language pcm` 表示尼日利亚皮钦语。文件转录时，只有省略该参数才会自动判断。空字符串会报错。在线 `request` 默认用英语，`short-pool` 需要逐条指定语种。两者都校验响应中的模型 ID，请配套使用同版客户端和服务。

For known speech, pass `--language ig` for Igbo or `--language pcm` for Nigerian Pidgin. Omit the option for automatic file detection. An empty value is invalid. The online `request` and `short-pool` clients verify the model ID on every response. Use the client and service from the same release. To require a specific registration before sending audio, run `bash start.sh request "$AUDIO" --language pcm --expect-id "$ID"` against a running service.

使用统一入口首次转录尼日利亚皮钦语时，可以直接在同一条命令中限定五个语种，并指定这条录音的语种。将下面两个路径替换为本地路径。模型必须含对应的五个语种词元。

```bash
bash ascendvox.sh transcribe /srv/models/naijavox /srv/audio/call.wav \
  --languages en ha ig pcm yo --language pcm --expect-sha256 "$SOURCE_SHA256"
```

## 离线导入已缓存的模型

已有 Hugging Face Hub 缓存时，可以先列出固定版本，再只从自己指定的缓存核验、导出。完整路径中使用普通目录，导出目标不要放进缓存或交付目录。已复制好的独立权重目录直接交给 register 即可。

```bash
bash start.sh app -- fetch --list
bash start.sh app -- fetch tiny.en --from-hub-cache "$HF_HUB_CACHE" --check
bash start.sh app -- fetch tiny.en --from-hub-cache "$HF_HUB_CACHE" --output "$MODEL"
bash start.sh register --model "$MODEL"
```

[导入说明](whisper-import.md) 中的 `python -B app/asr.py` 可换成 `bash start.sh app --` 执行本地处理命令。在线启动仍通过 up。此入口不开放 fetch --download。需要联网备货时，在独立的授权下载机使用验收包中的 app/asr.py 并按固定版本和文件摘要复核后转交。

## 批量处理与复用调优

将要识别的短音频按[清单格式](acceptance.md)整理为 `$JOBS`。每行写请求编号、语种和一条 16 kHz 单声道 PCM16 WAV 的路径。一次最多 30 秒指单条文件。长音频可用上面的 transcribe 或下文流式示例。先按可用内存自动选择批宽，无需准备标注。

```bash
bash start.sh batch --registered "$REG" --expect-id "$ID" --manifest "$JOBS"
```

返回值里的 `output` 指向按输入顺序排列的 JSONL，每行含 `request_id` 和 `text`。程序先在私有运行目录写入带音频摘要的清单，逐行核对结果编号、语种、采样数和实际 PCM 摘要。请保护原始路径和清单。检查 `count`、`batch_size`、`frontend` 和 `tuned`。本机结果含私有识别文本。命令失败时保留日志，中途生成的部分输出不能当作完整结果。

有独立数据后可以实测候选并验收。先准备调优清单 `$CAL`、与其音频无交集的验收清单 `$ORDER`、对应标注 `$LABELS` 以及不存在的输出目录 `$CHECK`，使用绝对路径。以下使用更全面的搜索，需独占设备，可能耗时数十分钟。完整选项和计分方法见[离线验收](acceptance.md)。

```bash
bash start.sh accept -- --device 910B3 --profile tune-extended --frontend npu-dft \
  --registered "$REG" --expect-id "$ID" --validation-manifest "$CAL" \
  --manifest "$ORDER" --references "$LABELS" --orders 3 --output "$CHECK"
```

退出 0 后，先核对验收范围、实测速度、逐条差异和质量。确认这批样本代表实际业务，再将下列摘要保存在受信的独立位置。

```bash
sha256sum "$CHECK/acceptance.json"
```

把刚才保管的摘要设为 `PIN`。保留验收目录的原始结构。在同机同版本上处理新清单时执行以下命令，无需重复调优或填写批宽、注意力内核和特征前端。

```bash
bash start.sh batch --registered "$REG" --expect-id "$ID" --manifest "$JOBS" \
  --acceptance "$CHECK/acceptance.json" --acceptance-sha256 "$PIN"
```

只接受同版本、同模型、同一执行环境下通过的 tune 或 tune-extended 回执。程序校验验收摘要、配对报告和原调优文件，再由推理引擎重新核验实际配置。摘要不符、型号或运行环境改变时会报错。请保留原始记录并重新验收。复用仅适用于离线整句识别，不能代替在线并发、长音频或新语种测试。

### 试验短窗批处理 / Experimental short-window batches

每条录音须为 1–4 秒（含两端，16,000 至 64,000 个采样），清单每行明确指定已注册的语种。不同录音可使用不同语种。用同一份清单先跑普通 batch，保留结果，再单独试用以下命令。不要同时传入验收复用参数。

```bash
bash start.sh batch --registered "$REG" --expect-id "$ID" --manifest "$JOBS" --short-window
```

短窗使用 910B3 FP16 eager、ND 布局、448 帧 npu-dft、288 位置 short-graph 和 vector-graph，每四步检查一次结束标记。默认每批最多 8 条，可用 `--short-batch-size 1` 到 `--short-batch-size 32` 调整离线批宽。尾批按实际条数运行。成功回执含 `short_window` 和 `physical_widths`。按默认值处理 11 条时会有一个 8 条批次和一个 3 条批次。此路径会改变识别结果，可能出现未结束的解码。请按实际模型和语种验证质量与速度。若失败或质量不达标，保留日志，去掉 `--short-window` 重跑普通 batch。超过 30 秒请用 transcribe。

Use 1–4 second recordings and specify a registered language per row. Languages may vary within a batch. This opt-in mode cannot reuse an acceptance receipt. Check `physical_widths` for the actual batches and compare speed and transcripts with a normal run. A missing end token fails the order. The offline width defaults to eight. Try `--short-batch-size 16` or any integer from 1 through 32. Remove both short options to rerun normally.

仅传 `--short-window` 时，启动器使用分级位置方案 `graded_5_2_v1`，不需要预先拟合。校准适合能提供业务录音并自行复核质量的用户。低层命令 `asr.py` 仍保留历史均匀位置布局，复现启动器时显式传入 `--short-positions graded` 或校准文件与摘要。

如果短语音一直重复直到解码上限，先比较普通路径和四条校准录音拟合的短窗。仍有问题时，可在短窗 `batch` 或 `up` 上额外试用 `--short-repeat-guard`。从第 20 个词元起每四步检查一次。命中连续重复时，只对当前请求在下一步屏蔽一个候选，仍须模型自行给出结束标记。它不会删除已生成的重复，可能改变真实复述、编号或数字。默认关闭。请单独抽听并比较，使用普通模式时一并去掉这个参数。

### 用自有录音选择离线配置

在已解压的 DirectKit 中运行下面的命令。先设置注册路径、可信模型 ID 和新输出目录 `OUT`。准备四条校准录音 `CAL`、不同说话人或场次的对照录音 `JOBS` 与逐条标注 `LABELS`。清单格式见下文，每行标注形如 `{"request_id":"ng1","reference":"Please call again.","group":"NG-English"}`。请保护标注和运行目录，分组名会出现在报告中。

```bash
bash start.sh tune-short \
  --registered "$REG" --expect-id "$ID" --calibration-manifest "$CAL" \
  --manifest "$JOBS" --references "$LABELS" --max-wer-increase-pp 0.5 --output "$OUT"
```

工具对比普通、分级短窗、拟合短窗各一次。相同 PCM 不能同时用于校准和对照。每组词错率相对普通配置最多增加 0.5 个百分点，可自行调整。缺失、失败或空输出使该候选退出选择，普通配置失效则不推荐。在 `report.json` 中查看建议和可复用命令。默认按就绪后完成该批的耗时排序，可能包含首次建图，持续吞吐需另测。每次都启动新进程时，可用 `--objective call` 比较完整调用耗时。仅处理一批数据且需要计入拟合时，用 `--objective first-use`。这三种指标均不含搜索其他方案的时间，完整搜索耗时在 `total_wall_s` 中。请另留独立语料确认最终质量，流式与在线负载需单独测试。

在选型命令中加入 `--widths 8 16 32` 可实测多个短窗批宽。工具只做一次拟合、一次普通对照。每种批宽分别测分级和拟合，按标注分组和每个语种检查词错率。宽度按定稿条数封顶并去重，取值 1 到 32。若只有十条定稿，上述命令会测 8、10 两个批宽。查看 `arms` 下的 `physical_widths` 核对尾批，`reuse_command` 可复用获选方案。卡上显存有限时从较小批宽开始。

如果服务需要随录随发，可给上述选型命令加 `--check-prefixes`。工具在每条定稿前插入所有更短的整秒音频。实时回放会把距结尾不超过 200 毫秒的预览并入定稿，因此离线对照有时会多测一条预览。3.4 秒录音会产生 1、2、3 秒三条预览，再加一条定稿。每种配置只提交一次混合清单。报告的词错率只按定稿计算，预览缺失或未结束会淘汰该配置，正常结束的空预览单独统计。报告中 `77-32000` 表示第 78 条前 32,000 个采样点。计时覆盖全部请求，复用命令只跑定稿。请另测线上并发和排队时延。

### 把调优结果用于下一批录音

`tune-short` 成功时返回 `report` 和 `report_sha256`。审核每个分组的质量后，将原始回执中的路径和摘要分别保存为 `REPORT` 和 `PIN`。保留校准文件和运行目录。给 `NEW` 指定另一份相同业务、语种和音频格式的清单。

```bash
bash start.sh batch --registered "$REG" --expect-id "$ID" \
  --manifest "$NEW" --tuning-report "$REPORT" --tuning-sha256 "$PIN"
```

程序按同一发行版和模型的已选方案执行，回执用 `tuning_choice` 标出选择。普通方案仍自动选宽，短窗方案沿用所选批宽和位置规则，尾批使用实际条数。短窗输入每条须为 1 至 4 秒。程序只读取配置字段，不执行报告中的命令文本。这个入口只用于离线任务。请勿混入手动短窗参数或 `--acceptance`。更换权重、发行版、设备或语音分布后请重新调优。

### 核对金额、日期和电话号码

在标注 JSONL 中，只给需要检查的录音添加 `critical_phrases`。以下两行是虚构示例。使用独立验证录音的真实标注，所有候选用同一份。标注留在本地，分组名避免包含个人信息。把批处理回执的 `output` 路径赋给 `OUTPUT`，标注路径赋给 `LABELS`。

```jsonl
{"request_id":"ng1","group":"Nigeria-English","reference":"Pay ₦1,250.50 on 13/06/2026.","critical_phrases":[["₦1,250.50","1250.50 naira"],"13/06/2026"]}
{"request_id":"gh1","group":"Ghana-English","reference":"Call +233 00 000 0000?","critical_phrases":[["+233 00 000 0000","+233000000000"]]}
```

```bash
bash start.sh score --references "$LABELS" --output "$OUTPUT"
```

每一项只计一次。可接受的不同写法放在同一个数组内，第一种必须在参考文本中依次出现。金额要带币种，电话要带前缀。评分器取按顺序、互不重叠的最大匹配数。只统一 Unicode NFC、大小写及空白，保留内部标点、正负号和前导零。末尾可跟句号或问号。即使 WER 为零，`₦1.250,50` 也无法命中示例金额。相邻数字可能有歧义，可标注完整片段或带上连接词。

逐组检查 `critical_phrases` 个标注项中命中和未覆盖的数量 `critical_matched`、`critical_missed`，再看 `critical_clips` 条有标注的录音中，全部命中的有几条 `critical_all_matched`。对应百分比分别为 `critical_recall_percent` 和 `critical_all_matched_percent`。缺失、失败或空结果的标注项全部计为未覆盖。有漏识、失败或空结果时评分器返回 1，输入错误时返回 2。无标注录音仍计入 WER 和 CER。候选需逐组对照，额外识别或相互矛盾的值还需人工复核。命中标注无法证明整笔业务正确。

`tune-short` 会沿用同一字段。只有全部命中才可入选。普通模式定稿完整但漏掉关键值时，仍可作为词错率对照。报告不打印标注的短语。

### 在同一进程中复测订单

默认只跑一单。若要在同一次加载后重复处理相同清单，在已解包的 DirectKit 内执行下面的第一条命令。第二条命令用于比较候选配置。沿用上文的注册信息、四条校准录音、独立对照清单与标注，输出目录必须是新的。

```bash
bash start.sh batch --registered "$REG" --expect-id "$ID" --manifest "$JOBS" \
  --short-window --short-batch-size 8 --repeat-orders 4

bash start.sh tune-short --registered "$REG" --expect-id "$ID" \
  --calibration-manifest "$CAL" --manifest "$JOBS" --references "$LABELS" \
  --widths 8 16 32 --objective steady --output "$HOME/short-steady-01"
```

普通和短窗 `batch` 均支持 `--repeat-orders 1` 到 `5`。多次时，`count` 是单次条数，`calls` 是合计条数，`output` 指向首单，`outputs` 列出每单文件。核对每单 PCM、完成状态、逐行时钟和实际尾批，要求输出文件与首单逐字节一致。物理批次按整个进程汇总。例如 11 条、批宽 8 连跑四单，`physical_widths` 应为 `{"8":4,"3":4}`。请为重复输出预留空间。

`--objective steady` 每个候选启动一个进程、跑四单，按第 2 至 4 单用时中位数 `steady_order_s` 从质量达标的候选中选择。任一单失败或结果变化都会淘汰该候选。普通对照失效时不推荐。定稿只评分一次，`--check-prefixes` 的前缀计入耗时。复用命令只提交一次定稿清单。

稳态调优默认在最快合格用时的 1% 范围内，优先选择定稿总词错数更少的方案。错词数相同则选用时更短的方案。其余目标默认严格按时间选择。报告列出时间最短的 `fastest`、实际选用的 `selected` 和容差 `quality_tie_percent`。使用 `--quality-tie-percent 0` 可关闭这项取舍。改变容差不会放宽任何质量限制。

在 `report.json` 中，`load_s` 是底层进程从启动到就绪的用时，`first_order_s` 是首单自身用时，可能包含首次建图。`first_output_including_fit_s` 从本次 Direct 调用开始计到首单文件写完，拟合配置另加一次拟合耗时。此时其余订单和最终验收可能尚未完成。`wall_s` 是整个四单调用耗时，`one_call_including_fit_s` 还计算一次适用的拟合，`total_wall_s` 为完整搜索耗时。只跑一单时请用 `--objective first-use`。重复同一批录音可能命中缓存，请另用新语料验证，在线容量需单独压测。

### Measure later orders in one process

For a one-off measurement, add `--repeat-orders 4` to an ordinary or short `direct batch` command. The default is one order. Values 2–5 repeat the same pinned inputs in one process. Repeats must reproduce the first output byte for byte, including PCM digests, text and tokens. The receipt lists all `outputs` and each `order_elapsed_s`. Read `count` per order and `calls` and `physical_widths` across all orders.

```bash
bash ascendvox.sh direct tune-short --registered "$REG" --expect-id "$ID" \
  --calibration-manifest "$TRAIN" --manifest "$VALID" --references "$LABELS" \
  --widths 8 16 32 --objective steady --output "$HOME/short-steady-01"
```

Each candidate runs four identical orders in a fresh process. `steady_order_s` ranks eligible candidates by the median of orders 2–4. Any failed or inconsistent repeat rules out that candidate. Finals count once for quality. Optional prefixes count toward timing. The reuse command submits finals once.

Steady tuning prefers fewer word errors on finals when eligible times are within 1% of the fastest. Equal error counts favor the shorter time. The report lists `fastest`, `selected` and `quality_tie_percent`. Use `--quality-tie-percent 0` to select strictly by time, the default for other objectives. Quality limits still apply.

Check `load_s` for native startup to readiness and `first_order_s` for order 1, which can include graph capture. `first_output_including_fit_s` measures Direct startup through the first output write plus one fit where needed. Final checks still follow. `wall_s` covers the full four-order invocation, `one_call_including_fit_s` adds any fit, and `total_wall_s` covers the entire search. Use `--objective first-use` for a single order. File caches can affect repeats. Check new audio separately and measure online capacity with a dedicated load test.

### 可选短窗校准 / Optional short-window calibration

默认拟合 288 个编码位置。若单卡主要处理 1 至 4 秒独立短句，可在 `prepare-short` 或 `tune-short` 上加 `--short-frames 256` 单独比较。只减少用于表示静音的内部位置，保留原短音频和两端位置。生成的 `whisper-c256-v1` 文件会在批处理和在线服务中自动选择匹配的注意力和缓存形状。复用时同时传文件和摘要，无需再次指定长度。无校准文件的分级路径仍为 288。完整窗口和专用 Large-v3 原生服务不受影响。

The fitted route defaults to 288 encoder positions. For an independent 256-position trial, add `--short-frames 256` to `prepare-short` or `tune-short`. The fitted profile and its hash select the matching encoder and decoder in later batch, service and benchmark runs. Test the same recordings with the ordinary route. Check each language before accepting the speed and accuracy trade-off.

直通版需要一张空闲卡。沿用注册结果 `REG`、`ID`，设置两份 JSONL 清单。用 `CAL` 校准，用独立的 `JOBS` 测试。每行包含 `request_id`、`language`、`path`，指定已注册的语种和 1–4 秒的 16 kHz 单声道 PCM16 WAV。默认只取前四行，录音内容必须互异，缺失或重复会直接报错。也可将 `--registered "$REG" --expect-id "$ID"` 替换为 `--model "$MODEL"` 导入本地权重。

Direct needs an idle card. Set `REG` and `ID` from registration, or replace the two registration arguments with `--model "$MODEL"` for local weights. Use separate JSONL manifests for calibration (`CAL`) and evaluation (`JOBS`). Each row needs `request_id`, a registered `language`, and the `path` to a 1–4 second mono 16 kHz PCM16 WAV. By default the first four calibration rows must contain distinct recordings.

**自动选样**。如果录音按时长、说话人或来源排序，可对 `prepare-short`、`tune-short` 或带 `--calibration-manifest` 的 `sweep_short.py` 加上 `--calibration-selection representative`。它在本机读取整份校准清单，去除逐样本相同和全零的音频，再从中选出声学特征较有代表性的四段。特征包括时长、音量、峰值、过零率、相对活跃比例和首尾低音量占比。它不读取转写内容。候选超过 256 个时，按 PCM 的 SHA256 排序取前 256 个，控制计算量。至少需要四个候选。回执或调优报告中的 `calibration_selection` 列出各阶段计数及所选四段的时长。

请把整份校准集和验收集分开，包括未选中的录音。自动选样无法保证某种口音一定入选，部署前仍应按语种和场景检查独立订单的词错率。继续使用已有校准清单的前四行时，无需增加参数。

**Automatic selection**. If the files are sorted by speaker, source or duration, try `--calibration-selection representative` with `prepare-short`, `tune-short` or `sweep_short.py --calibration-manifest …`. It reads the entire calibration order locally, ignores duplicate PCM and all-zero clips, and selects four recordings by duration, level, crest factor, zero crossings, activity and quiet margins. It needs at least four candidates and uses no transcripts. For large orders it compares the first 256 candidates sorted by PCM SHA256. The receipt or tuning report records counts and durations under `calibration_selection`. Keep **all** calibration recordings separate from evaluation. Check word errors by language and use case on new speech. The selector cannot guarantee accent coverage.

```bash
(
  set -eu
  model=(--registered "$REG" --expect-id "$ID")
  fit=$(bash start.sh prepare-short "${model[@]}" --manifest "$CAL")
  printf '%s\n' "$fit"
  profile=$(python3 -IBS -c 'import json,sys; print(json.load(sys.stdin)["short_profile"])' <<<"$fit")
  pin=$(python3 -IBS -c 'import json,sys; print(json.load(sys.stdin)["short_profile_sha256"])' <<<"$fit")
  short=(--short-window --short-profile "$profile" --short-profile-sha256 "$pin")
  bash start.sh batch "${model[@]}" --manifest "$JOBS" "${short[@]}"
  bash start.sh up "${model[@]}" "${short[@]}" --workers 2 --batch-size 4 --batch-wait-ms 1
  bash start.sh status
)
```

请单独保管输出的 `short_profile_sha256`，保留运行目录中的 `fit/short-profile.json`。换模型需重做校准。显存不足以启动两份模型时省略 `--workers 2`。保留 `--short-window` 并省略两个校准参数可使用默认短窗。短窗可能改变转录质量，请用独立测试集和普通模式对照。停机时使用同一版本、同一数据目录。

Keep `short_profile_sha256` separately from `fit/short-profile.json` in the run directory. Refit after changing models. Omit `--workers 2` to use one worker. Keep only `--short-window` for the default uncalibrated window. Compare accuracy on held-out speech against ordinary inference. Stop the service with the same release and data directory.

```bash
bash start.sh stop
```

### 试验单条加速

对单条定稿、同一模型常驻的工作量，可单独测 `--profile mask-graph --graph-batch-size 1 --frontend npu-dft`。先用上面的验收命令，把原 profile 和 frontend 换成这组参数，移除 `--validation-manifest`，使用新输出目录。该试验只针对通用 FP16 910B3 路径，可能改变结果或没有收益。需要逐字逐词元一致时加 `--strict`。手工配置不产生可供 batch 复用的自动选择文件。

确认证据满足业务要求后，按相同配置运行新订单。OUT 应指向不存在的新绝对路径。核对 `$OUT/summary.json` 的实际批宽、算子、结束标记和失败数，再使用 `$OUT/outputs/000.jsonl`。

```bash
bash start.sh app --frontend npu-dft -- offline --device 910B3 --engine eager \
  --registered "$REG" --expect-id "$ID" --manifest "$JOBS" --run "$OUT" \
  --batch-size 1 --encoder-attention fused-nd --decoder-mode mask-graph --eos-interval 4
```

## 启动和停止本地 HTTP 服务

```bash
bash start.sh up --demo
bash start.sh status
bash start.sh request --listener 0
bash start.sh request --listener 1
bash start.sh stop
```

以上命令使用包内英语样例。`request` 默认使用当前服务的模型，可选 `--expect-id` 在发送录音前确认是你指定的注册版本。接入自己的模型和音频时，使用已经注册的模型，或将 `--registered "$REG" --expect-id "$ID"` 换成 `--model "$MODEL"`。指定固定端口时，刚刚关闭的连接可能暂时阻止重绑。等待约一分钟或改为自动端口。两端口都只绑定本机回环地址，默认自动分配。调用方负责权限控制和敏感内容保护。请勿直接向公网开放。

```bash
bash start.sh up --registered "$REG" --expect-id "$ID" --ports 18080 18081
bash start.sh request /srv/audio/short.wav --language zh --listener 0 --expect-id "$ID"
bash start.sh status
bash start.sh stop
```

在线请求是单条定稿，输入为单声道、16 kHz、16 位 PCM WAV，最长 30 秒，需要模型支持请求语言。request 成功后在本机显示识别文本。两端口共用一个推理实例。服务默认批宽 1、等待拼批 0 毫秒、最多排队 48 行。可设置 `--batch-size`、`--batch-wait-ms` 和 `--queue-capacity`，或显式使用 `--fast` 启用设备前端、融合编码、预填充图和每四步检查结束。先用标注集检查精度、峰值内存和尾时延。不要把并发路数填入批宽。

### 只处理 1 至 4 秒短句

已知每条请求都是 1 至 4 秒语音时，可以使用实验短窗。先用标注录音做小批对照，结合模型自己的词表确认语种。`--fast` 与 `--short-window` 互斥。服务不截取长录音，也不缓存上一条请求。每个请求都是一段完整的 PCM。连续录音请用下文的流式接口。

```bash
bash start.sh up --registered "$REG" --expect-id "$ID" --short-window --batch-size 4 --batch-wait-ms 1
bash start.sh request /srv/audio/three-seconds.wav --language en
bash start.sh status
bash start.sh stop
```

启动和状态结果中 `short_window` 为 true 时，服务使用 288 位置短窗。若输入较长或质量不佳，正常停止后不带此参数启动普通服务。短句压力测试参考[短句前缀回放](whisper-prefix.md)。

### 单卡双进程 / Two workers on one 910B3

使用直通版的同一份注册模型和一张独占空闲卡。两个进程各自加载模型、缓存和图，先确认内存与显存充足。默认仍为一个进程。双进程只用自动端口，批宽、拼批等待和队列容量分别作用于每个进程。

For Direct, reserve an idle card and enough memory for two copies of the model, caches and graphs. The default is one worker. Two workers use automatic loopback ports. Batching and queue limits apply per worker. This example requires 1–4 seconds of English speech in a mono 16 kHz PCM16 WAV.

```bash
bash start.sh up --registered "$REG" --expect-id "$ID" \
  --workers 2 --short-window --batch-size 4 --batch-wait-ms 1 --queue-capacity 48
bash start.sh status
bash start.sh request "$AUDIO" --listener 3 --language en
bash start.sh stop
```

双进程启动后，使用[短句并发客户端](customer-pool.md)读取文件或标准输入中的 JSONL 清单。该示例按当前客户端的活跃连接数分流，并支持按顺序返回每个会话的前缀与定稿。

保存 `up` 返回的主目录 `run` 和两份服务目录 `runs`。全部四个监听端口通过检查后才会就绪。按返回顺序，0、1 属于第一个进程，2、3 属于第二个。调用方负责分流。短窗可能改变转录，普通服务请去掉 `--short-window`。示例参数需要用自己的录音验证，240 路只是一次施加的测试负载。

Keep `run` and both `runs` paths. All four listeners must pass health checks. Route requests yourself, using listeners 0 and 1 for the first worker and 2 and 3 for the second. Omit `--short-window` for ordinary audio. Recheck quality and load on your data. The 240-channel experiment does not establish a capacity guarantee.

若任一侧退出或健康检查失败，停止发单，用原版本和原数据目录执行 `stop`，让仍在运行的进程排空。若提示缺退出回执，两进程都已消失且卡空闲后，使用 `bash start.sh recover --run "$RUN"`，其中 `RUN` 是原来的主目录 `run`。这只隔离遗留记录。启动器在发布前被强制终止时可能没有完整记录，请保留刚打印的运行目录、两份日志和各自的 `ready.json`，由管理员核对实例归属和设备状态。不要按 PID 清理或接管其他服务。

If one worker fails, stop sending requests and run `stop` with the original release and data directory. It also drains the surviving worker. For a missing exit receipt, use `bash start.sh recover --run "$RUN"` with the original primary `run` path only after both processes are gone and the card is idle. Recovery archives records. A hard kill during startup may prevent publication of ownership records. Keep the printed run directory, both logs and readiness files for an administrator to check. Never kill by PID or take over another service.

## 一条命令测短句并发

在空闲卡上开始，**无需预先启动服务**。沿用注册目录 `REG` 和模型编号 `ID`。清单 `JOBS` 中每条是 2–4 秒、16 kHz 单声道 PCM16 WAV，编号和音频均不重复，并指定已注册的语种。标注 `LABELS` 按相同编号提供 `request_id` 和 `reference`。省略 `--references` 时只对照串行输出，不计算参考词错率。

```bash
bash start.sh benchmark-short --registered "$REG" --expect-id "$ID" \
  --manifest "$JOBS" --references "$LABELS" --lanes 8 --seconds 30
```

这会在本机生成同配置的单条串行对照，再启动本轮独占的短句服务、回放语音、排空并从事件复核时钟和计数。默认分级位置，拼批等待 1 毫秒，队列 48 条。可加与 `up` 相同的两个拟合参数，也可以单独试用 `--short-repeat-guard`。输入清单、串行文字和日志都在本机，保护好运行目录。在线回复不保留原文，按语种和全部定稿汇总差异。关键值核对请另用 `score`。

每个进程有两个端口。路数须在端口之间均分，默认每端口最多 64 路。时长从 30 到 1800 秒，按 30 秒递增。先确认单进程、小负载下的质量与资源。显存够两份权重及缓存时，可把上例的负载选项换成 `--workers 2 --batch-size 8 --lanes 144 --seconds 300 --seed 1217`，这是一个实验负载。实际容量取决于模型、输入分布和设备。

查看 `run` 下的 `benchmark.json`。各路连续发言，首响从第一秒录音可用起算，定稿从末帧可用起算。客户端、排队和推理均计时。首个有效回复和首个非空回复分别统计。每 30 秒的左右两侧与物理端口时间窗通过情况见 `window_targets_met`，逐路结果见 `per_lane`。退出 0 要求无请求失败、各时间窗通过、每路首响和首个非空回复的 P95 均不超过 120 毫秒、定稿 P95 不超过 200 毫秒。退出 1 表示完成测量但未达标，退出 2 表示运行或复核失败。P95 通过仍可能有单次超限。短测、词错率或一个负载点都不能证明最高稳定并发。详见[前缀回放](whisper-prefix.md)。

在迁移带长静音的电话录音时，可用[词时间示例](customer-migration.md)核对每个片段的时间和词数。

### 双进程短窗连接上限 · Two short-window workers

默认每端口 64 条业务连接。双进程短窗可显式选 128、192 或 256。每端口另有 4 个健康检查等控制连接槽，所有客户进程的业务连接合计仍须遵守每端口上限。队列和批宽不随连接数扩大。先在空闲卡上从小负载开始，确认质量与资源后再增加路数。

Each port defaults to 64 sessions. Two short-window workers can opt into 128, 192 or 256 per port. Stay within the combined cap across clients and leave four extra slots per port for control traffic. Increasing the connection cap leaves batch size and queue depth unchanged. Start small on an idle card.

```bash
bash start.sh benchmark-short --registered "$REG" --expect-id "$ID" \
  --manifest "$JOBS" --references "$LABELS" --workers 2 --connections-per-port 128 \
  --batch-size 4 --batch-wait-ms 1 --queue-capacity 48 --lanes 384 --seconds 120
```

```bash
bash start.sh up --registered "$REG" --expect-id "$ID" --workers 2 --short-window \
  --connections-per-port 128 --batch-size 4 --batch-wait-ms 1 --queue-capacity 48
bash start.sh status
bash start.sh short-pool --expect-id "$ID" --manifest "$JOBS" --connections-per-port 128 --jobs 8
bash start.sh stop
```

`--lanes` 控制独立语音时钟。查看 `benchmark.json` 中的 `all_on_time`、`failed`、`serial_mismatch` 和质量指标。`short-pool` 尽快提交，`--jobs` 限制同时处理的录音数。下面给出双进程短窗的连接配置示例。连接上限不代表能稳定服务的路数。

`--lanes` sets the number of independently timed speakers. Review `all_on_time`, `failed`, `serial_mismatch` and quality in `benchmark.json`. The pool sends as fast as possible and `--jobs` caps simultaneous clips. The examples below describe socket counts. Validate sustained load on your own audio.

| `--lanes` | `--connections-per-port` | 每端口实连 / Sessions per port | `driver` (soft nofile 1024) |
|---:|---:|---:|---|
| 512 | 128 | 128 | `threads` |
| 768 | 192 | 192 | `threads` |
| 896 | 256 | 224 | `threads` |
| 1024 | 256 | 256 | `dual-threads` |

**资源预算 · Resource limits**

192 和 256 档会检查每个服务进程预热后的文件描述符余量。1024 路及单客户进程余量不足时，压测工具启用两个回放进程，各负责一个服务的两个端口。两边握手完成后共用一次起跑时刻和同一张全局排程表。查看 `benchmark.json` 的 `driver`，双回放时 `replay/summary.json` 另有 `client_processes`。保留原始截止时间与逐路审核。系统限制不会被修改。

At the 192 and 256 settings the launcher checks open file headroom after each worker warms up. The benchmark uses two replay processes at 1024 lanes or when a single client lacks file descriptors. They share one global schedule, one start after all handshakes, and the original deadlines. See `driver` in `benchmark.json` and the dual client's `client_processes` in `replay/summary.json`. Host limits stay unchanged.

192、256 两档的独立服务进程在预热后、监听前执行一次 Python 全量垃圾回收，再冻结已有对象。后续请求创建的对象仍按正常阈值回收。检查每个服务进程的 `ready.json` 中 `startup_gc`，其中 `state=frozen` 表示已生效。已有冻结、外部禁用回收或非主线程时保留原状态，服务退出时只撤销本进程自己设置的冻结。此设置会增加启动开销，容量验证时还应检查长时间运行的内存峰值。

At 192 or 256 connections per port, a dedicated worker collects cyclic garbage after warmup, then freezes existing objects before opening the listeners. New objects are still collected normally. Inspect `startup_gc` in the worker’s `ready.json` for the state, object count and startup cost. The worker leaves a pre-existing freeze or disabled collector alone and skips this step outside the main thread. Check peak memory under sustained traffic.

同容器中，每路在客户端与服务端各需一个线程，还要给监听器、主线程和 CANN 预留空间。1024 路时 `pids.max=2048` 仍不足。请检查 CPU、内存及所有上级任务配额，不足时降低路数。服务仅绑定回环地址，客户进程须位于同一网络命名空间。压测时长越长，保存时钟和定稿所需的内存越多。

Budget two threads per lane plus listeners, main threads and CANN tasks. A shared `pids.max=2048` is too low for 1024 lanes. Check CPU, memory and parent task quotas before raising load. Longer replays require more memory. Clients must share the service's loopback network namespace.

### 让先解码结束的请求先返回

在短窗服务或短句压测中，指定 `--batch-size` 为 2 到 20。默认整批校验后统一回复。可加 `--early-eos shadow` 观察能提前完成的请求，或用 `--early-eos dispatch` 实际提前回复。仅处理同批有多条、取批前已排队至少 40 毫秒、第 8 步已读到结束标记、返回文字非空且仍有其他行在解码的情况。各句的解码预算不变。该选项只改变完成通知和计时，不提前复用同一行的缓存。

以下示例需要能同时装入两份模型和图缓存。沿用上面的变量。要和整批返回作对照，去掉最后一个选项和它的值，保持其余参数不变。切换到服务时，给 `up --short-window` 传相同的批宽、拼批等待、工作进程和实验选项。

```bash
bash start.sh benchmark-short --registered "$REG" --expect-id "$ID" \
  --manifest "$JOBS" --references "$LABELS" --workers 2 --batch-size 8 \
  --lanes 144 --seconds 300 --seed 1217 --batch-wait-ms 1 \
  --short-repeat-guard --early-eos dispatch
```

压测回执的 `early_eos` 包含模式、复核结果和汇总计数。`early_sent` 统计交给请求处理线程的结果，实际 HTTP 成功数请看客户端统计。`early_lead_ns` 是这些候选提前完成的累计时间，包含观察模式，不能当作整卡省下的时间。提前交付后仍会比对批末结果，后续故障不会撤回已交付的回复。若复核失败，服务停止接单，排空并保留故障记录。每次识别使用独立请求编号，核对返回值及排空记录。

## 用实测结果选择短句服务配置 · Choose a short-window service configuration

把两次或更多 `direct benchmark-short` 输出的 `run` 目录保存在本机，按输入顺序编号。下例将可接受词错率设为 8%，请根据业务调整。分析只读，无需设备。也可以传入一次运行查看是否满足要求。

Save the local `run` directory from each `direct benchmark-short` result. Inputs are numbered in argument order. Choose your own word error rate (WER) budget. The example uses 8%. Review runs offline, with no device required. A single run works too.

```bash
bash ascendvox.sh direct recommend-short --max-wer 8 "$RUN_A" "$RUN_B/benchmark.json"
```

- 省略 `--max-wer` 只查看结果。加 `--max-wer-rise-pp 0.5` 可同时限制相对同配置单条串行对照的 WER 增幅。加 `--all-on-time` 要求每路全程准时。加 `--json` 导出汇总。
- Omit `--max-wer` for a report only. Add `--max-wer-rise-pp 0.5` to also cap the increase over the matched serial run at 0.5 percentage points. Use `--all-on-time` for strict timing on every stream and `--json` for aggregate JSON.

### 首次采集 · Collect runs

直通版需一张空闲卡。使用注册返回的目录 `REG` 和编号 `ID`。测试清单 `JOBS` 每行给出 `request_id`、`language` 和 `path`，使用不同的 2–4 秒、16 kHz 单声道 PCM16 WAV。标注清单 `LABELS` 按相同编号逐行提供 `request_id` 和 `reference`。两份均为 JSONL，测试录音与校准录音分开。下例依次测试两个负载和两种批宽，保留超线结果。

Use an idle card for Direct collection. Set `REG` and `ID` from registration. Each `JOBS` JSONL row needs a unique `request_id`, a registered `language` and a `path` to a distinct 2–4 s mono 16 kHz PCM16 WAV. Supply one `request_id` and `reference` per clip in the `LABELS` JSONL file. Keep test audio separate from calibration. This Bash example retains missed targets for comparison.

```bash
(
set -eu
umask 077
runs=()
for lanes in 16 32; do
  for width in 4 8; do
    rc=0
    result=$(bash ascendvox.sh direct benchmark-short \
      --registered "$REG" --expect-id "$ID" --manifest "$JOBS" --references "$LABELS" \
      --lanes "$lanes" --workers 1 --batch-size "$width" --batch-wait-ms 1 \
      --queue-capacity 48 --seconds 120 --seed 1217) || rc=$?
    if (( rc > 1 )); then exit "$rc"; fi
    run=$(python3 -IBS -c 'import json,sys; print(json.load(sys.stdin)["run"])' <<<"$result")
    runs+=("$run")
  done
done
bash ascendvox.sh direct recommend-short --max-wer 8 "${runs[@]}"
)
```

### 如何选择 · Read the result

建议测试前选好两个回放种子，同一档位与时长各跑一次并保留所有记录。下面的 8% 是示例词错率预算。用实际客户语料确定预算。

Choose two replay seeds before measuring. Repeat each load at the same duration and keep all runs. Replace the example 8% WER limit with a budget for your recordings.

```bash
bash ascendvox.sh direct recommend-short --max-wer 8 --require-seeds 2027,3141 "$RUN_2027" "$RUN_3141"
```

`--require-seeds` 要求同组同档、同参数和相同客户端模式覆盖指定种子。额外输入的重复也必须通过。单次最高档只作参考，缺少指定种子时不推荐该档。低档缺复测不等于已观测到失败。不同测试时长分开报告。

With `--require-seeds`, every named seed must be present at the same load, settings and client mode in a group. All supplied repeats must pass, including extra seeds. A single-run high is informational. A missing seed rules out that load without counting as a lower-load failure. Durations stay separate.

按模型、运行时和回放代码、录音顺序与标注、串行对照、时长和种子分组。组内查看 `Suggested` 及对应输入编号。最高实测时延档可能因质量超线而不获推荐。同档同配置的重复必须都通过，较低负载有失败也会阻止上调。同档优先全准时，再比较最差 P95 占时限的比例。满批率、队列峰值和排队 P95 可帮助解释差异。

Groups match model, runtime and replay code, ordered recordings and labels, serial reference, duration and seed. Look for `Suggested` and its input numbers. Quality can rule out the highest load meeting latency targets. Every repeat of the same setting at that load must pass. A lower-load failure also blocks promotion for that setting. Ties favor all-on-time results, then lower worst P95 relative to its limit. Inspect full batches, queue peak and queue P95 for clues.

| 指标 · Metric | 约束 · Requirement |
| --- | --- |
| P95 | 每路首响及首次有字 ≤120 ms，定稿 ≤200 ms。两侧及每个物理端口的每个 30 秒窗均验首响和定稿，零请求失败。Each stream must meet 120 ms for first response and first visible text, 200 ms for final. Every 30 s window on both sides and each port must meet first and final targets. No request failures. |
| All on time | 还要求每条首响和定稿准时，无空首响、过期预览或拖到下一时点才发单。Every first response and final meets its deadline, with no blank first reply, expired preview or send at or after the next due time. |
| WER | 每条录音先对重复结果的错词数取平均，再合计并除以参考总词数。缺标注、缺录音覆盖、缺定稿或任一路任一时序指标少于 20 次观测，均只报告。Average errors across repeats of each clip, sum and divide by total reference words. Missing labels, clips or finals, or fewer than 20 observations on any stream metric, prevent a suggestion. |

仅显示 `up` 模板。按所选输入使用原版本、原注册模型和同一拟合文件及摘要（如适用）。实测路数由客户端控制。更换负载、环境或版本请复测，短测不能保证长期容量。

The tool prints an `up` template for manual use. Match the selected build, registered model and fitted profile with its digest if applicable. Control stream count on the client. Retest on workload, environment or build changes. Short runs cannot establish sustained capacity.

保留本机原目录。工具只核对下列固定汇总文件，双进程还需 `live-2/ready.json`。不会打开标注、音频或逐条事件。请保护原目录中的输入、日志和文字。

Keep the original runs private. The tool cross-checks the local files below, plus `live-2/ready.json` for two workers. It relies on the original audit and reads no label files, audio or raw events.

```text
benchmark.json     audit.json
replay/plan.json   replay/summary.json
batch/summary.json live/ready.json
```

退出码 · Exit status — `0` 报告完成或各组均有建议 / report only or all groups have suggestions, `1` 至少一组无合格配置 / at least one group has no qualifying setting, `2` 参数或证据不完整 / invalid arguments or incomplete evidence.

## 试用流式识别

将 `$AUDIO` 指向一条英语录音，使用支持英语的 `$REG` 和完整模型编号 `$ID`。以下命令按 100 毫秒分块读取本地音频，不模拟真实采集等待。默认只显示统计。

```bash
bash start.sh python -- "$PWD/examples/stream_once.py" --device npu \
  --registered "$REG" --expect-id "$ID" --audio "$AUDIO" --language en --preview
```

需要在本机查看文字时加 `--show-text`。把每个更新的 `append` 追加一次，用 `replace_preview` 整体覆盖上一条预览。可修改的预览只用于显示，落盘字幕使用定稿。详见[流式例子和无卡检查](customer-stream.md)。

## 个性化验收

```bash
bash start.sh accept -- --check
bash start.sh accept -- --help
bash start.sh online-check -- --help
bash start.sh app -- help-registered
```

按 [离线验收](acceptance.md) 准备本地权重、校准清单、独立验收清单和标注。将其中调用 `python -IB tools/accept_whisper.py` 的前缀换成 `bash start.sh accept --`，保留后续参数。用绝对路径，结果目录必须是新目录。在线测试见 [并发验收](online-release.md)，改用 `bash start.sh online-check --`。命令使用同一套安装和独占锁。无卡复核可解开单独的验收包运行其中的标准库命令。

`bash start.sh python -- /srv/scripts/client.py` 使用独立解释器与打包的应用模块运行本机脚本，接口见 [Python 使用说明](python-whisper.md)。入口禁用脚本目录的隐式导入，防止同名文件遮蔽框架。若需要同目录的辅助模块，请显式导入可信目录，并避免使用与框架和依赖相同的包名。请只运行自己信任的脚本，调用者提供的程序拥有当前账号的权限。

## 维护和排查

- **启动失败**。核对 stderr 指出的 run 目录和本机 .err、.log 文件。日志可能含转写内容、标注或本机路径，请勿直接外发。校验失败时从可信来源获取原包。权限不符时选用当前账号新建的空目录。
- **无法确认设备空闲**。先查 status 和 npu-smi info。驱动需能显示单张健康的卡、零 AICore 占用、显存占用低于 20% 和无运行进程。设备刚释放时稍后重试。工具不会强制结束其他进程。
- **运行中断**。stop 只向核验过身份的本次服务目录写入 STOP，让请求排空。若服务进程已消失且缺失退出回执，先检查设备与上次日志，再用 `bash start.sh recover --run "$LAST_RUN"` 指定上次 up 返回的完整 run 路径。仅在原 PID 不存在且设备空闲时隔离旧指针，保留旧记录。身份不明时拒绝接管。PID 被复用时可在确认设备空闲后改用独立的新 HOME。
- **解释器或 CANN 更新**。停止服务，使用 `bash start.sh install --fresh`，保留旧安装，只有新环境通过自检才登记。多次安装会增加磁盘占用。
- **升级和回退**。保留原包、模型 ID 和原 ASCENDVOX_HOME，先用原入口停止旧服务。把新版解开到另一目录，指定新的 ASCENDVOX_HOME，完成 demo 和自有数据验收。回退时先停止新服务，再恢复旧目录、原解释器和原始摘要，运行原版 doctor 并用固定模型 ID 启动。工具不自动清理模型和历史结果。

## 短窗首段优先试验 / First-preview priority

仅用于帮助中列出 `--preview-boost-ms` 的研究构建。RC3 固定包不含此选项。使用 `up --short-window` 或 `benchmark-short`，批宽取 2 到 20。省略该选项时按到达顺序取批。

只在可信接入层知道哪个请求是每句话的首次预览时使用。例如同时在服务与压测端指定 `--preview-boost-ms 24`。应用仅在首次预览加 HTTP 头 `X-First-Preview: 1`，后续更新和终稿不带此头。短句压测会按同一规则标记。服务未开启该选项时不要发送此头。

An optional 1–24 ms ordering offset applies to an explicitly marked first preview while the queue exceeds one batch. No extra wait is inserted. A displaced request in the original FIFO batch is protected on the next claim. A delayed final can therefore cost another batch, even when the configured offset is small. Keep the gateway in control of this header. Compare first visibility, final latency, word error and the number of expired previews under real load before enabling. Review `first_previews` and `first_promotions` in the drained benchmark receipt. Omit the flag and the header to go back to FIFO.
