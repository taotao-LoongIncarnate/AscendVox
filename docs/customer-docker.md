# 在昇腾 910B3 宿主机上启动 Whisper

[English quick start and regional evaluation](quickstart-en.md)

拿到并核对同版启动器后，运行 `bash ascendvox.sh plan` 查看适合本机的入口。可直接执行 `bash ascendvox.sh transcribe /srv/models/whisper /srv/audio/call.wav`，用绝对路径传入本地模型和音频。选择直通或 Docker 后，程序按对应入口校验设备和文件。执行失败不会切换到另一方式。

若已单独取得并核对同版 `ascendvox.sh`，将它与 `DockerKit.tar` 放在同一私有目录。执行本包命令时可将下文的 `bash docker.sh` 换成 `bash ascendvox.sh docker`，首次运行自动解包。示例中的 `tools/` 和 `examples/` 仍指向解包目录。只拿到归档时，按下文手动解包并使用包内入口。

在 Linux ARM64 宿主机解压 Docker 交付包，进入同时包含 `docker.sh`、`docker/`、`RELEASE.json` 和 `SHA256SUMS` 的目录。镜像不带训练权重。准备一份本地完整模型，将下面的示例路径替换成你的绝对路径。

```bash
bash docker.sh up /srv/models/whisper-tiny.en
```

脚本会选择一张当前能确认空闲的物理卡，校验交付包，载入镜像，验证 CPU 接口，实际运行 NPU 自检，检查并注册模型，再启动服务。首次载入和编译可能需要几分钟。看到“服务就绪”、实际卡号、模型 ID 及两个本机地址后，即可使用。程序已在后台运行。

```bash
bash docker.sh status
curl --noproxy '*' -fsS http://127.0.0.1:18080/healthz
curl --noproxy '*' -fsS http://127.0.0.1:18081/healthz
```

两个回环端口共享同一套推理资源。以下示例发送一段 30 秒以内的英语语音。`sample.pcm` 应为 16 kHz、单声道、16 位有符号小端的原始 PCM，不含 WAV 文件头。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/transcribe \
  -H 'Content-Type: application/octet-stream' \
  -H 'X-Language: en' -H 'X-Request-Id: first-test' \
  --data-binary @/srv/audio/sample.pcm
```

核对返回的请求 ID、`ok`、`eos` 和文字。使用自己的语种和语料验证识别质量、时延及可持续并发。健康检查只表示服务已能接收请求。

使用注册模型时，建议把可信的完整模型 ID 存到 `ID`，在上述请求中加 `-H "X-Model-Id: $ID"`，并核对响应的 `model_id`。例如五语 NaijaVox 的尼日利亚皮钦语录音还需将 `X-Language` 改为 `pcm`。模型不符时，服务在排队前返回 HTTP 409。未提供模型 ID 时保留原有响应格式。

For registered models, set `ID` to the full trusted registration ID. Add `-H "X-Model-Id: $ID"` to the request and check the returned `model_id`. Use `X-Language: pcm` for Nigerian Pidgin on a matching five-language NaijaVox registration. An ID mismatch returns HTTP 409 before queueing. The header guards against selecting the wrong model. Keep the service on loopback.

## 离线转录单个文件 / Transcribe a local file offline

在 `ascendvox.sh` 所在目录运行。只需一张空闲卡，无需启动服务。已解包时可改用 `bash docker.sh transcribe`。请使用绝对路径，录音要放在模型、元数据、交付包和工作目录之外。

Run from the folder containing `ascendvox.sh` with one idle card. An unpacked DockerKit can use `bash docker.sh transcribe` directly. Keep the audio outside the model, metadata, kit and state directories. Use absolute paths.

```bash
bash ascendvox.sh docker transcribe /srv/models/whisper-small /srv/audio/call.wav \
  --language en --word-timestamps
```

默认转写原语种，开启声学 VAD 和上文提示，束宽为 1。省略 `--language` 可自动识别。`--languages en ha ig pcm yo` 仅用于支持这五种代码的模型注册，`--language` 选择本条输入语种。支持翻译的多语模型可用 `--task translate` 译成英语。还可用 `--no-vad`、`--beam-size 1` 到 `16`、`--timestamp-mode tokens`。单个文件内并行分段时使用 `--no-context --batch-size 4`，请复核上下文变化对识别的影响。

默认输出 JSON、SRT、VTT。用 `--subtitles none` 只保留 JSON，也可选 `srt` 或 `vtt`。成功时标准输出为一条 JSON 回执，`files` 包含宿主机绝对路径。回执还保存在本次私有 `transcript/receipt.json`，`audio_sha256` 针对录音文件原始字节。若段数为零，请核对录音，必要时试用 `--no-vad`。每次重新校验、登记并生成独立结果。请预留登记快照、输入副本与输出空间。

Omit `--language` for detection. Use `--task translate` for English translation with a model trained for that task. Defaults include acoustic VAD, previous text as context and beam size 1. Try `--no-vad`, `--beam-size 5`, or `--no-context --batch-size 4` for independent segments. Check accuracy after changing these options.

Each run verifies and registers the model, then transcribes a private copy of the selected file with networking off. Allow space for the snapshot, input copy and outputs. The command starts no service. Read the host paths for JSON, SRT and VTT from `files` in the JSON receipt on stdout or the private `transcript/receipt.json`. The receipt includes the original file digest and output digests. Use `--subtitles none` for JSON only. If there are zero segments, check the audio and try `--no-vad`.

## 1–4 秒短句服务（实验）

全量请求都是单条 1–4 秒录音，并且客户端能明确发送 `X-Language` 时，可以单独启动短窗服务。在占用同一张卡的旧服务排空后，换用以下命令。启动器默认使用分层取样 `graded`，启用 NPU DFT、288 行压缩编码图、向量解码图、每 4 步检查 EOS 和启动预热。默认批宽为 1，可用 `--batch-size 1` 到 `--batch-size 20` 明确指定。

```bash
bash docker.sh up /srv/models/whisper-tiny.en --short-window --batch-size 4
bash docker.sh status
```

发送单声道 16 kHz PCM16 的 16,000 至 64,000 个采样点。短窗不做自动截断。时长不确定或超出范围时，请用普通服务。压缩可能改变识别结果，请用独立录音检查错误率、空结果、重复、延迟及失败数。短窗服务就绪只确认启动参数和监听状态。

如果短窗解码一直重复，先比较普通模式和四条录音拟合。可选的 `--short-repeat-guard` 会在循环出现时暂时屏蔽当前请求的一个候选词元。它可能改变数字和真实复述，不能清除已经输出的重复。默认关闭，启用后可用 `status` 确认 `periodic_suffix_20_v1`。

短窗批宽在 2 至 20 时，`up` 可加 `--early-eos shadow` 观察提前完成的请求，或用 `--early-eos dispatch` 提前交付已排队至少 40 毫秒、在第 8 步已结束并有文字的行。只在同批其他行仍需解码时触发。默认关闭。`status` 会显示已启用的模式。提前交付后若本批后续发生故障，已返回的文字不能撤回，服务会停止接单。请在目标主机用自己的录音复测。

### 可选的四条录音拟合

默认拟合 288 个编码位置，`prepare-short` 可另加 `--short-frames 256` 做对照。两种校准文件都带有模型身份和独立的摘要。`up` 读取文件中的实际长度并核对就绪信息。分级方式仍使用 288 个编码位置。更换长度后应按语言分别验证准确率和时延。

在独占的空闲卡上运行 `prepare-short`，为同一注册模型生成一份校准文件。清单前四行的请求编号和录音内容必须分别互异，每条指定已注册的语种。支持上述 PCM 格式的 `.wav` 或 `.pcm`。音频可写绝对路径，或写相对清单目录的路径。若提供 `pcm_sha256`，填写不含文件头的 PCM 内容摘要。

```jsonl
{"request_id":"cal1","language":"en","path":"one.wav"}
{"request_id":"cal2","language":"en","path":"two.wav"}
{"request_id":"cal3","language":"en","path":"three.wav"}
{"request_id":"cal4","language":"en","path":"four.wav"}
```

```bash
bash docker.sh prepare-short /srv/models/whisper-tiny.en --manifest /srv/audio/cal.jsonl
# 把下方两个值分别替换为本次输出的文件绝对路径和可信摘要
PROFILE='/absolute/path/short-profile.json'
SHA256='replace-with-64-lowercase-hex-digits'
bash docker.sh up /srv/models/whisper-tiny.en --short-window \
  --short-profile "$PROFILE" --short-profile-sha256 "$SHA256"
```

`prepare-short` 与 `up` 各自核验镜像、设备和模型，并各保留一份注册快照。若模型需要 `--metadata` 或指定了 `--expect-id`，两次请使用相同参数。校准时只将前四条 PCM 和必要字段暂存于本次只读输入目录，命令返回时清理。校准成功后保存输出路径和摘要。拟合启动只复制通过摘要与模型 ID 检查的校准文件，不挂载原音频目录。可用 `status` 确认取样方式为 `position_fit4_v1`。切换模型后请重新校准，或省略这两个校准参数使用默认的 `graded_5_2_v1`。

## 首次部署前

- 宿主机需要 Bash、Python 3.10 或更新版本、Docker CLI 和可访问的本机 Docker 服务。宿主 Python 只用标准库。请使用可信的系统命令路径，并确保运行账户有加载本地镜像的权限。
- 需要与 CANN 8.5.1 兼容的昇腾驱动、可用的 `npu-smi info`、`/usr/local/Ascend/driver` 及 `/dev/davinciN`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 字符设备。引导脚本不会安装驱动、修改系统设置或调整 Docker 守护进程。
- 为解压后的镜像、每次启动的模型快照、编译卷和记录预留磁盘空间。每次 `up` 都有独立工作目录和 Docker 构建卷，旧模型与日志会保留。量化来源会还原为 FP16，需要按每参数 2 字节另计快照空间。
- 安装前用独立可信渠道提供的摘要核对 `sha256sum SHA256SUMS`。也可以将该 64 位小写十六进制值设置为 `ASCENDVOX_RELEASE_SHA256`，这样每次运行都会检查它。包内清单本身不能证明来源。请保留发布目录的原始内容，避免并发修改。

如果想把检查分开运行，可使用以下命令。直接运行 `up` 已覆盖这些检查。

| 命令 | 用途 |
| --- | --- |
| `bash docker.sh help` | 查看中文命令概要 |
| `bash docker.sh doctor` | 检查本机 Docker、入口文件、驱动、设备节点和逐卡占用，不启动容器 |
| `bash docker.sh verify` | 离线核对顶层清单、版本、Docker 清单及应用摘要，并运行原包的 `verify_release.py --deep` 检查镜像和解压层。可在无 Docker、无 NPU 的电脑执行 |
| `bash docker.sh verify --npu --card 1` | 深验后载入镜像，运行容器 CPU 检查和真实 910B3 FP16 矩阵乘法，不导入用户模型 |

镜像深验和原包 `verify_container.sh` 的容器 CPU 检查都会复核顶层清单绑定的 `docker/SHA256SUMS` 摘要。由于镜像加载可能耗时，脚本在 CPU 检查后重新核实指定卡空闲，再使用原包 `deploy.sh doctor --npu`。这一步要求容器只看到一张卡，设备名称匹配 910B3，并在逻辑设备 0 上对两个 32×32 的全一 FP16 矩阵做乘法。程序显式同步，核对输出设备、形状和精度，在 CPU 上逐一检查 1,024 个结果均为 32。脚本不触发在线下载。

## 指定模型、卡和端口

```bash
bash docker.sh up "/srv/models/我的 Whisper" --card 2 --ports 19080 19081
bash docker.sh status --card 2
bash docker.sh stop --card 2
```

`--card` 接受 `auto` 或物理编号 0 到 7。已导出的 `ASR_CARD` 会固定卡号，与命令行冲突时拒绝启动。自动模式选编号最小的合格卡，显式指定的卡不可用时直接报错。一个用户在同一版本启动多个服务时，请为每个服务指定不同的卡号和端口。`status` 和 `stop` 只有在唯一一份当前启动记录可识别时才能省略卡号。

引导脚本只接受本机标准 Docker Unix 套接字。遇到远程上下文、卡号重映射、特权容器或无法确定的设备分配会停止操作。候选卡需要逐卡显示 `910B3` 和 `OK`、芯片 0、AICore 利用率为 0、HBM 用量低于总量的五分之一，并明确显示该卡无运行进程。已有容器的设备映射和同名容器也会占用卡位。自检前和服务启动前会再次检查。空闲判断属于即时检查，不能替代集群调度或整卡独占配额。

启动使用本机 Docker 的默认运行时。若已有容器采用自定义运行时、虚拟卡或额外设备规则，脚本可能无法确认物理卡归属。请由管理员核实分配，不要为了通过预检而停用其他任务。本服务启动后会核对运行时名称、设备策略、驱动目录及 `npu-smi` 的只读挂载。通过 `status` 可以再次执行这些检查。

### 模型目录

- Hugging Face 示例目录含 `config.json`、`preprocessor_config.json`、`tokenizer.json`、`model.safetensors` 和配套的 `generation_config.json`。多分片模型需同时提供索引及全部分片。CTranslate2 目录通常含 `config.json`、`model.bin`、`tokenizer.json` 和 `vocabulary.json` 或 `vocabulary.txt`。
- 模型目录、外部元数据目录、工作目录和交付包必须相互独立。路径允许中文和空格，不能含链接、逗号、双引号或控制字符。先从可信来源准备普通本地文件，不要直接挂载带符号链接的 Hub 缓存。
- 使用单个文件时，其父目录会作为只读输入挂载，请只保留权重和配套文件。外部元数据必须与此权重的词表、结构和版本匹配。独立 LoRA 增量请先使用原版 `deploy.sh merge-adapter` 与已审核的基座合并。

默认注册模型词表中的全部可用语种。选定语种会改变模型 ID。若复用 Direct 五语注册 ID 或对应的短窗校准文件，请在 Docker 的 `prepare-short` 和 `up` 中使用同一份原始模型、元数据和相同的语种集合。以下示例限于带有对应语种标记的 NaijaVox-2.0 原始导出。

```bash
bash docker.sh up /srv/models/NaijaVox-2.0 --languages en ha ig pcm yo --expect-id "$ID"
```

以下命令使用原版 OpenAI 权重和相匹配的本地 HF 元数据。

```bash
bash docker.sh up /srv/checkpoints/tiny.en/tiny.en.pt \
  --metadata /srv/metadata/whisper-tiny.en --card 1
```

生产环境可在 `up` 时加 `--expect-id` 固定审核过的完整登记 ID。单文件还可加 `--expect-sha256` 核对原始权重文件。分片应先逐一核对可信摘要。注册容器只读挂载原模型和元数据。推理容器使用同一次注册生成的快照和固定 ID，原始输入目录不再挂给服务。支持导入低位权重并不代表运行中使用了同位宽的 NPU 算子。

## 记录、停机和恢复

默认工作目录是 `~/.local/state/ascendvox`。也可以在首次启动前设置 `ASCENDVOX_HOME` 为另一个绝对路径。该目录须由当前账户独占，权限为 `700`。以后查询或停机时使用相同账户、原包和同一个工作目录。

每次启动会打印本次记录目录。`verify.log`、`npu.log`、`probe.log`、`register.log` 和 `up.log` 分别记录容器检查、设备自检、模型探测、注册与启动。`owner.json` 位于容器外，记录本次容器 ID、镜像 ID、运行标记、卡号、端口和模型 ID。请将这些记录作为私有资料保留。

```bash
bash docker.sh stop --card 1
```

只有 `stop` 会主动停止已托管的服务。脚本核对版本、私有记录、完整容器 ID、`io.ascendvox.task=up` 标签、运行标记、设备映射、启动参数和数据挂载，只对核实后的完整容器 ID 发出停止请求，留出 180 秒退出时间。不会按 PID 或名称清理其他进程。原版启动器若在就绪前超时，会自行结束该次启动。默认就绪期限为 1200 秒，慢速宿主机可以在 `up` 前将 `ASR_READY_SECONDS` 设置为 1 到 99999 之间的整数。

| 情况 | 处理方式 |
| --- | --- |
| 版本或摘要不一致 | 停止使用当前副本，重新核对可信摘要并解压到新目录 |
| 无法确认空闲 | 检查宿主机 `npu-smi info`、卡号映射和 Docker 占用。等待调度释放或指定另一张确实空闲的卡 |
| 注册失败 | 查看 `probe.log` 和 `register.log`，核对导出是否完整、词表是否同源及磁盘空间是否足够 |
| 未就绪 | 先用 `status` 复查，查看 `up.log` 和本次 `state/` 下的容器启动日志。重启或回滚时上次的端口可能暂时仍被占用，等待端口释放或改用 `--ports` |
| 启动后设备策略、驱动挂载或监听检查失败 | 核对日志和卡号。只要服务身份仍能核实，可用原包 `bash docker.sh stop --card 1` 显式停机，将 1 换成实际卡号。停机不要求服务健康或卡空闲 |
| 启动记录缺失或身份不一致 | 不会接管或停止现有容器。核对原包、原账户、工作目录和卡号。若宿主机在写入回执前意外中断，请由部署管理员依据不可变容器 ID 和启动日志核验 |

升级时保留旧包、可信摘要、工作目录和模型。用新包先运行 `verify`。若有另一张空闲卡，可指定不同端口平行验证，再切换业务请求。若共用一张卡，请先用旧包显式停止旧服务。新包会使用单独的版本目录。Docker 的固定镜像标签可能随加载切换，服务身份按镜像 ID 核对。需要回滚时，用新包停止新服务，再从旧包目录按旧参数、原模型和旧登记 ID 重新执行 `up`。不要覆盖原包或清除旧构建卷。

含 `--preview-boost-ms` 的研究版 `up` 支持[短窗首段优先试验](customer-direct.md#短窗首段优先试验--first-preview-priority)。显式指定 `--short-window --batch-size 8 --preview-boost-ms 24` 后，仅对每句话的首次预览加 `X-First-Preview: 1`。核对 `status` 中的偏移。此功能默认关闭，尚未在 Docker 直连设备验证。
