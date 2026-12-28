# CosyVoice 2 U-Net 的 NVIDIA Triton 对照

[研究工具](../tools/cv2_triton.py)从同机、已核验的 Triton 实例采集流式和非流式 gRPC 结果，复用 [HTTP 评测](tts-evaluation.md)与[原生 SDK 对照](cosyvoice2-reference.md)的语料摘要、播放模拟、吞吐和波形检查。离线比较仅需本地 JSON 及可选的 WAV。实机采集与模拟测试分别标为 `loopback_grpc` 和 `simulation`，不允许混算。

## 准备工作

1. 目标是 [CosyVoice 固定提交 06becc8 的 TensorRT-LLM 与 U-Net 服务](https://github.com/QwenAudio/CosyVoice/tree/06becc8476ae40d1cb9afe8143e7311e650a301c/runtime/triton_trtllm)。`--upstream` 给出干净的源码根目录。工具只核对 `model_repo` 下 4 个 Python 后端及 5 份配置模板的 SHA-256。服务应从独立的部署目录启动，保留模板原样。此工具不会下载、编译、启动或改写服务。
2. 仅使用受信任的自有本地部署，确认回环端口无代理转发，明确获准处理测试文本和音色。[上游脚本](https://github.com/QwenAudio/CosyVoice/blob/06becc8476ae40d1cb9afe8143e7311e650a301c/runtime/triton_trtllm/run.sh)使用转换版 `yuekai/cosyvoice2_llm`、`iic/CosyVoice2-0.5B` 和第三方说话人表。即便逐请求发送录音，[模型初始化](https://github.com/QwenAudio/CosyVoice/blob/06becc8476ae40d1cb9afe8143e7311e650a301c/runtime/triton_trtllm/model_repo/cosyvoice2/1/model.py#L83-L87)也以 `weights_only=False` 加载 `spk2info.pt`。只加载来源、内容与授权均已独立核验的资产，避免直接执行下载脚本。
3. 分别封存实际权重清单与部署清单。前者包含 LLM 转换权重、分词器、Flow、HiFT、语音分词和说话人模型。后者包含容器、引擎、精度、客户端和服务端版本、实例数、动态批配置和驱动。将两份清单的 64 位小写十六进制 SHA-256 及公开 GPU 型号、部署总卡数传给命令。参考构建使用 BF16 语言模型与 FP16 U-Net 估计器。部署声明不构成实测精度、模型同源、硬件身份或功耗证明。
4. 使用 Linux、Python 3.11 或更新版本。采集环境需 NumPy 和支持 `channel_args`、`stream_timeout`、`enable_empty_final_response`、`stop_stream(cancel_requests=...)` 的匹配版 `tritonclient[grpc]`。比较与基础单测用标准库即可。工具只接受显式的 `127.0.0.1:端口` 或 `[::1]:端口`，禁用 gRPC HTTP 代理和自动重试。没有默认目的地址、远程地址或身份凭据参数。
5. 将语料和报告放在仓库外的私有目录。每行使用一个预先规范化的零样本短句，显式指定整数种子 42、音色名和布尔 `stream`，语速固定 1。与 SDK 配对时每行限制在 80 个 Qwen 词元内，先用原生工具核验。Triton 端无法直接读取词元序列。每份 JSONL 只允许一种输出模式。

```json
{"text":"今天的风很轻。","voice":"001","seed":42,"stream":true}
```

## 两种提示条件

- `--cache-001-sha256` 声明已预装音色表文件的实际摘要。服务固定选择 `001`，客户端只发送目标文本，拒绝其他音色名。先自行核对该条目与配对录音的对应关系。
- `--voices` 读取与 SDK 同结构的清单。路径须在清单目录内，录音要求单声道 16 kHz PCM16 WAV，时长 0.1 至 30 秒。仅在同时指定 `--allow-prompt-upload` 时，每次请求发送该条目对应的录音、有效长度、转写及目标文本。客户端按实际长度转 FP32，不额外补齐静音。请求耗时包含发送录音和服务端提示处理。与缓存模式分别报告。

本地的 `voices.json` 可使用以下结构。

```json
{"001":{"prompt_wav":"authorized.wav","prompt_text":"已许可录音的实际转写。"}}
```

## 采集

以下命令在 AscendVox 源码根目录执行。示例变量代表前述本机路径、公开设备信息及已核验的摘要。输出文件和音频目录须为新路径，父目录需已存在。以下两个服务配置应分轮准备，工具不会切换服务。

```sh
# 已注册提示，流式服务。顶层模型与 TensorRT-LLM 均开启 decoupled
python -I -B tools/cv2_triton.py collect "$WORK/online.jsonl" \
    --server 127.0.0.1:8001 --upstream "$COSYVOICE" \
    --weights-sha256 "$WEIGHTS_SHA256" --build-sha256 "$STREAM_BUILD_SHA256" \
    --gpu "$GPU" --cards 1 --cache-001-sha256 "$SPEAKERS_SHA256" \
    --concurrency 1 --warmup 4 --repeat 5 --buffer-ms 120 \
    --output "$WORK/triton-stream.json"

# 逐请求发送已授权提示，非流式服务。两个模型均关闭 decoupled，语料逐行 stream=false
python -I -B tools/cv2_triton.py collect "$WORK/offline.jsonl" \
    --server 127.0.0.1:8001 --upstream "$COSYVOICE" \
    --weights-sha256 "$WEIGHTS_SHA256" --build-sha256 "$OFFLINE_BUILD_SHA256" \
    --gpu "$GPU" --cards 1 --voices "$WORK/voices.json" --allow-prompt-upload \
    --concurrency 1 --warmup 4 --repeat 5 --buffer-ms 120 \
    --output "$WORK/triton-offline.json"
```

- 先核对 `cosyvoice2`、`tensorrt_llm`、`token2wav`，发送录音时再核对 `audio_tokenizer` 和 `speaker_embedding`。要求版本 1、匹配的后端、张量接口及事务模式，LLM 关闭 KV 跨请求复用且只返回新生成的词元。测后复查公开设置。缺失或发现变化则不允许正式对比。只核验接口和本地模板，无法远程证明服务加载了这些源文件或声明的引擎。
- 预热为串行请求，按语料顺序循环。预热失败会停止，不虚构正式吞吐。正式负载按 `--concurrency` 闭环发出，单次只送一个样本，服务端可动态合批。每个请求新建通道并使用独立 ID。非流式是一次请求取回完整结果，与 [上游的进程内离线批程序](https://github.com/QwenAudio/CosyVoice/blob/06becc8476ae40d1cb9afe8143e7311e650a301c/runtime/triton_trtllm/offline_inference.py)具有不同开销。增加并发后需另报实际在途数、服务配置与逐窗稳定性。
- 性能轮不写 WAV。留样轮两侧都另加 `--audio-dir` 并更换报告名。音频按正式请求顺序编号，单个文件在成功收尾后发布。写盘在单请求计时之后，仍会拖慢后续提交。报告包含逐请求相对时刻、接缝位置与摘要，不写入原文、提示、音色向量或服务端报错原文。按敏感评测产物管理，包括所有摘要。
- 退出码 0 表示完整并满足已选的 `--max-ttfa-ms` 和 `--max-stall-ms`。1 表示未完成、测后检查失败或未满足阈值。2 表示输入、依赖、连接预检、比较或输出失败。未提交、失败和低能量不能合并为成功结果。

## 读数与复核

| 问题 | 查看与解释 |
| --- | --- |
| 第一包能否立即播放 | 从构造请求张量之前开始，计入通道建立、服务排队、推理、接收及 FP32 到 24 kHz PCM16LE 转换。`first_pcm_ms` 是首个非空 PCM，`ttfa_ms` 是首次攒够播放缓冲的时刻。默认 120 ms。未凑够缓冲的短片段在成功收尾时起播。空回调不会提前计时 |
| 什么时候听见信号 | 另看 `first_signal_play_ms`、`first_signal_detect_ms` 和 `low_energy_streams`。按 20 ms RMS 窗口与默认 −45 dBFS 诊断，首个达阈窗口播放时刻包含其前的播放欠载。低能量样本不进入达阈时延分位数。RMS 无法判断语义或自然度 |
| 是否中途卡顿 | `stalls` 是全部成功请求欠载次数，`stall_ms` 是逐请求累计欠载分布，`stalled_streams` 是发生欠载的请求数。单包响应也可能有很长首包等待 |
| 是否完整 | 流式要求收到 final 标记，带音频的 final 包照常消费。缺尾、长度异常、非有限波形、超时和 RPC 错误均记失败，已收到的部分音频不计入成功时长。每次默认超时 180 秒，计到通道关闭。750 个语音词元对应的 30 秒上限按疑似截断处理。final 只确认传输结束，无法证明模型命中 EOS，较短的截断仍需回读与听检 |
| 吞吐和成本如何计算 | `audio_s_per_s` 为完成音频秒数除以从发起工作池到最后请求收尾的墙钟秒数，包含失败及排空。`trimmed_audio_s_per_s` 去掉低能量首尾，另看请求吞吐、总时长及 `qualified_audio_s_per_s`。`--hourly-cost` 输入同币种、整套资源每小时总成本，除以未裁剪的完成音频倍速得到 `cost_per_audio_hour`，无价格或完成音频时为空。SLA 达标与已通过质量验收须分开，合格音频单位成本要待独立质量验收后再计算 |

## 离线比较

```sh
# 比较两份同条件留样，按原始时间线重算播放和达阈指标
python -I -B -S tools/cv2_triton.py compare "$WORK/candidate.json" "$WORK/base.json" \
    --candidate-audio "$WORK/candidate-wav" --baseline-audio "$WORK/base-wav" \
    --output "$WORK/paired.json"

# 对同一份语料的原生 SDK 报告或闭环 HTTP 报告做并列诊断
python -I -B -S tools/cv2_triton.py compare "$WORK/triton-stream.json" "$WORK/native.json" \
    --diagnostic --output "$WORK/side-by-side.json"
```

比较只接收完整结果。Triton 报告要通过逐条时序、分包、汇总与费用复算。有留样时另核对原始 PCM 摘要，并重算首达阈、峰值、削顶、静音、停顿及接缝。原生报告支持时长和接缝复核，HTTP 只支持总时长核对，二者均无逐条 PCM 摘要。HTTP 读取边界不用作声学接缝。

- 同条件 `cv2-triton-v1` 可计算候选除以基线的吞吐比和时长比，时延差为候选减基线。需一致的语料及顺序、权重清单摘要、缓存方案与提示摘要、采样、并发、预热、缓冲、超时、阈值及留样策略。若任一侧存在全程低能量样本，不给首达阈时延差。另核查部署差异与卡数，避免把整套多卡吞吐作为单卡成绩。
- `--diagnostic` 只并列显示结果。允许 `cv2-native-v1` 或闭环 `tts-http-v2` 作为基线。两端仍要相同语料、并发、预热、重复、模式、缓冲、RMS 门槛及留样选择。HTTP 默认缓冲和预热不同，须显式对齐。原生是注册完成后的推理入口到设备排空，HTTP 是新连接到响应结束，gRPC 含张量构造及通道关闭。
- [此版服务](https://github.com/QwenAudio/CosyVoice/blob/06becc8476ae40d1cb9afe8143e7311e650a301c/runtime/triton_trtllm/model_repo/cosyvoice2/1/model.py)拼接提示与目标文本后分词，采用 top-k 50、top-p 0.95、温度 0.8、重复惩罚 1.1。流式首跳 15、前瞻 3，之后按 25、50、100 等递增。与原生 RAS 采样、提示对齐和步长策略不同。相同随机种子无法保证相同生成内容。报告中的 `sampling` 和 `first_hop` 对应固定源码设定，服务实际执行情况仍需部署证据。
- 验证文件一致性不能代替签名或实机证明。持续保留 `hardware_verified=false`、`server_artifacts_verified=false` 和 `quality_approved=false`。使用[独立质量验收](tts-evaluation.md)补充 ASR 回读、说话人相似度、停顿与盲听，按语种、难度和音色分组。公开论文和作者报告见[测量口径](engineering-notes.md#cosyvoice-service)。

## 已验证范围

2026-12-26 在 CPU 上核对了 9 份上游模板和后端源码摘要。下列测试仅使用合成 PCM、模拟 gRPC 回调与临时文件，不创建网络连接。第一条跳过 NumPy 转换用例，第二条需本地 NumPy。真实客户端兼容性、服务部署、CUDA 引擎、卡上性能、容量与语音质量均待实测。

```sh
python -I -B -S tests/test_cv2_triton.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -I -B tests/test_cv2_triton.py
```
