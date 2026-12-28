# 单卡双端口交付短测

`tools/check_online_release.py` 在单台 Linux ARM64 主机上验证一份完整注册、一个独占的 910B3 和同版服务。它先建真实的单行串行对照，再为每一档活跃连接启动一个新进程。所有流量只走本机回环地址。使用者须有权运行所选模型和录音。

## 准备

- 从可信渠道取得版本说明和 SHA256，核对并解开[验收包](acceptance.md)。使用带顶层 `SHA256SUMS`、`tools/` 和 `app/` 的完整验收目录。保留原件。源码目录、单独的应用或清单均不够。
- 板上先按厂商要求初始化 CANN 环境，使用同版部署提供的 CPython 3.11 虚拟环境。将 `PY` 设为该环境解释器的绝对路径。虚拟环境内需有配套的 torch、torch_npu、CANN Python 模块和共享库。执行器忽略外部 `PYTHONPATH`。进程须只看到一张空闲的 910B3。请从主机确认物理卡号、健康和其他作业占用情况。单卡可见不能证明独占。
- 按[导入说明](whisper-import.md)完成模型注册。将 `REG` 设为完整注册目录，`ID` 设为已核对的完整模型 ID。模型需支持通用 FP16 eager 引擎及下文指定的算子。此命令不会安装依赖、更换权重、校准或静默回退。
- 将 `ORDER` 和 `LABELS` 设为[验收清单](acceptance.md)的绝对路径。每条为单声道 16 kHz PCM16 WAV，时长大于零且不超过 30 秒。每个编号和 PCM 只能出现一次。所有录音都需要参考文本。请在运行前确定样本和标签，避免用测试结果挑录音。
- 工作目录 `WORK` 位于套件和模型目录之外。为每次尝试使用全新的私有目录。结果含原始模型回复、输入标识、运行日志和本机信息，按客户数据保管。禁止将日志和完整结果直接公开。

## 冻结、执行、独立复核

以下命令在同一份验收包的根目录下用 Bash 分步执行。准备和复核可在无设备的 Python 3.11 或 3.12 主机上进行。执行阶段必须使用上述板上虚拟环境。

```bash
umask 077
SESSION="$WORK/online-01"
"$PY" -IBS tools/check_online_release.py prepare --expect-id "$ID" \
  --manifest "$ORDER" --labels "$LABELS" --output "$SESSION"
```

准备阶段检查套件、清单、PCM 和标注，按每一条录音的长度生成确定性采集计划。不会启动推理或核验注册内容。将输出的 `plan_sha256` 单独留存并设为 `PIN`。核对 `plan.json` 中的应用、验收包、模型、标注、时钟、计划请求数及尾段条数。默认按 WER 计分。以字为单位的场景在准备时加 `--metric cer`。不同计分单位分开测。

```bash
"$PY" -IB tools/check_online_release.py run --session "$SESSION" \
  --plan-sha256 "$PIN" --registered "$REG" --manifest "$ORDER" --labels "$LABELS"
```

`run` 会再次计算计划并比对预留摘要，运行 `doctor --target --resources --npu`、串行参考、双端口服务和发压客户端。结束后排空服务并自动复核。不启动其他模型。运行过程中不可向同一服务发额外请求。主窗为 300 秒，另计冷启动、串行、预热、完整收尾和复核时间。

```bash
"$PY" -IBS tools/check_online_release.py review --session "$SESSION" \
  --plan-sha256 "$PIN" --manifest "$ORDER" --labels "$LABELS" \
  --output "$WORK/online-01-readback"
```

离线复核只读相同套件、计划、标签、录音及 `measurements/`，不需要注册目录或 NPU。跨机复核需保留清单原字节和录音相对路径。它核对原始证据和日志摘要，再逐项重算尾窗、质量与稳定性。查看新输出中的 `result.json`，与 `$SESSION/review/result.json` 比对。保留失败尝试并用新目录复测。不要从待核对的计划重新生成可信摘要。

## 固定协议

| 项目 | 本轮条件 |
|---|---|
| 参考 | 同一应用、注册 ID、运行栈和录音。eager、npu-dft、宽度 1，单笔完整清单。禁用额外编码器和解码器图试验 |
| 服务 | 单进程两个监听口，eager、npu-dft、fused-nd、prefill-graph，每 4 步检查 EOS。预热后开始。宽度 1、排队上限 48、额外等待 0 毫秒。关闭逐批诊断 |
| 客户端 | 默认 8 条持久连接，两个端口各 4 条，独立录音时钟，种子 17。每条请求只发一个入口。两个端口的请求次数允许不同 |
| 时钟 | 30 秒一窗，主窗内已结束的录音须覆盖清单。继续投递每路跨过主窗边界的完整录音。每条从计划采集结束到收完回复 ≤200 毫秒，且不晚于该路下一条采集结束 |
| 交付 | 全部请求成功、连接复用、签名与串行逐条一致、实测宽度及解码步数可核验、干净退出。迟到、漏单或原文和词元任一变化均导致严格失败 |
| 质量 | 按请求累计、按录音平均后累计两种口径都须完整计分。错误率各 ≤12%，相对串行的增幅各 ≤0.5 个百分点。独立复核要求客户端签名和计数齐全，逐条匹配串行后从原输出重新计分 |

如需扩展，在准备新计划时加 `--clients 8 16 24`。三档共用本轮新建的单行参考，按顺序各启动一个新服务，所有档次都须达标。使用不同正偶数递增档位，最多 128 路。可在准备时设置 `--seconds` 为 30 的正整数倍，`--seed` 为固定非负整数。若最短全覆盖时长超出设定，请扩大时长后重建计划，不能删掉未覆盖的录音。

## 如何判读

- `$SESSION/result.json` 中的 `prepared` 只表示准备成功。实际结果看 `$SESSION/review/result.json`。只有 `run` 和独立 `review` 都以 0 退出且结果为 `met_protocol` 才可记录为本次指定条件下通过。
- 退出码 2 表示测量失败、输入或证据无效，3 表示证据不充分。先看 `phase`、`measurements/failure.json` 或 `review/result.json`，再看专属步骤的私有日志。若启动或回收失败，没有完整结果即不能通过。缺少独证的质量值不可当作零误差。
- `measurements/reference/` 为单行原件。每档的 `measurements/c8/` 等目录下有 `live/` 和 `replay/`。判断漏单、迟到和签名漂移时查看[尾窗](online-tail.md)、[在线质量](online-quality.md)和[稳定性](online-stability.md)三个报告。P95、平均时延和识别质量均不能替代逐条时限。
- 本轮无外网链路、流式首字、跨厂商对照或长期稳定容量结论。复算基于本地证据，不能独立证明设备独占、标注真实性、运行日志来源或词元到文本的解码过程。另做[带标注的离线验收](acceptance.md)和[多档容量验证](online-capacity.md)。
