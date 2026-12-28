# 整段录音回放的并发阶梯验收

`tools/audit_online_capacity.py` 在测量前生成负载表，测量后从每个进程的原始回执重算结果。适用对象是同一台机器上的通用 eager 双监听服务。只读取本地归档。模型选择、服务启动和测量都由现场单独完成。这里的并发数是持续采集录音的通道数，默认每两个通道复制同一录音给两个监听端，也可选择每条连接独立采集。

## 准备

先仅用录音时长选择测试时间，无需参考结果或标签。

```bash
python -IBS tools/audit_online_capacity.py coverage --manifest "$ORDER" --clients 16 20 24 \
  --window-seconds 30 --arrival-seeds 17 29 43 --output "$PREFLIGHT"
```

`coverage.json` 中的 `first` 列出每种负载合计覆盖所有录音的最早整窗时间。它不要求每个通道都收到每条录音。`combined_seconds_including_cycle` 还保证轮转时钟经历至少一次完整周期，并已对该时长实际重建所有负载。可再延长统一时长，控制录音总量和同步高峰出现次数。

独立通道回放可在启动模型之前只检查某一档并发和一个种子。将结果中的 `first_full_window_seconds` 与拟测时长比较。整窗时间只按主窗内已经结束的录音计算，跨界尾部不补覆盖。

```bash
python -IBS tools/audit_online_capacity.py coverage --manifest "$ORDER" --clients 24 \
  --window-seconds 30 --arrival-pattern independent --arrival-seed 17 --output "$PREFLIGHT_ONE"
```

多档独立通道预检可改用 `--clients 16 20 24 --arrival-seeds 17 29 43`。`first` 同时给出最短时长下的时序摘要、计划总数、完整尾段数和两端请求数 `listener_requests`。`combined_seconds` 是满足各档覆盖的统一时长，`combined_conditions` 在此时长重新计算各档负载。相同负载下种子产生的主窗应到时序完全相同时，不计为多个到达形态，可单种子诊断。

准备一个与待测服务构建、机器环境和模型一致的离线参考。使用 `--batch-size 1`，每条录音只跑一次，保留原始清单、音频、全部输出和轨迹。所有录音须为 16 kHz 单声道 PCM16，每段不超过一个统计窗，禁止重复请求编号或重复 PCM。标签与清单按请求编号一一对应。标签只供复核，服务端不需要读取。

以下示例使用 Bash 与 Python 3.11 或更高版本，测量机的源码构建放在 `MEASURED_STAGE`。生成三个负载、两档时长，每档一个轮转时钟和三个独立抽样时钟，每个条件至少两次独立进程。务必使用没有其他流量的专属实例。先固定试验目标，保留计划目录和输出的 SHA-256。

```bash
umask 077
common=(--recorded-stage "$MEASURED_STAGE" --manifest "$ORDER" --reference "$SERIAL" --labels "$REFS")
python -IBS tools/audit_online_capacity.py freeze "${common[@]}" \
  --expect-id "$MODEL_ID" --clients 16 20 24 --seconds 600 1800 \
  --window-seconds 30 --deadline-ms 200 --arrival-seeds 17 29 43 --min-repeats 2 \
  --batch-size 16 --queue-capacity 48 --batch-wait-ms 0 --eos-interval 4 --frontend compact-stft \
  --metric wer --max-error-percent 12 --max-clip-percent 15 --output "$PLAN"
```

若要改用独立通道，在同一 `freeze` 命令中加入 `--arrival-pattern independent` 并更换输出目录。每档只测指定种子，省略种子时使用 17 和 29。两种协议分别冻结和判定。

- 配对模式中每个通道对的两个请求具有相同的计划结束时间。轮转与有放回抽样均须在主窗内合计覆盖整个清单。若覆盖不足，统一延长时长后重新冻结全部条件。不能删除难测的种子。时钟算法见[尾部复核](online-tail.md)。
- `--clients` 至少给出两个严格递增的偶数，配对模式范围为 4 至 128，独立通道范围为 2 至 128。`--seconds` 列出递增且为整窗倍数的时长。新构建配对模式默认含轮转和种子 17、29，手工提供至少两个不同的种子。主窗中所有请求的应到时间序列完全相同的两个条件会被拒绝。旧构建只能生成轮转诊断表。
- 并发、物理批宽、共享队列容量和合批等待分别控制。固定模型、构建、串行参考、录音和顺序、预热、批宽、算子、精度、结束检查间隔、排队策略和响应期限。第一次复核会在试验记录中给出 `owner_sha256`。已有同条件记录时可在冻结阶段额外传入 `--owner-sha256` 固定完整配置。
- `--metric` 支持 `wer`、`cer`，或 `mixed` 配合 `--cer-languages zh ja` 等字符计分语言子集。片段阈值只统计达标响应数，录音清单和重复暴露的总体误差都要通过 `--max-error-percent`。混合指标按对应单位的总编辑数除以总参考单位数计算。若无标签，省略 `--labels` 和两项误差上限，仅复核服务时序。

## 测量及复核

按 `capacity-plan.json` 的 `cells` 逐项运行专属服务和 `tools/replay_online.py`，保留每次尝试的 `live/` 与 `replay/`。每次启用 `--reference`、`--audio-seconds`、`--window-seconds`、`--deadline-ms` 和 `--stop`。配对抽样组使用计划中的 `--arrival-pattern shuffled --arrival-seed N`。独立通道组使用 `--arrival-pattern independent --arrival-seed N`。轮转组不传种子。不要将上一轮服务或连接用于下一轮。测量时清单、输入和服务配置必须与冻结条件吻合。按试验设计平衡运行次序，记录外部负载和所有重试。

```bash
trials=()
for attempt in "$RUNS"/*; do
  trials+=(--trial "$attempt")
done
python -IBS tools/audit_online_capacity.py audit "${common[@]}" \
  --plan "$PLAN/capacity-plan.json" --plan-sha256 "$PLAN_SHA256" \
  "${trials[@]}" --output "$REPORT"
```

`RUNS` 下只放本次计划的各个进程目录。计划和结果都写入新的私有目录，并置于应用和原始试验目录之外。复核会重建全部负载，逐条核验计划时刻、两端返回、完整尾部、状态码、回复摘要、排队和进程排空。重复证据、时间交叉、不同执行配置或计划外负载会阻断整组并发判定。即使某一档已获足够重复，额外的失败也会保留。单条时限、尾部或追赶下一段失败均视为失约。

## 结果与边界

`capacity.json` 的 `trials` 保留全部尝试，包括错误阶段、时延、实际批宽、队列峰值、整轮同到时失约数，以及 `fill_attempts`、`fill_waits`、`fill_ns` 三个合批等待计数。它们已经包含在总时延中，不要重复相加。显式启用结束检查间隔后，`decoder_work` 给出实际解码工作量。若聚合回复签名与参考一致且全部后端调用对应已交付响应，复核器再按每段参考词元长度加结束符重算 `valid_row_steps`。详查失约所在的端口、时间窗和同到批次可使用 `tools/audit_online_tail.py`。

`reference_unique` 只计每条原始录音一次。`cells[].reference_exposure` 按计划中每次出现计数，包括双端和尾部。两者均为离线参考统计。只有所有实测回复完整交付且摘要与参考一致，才能据此评价该条件下的在线质量。缺失回复或旧版只有变化标志时 `matched_quality_pass` 为空。守时与识别质量分开保留，即使文本正确，迟到仍不通过。

`horizons` 为每档时长分别给出各时钟的时序观察、全部时钟的时序观察，以及同时满足当前和之前所有时长、完整回复与质量条件的联合结果。每个范围的 `highest_consistent_tested_clients` 只延伸到给定阶梯上的第一处缺失或失败之前。未测中间并发数不作插值。`passes_above_gap` 单列较低档未过却在较高档观察通过的情况。不能只取最大成功数字。

退出码 0 表示全部提交记录满足计划。退出码 2 表示至少一次实测失败，或存在不可核验的归档。后者标记为 `invalid_evidence` 并清空汇总范围。退出码 3 表示尚无实测失败，但缺少计划条件、独立重复、到达形态、质量上限或可复算的回复摘要。更高负载失败时保留已验证的较低档。

本工具无法凭本地文件证明冻结时间早于试验、确认未遗漏任何尝试，也无法证明物理设备独占、独立说话人或实际网络状况。应另行保管测量计划和完整归档，抽取未用过的说话人、语种及长度组合，做长时间稳定性和真实流量验证。上述整段定稿结果不包含流式首字时延、跨平台硬件对照或生产容量承诺。

各次回放的时限、输出漂移和独立进程样本量可使用[回放稳定性诊断](online-stability.md)分别核对。

`--diagnose-batches` 采集的[批次定位记录](online-tail.md)只用于分析。容量复核会拒绝这类试验。保留独立复测目录，用两端都关闭诊断的运行完成正式验收。
