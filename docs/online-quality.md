# 逐条复核在线识别质量

在线整段回放的严格结果要求每条响应跟上录音时钟，词元和原文完全等于串行参考。新工具在保留该结果的前提下，单独核对 WER、CER 和交付完整性。即使标点变化没有增加错误，原回放仍判失败。

## 测量

先保存同构建、同模型、相同清单的单行离线参考，只运行一个完整订单。启动新的专属双监听 eager 进程。回放时明确指定 `--quality-labels`，默认关闭。标签文件按请求编号对齐清单，每行包含 `request_id` 和 `reference`，若提供 `language` 也须一致。每条标签规范化后须非空。仅用于无校准的连续录音回放，时钟和归档要求见[尾部复核](online-tail.md)。

```bash
umask 077
python -BS tools/replay_online.py --owner "$RUN/live" --output "$RUN/replay" \
  --expect-id "$MODEL_ID" --engine eager --device 910B3 --manifest "$ORDER" \
  --clients 20 --audio-seconds 600 --window-seconds 30 --deadline-ms 200 \
  --arrival-pattern shuffled --arrival-seed 17 --reference "$SERIAL" \
  --quality-labels "$REFS" --stop
```

使用独立通道时将上例的 `shuffled` 改为 `independent`。每条请求只在分配的一个端点计分。复核时自动识别协议，批次归因仍检查物理行的变化，省略同对副本的统计。

标签只在客户端读取。响应已有的词元与原文摘要相同则直接复用参考。对变化的响应，在内存中按清单位置和摘要去重。每条录音最多暂存 4 种新增原文，全部新增字符串的内存合计上限为 8 MiB。超限仍保留请求位置与摘要，并计入 `retention_limited`。达到上限时保留的变体取决于实际完成顺序。编辑距离在回放及进程排空后计算，开启采集仍可能给客户端增加少量负担，比较时应保持采集条件一致。

`replay/reply-counts.jsonl` 每个计划位置一行，保存位置、清单下标、响应摘要、编辑数、规范化长度和一致性标志。漏交付的位置保留空值。此附录和复核汇总均不保存参考文字、识别文字、音频或词元序列。单条摘要仍可能关联相同片段，请将完整归档保存在私有目录，避免外发。回放的 `ok` 和 `issues` 保持原义。若附录写入失败，原时序结果仍会保存，查看 `quality_result` 和退出码。

## 离线复核

```bash
python -IBS tools/audit_online_quality.py \
  --trial "$RUN" --recorded-stage "$MEASURED_STAGE" --expect-id "$MODEL_ID" \
  --manifest "$ORDER" --reference "$SERIAL" --labels "$REFS" \
  --require-client-counts --deadline-ms 200 --min-seconds 600 \
  --metric wer --max-error-percent 12 --max-delta-pp 0.5 \
  --batch-attribution --output "$NEW_REPORT"
```

- 逐项核对原计划、真实录音顺序、进程回执、窗口与尾部、每个成功位置的摘要、失败空位和有序回复总摘要。可重复提供 `--trial`，每个进程在 `online-quality.json` 中独立报告。
- `--reference` 仍只接受批宽为 1 的单笔完整离线订单。用 `--alternative "$ALT_A" --alternative "$ALT_B"` 可另附独立离线进程的完整结果目录。每个进程都须与串行使用相同构建、模型、设备类型及有序清单，允许不同批宽或前端。
- 一个附加进程可重复运行同一清单。复核覆盖首笔及所有后续订单，逐行检查输入、成功交付、词元和原文完全一致，重算每笔摘要与时钟，重建物理批宽、尾批、特征帧数、EOS 轮询及各宽度的固定解码步数。任何一笔有差异、缺行、缺少轨迹或多出未登记的输出文件，整份证据无效。不要挑选其中一笔。
- `alternative_work` 与 `alternatives_sha256` 先按普通补充结果的提供顺序排列，再按复制批次的提供顺序排列。每个进程的摘要覆盖 `metadata.json`、`loaded.json`、`summary.json` 及按订单编号排列的每对结果和轨迹文件。复测不会增加在线评分的样本量。只有同一录音位置、词元和原文摘要一致的在线响应才能使用补充结果重新计分。原回放结论、漂移条数和串行基线不变。
- `client_counts` 来自测量时保存的脱敏计数。`independently_recomputed` 只使用可与离线输出匹配的签名重新计分。新变体如果没有匹配的离线输出，即使客户端计数完整，独立列也会明确留空或标为部分观察。标签编号和内容摘要会被核对，标签本身的正确性及词元重新解码需另行验收。
- 历史记录只有有序总摘要时，若成功位与串行签名及失败空位完全相符，可据此复算成功位，显示 `matched_aggregate`。摘要不符或更早的归档只有 `changed` 标志时显示 `no_per_reply_proof`，不推测任何一行识别结果。需要测量时就绑定标签并全量保存计数时，加 `--require-client-counts`。
- `--batch-attribution` 为可选诊断。在队列、服务与计时代码相符且请求全交付时，核对不同后端耗时的数量是否等于全部物理批次数，分组宽度直方图是否一致。同批共用分配时刻，先入队的等待更长，可据此推测 FIFO 批内行号。遇到耗时碰撞、排队先后无法区分或历史实现不符时，不给出推断。行号与变动的关联不能证明具体算子存在数值问题。只有原变化标志可用时，位置分组也只代表这些标志。

## 解读误差和缺口

`request_exposure` 按请求累计编辑数和对应参考单位数，包括重复录音、两个端口及尾段。`recording_average` 先对每条录音的已计分编辑数取平均，再求和除以各录音只计一次的参考总单位数。两种统计都提供 WER 与 CER。规范化沿用框架的分词、大小写和标点处理。CER 使用规范化词序列拼接后的字符。重复回放不会增加独立录音或说话人样本量。

`observed_percent` 只反映已计分部分，`observed_delta_pp` 也只与相同部分的串行结果配对。若有任何漏交付或无法独立复算的响应，该列的 `full_percent` 与 `full_delta_pp` 均为空。查看 `undelivered`、`verified_matches.unknown` 及 `missing_requests` 区分漏交付和计分缺口。迟到仍可统计识别质量，但仍不满足时限。变化可进一步分为仅词元、规范化后相同、仅分词边界、规范化内容改变，并单列编辑数上升、下降和相同的请求数。

`strict_status` 反映原回放与指定最低时长的复核，`quality_status` 是独立误差判定。未设误差门槛时只报告复算结果。设定后，两种聚合都要通过指定指标的绝对上限及相对串行的增量上限。退出码 0 表示已按所给条件完成复核，2 表示已测失败或证据无效，3 表示在没有确定失败的前提下证据不足。任何一项确定失败都优先于证据不足。该结果不授予生产许可。

## 同一条录音在不同批位置的差异

相同录音放在同一批的不同位置也可能产生不同词元。若离线普通订单仍有未匹配的响应，用以下命令为每条录音生成一个完整的诊断批次。选择同一设备和模型，按需显式补上当时使用的前端、编码器和解码器选项。清单放在已有的私有数据目录，文件名须未使用。批宽允许 2 至 32。

```bash
umask 077
python -IBS tools/audit_online_quality.py prepare-replicas \
  --manifest "$ORDER" --batch-size 2 --output "$COPIES"
python -B app/asr.py offline --registered "$REG" --expect-id "$MODEL_ID" \
  --engine eager --device 910B3 --batch-size 2 --run "$REPLICAS" \
  --manifest "$COPIES" --manifest "$COPIES"
```

复核时仍传原始 `--manifest "$ORDER"`，为质量或[稳定性复核](online-stability.md)另加 `--replica-alternative "$REPLICAS"`。每个备选进程须显式给定批宽并执行至少两笔完整订单。工具按原顺序展开每条录音，逐个位置检查新编号、语言、长度和 PCM 摘要，再比对各笔订单同位置输出。复制批次只用于确定已观察到的响应内容与分数，不能由此认定真实在线批宽、原因或用户数。不会改变串行基线、严格验收结论或样本量。

[实测批次诊断](online-tail.md)通过逐位置核验后，`--batch-attribution` 的来源为 `measured`。此时即使两个批次恰好耗时相同，也按实际批内行号核对变化。422 记作已进入执行但未交付，配对回放另列欠缺响应的请求对。诊断不会替代独立的转写签名复核。
