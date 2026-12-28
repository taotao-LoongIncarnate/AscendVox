# 短句前缀回放与离线复核

此工具用于在同一张 910B3 上诊断注册模型的短句并发。每路模拟一位持续发言的用户，建立一条独立回环 HTTP 连接，按真实采样时钟发送完整前缀和定稿。客户可以选择 144 路或 240 路观察排队与延迟。**路数是施加的负载，不能直接当作稳定容量或正式验收结论。** 工具随研发源码、装配树和独立验收包提供。此试验按需手工运行。

每次回放结束后，`quality.overall` 同时给出原文差异 `different_text`、词元差异 `different_tokens`、规范化分词差异 `different_words` 的定稿次数。这些数字可能重叠。前两项的并集是 `different_from_native`。规范化沿用 WER 规则，保留声调与附加符号。相同的汇总 WER 不能证明逐条结果相同。

## 1. 准备测试

在与服务匹配、已装配的可信根目录操作，使用已完成部署初始化的 Bash 与 Python 3.11 以上环境。根目录含 `app/` 和 `tools/`。准备以下变量。

| 变量 | 内容 |
| --- | --- |
| `REG`、`ID` | 本机不可变的多语或单语注册目录与可信模型 ID |
| `MANIFEST` | CLI JSONL，字段为 `request_id`、`language`、`path`，可附 `pcm_sha256`。相对路径基于清单目录 |
| `LABELS` | 可选 JSONL，字段为 `request_id`、`reference`，一一对应全部录音。没有真值时不设置 `LABELS` |

每个输入须为 **2 至 4 秒**、16 kHz、16 位有符号 PCM、单声道 WAV。ID 与 PCM 分别去重，提示语言必须已注册。独立评估时请排除已用于校准、开发调优和模型选择的样本。保护串行输出与工作目录。两进程会各自加载模型并建立计算图，先检查单卡可用内存与设备占用，另存同卡、独占和温度等现场信息。仅靠 HTTP 不能证明物理卡独占。

以下示例以实验性的 288 位置短窗与向量解码为例。该路径显式启用，服务仅支持 1 至 4 秒的请求。对照完整 1500 位置编码时将 `short-graph` 改为 `fused-graph`，单独保存试验目录，并固定模型、输入、解码与负载。短窗可能改变词元和转写，单独检查带标注的识别质量。

```bash
umask 077
ROOT=$(pwd -P)
WORK=$(mktemp -d)
export ASCENDVOX_EAGER_FRONTEND=npu-dft
model=(--registered "$REG" --expect-id "$ID" --device 910B3 --engine eager)
route=(--encoder-attention short-graph --decoder-mode vector-graph --eos-interval 4)
live=(--ports 0 0 --batch-size 4 --batch-wait-ms 1 --queue-capacity 48 --warmup)

python -B app/asr.py offline "${model[@]}" --offline-policy general \
  --batch-size 1 --manifest "$MANIFEST" --run "$WORK/serial"
```

串行参考必须是同一注册权重、同一清单顺序的单轮未校准 eager 串行结果，每条均需成功。保留整个目录，含元数据、加载记录、汇总和输出轨迹。上例用完整 1500 位置和批宽 1 生成串行参考，以便同时暴露短窗和批处理的差异。若只比较同一路径的并发差异，请在参考命令中也传入 `"${route[@]}"` 并更换工作目录。

## 2. 启动两个专用服务

下列变量在上一步的同一终端中继续使用。每个服务的两个监听口由系统动态分配。队列容量是单进程共享的等待行数，本例每个物理端口默认最多 64 条连接。只使用本次全新进程，不要混入其他调用。

```bash
python -B app/asr.py online "${model[@]}" "${route[@]}" "${live[@]}" \
  --run "$WORK/a" >"$WORK/a.log" 2>&1 &
python -B app/asr.py online "${model[@]}" "${route[@]}" "${live[@]}" \
  --run "$WORK/b" >"$WORK/b.log" 2>&1 &
printf '%s\n' "$WORK"
```

等待两个 `ready.json` 均发布，执行以下检查，确认两个服务均就绪后再回放。首轮编译和各批宽预热可能耗时。启动异常时先检查两个日志、设备余量和算子环境。更换配置或重测时重新准备新服务目录。

```bash
python -IBS app/service_health.py "$WORK/a/ready.json"
python -IBS app/service_health.py "$WORK/b/ready.json"
```

## 3. 回放和复核

超过 256 路时，改用[直通包双进程短窗压测](customer-direct.md)的 `benchmark-short --workers 2`，按每端口业务上限指定 `--connections-per-port` 为 128、192 或 256，让启动器统一配置服务和客户端。所有路数均按原采样时钟、逐条记录和分窗规则复核。

```bash
LANES=144
labels=()
if [[ -n ${LABELS:-} ]]; then labels=(--labels "$LABELS"); fi
python -IBS tools/replay_whisper_prefix.py --root "$ROOT" \
  --owner "$WORK/a" --owner "$WORK/b" --expect-id "$ID" \
  --reference "$WORK/serial" --manifest "$MANIFEST" "${labels[@]}" \
  --lanes "$LANES" --seconds 120 --seed 1217 --output "$WORK/replay" --stop

python -IBS tools/audit_whisper_prefix.py --root "$ROOT" "$WORK/replay"
```

- 240 路时更换全新目录和专用服务，把 `LANES` 改为 240。144 路和 240 路在四个物理端口分别为 36 和 60 路。双进程要求路数为 4 的倍数，默认最多 256。只启动一个进程时只传一次 `--owner`，使用 2 至 128 之间的偶数。
- 测量区间为 30 至 1800 秒，使用完整的 30 秒窗。默认 `--driver threads`，可显式改为 `asyncio`。双进程短窗的 192/256 档可用 `dual-threads` 或 `dual-asyncio`。两个回放进程分别承接一个服务进程的两组连接，共用全局排程和起始时刻。比较时固定客户端。预热和连接检查在计时前完成。每条连接同一时间只保留一个请求，落后仍按原时钟补发，不重试。过载时排空可能远超窗口长度。驱动在内存中保留计划、逐条时延与有效定稿以便核对，内存占用随路数和时长增加。若连接断开或响应身份无效，这一路后续请求仍保留为未发出。
- `--stop` 仅在回放后针对指定进程复验身份，分别写入专用 STOP 并核对退出记录。输入、参考或健康预检失败时不会自动关闭。检查本次启动日志和服务身份，只回收本次专用进程。没有 `--stop` 时不能核对完整服务计数。
- 回放退出码 0 表示全部请求有效并完成所要求的排空检查。1 表示请求失败，2 表示配置、驱动、文件或排空核对失败。时延超限、串行差异与 WER 另行报告。发生失败也请保留回执。离线复核退出码 0 只说明轨迹与汇总一致，2 表示复核失败。

## 4. 分开读预览、定稿和质量

按种子洗牌，错开发言起点，各路无间隙衔接。首秒可用时发送第一秒，随后每到整秒发送一次截至当时的完整音频。距末帧不超过 200 毫秒的预览并入定稿。比如 2.2 秒的录音发 1 秒预览和 2.2 秒定稿，2.3 秒则另发 2 秒预览。按计划时刻归入左闭右开区间 `[0,T)`，跨起止边界时首响和定稿数量可以不同。

| `summary.json` | 口径 |
| --- | --- |
| `total.first` | 首秒可用至完整首个回复校验结束，允许已验证的空预览。开口起算需再加 1 秒 |
| `total.first_nonempty` | 从首秒可用至同一轮首个非空成功回复，可能等到定稿。按首次计划时刻归窗，未观察到文本另计。非空内容仍可能被修订 |
| `total.final` | 从整条录音末帧可用至完整定稿校验结束。空定稿、无 EOS、无回复均计失败。未计入录音自身时长 |
| `total.first_wire`、`total.final_wire` | 同样从音频可用开始，到 HTTP 整包读完为止。主指标还包括响应校验 |
| `total.send_lag`、`queue`、`backend` | 客户端积压、服务端排队与执行耗时。各项分位数不能直接相加 |
| `expired_previews`、`queue_expired` | 下一次前缀或定稿已到才完成校验的成功预览，以及 HTTP 504。超预算的成功首响、定稿分别看 `first.over`、`final.over` |
| `failed`、`no_http_reply`、`not_sent` | 失败、无完整 HTTP 回复、未投递。后两者存在包含关系 |
| `serial_mismatch`、`quality` | 成功定稿的文字或词元与串行有别的次数。带标注时每条录音内部先平均各次定稿错词，再除以总参考词数。另看未覆盖录音及失败。提示语言不保证等于真实语种。未覆盖全部录音时不报整组 WER，无空格分词的语言另行检查字错率 |

延迟分位数只统计对应有效回复。每个逻辑端口每窗需无失败、连接全复用、首响与定稿均有样本，并满足首响 P95 ≤120 毫秒和定稿 P95 ≤200 毫秒。P95 使用最近秩。双进程保留原两个逻辑端口的分组，再在每侧按路号交替分配进程。检查 `windows`、`paired_pass` 与 `physical_windows`，整段统计不能替代分窗检查。按时有效音频倍数只累加合格定稿的原始采样点，除以采样率及含排空的实际跨度。`eligible_serial_audio_seconds_per_s` 还要求定稿与串行完全相同。

保存 `plan.json`、`events.jsonl`、`summary.json`，指定排空时另存 `shutdown.json`，以及原构建、服务和串行回执。建议独立保管汇总文件摘要，复核时可传 `--summary-sha256`。若复核报告 `summary` 阶段出错，先检查原构建和回放脚本版本及汇总摘要。`trace` 指向逐条轨迹与时钟，`counts` 指向分窗、排空或总数不一致。复核程序使用本地可信代码重建采样时钟和分窗，可以用 `--root` 只读对照原构建摘要。有同一格式的旧客户端时，显式传入独立保留的 `--client-sha256`。不要从待核验归档直接认领可信值。核对 `same_client`、`same_protocol_build`、`same_runtime_build` 和 `dedicated_counts_verified`。匿名轨迹没有文字、词元或音频，无法离线重算 WER 或自行证明串行比较的真实性。

此处模拟的是通用 eager 整前缀重算。历史 short144 使用专门的草稿、模型和服务实现。不能以相同并发数推断复现旧记录，也不能替代[独立长录音回放](online-tail.md)、[常规并发验收](online-capacity.md)或真实用户流式测试。

## 5. 核对逐路时延 / Check latency per connection

审阅命令在输出中增加 `per_lane`，按每条连接的整段测量时间计算。原 30 秒窗与退出码保持不变。例如 20 个有效样本中，近秩 P95 是第 19 个，一次超时仍可能通过。单口、双侧和整段汇总也可能掩盖个别连接的尾延迟。

- `first` 统计首秒可用到首个有效回复，允许空预览。`first_nonempty` 从同一时刻等到同一轮第一条有效非空回复，可能跨窗或等到定稿。`final` 从末帧算至定稿。三者均计至客户端核验完成。
- 每项的 `p95_within_limit` 只计该项样本齐全且近秩 P95 达标的路数。首响与首个非空回复限 120 毫秒，定稿限 200 毫秒。`worst_p95_ms` 取有观测值各路的最大 P95，包括部分缺失的连接。全无观测时为 `null`。`with_late`、`with_missing` 分别统计有超限、有缺失的路数。`no_samples` 统计零样本路数，`under_20` 统计只有 1–19 条观测的路数，此时 P95 等于最大值。
- `timing_pass` 要求整路请求成功、连接复用，且 `first` 和 `final` 的 P95 均达标。`visible_timing_pass` 换用 `first_nonempty`。`all_on_time` 还要求每个首响非空、逐次首响与定稿均按时、预览未过期、没有拖到下个计划时刻才发出的请求。各项问题路数可重叠，检查 `with_failed_requests` 与 `with_empty_first`。
- 历史 short144 逐连接指标对应 `first`，只反映首响 P95。比较前还需对齐语料、模型、监听布局和时长。历史输入、回放与协议代码、运行时、计划、轨迹和汇总的摘要校验方式均保留，旧回执无需改写。发布包含新版审阅工具的验收包时刷新包清单。

The audit adds `per_lane` over the whole run for each connection. Window verdicts and exit codes stay unchanged. With 20 observations, nearest-rank P95 selects the 19th value, so a late reply can coexist with a passing P95.

- `first` measures the validated response after the first second of audio, including empty previews. `first_nonempty` starts at the same scheduled time and waits for visible text on that turn, even across windows. `final` starts when the last frame is due. All end after validation.
- `p95_within_limit` counts lanes with complete observations for that metric and P95 within 120 ms for either first metric or 200 ms for finals. `worst_p95_ms` includes partially observed lanes and is `null` if none were observed. `with_late` and `with_missing` count lanes with late and missing observations. `no_samples` counts zero observations. `under_20` counts lanes with 1–19 observations, where P95 equals the maximum.
- `timing_pass` requires all requests valid on reused connections and passing P95 for `first` and `final`. `visible_timing_pass` substitutes `first_nonempty`. `all_on_time` additionally requires every first reply nonempty, every first and final response on time, no expired previews, and no sends delayed until the next due point. Problem counts can overlap.
- Historical short144 reported per-connection `first` P95 only. Align audio, model, topology and duration before comparing. Existing input hashes and archives remain valid. Refresh the package inventory when distributing the updated auditor.
