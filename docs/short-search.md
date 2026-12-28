# 按语音质量和时延自动试配 · Short stream search

只有录音和标注表时，请先按[录音 CSV 导入](voice-table.md)准备。To start with a folder and a spreadsheet, follow [Prepare recordings from CSV](voice-table.md).

Run this optional helper on the Linux ARM64 host with a trusted DirectKit installation. It calls the launcher sequentially. The launcher runs the serial baseline, starts the service, replays the speech, drains it and verifies the result. The helper compares all results through `recommend-short` or the matching host script when confirming seeds. It never starts the recommended production service.

将核验过的 `sweep_short.py` 和同一版本的 `ascendvox.sh`、`DirectKit.tar` 放在一起，从宿主环境用 CPython 3.11 调用。源码构建可在 `tools/` 取得脚本。运行前完成 Direct 安装及模型注册。不要在 `direct python` 内调用此工具，那个入口已经持有本次安装的运行锁。测试需要一张空闲卡。

| Variable | 内容 / Set this to |
| --- | --- |
| `REG`, `ID` | 注册回执中的 `registered` 目录及完整 `model_id`. Use the local registration and its pinned ID. |
| `JOBS` | 2–4 秒单声道 16 kHz PCM16 WAV 清单。One JSON object per line with `request_id`, `language`, `path`. Paths are relative to the manifest. |
| `REFS` | Each JSON line contains the corresponding `request_id` and an accurate nonempty `reference`. 每条录音提供真实标注。 |
| `OUT` | 未使用的私有输出目录。A new directory outside the model and installation. |

```bash
umask 077
search=(python3 -IBS ./sweep_short.py --launcher ./ascendvox.sh
  --registered "$REG" --expect-id "$ID" --manifest "$JOBS" --references "$REFS"
  --workers 2 --lanes 96 112 128 --batch-sizes 4 8 --wait-ms 0 1
  --seconds 120 --seed 1579 --max-wer 8 --max-wer-rise-pp 0.5 --out "$OUT")
"${search[@]}" --plan
```

`--plan` only prints the upper bound for replay time. Here it is 24 minutes for up to twelve runs. Startup, baseline, compilation, review and drain take extra time. Set the quality limits for the application. The example allows WER up to 8% and an increase of up to 0.5 percentage points over the corresponding B1 serial short route. Run without `--plan` when ready.

```bash
"${search[@]}"
```

在每种批宽及等批时间组合下，从低到高试并发。第一次有一档未达到逐路、窗口或质量要求，就跳过该组更高负载，继续下一组。命令执行异常、证据缺失或条件不可比则保留本地记录并停止。每轮都会等到启动器完全退出，卡空闲与报告写完之间可能相隔一段时间。

- `--calibration-manifest "$CAL"` fits one profile for the whole sweep. Set aside four different 1–4 s recordings at the start of that manifest. The script checks them for PCM overlap with the trial clips. Keep labels and holdout speakers separate. Alternatively pass `--short-profile "$PROFILE" --short-profile-sha256 "$PIN"` to reuse a verified profile. With neither option the search uses graded positions.
- `--short-repeat-guard --early-eos dispatch` 能减少部分重复输出或提前返回已结束的行，可能改变识别结果。首次试用请比对普通模式。`--all-on-time` 要求首响和定稿逐次达标。两组条件均应用于整个搜索。
- `--include "$RUN"` adds a matching earlier `benchmark-short` run to the comparison. Repeat the option for more runs. Match the model, runtime, serial reference, recordings, labels and duration. Use the same seed unless running with confirmation. The recommendation can come from a previous run.
- `report.json` includes candidates, exclusion reasons and the suggested launch template. Each `run-*.json` contains the private run path. Keep the original run directories until review is complete. Exit codes are 0 for a recommendation, 1 for no eligible configuration, 2 for incomplete search or invalid arguments.

先以独立说话人和新种子延长测试，确认末字质量、时延与稳定性，再按报告中的启动模板部署。模板需要使用本机已核对的注册目录、模型编号及适用的校准文件。请保留日志在本机，避免外传录音、转写、主机路径和身份信息。

Before rollout, use fresh speakers, a new seed and a longer rehearsal. Measure full calls separately with the real microphone, network, VAD and endpoint policy. This short-utterance search does not establish production capacity.

On kits supporting 256 encoder positions, add `--short-frames 256` with `--calibration-manifest` for a separate sweep. Without an explicit size the fit uses 288. A supplied profile already fixes its size. Compare both sizes against the same full-window output before deployment.

## 只复测候选档 · Confirm contenders

Keep the matching `recommend_short.py` beside `sweep_short.py`. Add `--seed 2027 --confirm-seed 3141` to the command above. To require another replay add `--confirm-seed 1579`. Use distinct nonnegative numbers. Repeat the plan with `--plan` for the maximum replay time, excluding setup. Without confirmation, the original single-seed search is unchanged.

将配套的 `recommend_short.py` 和 `sweep_short.py` 放在一起。在原命令后加 `--seed 2027 --confirm-seed 3141`，如需第三个种子可再加 `--confirm-seed 1579`。使用互不相同的非负整数。加 `--plan` 查看不含启动等开销的最长回放时间。未指定复测时仍按原单种子流程运行。

The first pass measures the grid. The host compares local run summaries and replays the highest ranked contender first. A new miss drops that setting. Lower-ranked candidates are skipped once they cannot beat the best confirmed result, even with perfect repeats. Only settings in this sweep are started. Prior comparable runs supplied by `--include` still count. Initial entries in `tested` describe each decision at the time. Use the final `suggestion` and `comparison` for deployment.

第一轮按网格实测。宿主机读取本地汇总，先复测排在最前的候选。失利后改测下一档。即使补测结果完美也无法超过已确认档的候选会跳过。只启动本轮网格内的配置，`--include` 传入的可比实测也参与评判。`tested` 记录每一步当时的判断，部署请看最终 `suggestion` 和 `comparison`。种子只改变录音调度顺序，仍需单独检查新说话人和长时通话。

## 延迟余量 / P95 headroom

`recommend-short` 和搜索脚本均可加 `--min-p95-headroom-pct 5`。此时只推荐最慢一路和最慢端口时间窗的首响 P95 均不超过 114 ms、定稿 P95 均不超过 190 ms 的配置。首个非空预览也按逐路 P95 核验。默认值为 0，原始通过路数不变。请以业务实测确定所需余量。

Use `--min-p95-headroom-pct 5` with an explicit word error budget to leave 5% of each latency limit unused. This changes selection only. It does not alter any clocks or the reported number of streams passing the original limits. Use `--all-on-time` when even a single late first or final reply is unacceptable. Check that the requested margin still holds on new audio before deployment.

## 固定质量基准 / Keep a fixed quality reference

短窗长度和拟合方式都会改变单路识别结果。仅与每组自己的 B1 比较可能漏掉这部分损失。选定现有线上配置的一份完整、有标注的回执为 `BASE`。在同一模型、同一批语音和标注上比较候选回执 `RUN`。

```bash
bash ascendvox.sh direct recommend-short --baseline-run "$BASE" --max-wer 8 \
  --max-wer-rise-pp 0.5 --min-p95-headroom-pct 5 "$RUN"
```

Using `--baseline-run` also applies the rise limit to the difference between the candidate's final WER and the fixed run's serial B1 WER. The candidate must still meet its own serial and absolute limits. Timing groups stay separate. A baseline is only a quality reference unless it is also passed as a positional candidate. The same option is available for sweeps on versions that support it. A different model, recording list or set of labels makes the comparison incomplete.

8% 和 0.5 个百分点是示例值，请按上线业务约定。基准仅用于计算质量差异。若还想为基准配置生成启动建议，再把该目录作为位置参数列出。退出码 0 表示每个候选组都有建议，1 表示至少一组没有通过，2 表示输入或证据不完整。
