# Quality and capacity from CSV · 一份标注表试用自有模型

Use **one idle 910B3 with Direct**. Verify the delivery checksum and install Direct first. Run in the host shell that normally launches it. Keep all model files from one trusted export together. All processing is local. Files under the trial folder include recordings and private paths. Do not send this folder to support.

使用直通方式和一张空闲 910B3，先核验交付包并完成安装。在平时启动直通服务的宿主环境执行。完整模型来自同一可信版本。所有数据留在本地，输出目录包含录音、注册路径和标注，不能整包外发。

## 1. Score your calls · 检查自己的通话

Prepare a [UTF-8 CSV](voice-table.md) of test recordings up to 30 seconds each. Use the verified host launcher. For the RC3 delivery, run from its root with `./start.sh`. For a standalone DirectKit, set `--launcher` to its corresponding `ascendvox.sh`. Set `TOOLS` to the extracted tools directory. For the validation archive set it to the absolute path of its `AscendVox/tools` directory. Check inputs with `--plan` before allocating a card.

按[CSV 格式](voice-table.md)准备测试录音，每条最多 30 秒。RC3 交付包直接在根目录执行，独立 DirectKit 请指定同版本 `--launcher ./ascendvox.sh`。把 `TOOLS` 设为实际工具目录。加 `--plan` 只在本地临时目录检查表格、音频和排程，不加载模型，不占卡。

```bash
umask 077
TOOLS=Trial/tools
CSV=/srv/acceptance/calls.csv
MODEL=/srv/models/whisper
Q="$HOME/voice-quality-01"
trial=(python3.11 -IBS "$TOOLS/voice_trial.py" quality --csv "$CSV" --out "$Q")
"${trial[@]}" --plan
"${trial[@]}" --model "$MODEL"
```

Use `--languages en ha ig pcm yo` only for a compatible export when you want that exact registration. Use `--max-wer 18` for an example 18% per-group limit, or omit the limit on the first measurement. Inspect `report.json` for the overall score, each group's WER and CER, empty or failed replies and optional critical phrases. A group in the CSV can identify the language, channel and call type. Avoid customer identities.

按模型和需要选择是否限制注册语种。例示的 `--max-wer 18` 要求每个组词错率均不超过 18%。初测可先不设，结果只表示测量完成。查看 `report.json`，分别检查各组词错率、字符错率、空白、失败与指定关键短语。分组可按语种、线路和语音类型划分，请勿写入客户身份。

## 2. Find a short-window setting · 自动选短窗档位

Use a second CSV with 2–4 s test clips and explicit language prompts. To fit a profile add at least four 1–4 s recordings marked `fit` from other speakers. With more than four fit rows the tool selects four by acoustic coverage. Without any it uses the supplied profile or the standard short window. It checks the B1 short-window baseline for each setting. Also check full-window quality on the same test clips before rollout.

使用另一份表，测试录音 2–4 秒，明确指定解码语种。拟合档案时，另选不同说话人的 1–4 秒录音，标记 `fit`，至少四条。多于四条将按声学特征选择四条。没有拟合录音时使用已提供的档案或标准短窗。短窗串行基线用于约束合批损失，部署前还应对同组测试音频比较完整窗口识别质量。

```bash
C="$HOME/voice-capacity-01"
search=(python3.11 -IBS "$TOOLS/voice_trial.py" capacity
  --registration "$Q/registration.json" --csv /srv/acceptance/short.csv --out "$C"
  --workers 2 --lanes 64 96 --batch-sizes 8 --wait-ms 0 1 --seconds 300
  --seed 2027 --confirm-seed 3141 --max-wer 18 --max-wer-rise-pp 0.5)
"${search[@]}" --plan
"${search[@]}"
```

The example allows 18% WER overall and up to 0.5 percentage points of increase over the matched short serial result. Set your own budget. Here at most eight five-minute replays are needed, plus setup, compilation, serial checks and drain. The second seed is used only for contenders. Inspect the selection in `report.json` and every trial in `search.json`. See [search options](short-search.md). No setting is recommended if the budget, timing or required repeats fail.

示例要求整体词错率不超过 18%，相对于相同配置串行短窗增加不超过 0.5 个百分点。请改用业务预算。最多回放八轮，每轮五分钟，另计启动、编译、串行验证和排空时间。第二个种子只复测仍有机会胜出的配置。`report.json` 给出建议，`search.json` 列出各档详情，另见[详细选项](short-search.md)。没有满足质量、时延和复测要求的档位时不生成启动文件。

## 3. Inspect and start · 核对后启动

Only a successful search writes `start-selected.sh`. It binds the measured model ID, launcher, settings and fitted profile when used. Review it locally and start under the same account with the same state paths and device. Capacity is controlled on the client. Test complete calls before rollout. A recorded prefix replay does not measure the phone network, endpointing, microphone capture or user-perceived latency.

只在获选时生成 `start-selected.sh`，使用本次模型、入口和实测参数，若启用拟合则包含对应文件和摘要。请先在本地检查，沿用原账号、设备和状态目录。服务由操作员启动，路数由客户端控制。短句回放不含电话网络、真实端点和麦克风采集时间，上线前请验证完整通话。

```bash
bash "$C/start-selected.sh"
bash start.sh direct status
```

Exit 0 means the plan ran, the measurement completed within the specified checks, or a setting qualified. Exit 1 means review is needed, including any empty response or missed critical phrase in quality mode. Exit 2 means the trial could not finish. Check local logs and rerun in a fresh directory. The tool never starts a production service on its own.

退出码 0 表示计划生成、测量满足已指定检查或搜索找到档位。1 表示需要复核，例如识别为空、漏关键短语或无档位可推荐。2 表示执行未完成，请根据本地日志处理后更换新输出目录。工具不会自动开启生产服务。
