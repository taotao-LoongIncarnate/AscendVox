# 从标注表准备语音验收 · Prepare recordings from CSV

使用自有模型时，可直接运行[语音试用](voice-trial.md)完成注册、分组评分与选档。See [Quality and capacity from CSV](voice-trial.md) to register a model, score groups and select a short-window setting.

Use a private local folder. Export a UTF-8 CSV next to the recordings. Use a header row with the exact names below. The example is illustrative. Replace each path and reference with your own recording and a human transcript. One recording per line. Pseudonymous IDs help keep people from appearing in both calibration and evaluation.

在录音目录内保存 UTF-8 CSV，首行使用下列英文列名。示例仅演示格式。每条录音填写自己的相对路径、明确的解码语种和人工转写。请用匿名编号区分说话人，避免校准和评测重叠。

```csv
path,language,reference,group,speaker,role,codec
accra/01.wav,en,"Please, call me at five",GH-conversation,g01,test,wav
lagos/02.alaw,en,I will be in Lagos tomorrow,NG-conversation,n01,test,pcma
```

Only `path,language,reference` are required as columns. The two example lines use English. Choose the actual prompt supported by the registered model. Dialect, country and recording format cannot determine the language. Never include customer names in group labels. The score report prints groups. Keep CSV files, private paths, labels, output audio and transcript logs local.

仅 `path,language,reference` 三列必需。请按注册模型支持的提示和录音内容选择语种。国家或编码格式不能决定语种。分组名会出现在报告中，请勿在分组名里写入个人信息。录音、路径、标注、原始日志与文本留在本地。

| Column | 含义 · Meaning |
|---|---|
| `path` | 相对于 CSV，限同一目录内或其子目录。Relative to the CSV inside that folder. |
| `language` | 显式提示，例如 `en`。Use an explicit supported prompt. |
| `reference` | 测试行填完整人工标注，校准行可留空。Full human transcript for test rows. Optional for fit rows. |
| `group` | 默认语种。Public scoring group, defaults to language. |
| `speaker` | 匿名稳定编号，禁止跨校准和测试。Pseudonymous ID. If omitted, speaker overlap cannot be checked. |
| `codec` | 默认 `wav`。Raw mono data requires `pcma`, `pcmu`, `s16le` for 8 kHz or `pcm16k` for 16 kHz PCM16LE. |
| `role` | 默认 `test`。Use `fit` for four or more different calibration clips in short mode. No fitting is required for an unfitted baseline. |
| `request_id` | 可选的唯一匿名编号。Unique opaque ID. Generated in CSV order if empty. |
| `critical_phrases` | 可选的 JSON 数组，例如 `["Lagos",["50","fifty"]]`。Optional ordered phrases. The first form of each alternative must occur in order in the reference. Use CSV quoting for JSON. |

**Audio.** Use mono PCM16 WAV at 8 or 16 kHz, or 8 kHz mono A-law or μ-law WAV. Keep each file within 8 MiB. Split stereo calls before import. Remove packet headers before using raw formats. No resampling of arbitrary rates, VAD, automatic trimming or speaker separation. The phone converter uses the same interpolation as the live phone adapter and emits two samples per 8 kHz input sample. An odd number of original 16 kHz samples can gain one trailing sample after a round trip. Always compare the exact audio used for inference.

**音频。** 支持单声道 8 或 16 kHz PCM16 WAV、单声道 8 kHz A 律或 μ 律 WAV，每文件最多 8 MiB。双声道通话请先拆轨，裸编码请先去掉包头。工具不自动裁剪、分段或分离说话人。8 kHz 每个样本生成两个 16 kHz 样本。若原始 16 kHz 录音长度为奇数，模拟电话往返可能多出一个尾样本。评分请使用推理实际接收的音频。

## Prepare · 制单

From the extracted validation folder, use Python 3.11 with the standard library. No model, network or card is needed. Omit `-S` to use NumPy if installed. Use a new private output directory for each order.

在验证包根目录执行，无需设备、模型和网络。默认仅使用 Python 3.11 标准库。环境已有 NumPy 时可去掉 `-S` 加速电话转换。每次选用新目录。

```bash
umask 077
CSV=/srv/acceptance/calls.csv
OUT="$HOME/voice-trial-01"
python3.11 -IBS tools/voice_table.py --csv "$CSV" --out "$OUT"
```

- Default `short` accepts **2–4 s** test clips. For fitting, add at least four separate `fit` rows of **1–4 s**. Use `$OUT/order.jsonl`, `$OUT/labels.jsonl` and, when present, `$OUT/calibration.jsonl` for [short stream search](short-search.md).
- For normal offline files through 30 seconds, use a separate test-only CSV with `--purpose files`. Use `order.jsonl` as the Direct batch manifest. Use `regional_score.py --references "$OUT/labels.jsonl" --output "$PREDICTIONS"` with the actual `output` JSONL returned by Direct batch.
- For paired evaluation use `paired.jsonl` with the same `labels.jsonl` and recordings. Add `--pair-by-speaker` when preparing if every test row has a speaker ID and the study resamples speakers. This copies the pseudonymous IDs to the private labels as `cluster`.
- The summary records sample counts and clipping introduced by interpolation. A duplicate waveform, missing reference or invalid duration stops import. Correct the reported row and rerun.

短句模式要求测试音频 2–4 秒。需要拟合时加入至少四条独立的 1–4 秒 `fit` 行。普通离线文件可用 `--purpose files`，只含测试行，每条最多 30 秒。`order.jsonl` 用于直通批处理，`paired.jsonl` 用于双端对照，两者共用同一套录音及 `labels.jsonl`。需要按说话人重采样时，所有测试行提供匿名编号，并在制单时加 `--pair-by-speaker`。出现重复波形、缺少标注或时长错误时，按提示修改对应行后再试。
