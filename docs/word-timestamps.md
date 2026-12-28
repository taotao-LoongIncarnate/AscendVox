# 检查 Whisper 词级起止时间

`tools/check_word_timestamps.py` 读取带词界标注的本地 JSONL 及转写命令生成的 `transcript.json`。使用 Python 标准库与仓库中的文本规范化函数，检查时无需加载模型或访问网络。建议先用留出集固定容许误差和最低覆盖率。

## 准备数据

研究仓库和独立构建树使用 `tools/check_word_timestamps.py`。在原生运行包中可把命令中的脚本路径改为 `"$RELEASE/app/evaluation/word_timestamps.py"`。两处共用一份标准库实现。

每条录音单独转写，启用 `--word-timestamps`。同一清单按原始录音时间轴以秒为单位，每行一个 JSON 对象。以下为合成示例，仅演示格式。

```json
{"request_id":"clip-01","duration":2.0,"transcript":"runs/clip-01/transcript.json","words":[{"word":"Good","start":0.15,"end":0.48},{"word":"morning","start":0.52,"end":1.15}]}
```

- `request_id` 和 `transcript` 均在清单内唯一。路径相对于清单所在目录，最后的文件名必须为 `transcript.json`。只读本地普通文件，拒绝绝对路径、上级目录和路径上的软链接。工具面向 Linux 环境。
- `duration` 为完整录音长度。转写结果中 `info.duration` 与清单的差异应不超过 16 kHz 的一个采样点，另有 1 微秒浮点余量。
- `words` 按时间顺序排列。每个词须有非空词面，起止时间非负，区间长度为正，不重叠且不越出录音。多说话人重叠语音需要分别制作单声道标注。纯静音参考可用空列表。
- 同一轮只使用同一种标注来源。`--reference-source human` 表示调用方声明采用人工词界，`phone_derived` 表示由人工音素推导的词界，`automatic` 表示自动对齐或其他模型生成，`synthetic` 表示合成。工具无法认证来源。自动和合成标注可用于检查流程，不能替代独立人工真值。

## 运行

以下示例要求每个有效配对的起点、终点误差分别不超过 80 毫秒，满足要求的词同时覆盖至少 90% 的参考词和 90% 的预测词。这两个数值只用于演示，需按客户场景选择。

```bash
python -B -S tools/check_word_timestamps.py \
  --references /data/quality/labels.jsonl --reference-source synthetic \
  --tolerance-ms 80 --min-coverage 0.90 --expect-id "$MODEL_ID"
```

`--expect-id` 可省略。提供时，缺少或不匹配的模型 ID 单独计数，相关录音按漏词处理。脚本向标准输出写一份 JSON 汇总，不输出原文、路径或录音编号。返回码 0 表示本次指定指标满足条件，1 表示未满足，2 表示输入或设置错误。

## 判读结果

1. 按已有的 NFC、大小写归一和 Unicode 字母、数字、组合记号规范化每个词。标点不影响同词比较。标注中的单个词始终是一个评测单元，含空格、缩写和中文分词的标注需要先统一口径。`annotated_unit_error_rate` 统计标注单元编辑错误，不能直接替代不同切词规则下的 WER。
2. 先计算最少词面编辑次数，整个匹配过程不使用预测时间。汇总替换、删除、插入时按对角、删除、插入顺序处理并列。只有在所有最短编辑路径上都指向同一预测词的精确匹配可计时。重复词存在多种对应时计入 `ambiguous_reference_words`，不挑时间误差最小的一组。
3. `onset_absolute_ms` 和 `offset_absolute_ms` 分别是这些配对中有效起止时刻的绝对误差。P50 和 P95 用向上取整的顺序统计量。没有有效配对时返回 null。`above_tolerance_fraction` 的分母为有效计时配对数。
4. `within_reference_fraction`、`within_prediction_fraction` 分别按全部参考词和全部可读预测词计，`coverage` 取两个比例的较小值。漏词、错词、额外词和歧义匹配均不能提高覆盖率。缺失的转写文件按该录音全部漏词处理。
5. 缺文件、身份不匹配、非静音参考对应空结果、缺失词列表、无效时间、零时长、逆序、重叠、越界、词面不能复原原文以及录音长度不符均单列计数并判未通过。全库没有有效计时配对也无法通过。即使输出返回码为 0，还需单独核对标注来源、语种覆盖、样本量、识别质量和部署稳定性。

一个录音的完整编辑矩阵默认最多 8,000,000 单元。其大小为参考词数加一乘以预测词数加一。录音过长时请按有独立标注的片段拆分，或按可用资源调整 `--max-cells`。拆分时参考与转写应使用同一时间原点。脚本不会对长序列降采样或近似对齐。

## 排查强制对齐与前端差异

本地准备同一权重对应的注册目录和原版 CT2 导出。两个环境分别安装 AscendVox 和 faster-whisper 1.2.1。清单每行包含相对路径 `path`、`language` 和非空 `reference`。音频必须是 16 kHz、单声道、16 位、时长在 40 到 28,720 毫秒之间的 WAV。脚本固定使用单线程 CPU FP32。涉及记录、语种、模型和头选择的可比性需独立核实。

```bash
python -B tests/compare_python_alignment.py \
  --upstream-python "$FW_ENV/bin/python" --upstream-model "$CT2" \
  --registered "$REGISTERED" --manifest "$CLIPS"
```

脚本固定输入为参考文本的小写形式并加一个前导空格。给每条录音插入 1280 毫秒数字静音，分别让 240、880、617 毫秒位于录音前方。两侧都用实际输入的 Mel 帧数和特征端补零，先比对 Mel、词元与原始词组的摘要。报告包含两类测量。

1. `raw_vs_upstream` 和 `max_probability_delta` 比较两份 `find_alignment` 输出。兼容度高只能说明这两个实现的结果接近。
2. `upstream`、`raw`、`subtitle` 各自比较已知的 640 和 377 毫秒平移是否改变相对词界。后者不能被 20 毫秒整除。`subtitle` 表示同一编码结果和指定文本下的字幕对齐算法，不包含文本解码、语言检测、VAD 或时间词选段。固定起点可能把整段前置静音算到首词，报告保留零时长数和最大残差。

这里的 `automatic_relative_shift` 没有人工标签。测试数据只能用于兼容性与稳定性检查。独立人工词界仍需使用前面的验收入口。

## 进一步验证

[MF 实验](mf-timing.md)使用独立的原始词层和人工音素时间。若自有数据中也出现稳定的段内词界偏差，可通过[独立校准与验收](word-time-calibration.md)估计偏移，再检查另一批录音是否真正受益。
