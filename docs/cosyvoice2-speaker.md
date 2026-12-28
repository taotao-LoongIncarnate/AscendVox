# CosyVoice 2 的独立音色对照

[评测工具](../tools/cv2_speaker_check.py)用独立的 WeSpeaker ResNet34-LM 检查合成音频与目标录音的接近程度，尤其用于复核跨语言合成、声音转换和长句中间的音色变化。它只读本地文件，在 CPU 上运行。报告始终保留 `quality_approved=false`。音色余弦无法测量发音、情绪、自然度或接缝，也不宜用于判断个人身份。请配合[内容回读、波形检查和盲听](tts-evaluation.md)使用。

## 模型与准备

使用 WeSpeaker 团队在 VoxCeleb2 Dev 上训练的 [ResNet34-LM 官方快照](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e)，作者与许可见[原模型卡](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/blob/f0c48c298fd835726c27956a5d617bad7115627e/README.md)及 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。模型来自 [WeSpeaker 项目](https://github.com/wenet-e2e/wespeaker)，可参考 [Wang 等，ICASSP 2023](https://arxiv.org/abs/2210.17016)。本工具直接使用原始 ONNX，未改动权重。仓库及发布包中不包含这些权重。若另行分发，保留原作者、来源与许可证信息并标注改动。录音及其使用权须另行确认。

| 项目 | 固定值 |
| --- | --- |
| 仓库版本 | `f0c48c298fd835726c27956a5d617bad7115627e` |
| 文件 | `voxceleb_resnet34_LM.onnx`，26,530,309 字节 |
| SHA-256 | `7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068` |
| 测试环境 | Linux x86_64，CPU，Python 3.12，torch 与 torchaudio 2.7.1+cpu，onnxruntime 1.22.1，numpy 1.26.4，soundfile 0.13.1 |

准备评测专用的 Python 环境和仓库外的私有目录 `WORK`。仅在需准备模型且获准联网时执行下列取件命令。服务端及评测过程均无需自动下载。

```bash
set -eu
umask 077
base="$(mktemp -d "$WORK/wespeaker.XXXXXXXX")"
model="$base/voxceleb_resnet34_LM.onnx"
curl --fail --location --proto '=https' --proto-redir '=https' --output "$model" \
  'https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx'
printf '%s  %s\n' '7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068' "$model" | sha256sum --check -
```

工具在导入推理依赖前核验模型字节数和摘要，直接把同一份内存数据送入 ONNX Runtime，使用 `CPUExecutionProvider` 和单线程算子。不会读取同目录的代码、YAML、训练检查点或其他权重。该快照通过 ONNX 1.18.0 完整静态检查，opset 14，只有默认域算子，无外部张量。静态检查是本次取件复核的一部分，日常使用只需固定摘要和推理依赖。

## 运行

沿用质量评分的 UTF-8 JSONL 清单。每行包含唯一非空 `id`、语种标签、目标录音和候选 WAV。可同时提供 `baseline` 及另一条获准使用的对照录音 `control_prompt_wav`。启用的字段须覆盖整张清单。建议选择与目标音色不同、录音条件和发音语言相近的对照。声音转换要把**目标音色**放入 `prompt_wav`，源录音可作为对照。所有相对路径以清单目录为准。

```json
{"id":"s01","language":"zh","prompt_wav":"refs/a.wav","control_prompt_wav":"refs/b.wav","candidate":{"wav":"new/000000.wav"},"baseline":{"wav":"previous/000000.wav"}}
{"id":"s02","language":"en","prompt_wav":"refs/a.wav","control_prompt_wav":"refs/b.wav","candidate":{"wav":"new/000001.wav"},"baseline":{"wav":"previous/000001.wav"}}
```

- 只使用本地普通文件，不接受符号链接。清单最多 8 MiB，音频文件最多 32 MiB。支持常见语种标签，例如 `zh`、`zh-CN`、`yue`。已有文本、转写和接缝位置不参与音色评分。请去掉预计算的嵌入，保持每一端都由独立编码器重新提取。
- 提示音为 0.5 至 30 秒的 8 至 96 kHz 单声道或双声道 RIFF WAV，支持 PCM16、24、32 及归一化 Float32。候选与基线为 0.5 至 300 秒、单声道 24 kHz PCM16 WAV。非标准采样率若导致过大的重采样核，需预先转为常用采样率。拒绝截断、非有限、恒值和极低能量录音。低于 2 秒的有效候选仍计分，另报 `short_clips` 以提示稳定性风险。
- 不把输入音频、文本、文件路径、订单 ID、嵌入或音频摘要写入报告。内存中以重采样后的波形指纹检查精确重复，防止目标与对照混用同一录音或把提示本身当作输出。本检查无法排除再编码或裁剪造成的近重复。运行期间保持输入目录不变。

从源码根目录执行。测试命令的第一条只用标准库，真实模型测试使用本地合成噪声。

```bash
python -I -B -S tests/test_cv2_speaker.py
python -I -B tests/test_cv2_speaker.py --model "$model"
python -I -B tools/cv2_speaker_check.py "$WORK/pairs.jsonl" --model "$model" \
  --min-margin 0 > "$WORK/speaker.json"
python -I -B tools/cv2_speaker_check.py "$WORK/long-pairs.jsonl" --model "$model" \
  --window-s 3 --min-window-margin 0 > "$WORK/long-speaker.json"
```

退出 0 表示成功评分且未违反已设门槛，1 表示有门槛未通过，2 表示输入、模型或环境不满足要求。上述 0 只检查分数是否低于对照。正式门槛须使用有授权的业务音色、对照录音、独立样本和听审结果另行校准。

## 解释报告

特征参照[官方提取流程](https://github.com/wenet-e2e/wespeaker/blob/9fecd6cb4f47475d01761d87c826298dff4ef18c/wespeaker/cli/speaker.py)。本工具固定双声道取均值，所有输入统一到 PCM16 幅度后重采样至 16 kHz，不做静音裁剪或 VAD。按 25 ms 帧长、10 ms 帧移、Hamming 窗、无抖动提取 80 维 Kaldi FBank，逐频带减去时间均值，得到 256 维说话人向量。报告原始余弦，范围为 −1 到 1。WeSpeaker CLI 有将余弦映射为 `(cosine + 1) / 2` 的接口，不能直接沿用其阈值。也不要套用同源 CAMPPlus 的门槛。

| 指标或选项 | 计算方式 |
| --- | --- |
| `mean_cosine`、`min_cosine` | 同组各录音到其目标提示的余弦，按条等权平均和取最小值。`--min-cosine` 检查每条候选 |
| `mean_control_cosine`、`min_margin` | 对照录音平均余弦及最小的目标减对照差值。`--min-margin` 检查每条候选，`control_at_least_as_close` 统计差值小于或等于零的条数 |
| `mean_paired_delta`、`worst_regression` | 候选减基线的平均值，以及基线减候选的最大值。全部改善时后者可为负。`--max-regression` 检查最差单条退步，单位是余弦差 |
| `min_window_cosine`、`max_within_clip_range` | 该组对提示余弦最低的窗口，以及每条内部最高与最低窗口分数之差的最大值 |
| `min_window_margin` | 所有可评分窗口中最小的目标减对照差值。`windows_control_at_least_as_close` 计数与整句同理 |
| `distinct_prompt_audio`、`unique_audio` | 前者是全表目标录音的不同波形数，后者按语种和侧别统计不同输出波形数。重复项仍参与平均，波形数不能推算独立音色数 |
| `load_s`、`evaluation_s` | 本地编码器加载及评分的墙钟耗时，均不计入合成吞吐 |

`--window-s` 给出最小窗口长度的整数秒数，范围 2 至 30，默认 3，设为 0 时关闭。将音频秒数除以该值再向下取整，至少两窗才测。把整条按样本数均分为这么多段，保留最后一个采样点，窗口互不重叠。每窗单独提取特征。去直流后的幅度标准差低于 −65 dBFS 时记为 `quiet_windows`，不生成该窗分数。未启用窗口门槛时短句或缺失证据产生空值。设置 `--min-window-cosine` 或 `--min-window-margin` 后，每条候选都须能分成至少两窗，存在无法评分的低能量窗口也会失败。建议为此单列长句清单。

## 实测和反例

2026-12-26，使用[模式复核](engineering-notes.md#cosyvoice-modes)所列官方 0.5B 的已存 WAV，固定种子 1111，使用该轮句尾修正前的增量输出。仅有两份上游示例提示，分别轮作目标与对照。所有说话人分数均在上述 CPU 环境提取。表中中文组含四川话指令与声音转换，粤语另列。两套输出均无评分失败，机器负载会影响计时。

| 合成端 | 语种 | 条数 | 输出秒数 | 平均目标余弦 | 平均对照余弦 | 最小差值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 中文 | 7 | 45.82 | 0.7554 | 0.1431 | 0.5114 |
| CPU | 英语 | 1 | 2.12 | 0.5942 | 0.1878 | 0.4064 |
| CPU | 日语 | 1 | 5.04 | 0.6229 | 0.1610 | 0.4619 |
| CPU | 韩语 | 1 | 4.80 | 0.5523 | 0.2122 | 0.3400 |
| CPU | 粤语 | 1 | 3.20 | 0.7686 | 0.1142 | 0.6544 |
| 910B3 图模式 | 中文 | 3 | 11.68 | 0.7639 | 0.1028 | 0.5984 |
| 910B3 图模式 | 英语 | 1 | 1.92 | 0.6522 | 0.1311 | 0.5211 |

- CPU 输出共 60.98 秒，编码器加载 2.52 秒，评分 4.12 秒。另将 910B3 的 4 条输出与相同请求的 CPU 基线配对，两侧分别为 13.60 与 14.48 秒，加载 2.20 秒，评分 2.23 秒。中文 3 条平均配对差为 +0.0254，英语 1 条为 +0.0580。重复使用同一批录音不能增加样本量。额外检查[声学图复测](engineering-notes.md#cosyvoice-graphs)中同一条 2.24 秒热短句，流式与非流式对提示的余弦分别为 0.7479 和 0.7510。
- 只交换两份提示，保留全部 11 条 CPU 输出不变，五组全部未通过 `--min-margin 0`，11 条均更接近对照。从同一内容的正确与错误配对可以验证评分方向。
- 人工构造局部错音色反例。将 25.08 秒中文长句均分 8 段，只把第 5 段替换成另一目标音色的 3.48 秒声音转换输出中间的 3.135 秒。整句目标余弦从 0.8631 变为 0.8539，目标减对照差仍为 +0.5833，整句门槛通过。最低窗口目标余弦从 0.7660 降至 0.2180，最低窗口差值由 +0.6155 降至 −0.5634。8 个窗口中恰有 1 个更接近对照，`--min-window-margin 0` 返回 1。该拼接也改变了内容和音频边界，只验证筛查能力，不能推断模型发生真实漂移的概率。

模型卡标注英语。文本、语言、时长、录音环境与信号能量都会影响相似度。要验证产品音色质量，还需更多已授权的目标和对照、不同内容的同人复录、分语种校准以及人工盲听。
