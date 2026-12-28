# 用公开的葡萄牙语人工音素标注检查词界

[FalaBrasil MF 的发布页](https://huggingface.co/datasets/falabrasil/mf/tree/0e4a0ae1762f3e461fc9f753216d9116d74bdc20)将许可标记为 MIT。[语料说明](https://huggingface.co/datasets/falabrasil/mf/blob/0e4a0ae1762f3e461fc9f753216d9116d74bdc20/README.md)称两位说话人的音素时间由人工标注，原始音素表的历史来源不详。该检查读取原始 Praat TextGrid 的 `words` 层，要求词的起止边界与 `phones` 层完全吻合。它能提供独立于模型的时间依据。发布方没有确认人工逐词复听过每条词界。报告保留这一来源，不能把它标为多语言人工验收。

## 输入和命令

在仓库外准备上面固定版本的两个文件。把 `data/female/female.tar.gz` 和 `data/male/male.tar.gz` 放进同一个目录，保留原文件名。测试仅读取用户给定的本地压缩包，核对长度和 SHA-256 后从内存顺序读取，不在磁盘展开。

| 压缩包 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `female.tar.gz` | 13774432 | `a8d2b270ef94c8ee6fabb24c93f0aff94ec5c27cb28d000a0fbcb2c7d81660fd` |
| `male.tar.gz` | 14374848 | `551b9134977a819a60209ea4e42450b585176b2e63ce0efe27e8fd07d3b86d1e` |

只检查数据结构时使用标准库。

```bash
python -B -S tests/test_mf_timing.py
python -B -S tests/probe_mf_timing.py --archives "$MF" --split development --pairs 8
```

给定多语模型的注册目录时使用单线程 CPU FP32。可传 `--stage` 选择独立装配目录。加入 `--transcribe` 会另做一轮完整识别，默认仅衡量固定文本的强制对齐。

```bash
python -B tests/probe_mf_timing.py --archives "$MF" --split development --pairs 8 \
  --registered "$REGISTERED" --transcribe
python -B tests/probe_mf_timing.py --archives "$MF" --split holdout --pairs 8 \
  --registered "$REGISTERED" --transcribe
```

## 如何选样和读数

1. 每份音频与同编号的正字文本、音素层和词层必须一致。仅保留 16 kHz 单声道 PCM16、有序连续的非零区间，词层区间数须与声明一致。词层中的 `_` 代表静音。剔除缺失词面、单词覆盖多个词、正字文本不符、词层与音素边界有偏差的录音。这些检查在模型运行前完成，无效原因可重叠。
2. TextGrid 的终点与 WAV 样本时钟允许一个采样点以内的差异。仅当末词超出音频末尾时把该词终点截至文件长度，保留其余原始时间。报告列出发生差异的数量。计算绝对误差用毫秒。
3. 同一编号的两位说话人都必须合格且有相同的词序列。句子编号为奇数的进入 `development`，偶数的进入 `holdout`，按编号递增取前 `--pairs` 对。相同编号不会跨组。两组使用相同说话人，不能推断换说话人的泛化性能。
4. `raw` 与 `subtitle` 使用完全相同的注册权重、Mel、编码输出和已知词序列。前者是原版兼容的低层 `find_alignment`，后者是高层字幕实际使用的注意力对齐算法。`transcribe` 是用户入口的完整解码，使用葡萄牙语、贪心、禁用 VAD 与上下文、仅文字、词级时间打开、特征末端补零。漏识和多识也影响该路径的分母。
5. `interior_boundaries` 对已经给定文本的两种路径单列内部词界。每个词的起点和终点各计一次，仅剔除录音中首词起点、末词终点。它们都贴近已知文件边缘，计入会高估效果。零时长与反序等结构错误在完整分母内单独记录。正的 `median_signed_ms` 表示模型时间较晚。
6. [词界工具](word-timestamps.md)给出整词覆盖率。这里固定使用两端都在 80 毫秒以内、覆盖率 90% 的诊断门槛。该门槛仅便于复核此次实验。脚本遇到输入不合规或推理失败会报错，性能门槛不达标时仍会正常输出 `metric_pass=false`，不能仅按进程退出码判定质量。

## 独立检查系统性偏移

可将开发集的输出保存到仓库外一个新文件，在保留集启动前固定校准规则。该选项仅用于测试，不影响线上模型。

```bash
python -B tests/probe_mf_timing.py --archives "$MF" --split development --pairs 8 \
  --registered "$REGISTERED" --transcribe > "$DEV_RESULT"
python -B tests/probe_mf_timing.py --archives "$MF" --split holdout --pairs 8 \
  --registered "$REGISTERED" --transcribe --calibration "$DEV_RESULT"
```

开发集字幕路径的全部已知词必须有有效时间。程序核对数据版本、开发集标记、模型 ID、后端和精度。报告是调用方提供的本地输入，须自行确保没有修改，不能代替来源审计。将段内词界的有符号误差中位数舍入到最近的模型帧，保留集处理前即固定该值。正值表示所有内部边界向前，负值表示向后。每段首尾和文字不变，每个词至少保留原始时长与 20 毫秒中的较短者。非连续、重叠或零时长的段保持原样。

`adjusted` 为字幕算法给定文本后的调整值。`transcribe_adjusted` 复用同一次贪心转写，仅按相同规则调整内部词界。这一对照只评估该校准思路能否迁移到同一批说话人的另一些句子，不能将估计的帧数当作其他录音、语种、部署精度或模型的通用常数。
