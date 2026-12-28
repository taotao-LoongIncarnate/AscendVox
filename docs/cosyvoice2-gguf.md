# 离线导入 CosyVoice 2 的 GGUF 权重

[导入器](../tools/cv2_gguf.py)可以直接转换下表三份完整的语音语言模型，也可以[显式从底模补回一项偏置](#缺偏置的三个版本)再导入另外三份。CPU 将有效权重还原为 FP32，沿用官方分词器、前端、Flow 和 HiFT。运行时使用普通浮点后端，已发生的舍入和量化损失会保留。无需安装 GGUF 运行库。

| 本地输入 | 版本和身份 |
| --- | --- |
| [Tinysoft/Cosyvoice2-0.5B-GGUF](https://huggingface.co/Tinysoft/Cosyvoice2-0.5B-GGUF/blob/8c8443b92b10ee6a95cb70758054e57d9ccbfc74/README.md)，模型卡标注 Apache-2.0 | 提交 `8c8443b92b10ee6a95cb70758054e57d9ccbfc74`，文件 `cosyvoice_q8.gguf`，688,660,480 字节，SHA-256 为 `c4a0cd9d26180dea5d80fe4a3474b5a869b0c7e67f83e0eb49db2224a27b17f8` |
| [Tinysoft FP16](https://huggingface.co/Tinysoft/Cosyvoice2-0.5B-GGUF/blob/8c8443b92b10ee6a95cb70758054e57d9ccbfc74/cosyvoice.gguf)，同一提交 | 文件 `cosyvoice.gguf`，1,290,449,920 字节，SHA-256 为 `4fa1bf80f38f0b0f75ed0c7aab4d0cf5f1822d9db2b65ec7e8cfd061e5e26d49` |
| [Vokra FP32](https://huggingface.co/vokra/cosyvoice2-0.5b/blob/d707e0277e2a29e8fbd3972aec1b6a1cba0192ea/SOURCE.md)，模型卡标注 Apache-2.0 | 提交 `d707e0277e2a29e8fbd3972aec1b6a1cba0192ea`，文件 `cosyvoice2-0.5b.gguf`，2,567,779,936 字节，SHA-256 为 `bf4d5eb7d4be00118be4fa3c2605957e3699185d9dd1159a8710e6e8dd07c4c4` |
| [FunAudioLLM/CosyVoice2-0.5B](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/eec1ae6c79877dbd9379285cf8789c9e0879293d) | 提交 `eec1ae6c79877dbd9379285cf8789c9e0879293d`，使用[下载工具](../tools/cv2_fetch.py)登记的推理文件集合。模型身份为 `cv2-69953e5dfbdd4a2f7057bfc5ecf6e45ebc3647c93c1068b99a9d98823b0cec5c` |

**选取 Tinysoft 浮点版时请选 `cosyvoice.gguf`。** 同一提交中名为 `cosyvoice_f16.gguf`、`cosyvoice_q4k.gguf` 和 `cosyvoice_q6k.gguf` 的三个文件各有 291 个张量，均少了 `output.bias`。官方底模的 6,564 项语音偏置均非零。导入器根据内容识别，默认拒绝缺少偏置的版本，改名不改变判定。其他 GGUF、非官方底模和自定义前端尚未覆盖。导入器固定元数据字节摘要，忽略文件中的分词器和模板。

## 运行与验收

使用 Linux 和项目已有的 Python 3.11 或 3.12、NumPy、PyYAML、PyTorch 2.6 以上及 Safetensors。两个输入独立放置，保持只读，路径不经过符号链接。转换工具不联网，不加载第三方模型代码。官方 `.pt` 沿用[受限 CPU 加载流程](cosyvoice2-import.md#先验证再加载)。目标父目录须已存在，输出目录不得存在，且须在源码、底模及 GGUF 所在目录之外。

```bash
BASE=/srv/models/CosyVoice2-0.5B
BASE_ID=cv2-69953e5dfbdd4a2f7057bfc5ecf6e45ebc3647c93c1068b99a9d98823b0cec5c
SOURCE=/srv/exports/tinysoft/cosyvoice_q8.gguf
OUT=/srv/models/cv2-tinysoft-q8-fp32
python -I -B tools/cv2_gguf.py --model-dir "$BASE" --base-id "$BASE_ID" \
  --source "$SOURCE" --check-only
python -I -B tools/cv2_gguf.py --model-dir "$BASE" --base-id "$BASE_ID" \
  --source "$SOURCE" --output "$OUT"
python -B -m sdk.cosyvoice2 inspect --model-dir "$OUT" --analyze
```

也可以先运行 `python -I -B tools/cv2_prepare.py --source "$SOURCE"`。已选定的输入均报告 `format=gguf` 和文件摘要 `input_id`。`source_format` 区分发布版本。浮点导出另报 `matrix_dtype`，Q8_0 会给出分组量化信息，混合量化版本逐类报告矩阵数。选定输入后，按[统一入口](cosyvoice2-prepare.md)传入 `--input-id`、`--model-dir`、`--base-id` 与 `--output` 即可导入。

1. `--check-only` 只读核对整份数据，浮点和纯 Q8_0 导出按官方 LLM 独立重编码。混合量化矩阵对照独立解码摘要，已有向量逐项对照底模舍入值。该模式不创建模型目录，也不调用推理。出现版本或数值不符时保留原件并复核来源。
2. `--output` 独立核验两份输入身份并分块解码，不重复参考重编码。沿用[现有导入器](cosyvoice2-import.md)的完整形状检查、逐项回读、三组件重载和原子发布流程。输出包含约 2.02 GB 的 `llm.safetensors` 和约 1.06 GB 的其余组件，需为完整模型预留额外空间和回读时的内存。Linux 文件系统须支持 `RENAME_NOREPLACE`，不会覆盖其他进程创建的目标。
3. 保存报告中的 `source_sha256`、`revision`、`base`、`output` 和 `replacements`。输出有独立模型身份，重新建立校准和缓存。正式使用前对同一输入复核内容一致性、音色、接缝、时延与吞吐。参数误差不能直接推断语音质量。

## 缺偏置的三个版本

仅支持上述 Tinysoft 提交中的以下三个文件。指定 `--gguf-base-bias` 后，沿用该官方底模的 `llm_decoder.bias`，先舍入到 BF16，再转为 FP32，与同版本其他向量的精度一致。其余 LLM 参数全部来自导出文件。不要在包含偏置的输入上使用这个选项。合成时使用补齐后的模型，无法据此推断缺偏置的原推理程序会生成相同的语音。

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `cosyvoice_f16.gguf` | 1,289,815,776 | `f625aefc06556fe5e7b99dd8eda81932e4b2fc0e8094dbcbc73fe1e98740812b` |
| `cosyvoice_q4k.gguf` | 501,500,640 | `6c9aad8666e65ff863c157e83eb2688df4d9938bb2069193e77dc620a1f5988d` |
| `cosyvoice_q6k.gguf` | 662,694,624 | `85e858d30e1bda55938f461d120d3293982a3f801d5974ce1a13ff4cbaaa0f69` |

沿用上文的 `BASE`、`BASE_ID`，以下示例先检查输入，再固定摘要导入。

```bash
SOURCE=/srv/exports/tinysoft/cosyvoice_q4k.gguf
SOURCE_ID=6c9aad8666e65ff863c157e83eb2688df4d9938bb2069193e77dc620a1f5988d
python -I -B tools/cv2_prepare.py --source "$SOURCE" --gguf-base-bias
python -I -B tools/cv2_gguf.py --model-dir "$BASE" --base-id "$BASE_ID" \
  --source "$SOURCE" --gguf-base-bias --check-only
python -I -B tools/cv2_prepare.py --model-dir "$BASE" --base-id "$BASE_ID" \
  --source "$SOURCE" --input-id "$SOURCE_ID" --gguf-base-bias \
  --output /srv/models/cv2-tinysoft-q4k-fp32
```

报告中的 `inherited_llm_parameters`、`bias_source` 和 `bias_rounding` 记录补齐的参数名、底模身份和舍入方式。使用 `cv2_optimize.py` 从这三个文件开始寻优时，同样要传入该选项。已有完整输出目录则照常直接使用。

## 格式与映射依据

### Tinysoft

Q8 文件符合[小端 GGUF v3](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/docs/gguf.md)，包含 23 项元数据、170 个 Q8_0 矩阵和 122 个 F32 向量。工具核对全文件摘要、元数据摘要、每个张量名、维数、形状、存储类型、连续且 32 字节对齐的偏移与文件长度。读取期间再次计算摘要，拒绝变化、缺项、重叠和非有限值。

[Q8_0 每组](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-common.h)有一个 FP16 尺度和 32 个有符号 8 位码值。沿连续输入维逐组以 FP32 计算 [`weight = scale × code`](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-quants.c#L556)。该发布版本尺度非负，码值在 −127 至 127，尺度为零的组必须全零。

下表行号从零开始，区间右端不含。这里的语音首行是 151,938，不能套用 GRPO 导出的词表划分。

| GGUF 张量 | SDK 映射与额外检查 |
| --- | --- |
| `token_embd.weight` | `[0,151936)` 文本嵌入，与 Qwen2 文本头共享。`[151936,151938)` 是两行任务向量，`[151938,158502)` 是语音嵌入，末 26 行必须为零 |
| `output.weight` 与 `output.bias` | 只取 `[151938,158502)` 作为 `llm_decoder`，保留 6,561 个语音码及 3 个控制项。此前的权重为零，偏置为 −99,840，最后 26 行权重和偏置均为零 |
| `blk.0` 至 `blk.23` | 对应 24 层 Qwen2 的注意力和前馈投影、Q/K/V 偏置及两组归一化权重。按照 GGUF 维度次序恢复矩阵形状，不额外交换 Q/K 通道 |
| `output_norm.weight` | 映射为 Qwen2 最后一层 RMSNorm 权重 |

浮点版也有 292 个张量。按官方 LLM 舍入到 BF16 后，170 个矩阵存为 FP16，122 个向量存为 FP32。两者都使用上表的映射。还原的是 CV2 使用的语音输出空间。GGUF 词表尾部的零偏置与前部的有限负偏置并不等于所有非语音项均被屏蔽，不能据此保证通用 llama.cpp 全词表采样产生相同结果。

### Vokra

本版 GGUF 有 25 个元数据项、295 个原名张量。文件头中矩阵维度与 PyTorch 同序，数据按行连续。导入器不额外转置矩阵，核对每个张量偏移以及张量之间的零填充。输出层偏置直接有 6,564 项。对物理上独立的文本嵌入与文本输出头分别计算完整摘要，要求两者逐字节一致，再按 SDK 的规则绑定为同一张量。另有独立的语音输出头，保留其权重和偏置。

## 复验记录

```bash
python -I -B -S tests/test_cv2_gguf.py
python -I -B tests/test_cv2_gguf.py
python -I -B tests/test_cv2_gguf.py --model-dir "$BASE" --source "$SOURCE"
```

2026-12-26，Linux x86_64，Python 3.12.14、PyTorch 2.7.1+cpu、NumPy 1.26.4、Safetensors 0.5.3，单线程。纯标准库可执行 3 项检查。安装依赖后可运行 9 项，覆盖独立单层合成 GGUF 的全目录转换、回读、共享嵌入、负值和舍入、错误偏置与填充、数据篡改、目标竞争和清理。提供完整 Q8_0 与官方底模后增加全量只读核对，10 项测试全部通过。

独立对照先把官方权重舍入到 BF16，再以 FP32 为每 32 个元素计算最大绝对值除以 127 的尺度，按[参考量化公式](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-quants.c#L273)乘以未收窄尺度的倒数，半整数向远离零方向舍入。仅存储尺度时转为 FP16。向量直接对照 BF16 舍入后的值。这组运算完整复现了该文件中的有效权重，不能据此断定发布者使用了相同程序。

- 真实 Q8 文件的 292 个张量恢复为 294 个独立 SDK 张量。505,725,696 个有效码值、15,803,928 个尺度、78,116 个向量元素全部匹配。额外核对 136,335,004 个非语音头或填充元素。
- 相对官方原始权重，排除重复文本头、掩码和填充后的 L2 误差比为 0.00552772645，最大绝对误差为 0.183494568。`--check-only` 一次耗时 41.545 秒，进程峰值 RSS 2,242,872 KiB。该数字仅反映本次只读核对。
- 整模导入写出 2,023,250,928 字节的 `llm.safetensors`，完成逐项回读和三组件重载。此次输出身份为 `cv2-293950eda6e87ac3f6588befd6317438132f9252195a75a78a7553517d67d34b`，转换工具计时 40.666 秒。机器同时有其他 CPU 任务，写出峰值内存未测，耗时仅作本次运行记录。
- 未指定偏置来源时，真实 Q4_K 文件有 291 个张量，按预期拒绝。当时未检查 Q6_K，后续补查见下文。上述数据不能作为 TTS 音质或昇腾性能结论。

已使用还原权重完成四项 [还原后的合成与回读复核方法](engineering-notes.md#cosyvoice-variants)。

### 2026-12-27 · 浮点导出

同一官方底模，x86-64 CPU，运行包 `a12ba892fca50fe0c8059d22bcd43998af74f12ddacc800ab54127c38a820b09`。读取各发布物的文件头、维度和偏移，独立按官方浮点参数顺序重新编码、补齐对齐字节并流式计算完整 SHA-256。Tinysoft 的 `cosyvoice.gguf`、缺偏置的 `cosyvoice_f16.gguf` 和 Vokra 三个结果均等于各自发布的整文件摘要。另核对两个低位版本的文件头，Q4_K 与 Q6_K 均缺少语音偏置。

另行下载完整的 Tinysoft `cosyvoice.gguf`，用统一入口及独立检查命令复验。505,725,696 个有效矩阵元素和 78,116 个向量元素与预期舍入逐项匹配。相对原始 FP32 参数，L2 误差比 0.00166876029，最大绝对差 0.183494568。已完成小型两种浮点布局的目录发布、组件重载和输出逐项比较。全尺寸复建摘要、参数检查和实际语音验证分开计。

### 2026-12-27 · 混合量化

校验依据为 [GGML 对应块布局与反量化函数](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-quants.c) 和独立的 `gguf==0.19.0`（wheel 摘要 `70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd`）。分别构造 65,536 块 Q5_0、Q4_K 和 Q6_K，随机码值与有限尺度共解出 35,651,584 个 FP32 数据，两套实现逐位相同。反量化过程无新运行依赖。

下载上表两份完整的量化文件，用独立读取器按名称、偏移、有效行截取与 SDK 一致的区域。再用导入器分块检查，两份的有效数据各有 505,725,696 个矩阵元素、71,552 个向量元素，解码摘要全部匹配。每份还检查了 136,183,040 个应为零的非语音及填充元素。与 FP32 底模比较，排除缺失的偏置、重复的文本头和上述零区。

| 文件 | Q5_0 矩阵 | Q8_0 矩阵 | Q4_K 矩阵 | Q6_K 矩阵 | 相对 L2 误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cosyvoice_q4k.gguf` | 133 | 13 | 12 | 12 | 0.0425004953 |
| `cosyvoice_q6k.gguf` | 0 | 146 | 0 | 24 | 0.0070092410 |

因此文件名不能用来推断所有矩阵的位宽。两个版本均须按真实块类型解码，恢复后需重新评估音质和速度。

另行下载上表完整的 Vokra FP32 文件，复核 2,567,779,936 字节和整文件 SHA-256 后，以统一入口识别并执行 `--check-only`。295 个张量中去重后的 505,725,696 个矩阵元素与 78,116 个向量元素逐一对应官方底模，最大绝对差和相对 L2 误差均为零。
