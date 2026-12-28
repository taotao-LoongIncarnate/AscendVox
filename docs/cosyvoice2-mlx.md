# CosyVoice 2 的 MLX 4 位 LLM 离线导入

[转换工具](../tools/cv2_mlx.py)在 CPU 上解码 24 层 Qwen2 的 168 个 MLX 4 位投影，并导入同一文件里的语音、控制词和解码器权重。输出是独立的浮点 SDK 模型。量化误差仍然存在，运行时使用浮点后端。此转换不提供原生 4 位算子、显存节约或加速承诺。

## 输入与信任范围

准备两个互相独立、位于仓库外的本地目录。先核实模型来源、授权、训练底模和可信摘要，转换期间保持只读。

- 底模使用[官方浮点快照](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/eec1ae6c79877dbd9379285cf8789c9e0879293d)。[快照工具](../tools/cv2_fetch.py)锁定的 `model_id` 是 `cv2-69953e5dfbdd4a2f7057bfc5ecf6e45ebc3647c93c1068b99a9d98823b0cec5c`。请用干净的底模，不要将私有说话人表或其他权重放入此目录。
- MLX 输入使用[公开快照](https://huggingface.co/mlx-community/CosyVoice2-0.5B-4bit/tree/cb3383463f173cb5c630ab2c8eebe35c7333bd20)。[模型卡](https://huggingface.co/mlx-community/CosyVoice2-0.5B-4bit)说明该版本由 mlx-audio-plus 0.1.2 转换。仅允许下表所列的常规文件。缓存、链接、索引、替代配置、加载脚本、外部量化器及其他文件均不参与导入。请把所需文件单独放到干净目录。
- 使用项目锁定的 Linux、Python、PyTorch、Safetensors 和 PyYAML 环境。读取 MLX 文件需要 Safetensors 支持 `U32` 的 PyTorch CPU 视图。无需安装 MLX。工具不会下载权重、导入外部模型代码或执行第三方转换器。

| 文件 | 要求 | 公开版本 SHA-256 |
| --- | --- | --- |
| `model.safetensors` | 必需，公开版本 778,150,706 字节 | `199205e31f3b962da69f4b816f7ce2280723f6ecaafff88aa0caa1811cdc3e54` |
| `config.json` | 必需，固定原始文件 | `8e409468c0e733ed0f725377cd67be76af08673057c177de8141fa055258de84` |
| `tokenizer_config.json` | 可选，固定原始文件 | `46a369aa40642d4be780e4842ea299e08764ff8edc64c2ad7738e04d94a51637` |
| `README.md` | 可选，固定原始文件 | `b4f862c709565bbac0f9d1b3e6337c59844b199c009a5b6234a940e07bf79d8f` |

**客户微调模型**可以在以下两步均指定 `--weights-sha256`，传入训练方独立提供的 64 位小写十六进制摘要。仅支持同一官方底模、同一配置和相同完整布局，允许改变 `qwen2.*` 和 `llm.*` 的参数值。跳过的三个组件必须保留其公开快照中的张量名、形状、类型和全部参数内容。即使指定了可信权重摘要，工具仍会逐项校验。摘要本身不能证明训练来源、通道语义或模型质量。

## 核验与发布

先运行只读核验。工具检查两端身份和完整文件结构，逐张量检查浮点值及解码结果，不写模型。默认的底模和权重摘要已内置。

```bash
BASE=/srv/models/CosyVoice2-0.5B
SRC=/srv/imports/CosyVoice2-0.5B-4bit
python -I -B tools/cv2_mlx.py --model-dir "$BASE" --source "$SRC" --check
```

记录返回的 `input_id`。它绑定格式、底模及实际存在的全部输入文件。下例使用上表四个公开文件齐备时的身份。若省略可选文件或使用经过审核的微调模型，请换成刚才核验所得的值。

```bash
AUDITED=590b183803075eb9f9579e439ef424bfa7d206c758bc0132d9dee842cc4baef3
OUT=/srv/models/CosyVoice2-mlx-restored
python -I -B tools/cv2_mlx.py --model-dir "$BASE" --source "$SRC" \
  --input-id "$AUDITED" --output "$OUT"
python -B -m sdk.cosyvoice2 inspect --model-dir "$OUT" --analyze
```

目标必须位于仓库和两个输入目录之外，父目录已存在，目标目录尚未创建。按张量和底模文件大小估算，完整目录约 2.79 GB。请另留内存用于原模型映射、浮点权重、写出和重载。工具沿用[已有导入流程](cosyvoice2-import.md)，核对原始 ABI、逐张量回读新文件、重载所有组件、复核输入身份，再使用 Linux 原子重命名发布。失败时清理临时目录，避免覆盖已有目标。保存 `base`、`input_id`、`weights_sha256`、`replacements` 和 `output`，用新模型身份重做质量、性能和缓存验证。


## 布局与保留项

公开文件共 2,812 个张量。配置中的 `tokenizer/model.layers` 是该版本的量化范围标记。工具按完整张量清单识别映射，不能凭这一标签推断任意模型可用。

| 组件 | 数量 | 处理方法 |
| --- | ---: | --- |
| `qwen2.*` | 626 | `qwen2.model.*` 对应原生 `llm.model.model.*`。168 个 4 位投影各占三项，其余 122 项为 FP16，包括文本嵌入、归一化和注意力偏置。恢复原生共享的文本嵌入与语言头 |
| `llm.*` | 4 | 去掉首层 `llm.` 后保留 `llm_embedding.weight`、`speech_embedding.weight` 和 `llm_decoder` 的权重、偏置，均为 FP16 |
| `flow.*` | 1,121 | 两种布局的张量数量相同，去掉前缀后仅 19 项同名，15 项同名同形。卷积轴和模块名均有变化，沿用官方 Flow |
| `hift.*` | 246 | 原生 328 项，包括 82 组权重归一化参数。MLX 折叠卷积权重后无法唯一恢复原始参数对，沿用官方 HiFT |
| `campplus.*` | 815 | 保留官方校验过的 CampPlus 和 speech tokenizer ONNX。MLX 文件缺少后者，词表和文本配置也来自官方底模 |

每层导入注意力的 Q、K、V、O 以及 MLP 的 gate、up、down 投影。对形状为 `[O,I]` 的矩阵，`.weight` 是 `[O,I/8]` 的 U32 张量，`.scales` 和 `.biases` 为 `[O,I/64]` 的 FP16 张量。每个整数按[MLX 的低位优先规则](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)依次编码 8 个输入通道。组内偏移 `.biases` 和投影自身的一维 `.bias` 分别处理。用 FP32 计算

```text
g = i // 64
code = (weight[o, i // 8] >> (4 * (i % 8))) & 15
W[o, i] = code * scales[o, g] + biases[o, g]
```

该快照存在负缩放。工具拒绝零缩放、非有限值、超出 FP16 来源范围的解码值、类型或维度不符、缺失和多余张量、重叠区间以及尾部多余数据。AWQ 和 GPTQ 采用不同打包方式，请使用[相应导入器](cosyvoice2-dequant.md)。

## 重现实测

```bash
python -I -B tests/test_cv2_mlx.py
python -I -B tests/test_cv2_mlx.py --model-dir "$BASE" --source "$SRC"
```

两条命令均可加 `--stage` 指向包含 `app` 的装配目录或其 `app` 子目录。默认测试仅在临时目录中使用微型模型，覆盖 7 类投影、绑定、数值边界、组件回读、拒绝覆盖和失败清理。第二条额外对固定公开快照进行只读对照，分段读取官方 LLM，不写完整模型。

单线程 CPU 实测中，126 个浮点张量共 147,977,252 个元素与官方 FP32 转 FP16 的结果逐值相同。168 个投影共 357,826,560 个权重，5,591,040 组中有 2,800,995 个负缩放。将全部投影与官方 FP32 比较，整体相对 L2 误差为 0.09278944，单矩阵最低余弦相似度为 0.99455375，最大绝对误差为 0.09810013。这里测量的是权重差异。真实语音的自然度、内容、音色、连续性和昇腾性能仍需另行验收。

已使用还原权重完成四项 [还原后的合成与回读复核方法](engineering-notes.md#cosyvoice-variants)。
