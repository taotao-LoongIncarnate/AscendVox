# CosyVoice 2 的 AWQ、GPTQ 与 bitsandbytes 离线导入

[转换工具](../tools/cv2_dequant.py)在 CPU 上将 24 层 Qwen2 的 168 个四位或八位投影还原为 FP32，然后通过[现有导入器](cosyvoice2-import.md)组装新的浮点 SDK 目录。适用于已有完整 CosyVoice 2 语音权重、希望沿用浮点后端的客户。量化已经造成的误差会保留。运行时仍使用浮点投影。若目标是减少时延，请对导入的模型重新[校准和实测](cosyvoice2-optimize.md)。

## 执行前核对

从训练方取得浮点底模的 `model_id`、权重来源、量化器版本、实际存储格式及可信摘要。对来源不明的材料，先在断网、只读、限制内存和磁盘的隔离环境中审核。格式与形状验证无法发现所有错误标注的通道顺序、任意比特损坏或训练数据问题。缺少确定的打包规则时，请训练方按已知格式重新导出。

- 底模、输入目录和输出互相独立。底模使用[常规本地模型](cosyvoice2-import.md#准备目录)，须为完整浮点版本。输入是独立的量化 LLM 导出，仅接收下文列出的 JSON、词表和 Safetensors 文件。不要放入代码、二进制训练状态、额外量化配置或目录链接。
- 使用项目锁定的 Linux、Python 3.11 或 3.12、PyTorch 2.6 以上、PyYAML、NumPy 和 Safetensors 环境。工具不联网，不加载第三方量化器或外部模型代码。底模若含 `.pt`，沿用项目的受限 CPU 读取流程。量化来源不接受 `.pt` 和 pickle。
- 准备足够空间写出完整浮点模型和验证数据。转换期间还会映射原模型、暂存还原的权重并回读。下文小样的进程内存不能用于估算完整导入。输入应在整个转换期间只读和稳定。

### 两种完整导出

两种布局都需要 `config.json` 内的 Qwen2 架构和 `quantization_config`。结构字段需与底模的 `CosyVoice-BlankEN/config.json` 一致，包括 24 层、896 隐藏维、4864 中间维、14 个查询头和 2 个 KV 头。可额外声明 `ascendvox_base_id` 与指定底模核对。命令行的布局和格式必须与文件同时吻合。

| `--layout` | 文件、命名空间及其校验 |
| --- | --- |
| `cv2` | `model.safetensors` 或 `llm.safetensors`，二选一。保持原生 `llm.model.model.layers.*` 及所有语音、控制词和解码器参数。词表 151,936 行，`tie_word_embeddings=true`。共享的文本嵌入和语言头至少提供一份，若有两份则须相同 |
| `grpo` | `model.safetensors`，使用 `model.layers.*`，并提供 `tokenizer_config.json`、`vocab.json`、`merges.txt`。可附 `added_tokens.json` 和 `tokenizer.json`。按[上游 GRPO 规则](cosyvoice2-import.md#导入-hugging-face-grpo-导出)校验词表、语音区和未共享头。接受 158,229 或 158,336 行。语音偏置可省略，若存在须保留非语音区负无穷掩码 |

单文件也可换成对应 `.safetensors.index.json` 和索引中列出的全部同目录分片。单一索引至多 64 个分片，分片总计最多 3,072 MiB。逐分片固定 SHA-256，校验索引、每个文件头、字节区间、张量名、形状与类型。提供 `metadata.total_size` 时必须等于张量实际字节数。模型头元数据允许为空或 `{"format":"pt"}`，另支持下述受限旧版 GPTQ 标记。

普通 Qwen2 文本模型、缺少语音层的主干、只替换一部分投影、已融合的 QKV、量化语言头、量化嵌入与未声明的附加张量都会被拒绝。工具不会用底模填补缺项。

### AWQ 和 GPTQ 量化配置

下面列出 `config.json` 中 `quantization_config` 的三种最小示例。只使用与训练方的原始文件相符的选项，不要尝试修改标签来强制导入。

`--format awq-gemm`

```json
{"quant_method":"awq","bits":4,"group_size":128,"version":"gemm","zero_point":true}
```

`--format gptq`

```json
{"quant_method":"gptq","bits":4,"group_size":128,"checkpoint_format":"gptq","sym":true,"desc_act":false}
```

`--format gptq_v2`

```json
{"quant_method":"gptq","bits":4,"group_size":128,"format":"gptq_v2","sym":false,"desc_act":true}
```

- `group_size` 支持 32、64、128 或 −1，最后一种表示整条输入维共用一组。所有投影统一配置，无尾组补齐。每个投影的 `.weight` 换成同前缀的 `.qweight`、`.qzeros`、`.scales`。GPTQ 额外要求 `.g_idx`。打包张量与组编号为 INT32。缩放必须有限且严格为正，接受 FP16、BF16、FP32。保留的其他浮点权重沿用源精度。
- AWQ 只接受 AutoAWQ 的四位 GEMM 和显式零点。`version` 可为 `gemm` 或 `GEMM`。不接受 GEMV、Marlin、ExLlama 重打包、自定义融合以及排除主干投影的配置。
- GPTQ 使用 `checkpoint_format` 或 `format` 之一，精确区分 `gptq` 和 `gptq_v2`。可附同内容的 `quantize_config.json`，解析后各字段、类型和数值必须一致。只有旧版 AutoGPTQ 0.7.1 的 v1 格式允许缺失版本字段，且配置须明确 `is_marlin_format=false`、`damp_percent`，每个文件头都须含该版本完整的位宽、组长、激活重排、阻尼和非 Marlin 标记。未知或冲突的配置应重新导出。
- `desc_act=false` 或 `static_groups=true` 时检查连续的组编号。其他情况按每个原始输入通道的 `g_idx` 查找缩放和零点，要求编号在界内且各组大小相同。不会再次排列输入通道。`sym=true` 时要求所有解码后的零点均为 8。

### bitsandbytes NF4 和 FP4

支持训练方按 [Transformers 的 bitsandbytes 配置](https://huggingface.co/docs/transformers/v4.51.3/quantization/bitsandbytes)保存的完整语音模型。语言模型每个自注意力和前馈投影都要保留 `Linear4bit` 的序列化权重、码表、块尺度和量化状态。单独的 QLoRA 适配器走 [LoRA 导入](cosyvoice2-import.md)。推理或还原时无需安装 bitsandbytes、Transformers 或 CUDA。

以下是导出的 `quantization_config` 示例。检查原文件，保留训练方的实际配置。

```json
{"quant_method":"bitsandbytes","load_in_4bit":true,"load_in_8bit":false,"bnb_4bit_quant_type":"nf4","bnb_4bit_compute_dtype":"bfloat16","bnb_4bit_quant_storage":"uint8","bnb_4bit_use_double_quant":true}
```

* `bnb_4bit_quant_type` 为 `nf4` 或 `fp4`。单独运行转换器时分别传 `--format bnb-nf4` 或 `--format bnb-fp4`。建议使用[自动识别](cosyvoice2-prepare.md)，先只读检查。带底模时，识别阶段验证分片和张量表，完整导入时再核对每个投影的码表、状态与数值。
* 支持按行优先展开的 uint8 权重，每字节先取高四位再取低四位。每 64 个值共用一个尺度。开启二次量化时，先用 256 项映射表解码尺度索引，再乘每 256 个尺度共用的因子，加回偏移。每个投影独立解码。
* 以文件中的单精度码表和尺度还原到 FP32。不同后端可能将码表预先舍入，或将结果先转成 BF16、FP16。请在目标卡复核输出、音色和时延。暂不接收 FSDP 的浮点打包、128 元素块和部分投影量化。

```bash
python -IB tools/cv2_prepare.py --source "$EXPORT" --model-dir "$BASE" --base-id "$TRAINED_ON"
python -IB tools/cv2_prepare.py --source "$EXPORT" --model-dir "$BASE" --base-id "$TRAINED_ON" \
  --input-id "$INPUT_ID" --output "$WORK/restored"
```

`INPUT_ID` 使用第一条命令打印的 `input_id`。也可以将相同来源、底模和身份交给[一键寻优](cosyvoice2-optimize.md)。导入保留原浮点声学组件。若需要 W8A8 推理，请对新模型另作校准。

### bitsandbytes INT8

`bnb-int8` 支持 [Linear8bitLt](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.48.2/bitsandbytes/nn/modules.py) 的行优先权重。训练方的配置含 `"quant_method": "bitsandbytes"` 和 `"load_in_8bit": true`。Transformers 还会写入默认的 `"bnb_4bit_quant_type": "fp4"`。导入器按实际启用的位数识别，同时打开四位和八位的配置会被拒绝。

每个投影须有以下三个张量，允许分片。无论是否分片，都须保存全部投影。

| 字段 | 要求 |
| --- | --- |
| `weight` | INT8 矩阵，形状为输出通道数 × 输入通道数，取值从 −127 到 127 |
| `SCB` | 每个输出通道一个 FP32 绝对值上限，可以为零 |
| `weight_format` | 值为 0 的 UINT8 标量，表示按行存储 |

按 [0.48.2 的顺序](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.48.2/bitsandbytes/_ops.py)先把各行乘以 `SCB`，再乘以 FP32 的 1/127。自动识别报告中的 `group_size=-1` 表示整行一个尺度。沿用上面的 `prepare` 命令即可，也可以用 `--format bnb-int8` 直接转换。输出中保留量化误差。运行时使用 AscendVox 的浮点实现，未移植 LLM.int8 的动态离群通道计算。

## 转换与复核

下例使用固定的 [CosyVoice2-0.5B 官方快照](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/eec1ae6c79877dbd9379285cf8789c9e0879293d)作底模。把路径和身份替换为本地已审核训练记录中的值。目标的父目录须已存在，目标目录必须全新。

```bash
BASE=/srv/models/CosyVoice2-0.5B
TRAINED_ON=cv2-69953e5dfbdd4a2f7057bfc5ecf6e45ebc3647c93c1068b99a9d98823b0cec5c
python -I -B tools/cv2_dequant.py --model-dir "$BASE" --base-id "$TRAINED_ON" \
  --source /srv/exports/cv2-awq --layout cv2 --format awq-gemm \
  --output /srv/models/cv2-restored
python -B -m sdk.cosyvoice2 inspect --model-dir /srv/models/cv2-restored --analyze
```

独立输出沿用原底模的 Flow、HiFT、配置和已核验前端。默认排除底模私有说话人表，已获授权时可用 `--include-speakers`。自定义前端需按原导入器说明核验并显式传入摘要。发布前逐项回读新 LLM、重载所有组件并复核输入，使用 Linux `RENAME_NOREPLACE` 防止覆盖。

保存报告中的 `base`、`input_id`、`output` 和 `replacements`。`input_id` 同时绑定输入文件名、内容摘要、布局和版本。复验时用 `--input-id` 检查内容变化。上线前以原量化器可信参考输出做层级对照，再验收内容、音色、流式连续性和性能。新模型需重新建立校准和缓存。

## AWQ 与 GPTQ 的计算规则及证据

令 `I`、`O` 分别为输入和输出维度，`G` 为组数。每个 INT32 从低位开始存放 8 个无符号四位数，按位移后统一与 15 相与，避免符号扩展。`qzeros` 的形状为 `[G,O/8]`，`scales` 为 `[G,O]`。对原输入通道 `i` 及其组 `g`，用 FP32 计算 `W[o,i] = (code[i,o] - zero[g,o]) × scale[g,o]`。

| 格式 | `qweight` 形状与打包 | 零点解码 |
| --- | --- | --- |
| [AutoAWQ GEMM](https://github.com/casper-hansen/AutoAWQ/blob/88e4c76b20755db275574e6a03c83c84ba3bece5/awq/modules/linear/gemm.py) | `[I,O/8]`，每八个输出按 `0,2,4,6,1,3,5,7` 写入一个整数。权重与零点均做[逆排列](https://github.com/casper-hansen/AutoAWQ/blob/88e4c76b20755db275574e6a03c83c84ba3bece5/awq/utils/packing_utils.py) | 直接取值 |
| [AutoGPTQ v1](https://github.com/AutoGPTQ/AutoGPTQ/blob/b8b41270f3dd5d657aee049d7b64538ab5dd244e/auto_gptq/nn_modules/qlinear/qlinear_cuda.py) | `[I/8,O]`，按输入顺序打包。零点按输出顺序打包 | 存储值加 1。拒绝存储值 15，避免将旧编码的零点下溢误解为 16 |
| [GPTQModel v2](https://github.com/ModelCloud/GPTQModel/blob/8b6cc75193d237b727ffed004fca5b17b484f87b/gptqmodel/nn_modules/qlinear/torch.py) | 与 v1 相同，按[明确的格式标记](https://github.com/ModelCloud/GPTQModel/blob/8b6cc75193d237b727ffed004fca5b17b484f87b/gptqmodel/quantization/config.py)选择 | 直接取值 |

### 本地验证

```bash
python -I -B -S tests/test_cv2_dequant.py
python -I -B tests/test_cv2_dequant.py
python -I -B tests/test_cv2_dequant.py --model-dir "$BASE"
```

2026-12-26，在 Linux x86_64、Python 3.12.14、PyTorch 2.7.1+cpu、NumPy 1.26.4、Safetensors 0.5.3 上以单线程运行。仅标准库可执行 5 项格式检查。装好依赖且提供官方底模时，19 项全部通过。测试包括全尺寸 295 个逻辑张量的形状核对、独立整数打包、缩小到单层 7 个投影的完整导入、分片交叉索引、语音区拆分、错误零点、缺失和额外张量、重排、文件变化及并发目标创建。缩小模型均在临时目录中写入和回读。

官方样本先核验原版 `llm.pt` 大小和 SHA-256，再受限内存映射。仅取首层 `q_proj.weight` 的前 128 行、256 列，用分组长度 128 的简易量化器构造三种测试输入。通过独立 Python 整数打包器写入 Safetensors，将导入器输出与未打包的 NumPy 算术逐项比较，并用 4 组输入复核线性层。

| 测试编码 | 比较元素数 | 相对独立解量化的最大绝对误差 | 相对原始切片的 L2 误差比 |
| --- | ---: | ---: | ---: |
| AWQ GEMM 非对称 | 32,768 | 0 | 0.10423 |
| GPTQ v1 对称、重排 | 32,768 | 0 | 0.12670 |
| GPTQ v2 非对称、重排 | 32,768 | 0 | 0.10326 |

对比只验证存储格式和解量化算术。测试未运行 AWQ 或 GPTQ 训练算法，三组量化取值不同，不能比较算法优劣。尚未用完整第三方 W4 模型做全尺寸导入、语音质量或昇腾性能验收。
