# 导入本地 CosyVoice 2 权重

适用于 [FunAudioLLM/CosyVoice2-0.5B](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/eec1ae6c79877dbd9379285cf8789c9e0879293d) 和相同网络结构的合并微调模型。导入器只处理本地文件，不下载材料，不运行模型目录里的 Python、HyperPyYAML 构造器或 `!ref` 表达式。建议把已核实来源的完整目录只读挂载到推理环境。模型运行期间保留原文件不变，释放使用该版本的进程后再回收目录。

## 准备目录

使用常规文件。对带有缓存符号链接的快照，先在可信来源端导出独立目录。以下示例中每个推理组件可以单独换成同名 `.safetensors`，每个组件只保留一个版本。

```text
model/
├── cosyvoice2.yaml
├── llm.pt
├── flow.pt
├── hift.pt
├── campplus.onnx
├── speech_tokenizer_v2.onnx
└── CosyVoice-BlankEN/
    ├── config.json
    ├── tokenizer_config.json
    ├── vocab.json
    └── merges.txt
```

- 推理参数全部来自三个组件。原包中的 `CosyVoice-BlankEN/model.safetensors`、批量语音分词器和 TensorRT 用的 Flow 导出图无需另行提供。
- 可选的 `spk2info.pt` 存放说话人向量或提示特征。仅导入已获授权的音色。说话人表和校准材料随模型隔离，避免混用客户数据。
- 根目录的 `config.json`、`configuration.json` 及 BlankEN 中的 `generation_config.json`、`added_tokens.json`、`special_tokens_map.json`、`tokenizer.json` 存在时参与版本识别。
- 运行时只加载完整目录。单组件训练快照、Safetensors 分片、Qwen2 LoRA、rsLoRA、DoRA 和 GRPO 格式可先用下文的独立工具导入。完整的 [AWQ GEMM 与 GPTQ 四位导出](cosyvoice2-dequant.md)可以离线还原为浮点模型。另有 [MLX 仿射 4 位](cosyvoice2-mlx.md)及 [Tinysoft 浮点、Q8_0、混合 Q4_K 或 Q6_K 与 Vokra FP32 GGUF](cosyvoice2-gguf.md) 的受限导入路径，只替换语言模型。加载后运行浮点推理。尚未支持分布式优化器状态、混合多个家族的目录、TorchScript、旧式非 ZIP pickle、任意布局的 GGUF 及自定义模型代码。

### 自定义 ONNX 前端

默认仅接受上述快照的两份官方前端。若需替换，先独立审核新图的来源、外部数据、算子、输入输出形状和资源上限。向 `inspect_model` 传入 `trusted_frontends` 字典，键为 `campplus.onnx` 或 `speech_tokenizer_v2.onnx`，值为通过可信渠道取得的 64 位小写 SHA-256。未指定的前端仍须匹配官方版本。转换工具的对应参数为 `--campplus-sha256` 与 `--speech-tokenizer-sha256`。

信任项由调用方传入，不随导出的模型目录继承。重新部署时由部署方再次显式指定。推理前会复验传给 ONNX Runtime 的实际字节。确认摘要能校验文件身份，图的行为和资源消耗仍需单独验收。

## 先验证，再加载

在研发目录使用 Python 3.11 或 3.12。元数据检查需要 PyYAML 6，读取 `.pt` 需要 PyTorch 2.6 或更新版本，读写 `.safetensors` 还需要 safetensors。请使用部署方案锁定的依赖版本。

```python
from models.cosyvoice2.inventory import inspect_model
from models.cosyvoice2.weights import analyze_weights, load_speakers

model = inspect_model("/srv/weights/my-cv2")
print(model.summary())
print(analyze_weights(model))
speakers = load_speakers(model)
model.verify()
```

1. `inspect_model` 校验推理配置、分词词表、文件布局和存储编码，计算权重及配置两组 SHA-256。摘要中的 `reference_match` 仅在全部已登记文件与指定官方快照完全吻合时给出版本号。其他组合显示 `null`，仍可继续检查兼容性。
2. `analyze_weights` 逐组件执行受限 CPU 加载。检查投影和词表绑定、完整张量名与形状、数值有限性、实际参数总量和各 dtype 元素数。`.pt` 用 `weights_only=True` 和只读用途的私有内存映射。模型权重、前端 ONNX 和说话人数据仍须来自可信来源。对未经信任的导入文件，另用限额、离线的隔离环境复核。
3. `verify` 重算清单。组件映射前后还会比对文件状态。替换检查点、配置、词表、前端或说话人表会改变模型身份。切换版本时重新建立图、提示缓存和校准记录。
4. 以上步骤验证本地导入。启动推理后还需检查 ONNX 前端、音色记录的模式和形状、端到端声学输出、设备算子精度和吞吐。

文件大小上限按 MiB 计，LLM 3072、Flow 768、HiFT 192、CAMPPlus 128、语音分词器 768、说话人表 256。每份 `.pt` 最多 16384 条 ZIP 记录，中央目录和 `data.pkl` 分别限 2 MiB，拒绝压缩和加密记录。限制文件体积无法保证反序列化后的进程内存上限。

## 兼容范围

| 范围 | 已实现的检查 |
| --- | --- |
| 语言模型 | Qwen2 24 层，隐藏维 896，14 个查询头，2 个 KV 头，词表投影 151936，输入输出词嵌入共享。接受仅保存共享参数其中一份的导出。词表需包含全部 256 个字节符号，新增控制词元须遵循原版 ID 顺序 |
| 音频模型 | 25 Hz 语音词元、6561 个码、80 维 50 Hz Mel、192 维音色向量、24 kHz HiFT。前瞻 3 个词元，训练块长支持 1 至 256，编码器和估计器块长需要一致 |
| 配置 | 校验官方 RAS、CFM、声学特征和 HiFT 参数。允许训练用的损失与 dropout 设置不同。YAML 重复键、别名、未识别的推理结构和不匹配的采样率会被拒绝 |
| 微调 | 接受同形状的 FP32、FP16、BF16 张量。支持统一的 `module.`、`_orig_mod.`、`model.` 和组件名前缀、`state_dict` 等单一包装、整数 epoch/step 字段、HiFT 的 `generator.` 及早期 weight norm 键名 |
| 量化 | 仅支持下述显式标记的 INT8 逐行权重。量化元数据和缩放必须完整。未声明的整数权重会被拒绝 |

## 从训练产物组装新模型

使用 `tools/cv2_import.py` 把一个或多个训练产物与原始浮点底模合并。工具不会沿适配器配置查找、联网下载或另选底模。先核对训练方的模型版本、词表、前端和检查点摘要。命令要求提供训练记录中的完整 `model_id`。只有本地底模匹配此值才继续。来源不明且缺少底模记录时，单靠投影形状无法证实适配器与底模之间的关系。

示例假定训练使用了上述固定官方快照，并且已核对输入来源。`/srv/models` 需已存在，输出目录名必须全新。检查点、底模、输出和源码分开存放。

```bash
BASE=/srv/models/CosyVoice2-0.5B
TRAINED_ON=cv2-69953e5dfbdd4a2f7057bfc5ecf6e45ebc3647c93c1068b99a9d98823b0cec5c
python -I -B tools/cv2_import.py --model-dir "$BASE" --base-id "$TRAINED_ON" \
  --llm /srv/checkpoints/llm/epoch_8_whole.pt \
  --flow /srv/checkpoints/flow/model.safetensors.index.json \
  --hifigan /srv/checkpoints/vocoder/epoch_2_whole.pt \
  --output /srv/models/cv2-finetuned
python -B -m sdk.cosyvoice2 inspect --model-dir /srv/models/cv2-finetuned --analyze
```

每个组件只能指定一个来源。未指定的组件连同词表、配置和已校验前端逐字节复制。说话人表默认排除，确需复制时先确认音色授权并加 `--include-speakers`。底模使用自定义前端时，提供上文的两个 SHA-256 参数。与原模型一样，输出部署时还需重新给出自定义前端的可信摘要。

| 输入 | 作用及验收 |
| --- | --- |
| `--llm`、`--flow`、`--hift` | 替换整个对应组件。接受原生 `.pt`、`.safetensors` 或 `.safetensors.index.json`。支持[上游 torch_ddp 保存](https://github.com/FunAudioLLM/CosyVoice/blob/06becc8476ae40d1cb9afe8143e7311e650a301c/cosyvoice/utils/train_utils.py)的整数 epoch、step 和完整张量表。要求组件全量，缺失层不从底模补齐 |
| `--hifigan` | 与 `--hift` 二选一。处理[完整 GAN 快照](https://github.com/FunAudioLLM/CosyVoice/blob/06becc8476ae40d1cb9afe8143e7311e650a301c/cosyvoice/hifigan/hifigan.py)，只允许 `generator.` 和 `discriminator.` 两组参数。校验后仅保留完整生成器，报告省略的判别器张量数 |
| `--lora` | 以本地 PEFT 目录替换 `--llm`。在 CPU 合并 Qwen2 的 LoRA、rsLoRA 或 DoRA 投影，支持按层或按投影指定秩和 alpha，再写出完整 LLM |
| `--grpo` | 以本地[上游 GRPO](https://github.com/FunAudioLLM/CosyVoice/tree/06becc8476ae40d1cb9afe8143e7311e650a301c/examples/grpo/cosyvoice2) 合并后的 Hugging Face 目录替换 `--llm`。将扩展词表拆回 CosyVoice 2 的文本、语音、控制词嵌入和语音投影 |

各索引包含 `weight_map`，可带 `metadata.total_size`。最多 4,096 个张量、64 个同目录分片。每个键必须出现在指定分片，若给出总字节数，需与张量实际占用一致。拒绝目录跳转、链接、重复键、额外张量和非浮点编码。各组件文件总量按前文限制，完整 GAN、GRPO 和 LoRA 的额外上限分别为 1,024、3,072、512 MiB。DeepSpeed、FSDP 的训练状态需由训练方先导出完整权重或标准分片。

### 合并 LoRA、rsLoRA 和 DoRA

```bash
python -I -B tools/cv2_import.py --model-dir "$BASE" --base-id "$TRAINED_ON" \
  --lora /srv/checkpoints/adapter --output /srv/models/cv2-adapted
```

目录需包含 `adapter_config.json` 与 `adapter_model.safetensors` 或对应分片索引。接受 PEFT 直接保存及带 `.default` 的 A、B 键。支持将适配器挂到 `Qwen2LM`、`Qwen2Encoder`、`Qwen2ForCausalLM` 或 `Qwen2Model`。目录中所有投影须使用同一种命名方式。PEFT 在未设置任务类型时可能写入 `auto_mapping`，工具只核对上述已知类名、模块名和对应投影前缀，不导入声明的模块。若配置额外声明 `ascendvox_base_id`，必须与 `--base-id` 相同。通用的 `base_model_name_or_path` 路径字符串不会被访问，不能用它代替训练记录。

- `peft_type` 为 `LORA`，`bias` 为 `none`，`target_modules` 是 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj` 中的非空子集。覆盖全部 24 层或显式 `layers_to_transform`。每层的投影必须各有且仅有一对匹配的矩阵。
- 默认秩 `r` 为 1 至 256，`lora_alpha` 大于 0 且不超过 65,536。`rank_pattern` 和 `alpha_pattern` 可分别覆盖这两个默认值，取值范围相同。按 [PEFT 的匹配规则](https://github.com/huggingface/peft/blob/v0.15.2/src/peft/tuners/lora/model.py)使用挂载前的模块路径，省略 `base_model.model.` 包装和末尾的 `.weight`。支持完整路径、以点分隔的路径后缀和投影名。前导 `^` 限定从路径开头匹配，末尾 `$` 可省略，点可写为转义形式。
- 例如，挂到 `Qwen2ForCausalLM` 时，以下配置片段将各层的 Q 投影设为秩 4，第 0 层的 up 投影设为秩 2。第 1 层 Q 的 alpha 为 9，各层 up 的 alpha 为 11。其余位置使用对应的默认值。

```json
{
  "r": 3,
  "lora_alpha": 7,
  "rank_pattern": {"q_proj": 4, "layers.0.mlp.up_proj": 2},
  "alpha_pattern": {"^model.layers.1.self_attn.q_proj": 9, "mlp.up_proj": 11}
}
```

CPU 以 FP32 计算 `V = W + scale × (B @ A)`。普通 LoRA 的 `scale = alpha / r`，设置 `use_rslora=true` 时用 `alpha / sqrt(r)`。启用 `use_dora=true` 后，按 [PEFT DoRA 合并逻辑](https://github.com/huggingface/peft/blob/v0.15.2/src/peft/tuners/lora/layer.py)将 V 的每一行乘以该行的幅值与 L2 范数之比。两项开关可同时使用。每个 DoRA 投影必须提供长度等于输出行数的一维幅值向量。[PEFT 导出](https://github.com/huggingface/peft/blob/v0.15.2/src/peft/utils/save_and_load.py)的键以 `.lora_magnitude_vector` 结尾，带 `.default` 的 A、B 则搭配 `.lora_magnitude_vector.default.weight`。缺失幅值、方向范数为零或非有限值都会导致导入失败。

合并完成后转回各投影的原始数据类型。报告 `replacements.llm.changed` 给出实际发生数值变化的矩阵数。统一参数时保留 `rank` 和 `scale`，使用覆盖配置时改由 `groups` 按实际的秩、alpha 和缩放因子给出投影数。

旧版 PEFT 保存配置时会重排键的顺序。若同一字段的多条规则为同一投影给出不同取值，无法可靠恢复训练时的优先级，工具会拒绝导入。也不接受未命中目标的规则、任意正则表达式、PiSSA、QALoRA、附加偏置、`modules_to_save` 或量化底模。遇到这些情况，请由训练方在原框架中导出合并后的完整权重。部署时加载固定模型，不支持运行时热切换适配器。

### 导入 Hugging Face GRPO 导出

```bash
python -I -B tools/cv2_import.py --model-dir "$BASE" --base-id "$TRAINED_ON" \
  --grpo /srv/checkpoints/merged_hf_model --output /srv/models/cv2-grpo
```

目录需包含 `config.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt` 和 `model.safetensors` 或对应分片索引。若有 `tokenizer.json`、`added_tokens.json`，同时核对其中的词表和编号。工具直接检查 JSON 和文本，不运行外部模板或分词器。

按[上游扩展词表布局](https://github.com/FunAudioLLM/CosyVoice/blob/06becc8476ae40d1cb9afe8143e7311e650a301c/examples/grpo/cosyvoice2/pretrained_to_huggingface.py)，文本词与控制符共 151,663 项。后续 6,561 个语音码和三个结束符占据 151663 至 158226，最后两个控制词是起始和任务标识。接受 158,229 行或补齐到 158,336 行。导出时分离与 151,936 行文本表重叠的前 273 个语音行，保留共享文本嵌入。训练后无语音投影偏置的导出按上游补零。带偏置的导出要求语音区有限，区外均为屏蔽值负无穷，只保留语音区。普通 Qwen2、只含语音嵌入的 vLLM 权重和未知扩表布局均不兼容。

### 输出与重新验收

[微调权重复核](engineering-notes.md#cosyvoice-variants)给出一套已实际导入的公开模型、固定摘要、独立身份、成对合成结果和失败记录。

在支持 Linux `renameat2(RENAME_NOREPLACE)` 的文件系统上使用。工具在目标父目录中临时组装，替换项转为 Safetensors，按张量回读比对原有精度和数值，重载全部组件后才原子发布。即使并发进程已创建同名空目录也拒绝覆盖。为输出预留一份完整模型空间，将输入只读挂载到受控环境，避免其他进程同时改写。导入不会执行额外的模型代码或自动启动设备。

保留命令返回的 `base`、`input_id`、`output` 和 `replacements`，分别记录底模、各替换输入、导出模型及组件摘要。可用 `--input-id` 对照已审核的导入记录，检查输入文件名、分片或内容变动。重新部署时核对输出 `model_id`。独立重做数值、发音、音色、流式连续性和时延验收，再建立新模型的量化校准、计算图及性能计划。

## 导出与量化

在仓库和输入目录之外指定全新的目录。工具在独立临时目录中写入、逐张量回读比对、复验三组件及源清单后才会改名发布到目标路径。默认省略说话人表。若已获授权且确需复制，另加 `--include-speakers`。

```bash
python -B tools/cv2_convert.py --model-dir /srv/weights/my-cv2 --output /srv/weights/cv2-dense
python -B tools/cv2_convert.py --model-dir /srv/weights/my-cv2 --output /srv/weights/cv2-i8 --quantize qwen2-int8-row
```

第二条命令量化 Qwen2 的 24 层 Q、K、V、O、gate、up、down 投影。每行取绝对峰值除以 127 作为 FP32 缩放，全零行取 1，权重舍入到 −127 至 127。缩放与对应矩阵同文件，键名追加 `.scale`，元数据 `ascendvox_quantization` 为 `qwen2-int8-row`。其他参数保持原始精度。加载时投影还原到 FP32，当前收益仅限文件存储。部署前需要另做语音质量回归，尤其是发音、音色和长文本稳定性。

### 已复核的 CPU 结果

2026-12-26 使用上述官方快照和 PyTorch 2.7.1+cpu，两个 CPU 线程，三份原始参数与浮点、INT8 两种导出均通过严格加载。共 639,174,467 个独立参数，LLM 505,803,812 个，Flow 112,549,360 个，HiFT 20,821,295 个。INT8 导出时 168 个投影的整体相对 L2 误差约为 0.009004，LLM 文件由 2,023,316,821 字节降到 951,007,928 字节。该误差衡量权重变化，不说明音质、实时率或 NPU 加速比例。

```bash
python -B tests/test_cv2_inventory.py
python -B tests/test_cv2_inventory.py --model-dir /srv/weights/my-cv2
python -B tests/test_cv2_inventory.py --model-dir /srv/weights/cv2-i8
```

未提供模型目录时只使用临时合成数据。缺少可选依赖会显示跳过的用例。第二、三条命令各自追加一次真实本地加载和身份复核。

### 微调格式复核

2026-12-26，在共享 x86_64 CPU 上使用上述官方浮点底模、两个计算线程、PyTorch 2.7.1+cpu 和 Safetensors 0.5.3。以本地构造的训练产物测试两个完整的导入和推理流程。下表每行各运行一次，均无失败。语音测试使用同一公开短提示、9 个汉字的单句和种子 1111，缓存提示特征后调用非流式 SDK。导入包括校验、写入和回读。合成不含模型加载和提示提取。

| 导入样本 | 逐项验证 | 导入墙钟 | SDK 合成墙钟 | 音频长度 |
| --- | --- | ---: | ---: | ---: |
| 按 GRPO 扩表的 BF16 权重，4 个分片，带屏蔽偏置 | 295 个张量与独立构造的预期值逐值相等，含前 273 行重叠区域 | 52.12 s | 44.05 s | 2.44 s |
| 官方 FP32 加固定种子的低秩矩阵，24 层 Q、V，秩 4，缩放 2 | 48 个更新项与独立矩阵计算在绝对误差 1e-8 内一致，未修改项逐值相等 | 67.11 s | 53.53 s | 2.64 s |

两条音频均为有限值，均方根分别为 0.0722、0.0976。这里只测格式、模型绑定和 SDK 可执行性。没有使用客户权重、真实强化学习效果数据或设备加速结果，无听审和质量结论。

另做两组全尺寸权重复核，每组各成功一次，均未测合成性能。

- 将同一组 LoRA 矩阵按 A、B 分为两份，并同时导入由官方 HiFT 和随机初始化的上游判别器组成的 GAN 快照。一次组装 71.74 秒，成功导出与单文件版本摘要相同的 LLM，生成器 328 个张量逐值相等，144 个判别器张量全部排除。
- 将官方 Flow 转为三个 BF16 分片，统一加 `module._orig_mod.` 前缀。以单线程低优先级组装耗时 124.48 秒。导出 225,233,496 字节，全部 1,121 个张量与直接转成 BF16 的原值逐值相等。

以下第一条命令运行本地合成数据测试，含 FP32 和 BF16 的分层 rsLoRA 与 DoRA 组合导入及回读。第二条在另装 PEFT 的独立参考环境中，离线构造随机 Qwen2，直接读取 `save_pretrained` 保存的适配器，逐张量比较工具与 `merge_and_unload(safe_merge=True)` 的结果。推理环境无需安装 PEFT。

2026-12-26 在单线程 x86_64 CPU 上用 PyTorch 2.7.1+cpu、Safetensors 0.5.3、Accelerate 1.6.0 复核。分别使用 PEFT 0.15.2、0.17.1 配合 Transformers 4.51.3，以及 PEFT 0.22.0 配合 Transformers 4.57.6。每套环境各运行六组，均无失败，FP32 全模型最大绝对差均为 0。每套覆盖 70 个投影，固定种子 1919，隐藏维 16。单层组统一秩 3、alpha 7。双层组采用上文的变秩与变 alpha 设置，另做启用 DoRA 的双层组，将幅值逐行乘以 0.4 至 1.6 的系数。三种配置都分别验证普通缩放和 rsLoRA。该结果仅覆盖小模型的权重合并，未验证真实客户适配器、语音质量或昇腾性能。

```bash
python -B tests/test_cv2_import.py
HF_HUB_OFFLINE=1 python -B tests/test_cv2_import.py --peft
```
