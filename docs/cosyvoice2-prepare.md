# 识别并准备本地 CosyVoice 2 模型

拿到模型目录、训练快照或量化导出后，先把它交给[统一入口](../tools/cv2_prepare.py)。工具只访问指定的本地输入。默认输出 JSON 报告，不创建模型、不启动设备、不调用下载器，也不执行输入目录中的脚本。请使用项目锁定的 Linux、Python 和 CPU 依赖环境。

```bash
SRC=/srv/imports/cosyvoice2
python -I -B tools/cv2_prepare.py --source "$SRC"
```

请先把输入放在独立的只读目录，核对来源与授权。目录检查、摘要计算和 Safetensors 文件头检查均可能读取较多数据。普通模型的元数据报告不加载推理参数。通过元数据检查仍需验证参数、合成质量和性能。

## 在安装套件内直接导入和启动

已有完整模型目录时直接使用 `--model`。对单独导出的微调或量化权重，可以把识别、还原、组件重载、实机选型和首条合成连在一起。以下示例在一张空闲 910B3 上使用官方底模，状态目录应独立于两个输入目录。

```bash
bash start.sh --backend native --card 0 --model /srv/tts/base \
  --import-weights /srv/exports/customer --state "$HOME/cv2-customer" \
  --reference "$HOME/approved.wav" --tune-for west-africa --tune-workers 4
```

只转换时把最后一行改为 `--prepare-only`。首次导入另预留 4 GiB，转换在 CPU 上执行。Docker 后端也使用套件的主机 Python 和本地依赖完成这一步。再次传入同一导出时，程序检查源文件、底模和已恢复模型的身份。下次可直接用输出的 `--model` 路径。切换模型后重新注册参考音、生成声线包并寻优。

* 默认底模是官方 `eec1ae6c`。其他兼容底模需指定训练记录中的 `--base-id`。已知导出标识可传 `--input-id`。
* 单个无组件名的原生权重可用 `--component` 指定角色。只有[已审核的缺偏置 GGUF](cosyvoice2-gguf.md#缺偏置的三个版本)需要显式加 `--gguf-base-bias`。带训练音色表的完整微调模型直接用 `--model` 和 `--model-speaker`。
* 量化文件先还原后执行。运行时 W8A8 需要另加 `--tune-int8` 校准并实测。模型未通过识别、转换或重载时停止，不会用底模替代。

## 根据报告继续

| `status` | 已完成的检查 | 下一步 |
| --- | --- | --- |
| `inspected` | 已识别完整 SDK 目录，给出 `model_id`、容器类型和存储量化标记 | 可原地使用。加 `--analyze` 严格重载三个组件，核对参数量和数据类型 |
| `candidate` | 从 AWQ、GPTQ 或 bitsandbytes 配置和目录结构推断出候选格式。尚未验证张量，`input_id` 为空 | 加入训练底模和对应身份，完成权重头、布局和词表核验 |
| `identified` | 已识别派生输入并固定 `input_id`。检查范围由格式决定 | 核对 `components`、`retained_from_base` 和底模身份后，显式选择全新的 `--output` |
| `published` | 已调用匹配的导入器，完成组件回读、重载和原子发布 | 记录新 `model_id`，重新执行校准、语音质量和性能验收 |

失败时退出码为 1，标准错误只给出固定 `error` 和 `hint`。报告不打印输入路径、配置正文、张量内容或底层异常。识别失败不会换用其他权重。

### 完整模型

```bash
python -I -B tools/cv2_prepare.py --source /srv/models/CosyVoice2-0.5B --analyze
```

支持[完整 SDK 布局](cosyvoice2-import.md#准备目录)，包括本地 FP32、FP16、BF16、混用 PyTorch 快照和 Safetensors 的目录，以及显式声明 `qwen2-int8-row` 的逐行存储。参数分析按严格重载后的类型统计。INT8 投影加载时还原为 FP32，绑定的文本嵌入和语言头只计一次。完整模型不需要额外底模或输出目录。需要导出不同存储格式时，请使用[转换工具](cosyvoice2-import.md#导出与量化)。

### 派生输入

从训练或交付记录确认底模身份。下例使用固定官方底模，仅适用于训练方确认过的匹配版本。工具不会根据适配器中的路径自动选取底模。

```bash
BASE=/srv/models/CosyVoice2-0.5B
BASE_ID=cv2-69953e5dfbdd4a2f7057bfc5ecf6e45ebc3647c93c1068b99a9d98823b0cec5c
python -I -B tools/cv2_prepare.py --source "$SRC" --model-dir "$BASE" --base-id "$BASE_ID"
```

确认报告后，把 `INPUT_ID` 设为该次核验的 `input_id`。保留同一组输入参数和任何必要的可信摘要。

```bash
OUT=/srv/models/cosyvoice2-prepared
python -I -B tools/cv2_prepare.py --source "$SRC" --model-dir "$BASE" --base-id "$BASE_ID" \
  --input-id "$INPUT_ID" --output "$OUT"
python -I -B tools/cv2_prepare.py --source "$OUT" --analyze
```

`--input-id` 可选，建议跨次执行时明确绑定。它标识本次选择的输入，用于发现两次调用间的内容或格式变化。仍需独立核对底模记录和权重来源。目标父目录须已存在，目标必须全新，位于源码、底模和输入目录之外。以文件作为输入时，输出也应在该文件所在目录之外。预留完整模型空间及 CPU 回读内存。

## 格式识别和拒绝条件

| `format` | 如何指定 `--source` | 自动识别与保留范围 |
| --- | --- | --- |
| `native` | 一个组件、Safetensors 分片索引或仅含组件的目录 | 按完整参数名和形状识别 LLM、Flow、HiFT 与包含判别器的 GAN。一个目录可同时替换多个组件。重名、冲突、未归属分片和不完整组件会被拒绝 |
| `lora` | 包含 `adapter_config.json` 和完整权重的 PEFT 目录 | 校验 LoRA、rsLoRA 或 DoRA 配置、底模声明和已知包装类。导入时再核对逐层秩与缩放、A/B 对、方向向量范数及合并结果 |
| `grpo` | 合并后的 Hugging Face GRPO 目录 | 要求完整扩展词表、合并表及权重。提供底模时校验文本词表和新增标记，导入时拆回语音层 |
| `awq-gemm`、`gptq`、`gptq_v2` | 带原始量化配置的完整导出目录 | 自动区分原生 `cv2` 和 `grpo` 布局。提供底模后复用[W4 检查](cosyvoice2-dequant.md)，核对版本、组配置、分片和投影结构 |
| `bnb-nf4`、`bnb-fp4` | 含 Transformers 量化配置的完整 CV2 或 GRPO Safetensors 目录 | [bitsandbytes 导入](cosyvoice2-dequant.md#bitsandbytes-nf4-和-fp4)支持 64 元素块、uint8 存储及可选二次量化。`source_quantization.double_quant` 记录尺度是否压缩 |
| `bnb-int8` | 带 Transformers 量化配置的完整 CV2 或 GRPO Safetensors 目录 | [Linear8bitLt 行优先格式](cosyvoice2-dequant.md#bitsandbytes-int8)需同时保存 INT8 权重、逐行 `SCB` 和格式标志。报告中位数为 8，组宽为 −1 |
| `mlx` | [受支持的 MLX 目录](cosyvoice2-mlx.md) | 核对文件、张量结构与跳过组件的身份。同布局 LLM 微调需加 `--weights-sha256`，摘要由可信训练方提供。只替换 LLM |
| `gguf` | 一个 [Tinysoft 浮点、量化或 Vokra FP32 GGUF 文件](cosyvoice2-gguf.md)或只有这一个模型的目录 | 固定已审核的文件摘要。若同目录有多个 GGUF，需显式指定所选文件。仅列明的三个 Tinysoft 文件允许显式加 `--gguf-base-bias` 继承官方语音偏置 |

- 原生 `.pt` 预检只检查受限 ZIP 结构和身份，不靠反序列化猜组件。接受 `llm.pt`、`flow.pt`、`hift.pt`、`hifigan.pt` 的约定名称。其他名字须单独指定，例如 `--source /srv/checkpoints/epoch_8.pt --component flow`。报告中的 `declared_pt_components` 统计仅凭声明定角色的 PyTorch 快照。正式导入仍校验完整 ABI。
- 完整 SDK 目录可保留根目录下由 `sha256sum` 生成的 `SHA256SUMS`。它可以只列出部分模型资产。每条记录与已读取的模型文件摘要核对，重名、未知文件或摘要不符会给出 `checksums` 提示。这份附带清单不替代独立取得的模型身份。
- 一个目录按整体处理。为防止遗漏权重，移出缓存、链接、代码和其他无关文件。有意只选单个文件或索引时，范围限于该文件及索引明确引用的分片。分片索引请传 `.safetensors.index.json`，不要传其中一片。普通说明文件 `README.md` 若被跳过，计入 `readmes_skipped`。MLX 的已审核说明文件参与其输入身份。
- 不同目录中分别保存的多个替换项，可用[原生多组件导入器](cosyvoice2-import.md#从训练产物组装新模型)显式组合。每个组件只能有一个来源。完整 GAN 导入会报告丢弃的判别器张量数量。
- MLX 和 GGUF 只接受指定官方浮点底模，保留原始 Flow、HiFT 和两个前端。AWQ、GPTQ、bitsandbytes、MLX 和 GGUF 均为离线还原路线，运行时采用浮点后端，量化误差会保留。
- 其他格式要使用独立审核过的自定义前端时，传入 `--campplus-sha256` 和相应的 `--speech-tokenizer-sha256`，重新部署时再次指定。默认不复制底模的私有说话人表。只有已取得授权并需要复制时才在发布命令加 `--include-speakers`。

## 回归验证

```bash
python -I -B tests/test_cv2_prepare.py
```

可追加 `--stage` 指向装配目录或其 `app` 子目录。测试复用各导入器的小型 CPU 夹具，覆盖实际导入、参数重载、过期身份拒绝、混合文件、分片归属、输出保护与诊断脱敏。涉及真实数据的完整数值审计可使用相应的专用导入器。
