# 获取和导入 Whisper 权重

运行包的 `app` 目录提供 `asr.py`。使用 Python 3.11、只读源目录和独立注册库。首次发布需要注册库写权限。

查看[35 个公共版本的兼容矩阵](whisper-compatibility.md)，可逐项确认哪些已核对完整注册、哪些只检查了张量目录、格式前导或元数据。矩阵同时标出分词规则差异和对齐头回退。

## 下载指定版本的公共模型

安装包内有 19 个 faster-whisper 短名称和 35 个公共仓库的固定版本。短名称指向 CTranslate2，`large` 为 Large-v3，`turbo` 为 Large-v3-turbo。要使用 OpenAI、Distil 或 NaijaVox 的 safetensors，请指定仓库全名。各名称、版本、文件大小、摘要和许可标识可在下载前离线查询。清单只说明来源，当前版本通过的推理范围以逐模型验收为准。

```bash
python -B app/asr.py fetch --list
python -B app/asr.py fetch tiny.en
python -B app/asr.py fetch tiny.en --download --output "$MODEL"
python -B app/asr.py fetch tiny.en --check --output "$MODEL"
python -B app/asr.py fetch openai/whisper-tiny --metadata-only --download --output "$METADATA"
```

仅显式 `--download` 允许首次联网。下载器走公开 HTTPS，只接受清单中的数据文件和固定版本，逐文件核对字节数及 SHA-256 后再统一发布。`--revision` 可要求匹配完整提交号。输出使用尚未创建的专用路径，已有目录必须精确匹配。下载或校验失败时保留已有目录。可改用 `--cache-dir` 或 `WHISPER_MODEL_CACHE`，默认存入 `~/.cache/whisper-ascend/sources`。元数据与完整权重分开缓存。`ASCENDVOX_OFFLINE=1`、`HF_HUB_OFFLINE=1` 或 `TRANSFORMERS_OFFLINE=1` 均可禁用下载。私有模型由客户在独立流程中取件再本地导入。部署时请核对来源仓库相应版本的许可及模型卡。

### 获取尼日利亚五语模型 NaijaVox-2.0

使用完整仓库名 `Axiveri/NaijaVox-2.0`，没有短名称。固定版本为 `22b94de94e59419cc9d6e25e6eaeceb1f1c42d00`，许可标识为 Apache-2.0。完整导出为 3,091,071,353 字节，含一个 FP16 权重文件和六份 JSON。保留原版词表、`tokenizer_config.json` 及两份前端配置。专用导出目录中不要混放模型卡、其他权重或示例音频。

```bash
REPO=Axiveri/NaijaVox-2.0
NAIJA_EXPORT="$HOME/models/NaijaVox-2.0"
NAIJA_ID=lv3-c2470485aaa2059688d4806419a4d91ca349644e8d6db29061343b5341c4cf1a
NAIJA_REGISTERED="$HOME/whisper-registry/$NAIJA_ID"
python -B app/asr.py fetch "$REPO" --download --output "$NAIJA_EXPORT"
python -B app/asr.py fetch "$REPO" --check --output "$NAIJA_EXPORT"
python -B app/asr.py register --source "$NAIJA_EXPORT" --registry "$HOME/whisper-registry" \
  --languages en ha ig pcm yo --expect-id "$NAIJA_ID" \
  --expect-sha256 7d026e7088605bf2cfa35c8e00985ab4284f6a02ef29e80c2d2465556a6309f7
```

已有专用导出时跳过下载。已有 Hugging Face 缓存时可把 `--download` 换成 `--from-hub-cache "$HF_HUB_CACHE"`。Python 也可调用 `download_model("Axiveri/NaijaVox-2.0", hub_cache=hub_dir, local_files_only=True, output_dir=model_dir)`。

示例将注册范围限定为英语、豪萨语、伊博语、尼日利亚皮钦语和约鲁巴语。省略 `--languages` 时默认使用词表中全部 102 个语种提示，注册 ID 会改变，不能复用上述五语 ID。提示数量不代表实际识别能力，部署前请用本地场景数据验收。

### 离线复用 Hugging Face Hub 缓存

将 `HF_HUB_CACHE` 设为实际缓存根目录的绝对路径，例如 `$HOME/.cache/huggingface/hub`。它应直接包含 `models--组织--仓库` 子目录。第一条只核对输入，不写缓存。第二条将选定版本的完整文件复制到缓存外的专用目录。第三条只取同版元数据，可用于已有权重的配套核验。

```bash
python -B app/asr.py fetch tiny.en --from-hub-cache "$HF_HUB_CACHE" --check
python -B app/asr.py fetch tiny.en --from-hub-cache "$HF_HUB_CACHE" --output "$MODEL"
python -B app/asr.py fetch openai/whisper-tiny --metadata-only \
    --from-hub-cache "$HF_HUB_CACHE" --output "$METADATA"
```

`--from-hub-cache` 不可与 `--download` 同用。未指定时不会自动读取 Hugging Face 缓存。只读检查请省略 `--output` 和 `--cache-dir`。复制时也可用 `--cache-dir` 选择 AscendVox 的输出缓存根目录，需预留一份文件的空间。复制结果可用于下文的 `probe`、`register` 和 `WhisperModel`。

```python
from faster_whisper import download_model

model_path = download_model("tiny.en", hub_cache=hub_dir,
                            local_files_only=True, output_dir=model_dir)
```

该功能要求支持目录文件描述符的 POSIX 系统。只读取清单固定的仓库、提交和文件，忽略其他文件，不读取 `refs/main`、令牌或网络。支持快照中的普通文件，以及指向本仓库 `../../blobs/` 下 Git 或 LFS 对象的标准相对链接。每个文件均须与清单中的长度和 SHA-256 一致。直接向 `register` 传入带链接的目录仍会失败。

遇到版本缺失、断链、摘要不符或已存在的输出损坏时，命令会报错并保留原文件。即使输出已存在，仍会先复查输入。仅需使用已独立复制的文件时，省略 `--from-hub-cache`，用 `fetch ... --check --output "$MODEL"` 验证导出即可。

研究包可用 `huggingface_hub==0.36.2` 复测。以下命令在临时目录用已有导出构造缓存布局，通过官方库查找和扫描，再对照独立导出和指定注册 ID。需预留两份临时文件的空间。复核限定语种的注册时，另传原注册所用的 `--languages`，例如 `--languages en ha ig pcm yo`。仅核验全部固定元数据时，用 `--metadata-root "$ROOT"` 替换三个输入参数，按 `$ROOT/组织/仓库` 存放各元数据目录。该模式不核验权重或设备。

```bash
python -B tests/check_hub_cache.py --name tiny.en --source "$MODEL" --registered "$REGISTERED"
```

## 导入本地文件

### 权重格式覆盖表

以下是本地导入、重建和 CPU 对照的范围。重导出指使用已有权重制作测试文件，不能据此声称已验证其他发布者的包。查看 [35 个固定版本的逐项证据](whisper-compatibility.md) 可区分实载、文件头和元数据。每一份客户权重仍需分别核对来源、词表、识别效果和设备表现。

| 输入 | 选择方式与必要内容 | 当前边界 | 已有验证 |
| --- | --- | --- | --- |
| HF safetensors | `model.safetensors` 或索引和全部分片，配套 HF 元数据 | F16、BF16、F32 稠密张量 | 原有 17 个发行版本的真实头表，另有 NaijaVox-2.0 五语完整注册。Tiny 和 Tiny.en 的单文件及分片重导出已实载 |
| HF bitsandbytes | 同上，还需 `config.json` 中的 `quantization_config` 和每个量化线性层的完整状态 | NF4 或 FP4，U8 打包，64 元素分组，可带嵌套量化。LLM.int8 使用 I8 行主序和逐行 SCB | 用 Transformers 和 bitsandbytes 从已登记 Tiny、Tiny.en 重导，含单文件、分片和损坏反例 |
| HF PyTorch | `pytorch_model.bin` 或索引和全部规范编号分片，同一套元数据 | 小端 ZIP v3，未压缩，浮点 state_dict | 两种 Tiny 的单文件及分片均用 Transformers 重导出并与基座核对 |
| OpenAI | 单个 `.pt`，同版配置、词表和前端 | ZIP 内含 `dims` 和 `model_state_dict`，核对每个维度。只支持完整存储、稠密张量及已识别的二维列主序布局 | 12 个原版文件具备摘要和元数据匹配规则。Tiny 和 Tiny.en 原件已实载 |
| whisper.cpp GGML | 一个 `.bin` 或 `.ggml` 及原模型对应的 HF 元数据 | 小端 GGML，绑定权重，标准 80 或 128 维 Mel，量化类型见下文 | 公开 Tiny 的混合 F16、Q5_1、Q8_0 和 Tiny.en 的 Q5_1 已逐值复核 |
| CTranslate2 Whisper | `model.bin`、`config.json`、`vocabulary.json` 或 `vocabulary.txt` 二选一，以及随包或单独校验的 `tokenizer.json` | 文件格式 v6、WhisperSpec 修订 3。核对自注意力与交叉注意力、共享权重、比例和词元 ID，缺前端时可按卷积输入维度重建标准配置 | 5 个公开完整包和 12 个前导。另有上游工具从实载基座转换的浮点与整数验证 |
| MLX Whisper | `model.safetensors` 或索引与完整分片，OpenAI 尺寸配置、原始 `.tiktoken` 和外部 HF 元数据 | FP16 或 4、5、6、8 位分组仿射量化，核对分词顺序和对齐头 | 两种 Tiny 的 FP16、4 位及 8 位共 6 个原始单文件及其本地重分片 |
| mlx-whisper 0.4.3 单文件 | `weights.safetensors` 或 `weights.npz`，配套要求同上一行 | 只接受一种权重文件。NPZ 可用非压缩、DEFLATE 或混合的数值张量 | 核对官方 wheel 的选名和排名表。两种 Tiny 的 FP16、4 位和 8 位由 Apple MLX 脱机重导 |
| MLX ASR | 自带 HF 配置、前端和词表，单文件及其可选索引，或多分片及索引 | 两份量化声明必须一致。只接受相同的 MLX 分组仿射格式 | Tiny 的 4、5、6、8 位和 Tiny.en 的 4 位共 5 个原始单文件及其本地重分片 |
| PEFT LoRA | 先注册完整基座，再使用 `merge-adapter`。配置和增量单独成目录 | `adapter_model.safetensors` 或 `adapter_model.bin`，支持分层秩、缩放和受限偏置 | PEFT 0.17.1 和 0.18.1 在两个真实基座上生成的 18 组合成增量 |

需要训练端恢复的输入包括任意 pickle 对象、未合并的多适配器及需要自定义代码的导出。GGUF、ONNX 和其他量化布局尚不能直接导入。请从可信训练环境取得受支持格式的完整原始导出，不要更改扩展名或量化声明。

HF 元数据至少包括 `config.json`、配套音频前端配置，以及 `tokenizer.json` 或下文完整的五份旧版文件。保留原始 `generation_config.json`，尤其是抑制词元、时间戳注意力头及英语提示。OpenAI 的权重文件本身不能证明 BPE 合并规则与业务语种，须提供与该权重匹配的元数据。不要用维度碰巧一致的其他模型词表替代。增量适配器应与相应的基座分开存放，按下文合并或提供完整的微调权重。

```bash
python -B app/asr.py probe --source "$MODEL"
python -B app/asr.py register --source "$MODEL" --registry "$REGISTRY"
python -B app/asr.py register --source "$PT_FILE" --metadata "$METADATA" \
  --expect-sha256 "$ORIGINAL_SHA256" --registry "$REGISTRY"
python -B app/asr.py inspect --registered "$REGISTERED" --device 910B3
python -B app/asr.py verify-model --registered "$REGISTERED" --device 910B3 \
  --manifest "$ORDER" --run "$FRESH_DIR"
```

`probe` 通常仅读取元数据、文件头及必要的常量。自动匹配原版 OpenAI `.pt` 时还会读取整个文件计算摘要。MLX NPZ 会逐个读取所有成员核对 CRC。探测不执行完整的权重转换检查，返回 `weights_verified=false`。仅有元数据的目录无法通过 `probe` 或 `register`。注册时从可信渠道取得原始单文件 SHA-256，可传 `--expect-sha256` 核对。分片模型需在导入前单独核对所有分片。注册结果的 `root` 即 `REGISTERED`。生产部署把 `--expect-id` 固定到审核过的注册 ID，同一份输出文件的摘要与原文件摘要通常不同。

服务启动时也可传入 `up --source "$PT_FILE" --metadata "$METADATA" --expect-sha256 "$ORIGINAL_SHA256" --registry "$REGISTRY" --run "$FRESH_DIR"`。元数据必须与具体权重和语种匹配。不要在运行目录中保存源权重。

### 导入 Transformers 5 的 Whisper 前端

本地 HF 模型可使用传统的 `preprocessor_config.json`，也可直接提供 `processor_config.json` 中的 `WhisperProcessor.feature_extractor`。例如，保持原始单文件权重、嵌套前端、模型配置和词表在同一目录，使用可信渠道提供的权重摘要注册。

```bash
python -B app/asr.py register --source "$MODEL/model.safetensors" \
  --expect-sha256 "$ORIGINAL_SHA256" --registry "$REGISTRY"
```

SDK 的 `files=` 也接收这两种布局。两份前端同时声明特征参数时，各自须包含完整的必要字段，重叠字段必须一致。导入器拒绝自定义处理器和不支持的音频参数。使用嵌套前端时，回执的 `warnings` 包含 `whisper_processor_feature_extractor`。注册库仍保存规范化的 `preprocessor_config.json`，不改写源文件。相同权重和等价元数据的注册 ID 不因前端文件布局而改变。

### 导入旧版 Transformers 分词器

有些微调模型只保存了 `WhisperTokenizer` 的五份文件。若缺少 `tokenizer.json`，把配套的 `vocab.json`、`merges.txt`、`added_tokens.json`、`tokenizer_config.json` 和 `special_tokens_map.json` 放在同一个 HF 元数据目录即可。可选的英语拼写表 `normalizer.json` 会记录摘要，导入不会自动改写转录文本。无需执行模型代码。已有 `tokenizer.json` 时始终按该文件读取，损坏或与词表冲突时停止导入。

```bash
python -B app/asr.py probe --source "$MODEL"
python -B app/asr.py register --source "$WEIGHTS" --metadata "$LEGACY_METADATA" --registry "$REGISTRY"
```

第一条命令用于完整模型目录，第二条用于单独的完整权重文件。这条路径适用于本地 HF safetensors、HF PyTorch ZIP（两者均可采用分片目录），也可用于 OpenAI、GGML 和 MLX 按各自格式配套的 HF 元数据。CTranslate2 仍需其转换时的原始 `tokenizer.json`。

- 支持清单里英语和多语版本所用的基础词元 ID、BPE 表、控制词元和时间戳布局。`merges.txt` 需有 `#version: 0.2` 首行和文件末尾换行，允许 CRLF。保留已确认的 49,999 条合并表，不补写缺少的首条规则。
- `added_tokens_decoder` 明确指定所有新增词元及标志时，允许在标准布局后追加普通词元和专用词元。最早的导出若无此字段，必须有完整的标准角色表和显式结束标志，且没有扩词。遇到未知布局或定制分词代码，应从训练侧取得匹配的完整 `tokenizer.json`。
- 明确保存的 `language` 前缀需安装 Transformers 以核对语言顺序和别名。回执中的 `prefix_ids` 表示分词器的默认前缀，推理语种和任务仍按模型及调用参数处理。`add_prefix_space=true` 会导致前导空格分词不一致，例如 Tiny 的 ` the` 在慢版是 `[220, 264]`、快版是 `[264]`。此时必须提供完整快版文件并另行核对预期行为。

重建后回执的 `warnings` 包含 `rebuilt_legacy_whisper_tokenizer`。请保留 `legacy_tokenizer` 中的 `source_id`、`files_sha256`、`added_token_policy` 和 `tokenizer_sha256`。其中 `wsp-tok-…` 标识旧文件的原始摘要组合，`explicit_decoder` 和 `standard_role_map` 分别表示显式声明和标准角色表。`tokenizer_sha256` 则标识注册快照内的规范文件。仅换行不同也会改变来源 ID，却可生成同一快照。相反，即使权重相同、若干文本分词一致，模板或序列化结构变化仍可能产生另一注册 ID。不要覆盖原登记或替换已有的 `--expect-id`，应另行核对源文件、权重绑定及推理质量。

可用研发包中的以下命令离线复核。`METADATA_ROOT` 按 `所有者/仓库名` 存放固定元数据，可重复指定 `--only` 缩小范围。第二条命令需要原版未转换的 Tiny 和 Tiny.en `.pt` 及其原始注册目录。`--extensions` 在临时目录扩展两种词元并用 Transformers 分片及单文件重新导出，建议预留 200 MiB。可另加 `--audio "$EN_WAV"`，以不超过 30 秒的本地英语语音对照原登记、显式元数据和 SDK 的 `files=` 输入。这项 CPU 检查比对分词序列、分段文本和起止时间，报告只记录摘要和计数，不能替代语料验收。

```bash
python -B tests/check_legacy_tokenizer.py --root "$METADATA_ROOT"
python -B tests/check_legacy_tokenizer.py --root "$METADATA_ROOT" \
  --only openai/whisper-tiny --only openai/whisper-tiny.en \
  --full "$TINY_PT" "$TINY_REGISTERED" --full "$EN_PT" "$EN_REGISTERED" --extensions
```

在 Transformers 4.57.6、tokenizers 0.22.2 及 Torch 2.9.0 CPU 下，原有 17 份 HF 元数据各用 14 个文本、控制词和时间戳样例复核。五件套的重建结果均与原版重新加载的快版后端逐字段一致，去掉默认前后缀时与原始词元序列一致。这 17 份均与原始 `tokenizer.json` 的规范摘要不同。另用相同 14 个样例复查 NaijaVox-2.0，五件套重建前后的规范摘要相同。Distil-Large-v2 的原始模板包含英语和转录指令，默认五件套没有保留这两个设置，请优先使用原文件。两个原版 `.pt` 实载对照中，规范权重摘要及推理配置相同，分词器文件和注册 ID 均有变化。其余元数据复核不代表权重或设备验收。

### 为原版 OpenAI .pt 自动匹配元数据

把一份完整的原版 `.pt` 放入单独目录，不放其他权重和配置。`fetch --for-openai-pt` 会在本地核对整个文件的 SHA-256，根据 `openai-whisper==20250625` 发布时记录的摘要选择对应的 Hugging Face 仓库和固定提交。它只准备配置、分词器和前端文件，不复制或上传 `.pt`，也不下载其他权重。

```bash
export WHISPER_MODEL_CACHE="$HOME/.cache/whisper-ascend/sources"
python -B app/asr.py fetch --for-openai-pt "$PT_FILE"
python -B app/asr.py fetch --for-openai-pt "$PT_FILE" --from-hub-cache "$HF_HUB_CACHE"
python -B app/asr.py fetch --for-openai-pt "$PT_FILE" --check
python -B app/asr.py probe --source "$PT_FILE"
python -B app/asr.py register --source "$PT_FILE" --registry "$REGISTRY"
```

首条 `fetch` 只显示版本和配套计划。第二条从本机 Hub 缓存准备文件，需包含同一提交的四份元数据。在允许联网时，也可将 `--from-hub-cache "$HF_HUB_CACHE"` 换成 `--download`。第三条检查 AscendVox 的元数据缓存。使用 `--cache-dir` 时，请让后续命令的 `WHISPER_MODEL_CACHE` 指向这一目录。使用 `--output` 导出到自选目录时，请显式指定 `--metadata`。

`probe`、`register`、`up --source` 和 `WhisperModel(pt_file, ...)` 都支持相同的本地匹配。只在单独指定 `.pt` 文件、未提供 `--metadata` 或 `metadata_root` 且本地没有配套文件时触发。每次均复核原始归档和对应缓存。自动匹配的注册回执包含 `verified_source_sha256` 和 `openai_pt`，其中 `metadata_verified=true` 表示已核对指定提交的文件。首次审核后仍应固定注册 ID。

支持按摘要识别 Tiny、Base、Small、Medium 的多语和英语版，以及 Large-v1、Large-v2、Large-v3 和 Large-v3-turbo 共 12 份原版归档。Large-v1 的元数据仓库为 `openai/whisper-large`。识别版本只说明找到了对应的元数据。实际权重仍须通过结构、CRC、数值和注册检查。重打包、微调或其他版本请显式提供匹配的 `--metadata`，不会按文件名猜测来源。若本地已有部分配置，请先确认其来源，不会用缓存静默补件。

研究包可以离线复核发布包及真实权重。`METADATA_ROOT` 下按 `openai/whisper-*` 保存完整的固定版本元数据。第一条命令只静态读取 PyPI 上的 `openai_whisper-20250625.tar.gz`，比对 12 个原始归档摘要、对齐头和词元字节表。第二条使用原版 Tiny 或 Tiny.en 和对应的完整 CT2 固定导出，核对规范权重、注册 ID 与一段英语音频的 CPU 识别词元。两条命令均不安装发布包。

```bash
python -B tests/check_openai_pt.py --metadata-root "$METADATA_ROOT" --release "$OPENAI_SDIST"
python -B tests/check_openai_pt.py --metadata-root "$METADATA_ROOT" \
    --source "$PT_FILE" --ct2 "$CT2_DIR" --audio "$SHORT_ENGLISH_WAV"
```

在 5.855 秒的同一段英语音频上，原版 Tiny 和 Tiny.en 分别与对应的 CT2 导出得到相同的规范 FP16 权重摘要。两组 CPU 贪心解码各产生 21 和 22 个词元，组内逐个一致。两种来源的元数据不同，注册 ID 均不同。例如多语 Tiny 对提示 `" the"` 的编码分别为 `[264]` 和 `[220, 3322]`。这次短测没有使用提示，不能据此认定带提示的结果或整体验证集质量一致。

### 直接指定单个文件

`probe`、`register`、`up` 和 Python 接口可直接选择完整的 HF `.safetensors`、CT2 `model.bin`、HF `pytorch_model.bin`、OpenAI `.pt` 或 GGML `.bin` / `.ggml` 文件。`.safetensors` 的独立文件名可用英文字母、数字、点、下划线和短横线，并以字母或数字开头。目录导入仍使用标准文件名。分片必须传整个目录，不能传索引或某一片。

把完整文件和对应元数据放在一个专用目录时，可省略 `--metadata`。分开存放时，权重目录只放这一份权重，另一个目录只放匹配的元数据。CT2 要用 CT2 的配置和词表。原始 MLX Whisper 例外，必须在权重旁保留其尺寸配置和 `.tiktoken`。不要把同名权重、其他分片、适配器、脚本或另一套配置放入这两个目录。导入器不会替换所选文件，也不会根据尺寸猜测词表。两个目录中的相关输入在发布前都会复查。

首次注册后应独立核验模型、提示及语种配置。复现时可同时指定原始单文件摘要和此前已审核的注册 ID。即使权重文件完全一样，更换词表、时间头或启用语种也可能改变注册 ID。若任一校验不符，导入器会在发布新快照前拒绝该次注册。

```bash
python -B app/asr.py probe --source "$WEIGHT_FILE" --metadata "$METADATA"
python -B app/asr.py register --source "$WEIGHT_FILE" --metadata "$METADATA" \
    --expect-sha256 "$ORIGINAL_SHA256" --expect-id "$REGISTERED_ID" --registry "$REGISTRY"
```

```python
from faster_whisper import WhisperModel

with WhisperModel(weight_file, metadata_root=metadata_dir, registry=registry_dir,
                  expected_sha256=original_sha256, expected_id=registered_id,
                  device="cpu", cpu_threads=1) as model:
    segments, info = model.transcribe(audio_path, beam_size=1)
    print(info.language, "".join(s.text for s in segments))
```

`metadata_root` 可配本地单文件，或下文的原始 MLX Whisper 目录。`expected_sha256` 核对指定权重或目录中唯一的原始权重文件，分片不能只核对一片。本地权重选项不可与 `files=` 同用。导入已完成的注册目录只需 `expected_id`。`sdk.open_whisper` 接受相同关键字。

### 在只读注册库重复导入

第一次注册并审核后，保存回执中的完整 `model_id`。再次通过 `register`、`up --source` 或 Python 接口从本地权重导入时，传 `--expect-id` 或 `expected_id`。若该 ID 已存在，可以把注册库挂载为只读。每次仍需提供原来的源文件、匹配的元数据和语种选择，服务和 SDK 另需可写的运行目录。若只需运行审核后的快照，直接使用 `--registered` 或向 `WhisperModel` 传入注册目录及 `expected_id` 即可，无需保留源文件在线。

导入器只查指定 ID，独立核对快照的实际文件、摘要和结构。它还会重读源文件，按首次导入的规则逐块转换权重、计算规范快照摘要，并在返回前复查两边的文件是否变化。命中时省去第二份临时 FP16 快照和注册库写入，仍会消耗读取带宽和转换时间。回执中的来源格式、量化信息和原始摘要核验结果对应本次输入。不同来源可能生成相同注册 ID，单文件仍建议同时固定 `--expect-sha256`。

已有目录损坏、存在额外文件、指定 ID 是链接或转换结果不匹配时会报错，导入器不会自行修复或覆盖。未指定 ID 或该 ID 不存在时仍按首次发布流程写临时快照，需要可写注册库和足够空间。

如果目的只是复核，使用 `register --verify-only`。该模式要求完整的 `--expect-id`，即使登记项丢失也不会写入注册库或生成临时快照。第一条命令要求原始来源与指定库内的实际登记都通过，缺失、损坏、被替换时直接失败。第二条只复算来源，无需注册库。

```bash
python -B app/asr.py register --verify-only --source "$MODEL" \
    --expect-id "$REGISTERED_ID" --expect-sha256 "$ORIGINAL_SHA256" --registry "$REGISTRY"
python -B app/asr.py register --verify-only --source "$MODEL" \
    --expect-id "$REGISTERED_ID" --expect-sha256 "$ORIGINAL_SHA256"
```

两种模式均检查实际权重并返回 `weights_verified=true`、`published=false`。只有第一种可返回 `registration_verified=true`。第二种返回 `check=source_only`、`root=null`，不能作为部署现场已有快照的证据。可用 `models.whisper.registry.verify_import(source, registry, expected=sha256, expected_id=model_id)` 调用相同检查。元数据、分片、语种和外部词表的参数与普通注册相同。

可在研究包中离线复测。下面的命令只使用独立临时注册库，需预留两份 FP16 快照的空间。单文件需固定原始摘要，多分片目录省略 `--expect-sha256`。需要独立元数据、CT2 外部词表或限定语种时，沿用注册时的对应参数。

```bash
python -B tests/check_import_reuse.py --source "$MODEL" \
    --expect-id "$REGISTERED_ID" --expect-sha256 "$ORIGINAL_SHA256"
```

检查脚本比较首次发布、未固定 ID 的重复导入和固定 ID 的只读重复导入，要求三次回执一致。Linux 上 `duplicate.io.wchar` 和 `pinned.io.wchar` 统计进程向系统调用提交的写入字节，包含随后删除的临时文件，不能据此推断物理磁盘写入量或推理性能。

### 导入缺少 tokenizer.json 的 CT2 导出

CTranslate2 4.6.2 的 `ct2-transformers-converter --quantization int8` 在未要求复制文件时可只生成 `model.bin`、`config.json` 和 `vocabulary.json`。词元 ID 表无法还原 BPE 合并顺序。请向转换方取得**该次转换所用**的 `tokenizer.json` 及独立可信记录中的原文件 SHA-256。若来源不清，请先核实，或从原始模型重新转换并指定 `--copy_files tokenizer.json preprocessor_config.json`。

```bash
python -B app/asr.py probe --source "$CT2_DIR" \
    --ct2-tokenizer "$ORIGINAL/tokenizer.json" --expect-tokenizer-sha256 "$TOKENIZER_SHA256"
python -B app/asr.py register --source "$CT2_DIR/model.bin" --registry "$REGISTRY" \
    --ct2-tokenizer "$ORIGINAL/tokenizer.json" --expect-tokenizer-sha256 "$TOKENIZER_SHA256" \
    --expect-sha256 "$CT2_BIN_SHA256"
```

`up --source` 也接受上述两项词表参数。若只将 `model.bin` 放在权重目录，另用 `--metadata` 指定仅含同一份 CT2 配置和词元表的目录。Python 示例使用已审核的注册 ID 再次导入。

```python
with WhisperModel(ct2_bin, registry=registry_dir, device="cpu", cpu_threads=1,
                  ct2_tokenizer=original_tokenizer_json, expected_tokenizer_sha256=tokenizer_sha256,
                  expected_sha256=ct2_bin_sha256, expected_id=registered_id) as model:
    print(model.model_id, model.compute_type)
```

只读取指定的外部文件，逐个核对词元和 ID，再核对语种、控制词元及时间戳。只有 CT2 词元表完整多出标准的 1,501 个时间戳时才补齐它们。外部文件不能覆盖随包词表，不能用于其他格式或已注册模型。`ct2.tokenizer_origin` 为 `source` 或 `pinned_external`，`ct2.tokenizer_sha256` 记录原始字节摘要，`ct2.tokenizer_pin_verified` 表示是否核对了这项外部摘要。规范化快照会重新序列化 JSON，摘要可能变化。

首次导入请保留 `register` 输出和原始可信记录。词表摘要只能证明文件与指定值一致，无法从权重推断训练时的词表。若两个候选的词元和 ID 都相同，仍要比较 BPE 摘要，并在重放时固定 `--expect-id`。导入形式不会改变注册 ID，相同的规范快照可以复用。

### 判断词表和时间头是否兼容

`probe` 和 `register` 返回 `bpe_merge_count` 与 `bpe_merges_sha256`。计算摘要前会把字符串和二元列表统一成有序词元对，保留每条规则的顺序。若同目录另有 `merges.txt`，其内容和顺序必须与 `tokenizer.json` 一致。完整注册 ID 仍按规范化快照计算。

清单中的 Systran 多语 Tiny、Base、Small、Medium、Large-v1、Large-v2 和两种 Distil-Large-v2 导出的合并表有 49,999 条规则，少了 `Ġ t`。导入保留来源规则，回执提示 `source_bpe_without_leading_space_t_merge_preserved`。例如关闭特殊词元添加时，字符串 `" the"` 在这些词表中编码为 `[220, 3322]`，在 OpenAI 多语 Tiny 中为 `[264]`。带初始提示、前缀或热词的评测应核对实际提示 ID。

以下最小示例仅读取两份已固定版本的元数据。两边将相同的一串词元 ID 解码成相同的文本，但把文本编码为提示时占用的上下文长度不同。

```python
from pathlib import Path
from tokenizers import Tokenizer

for repo in ("openai/whisper-tiny", "Systran/faster-whisper-tiny"):
    tok = Tokenizer.from_file(str(Path(metadata_root) / repo / "tokenizer.json"))
    ids = tok.encode(" the time to tell them the truth", add_special_tokens=False).ids
    print(repo, tok.decode([264]), len(ids), repr(tok.decode(ids[:7])))
```

两个模型都把 `[264]` 解码成 `" the"`。上述热词在 OpenAI 多语 Tiny 中占 7 个词元，Systran 多语 Tiny 中占 16 个。若只剩 7 个热词位置，前者保留完整短语，后者只保留 `" the time to "`。`tests/check_whisper_metadata.py` 调用 SDK 实际提示构造函数复核这个边界。此差异不直接说明识别错误率发生了变化。

`alignment_head_count` 和 `alignment_policy` 说明默认的词级对齐选择。微调权重可将 `alignment_heads` 保存在 `generation_config.json` 或 `config.json`，同时声明两份非空表时必须相同。有效表统一写入快照的生成配置，标记为 `normalized_table`。两处都缺失时标记为 `last_half_decoder`，默认使用解码器后半层的所有头。固定版本中，HF Distil-Medium.en 和 Distil-Large-v2 会走这条回退路径。词级时间精度仍需用带标注的音频验证。

所有 ZIP 导入通过有限的描述符解析器读取，不调用 `torch.load`，不根据来源文件执行对象构造或加载插件。旧式原始 pickle、TorchScript、任意模块、带执行脚本的导出、分片混放、共享局部切片、未知步长以及损坏的 CRC 会被拒绝。只接受可信来源。解析器的检查不能验证资料来源或授予分发许可。

统一快照使用有限值 FP16。报告中的 `native_fp16` 表示来源为 FP16，`round_to_fp16` 包括可能发生舍入的 F32 或 BF16，`dequantize_to_fp16` 使用来源自带比例还原。量化执行还需在目标设备重新校准。不要把导入成功当作 INT8 加速或质量达标。

当前注册通用路径要求 16 kHz、30 秒 Whisper 窗口、80 或 128 维 Mel。Tiny、Base、Small、Medium、Large 系列及一部分非对称蒸馏结构可以进入形状检查。原生图、DHI 与短句服务仍按精确 ABI 和各自的校准、输入、词表条件放行。`inspect` 返回实际阻塞原因。所有新模型必须先做 CPU 或设备的逐模型复核。

在注册目录上使用[通用批处理和实测选宽](whisper-batches.md)时，可以从单条开始，在客户自己的设备和留出语音上比较不同并批数。

### 复核公共模型兼容矩阵

以下命令在研究包内运行。只加 `--matrix` 时仅列出固定版本，所有权重均标记为未核验。准备好[元数据目录](#复核来源清单与单文件导入)后，加 `--root` 核对 35 份输入的词表、语种提示、BPE 合并顺序和对齐头。CT2 侧采用配对的 HF 几何夹具，真实结构还须核对 `model.bin`。

```bash
python -B tests/check_whisper_metadata.py --matrix
python -B tests/check_whisper_metadata.py --matrix --root "$METADATA_ROOT"
python -B tools/prepare_whisper_headers.py
python -B tools/prepare_whisper_headers.py --download --output "$HEADER_ROOT"
python -B tools/prepare_whisper_headers.py --output "$HEADER_ROOT"
python -B tests/check_whisper_metadata.py --matrix --root "$METADATA_ROOT" \
    --headers "$HEADER_ROOT" --markdown
```

`prepare_whisper_headers.py` 只有显式指定 `--download` 才会联网。原有 34 份限定范围共 1,221,194 字节，加上 NaijaVox-2.0 的 149,856 字节后共 1,371,050 字节。离线环境可复制已准备的 `HEADER_ROOT` 后直接核对。脚本只接受固定路径的精确 HTTP 206 范围，服务器返回整文件时拒绝读取正文。每份头部有单独的 SHA-256，与公开清单版本绑定。HF 侧检查所有张量的名称、维度、精度及在整文件中的位置。CT2 侧的描述符与权重交错，只检查 26 字节的格式前导和变量数。两种情况都无法证明完整权重的摘要、有限值、共享投影或推理质量。

安装了 PyTorch 和 Transformers 时，可加 `--transformers` 做独立结构对照。脚本用固定版本的原始配置直接调用本地 `WhisperConfig` 和 `WhisperForConditionalGeneration`，在 Torch `meta` 设备上构图。它不执行模型仓库代码，不分配权重，也不读取数据区。JSON 结果的 `header.transformers_reference` 记录版本、图中投影的共享关系、结构摘要及预期数据区字节数。阅读版核验等级不变。用 Transformers 4.57.6 与 PyTorch 2.9.0 CPU 复核了原有 17 个 HF 版本的 10,363 项张量及 NaijaVox-2.0 的 1,259 项张量，名称、形状和字节跨度均一致。

```bash
python -B tests/check_whisper_metadata.py --matrix --root "$METADATA_ROOT" \
    --headers "$HEADER_ROOT" --transformers
```

对已有完整导出和经过审核的注册，重复传 `--full 名称 源目录 注册目录`。命令会从指定注册读取语种选择，核对源词表后重新校验完整源文件和已有注册，逐块重算实际转换结果。三项必须准确对应。缺失或不符时直接报错，既不会写注册库，也不会用较低级别替代。下例复核原有 5 个完整样本和新增的 NaijaVox-2.0 五语注册。可只提供已有的行并省略 `--check-doc`。输出默认是 JSON，加 `--markdown` 输出阅读版。若使用 `--check-doc`，阅读版必须逐字节匹配。

```bash
python -B tests/check_whisper_metadata.py --matrix --root "$METADATA_ROOT" --headers "$HEADER_ROOT" \
    --full tiny "$TINY_EXPORT" "$TINY_REGISTERED" \
    --full tiny.en "$TINY_EN_EXPORT" "$TINY_EN_REGISTERED" \
    --full base.en "$BASE_EN_EXPORT" "$BASE_EN_REGISTERED" \
    --full distil-small.en "$DISTIL_SMALL_EN_EXPORT" "$DISTIL_SMALL_EN_REGISTERED" \
    --full turbo "$TURBO_EXPORT" "$TURBO_REGISTERED" \
    --full Axiveri/NaijaVox-2.0 "$NAIJA_EXPORT" "$NAIJA_REGISTERED" \
    --check-doc docs/whisper-compatibility.md
```

#### 多分片迁移

HF safetensors 使用 `model.safetensors.index.json`，PyTorch ZIP 使用 `pytorch_model.bin.index.json`。索引须覆盖所有张量和文件，文件名只允许单层。safetensors 可以使用自定义安全文件名。使用 `前缀-00001-of-00003.safetensors` 这类五位编号时，每个前缀须从 1 连续到声明的总数。PyTorch 分片使用标准 `pytorch_model-00001-of-00003.bin` 形式。若索引声明 `metadata.total_size`，该值须为正整数并与张量字节数一致。PyTorch 共享存储允许按物理存储或逻辑张量计数。仍需独立核对索引及每个分片的可信摘要。

下面的 CPU 检查用 Transformers 从批准的 Tiny 或 Tiny.en 快照导出单文件和分片，再从每种输入独立重算原始注册 ID。仅信任本地已审核的快照。每次只保存一份临时权重，需预留约 100 MB 空间。

```bash
python -B tests/check_whisper_shards.py --registered "$REGISTERED" --expect-id "$REGISTERED_ID"
```

在 Transformers 4.57.6、PyTorch 2.9.0 CPU 环境，用原版 OpenAI Tiny 和 Tiny.en 的两个注册快照实测。两种容器的单文件和 3 分片共 8 组都重建出相应原始 ID，重命名的 safetensors 分片也通过。改错总字节数或声明额外分片均被拒绝。这些样本由本地重新导出，不计入公共 HF 权重的完整注册结果。

### 复核来源清单与单文件导入

离线环境可先运行 `python -B tests/compare_import_formats.py`。该脚本用 PyTorch、Transformers、NumPy、tokenizers 与 safetensors 合成两份小型非对称模型，分别采用 80 和 128 维 Mel，验证 HF 单文件和分片、Torch ZIP、OpenAI 与 GGML 导入后能否恢复同一注册 ID，无需获取真实权重。

以下第一组命令显式下载清单中 35 份元数据，约 98.5 MB，按仓库名放入专用目录。检查脚本只读本地清单和导出文件。CT2 的几何信息在 `model.bin` 中，因此这里只用同规格 HF 配置生成几何夹具，检查词表、提示和元数据往返。输出中的 `weights_verified` 和 `device_verified` 均为 `false`。

```bash
set -euo pipefail
python -B app/asr.py fetch --list |
  python -B -c 'import json,sys; print(*json.load(sys.stdin)["repositories"], sep="\n")' |
  while read -r repo; do
    python -B app/asr.py fetch "$repo" --metadata-only --download --output "$METADATA_ROOT/$repo"
  done
python -B tests/check_whisper_metadata.py --root "$METADATA_ROOT"
```

已持有清单中完整的 CT2 Tiny 或 Tiny.en、其默认语种注册快照和一条 30 秒内的英语 WAV 时，还可在独立 CPU 环境运行以下命令。它会比较原始 CT2 和本地生成的 HF 快照，核对源文件和元数据分开存放时的注册 ID、服务路由检查与 Python 解码词元。该检查不衡量识别质量或设备性能。

```bash
python -B tests/compare_local_import.py --ct2 "$CT2_DIRECTORY" \
    --registered "$REGISTERED" --expect-id "$REGISTERED_ID" --audio "$SHORT_WAV"
```

## 复核 CTranslate2 量化还原

要复现导入时的舍入和逐行比例，可在隔离验证环境中从同一 FP16 注册快照开始。使用 CTranslate2 4.6.2、Transformers 4.57.6、PyTorch 2.9.0、NumPy、tokenizers 和 safetensors。下例只写临时文件，限制在 Tiny 或 Base 等不超过一亿参数的模型。

```bash
python -B tests/compare_ct2_quant.py --registered "$MODEL" --expect-id "$MODEL_ID" \
    --mode int8_float16 --convert
```

可选模式为 `int8`、`int8_float16`、`int8_float32`、`int8_bfloat16` 和 `int16`。`int8` 使用默认加载精度且不复制额外文件，其余模式从 FP16 加载并复制词表及前端配置。程序调用一次官方转换器，再从原始浮点张量独立计算预期值，核对全部 FP16 位。用 `--candidate "$IMPORTED_MODEL"` 替换 `--convert` 可核对已有快照的元数据及数值关系。此时无法倒推出原存储类型。只有源 FP16 权重、规范元数据和量化约定一致时才应要求逐位相同。

`ct2.quantization` 分别报告 I8 和 I16 的物理矩阵数、合并与拆分后的参数数、元素数、尺度范围和尺度摘要。I8 每个输出行独立一个 FP32 除数，包括三维卷积的输出通道。I16 每个物理张量一个除数，融合的 Q/K/V 或 K/V 在拆分后沿用同一值。`scales_sha256` 按源文件中各尺度块的偏移顺序计算，只计一次共享矩阵。`probe` 检查尺度数量、类型、有限性和正值。注册时先在 FP32 中用整数值除以尺度，再检查有限性与 FP16 范围，最后写入 FP16 快照。

`different_fp16_values` 衡量导入结果与独立复算之间的位差。`quantization_loss` 对照量化前的实际 FP16 张量，报告数值变化元素数、最大绝对误差、平均绝对误差和全模型相对 L2。两类指标要分开看。在固定版本的 CT2 Tiny.en 和多语 Tiny 注册快照上，以上五种方式均与独立复算逐位一致。默认 `int8` 的相对 L2 分别为 0.004715 和 0.002628，最大绝对误差分别为 0.003540 和 0.003799。这些值只适用于这两份快照和上述工具版本。

复核真实迁移链可使用以下离线命令。须使用按默认语种注册的 Tiny 或 Tiny.en。脚本只写临时目录，覆盖同词元 ID 异序 BPE、语种与控制词元错配、尺度损坏、注册 ID、入口一致性和源文件变化。省去 `--calibration-manifest` 时跳过校准。提供真实语音时请用支持的语种和互不重复、30 秒内的完整样本，可通过 `--validation-manifest` 另给留出集。

```bash
python -B tests/check_ct2_migration.py --registered "$MODEL" --expect-id "$MODEL_ID" \
    --calibration-manifest "$TRAIN" --validation-manifest "$HELD_OUT"
```

CPU 默认加载 FP16 快照。重新校准会测试编码器 FC1 候选，复核留出解码和实际命中，其他算子仍使用原路径。整体计时无稳定收益、留出不符、模型或校准摘要不匹配时保留原生计算。`ct2.runtime_precision_verified=false` 表示导入回执尚未验证执行精度。评测还需在目标设备重新校准、核实命中和质量，不能据此推断昇腾性能、识别质量或全模型 INT8 执行。

## 导入 Hugging Face bitsandbytes NF4、FP4 和 LLM.int8

适用于 Transformers 已量化并以 `save_pretrained(..., safe_serialization=True)` 保存的 Whisper。需要完整 HF 元数据和权重。只有 LoRA 增量、量化参数或未量化模型时，不能靠添加配置字段得到这种格式。使用干净的导出目录。`model.safetensors` 或全部索引分片、生成配置、前端和词表都要核对可信来源。

```bash
python -B app/asr.py probe --source "$BNB_DIR"
python -B app/asr.py register --source "$BNB_DIR" --registry "$REGISTRY"
python -B app/asr.py register --source "$BNB_DIR" --registry "$REGISTRY" \
    --expect-id "$APPROVED_ID" --verify-only
```

首条命令验证每个矩阵的声明、形状、码表和分组尺度，不发布快照。第二条完成全量还原并注册。若已有审核过的 ID，请在第二条也加 `--expect-id`。第三条重新读取源数据，核对现存注册。只有单文件可以额外指定 `--expect-sha256`，也可直接传权重路径和 `--metadata`。分片须在导入前逐个独立核对摘要。`up --source` 及 `WhisperModel` 沿用相同的本地输入。

**这是反量化导入。** 普通安装件只使用 CPU 读取器，不导入 bitsandbytes，不从模型目录执行代码。规范快照存储 FP16，须预留相应空间。源配置中的 `bnb_4bit_compute_dtype` 或 `llm_int8_threshold` 只记录上游设置。LLM.int8 的动态激活异常值处理不会随权重移植。注册后应在实际设备重新校准、测量内存并验证识别质量与速度。此处没有验证昇腾 NF4、FP4 或 INT8 原生计算。

### 严格检查范围

- `quant_method` 必须为 `bitsandbytes`，显式启用 `load_in_4bit` 或 `load_in_8bit`。配置中若同时有带前导下划线的同名标志，两处必须一致。拒绝同时启用两种位宽、卸载、保留浮点主权重、缺失矩阵、悬空附表和自定义量化选项。
- 只量化编码器和解码器层内的线性权重。可在 `llm_int8_skip_modules` 使用完整模块路径或末级名称，如 `model.encoder.layers.0.fc1` 或 `fc1`。被排除的层须保存为稠密浮点张量。嵌入、输出投影、卷积、偏置和归一化参数保留稠密浮点格式。
- NF4 和 FP4 使用 `uint8` 打包。**输入维度须为 64 的整数倍。** 每个字节先取高四位，按 64 个权重一组使用 FP32 码表和非负尺度。双重量化使用独立的 256 项码表、每 256 个尺度一组的最大值和 FP32 偏移，支持不足 256 个尺度的末组。先按原声明还原，再转为快照的 FP16，保留 BF16 中间舍入。
- LLM.int8 只接受行主序 I8 矩阵 `weight`、按输出行排列的 FP32 最大绝对值向量 `SCB` 和值为 0 的 U8 标量 `weight_format`。三项缺一即拒绝，不推测旧版布局、跨卡重排或比例方向。4 位配置须缺省或保持导出器默认值。逐行量化无需对齐 64。完整注册时检查所有编码在 −127 到 127 之间，零尺度行全为零，每个正尺度行至少一个码的绝对值为 127。
- 主权重、比例、码表和量化状态可位于不同分片。索引逐张量匹配实际文件，检查声明的总字节数和参数量。回执中的 `bitsandbytes` 包括量化矩阵数、跨片矩阵数、层状态摘要及按规范张量名排序的还原尺度摘要。4 位还记录码表摘要。8 位记录 `quant_type=int8`、`weight_format=row` 和 `scale_scope=output_row`，`groups` 为总行数。`source_format=hf-bitsandbytes-safetensors` 与 `weight_transform=dequantize_to_fp16` 可用于区分源格式和注册结果。

**LLM.int8 的运算顺序。** 按上游 `int8_vectorwise_dequant` 的顺序，用有符号码乘以该行 SCB，随后乘以 FP32 的 `1/127`，最后转为 FP16。提前缩放 SCB 在某些 FP32 尺度上可能改变结果。例如码为 −82、SCB 为 0.366871178150177 时，上游得到 −0.2369384765625，提前缩放得到 −0.23681640625。这是独立的算术边界样本。

**为何逐行检查。** 在 bitsandbytes 0.49.2 的 Linux x86-64 CPU 上，使用 8×48 的 NF4 矩阵，将每个码设为代表 +1 的 15，给连续六组分别赋尺度 1 到 6。尽管 384 个元素恰好填满六组，上游 CPU 读取器在六个组首都产生了 1，与连续分组查表的结果有 320 个元素不同。将输入维度改为 64 后该差异消失。导入器拒绝这类跨行量化组，不会静默补零或改变张量顺序。

### 独立复核

研究包用本地已审核的 Tiny 或 Tiny.en 注册，调用原版 `WhisperForConditionalGeneration` 创建新的量化导出。复核环境使用 PyTorch 2.9.0 CPU、Transformers 4.57.6、Accelerate 1.12.0、bitsandbytes 0.49.2、safetensors 0.7.0 和 NumPy 1.26.4。请在隔离环境安装这些验证依赖。脚本只读本地模型，禁止联网并停用额外的远程 GEMV 插件。上游可能提示 `gemm_4bit_forward` 未载入，本检查无需安装该插件。每次预留约 250 MB 临时空间。

```bash
python -B tests/check_bnb_weights.py --registered "$MODEL" --expect-id "$MODEL_ID" \
    --quant-type nf4 --double-quant --check-cli --audio "$SHORT_ENGLISH_WAV"
python -B tests/check_bnb_weights.py --registered "$MODEL" --expect-id "$MODEL_ID" \
    --quant-type fp4
python -B tests/check_bnb_weights.py --registered "$MODEL" --expect-id "$MODEL_ID" \
    --quant-type int8 --dtype bfloat16 --skip fc1
```

每次均写出单文件和多分片，用上游模块独立还原全部矩阵，并核对每个 FP16 位型、注册 ID 和剩余稠密张量。`--check-cli` 与 `--audio` 分别核对命令行和短英语语音的 CPU 解码。另测 3、257 和 4,097 个尺度的边界。输入宽度 48 的测试分别覆盖 4 位拒绝及 8 位逐行还原。结果中的 `different_fp16` 衡量导入相对上游还原的偏差，`linear_quantization_loss` 衡量原线性权重经量化后的变化。两者都不能替代语音质量验收。这个验证范围是本地重导出，第三方原始包及不同上游实现仍须独立核对。

## 导入 MLX Whisper 和 MLX ASR

生产导入只需要常规 CPU 导入依赖。无需 Apple 硬件或 MLX 软件包，也不加载权重目录中的程序。请先向模型供应方确认权重、分词器、原始版本和许可证，核对文件清单与摘要。这两类输入的张量名称相近，元数据位置不同。

**原始 MLX Whisper。** `config.json` 使用 `n_audio_ctx`、`n_text_layer` 等 OpenAI 字段。权重目录内保留原装 `model.safetensors`、`config.json` 和 `multilingual.tiktoken` 或 `gpt2.tiktoken`。选择该权重文件，并通过 `--metadata` 单独给出同版本 HF 目录，至少含 `config.json`、`preprocessor_config.json` 和 `tokenizer.json`，建议保留 `generation_config.json`。下例适用于明确来自 OpenAI 多语 Tiny 的导出。Tiny.en 对应 `openai/whisper-tiny.en`。

```bash
python -B app/asr.py fetch openai/whisper-tiny --metadata-only --download --output "$HF_META"
python -B app/asr.py probe --source "$MLX/model.safetensors" --metadata "$HF_META"
python -B app/asr.py register --source "$MLX/model.safetensors" --metadata "$HF_META" \
    --expect-sha256 "$MLX_SHA256" --registry "$REGISTRY"
```

**MLX ASR。** `config.json` 使用 `d_model`、`decoder_layers` 等 HF 字段，同时声明 `quantization` 与 `quantization_config`。将随包的模型配置、生成配置、前端、词表、权重和原有索引放在一起，直接选择目录。下例适用于单文件，随包索引的所有条目都必须指向该文件。多分片示例见下文。

```bash
python -B app/asr.py probe --source "$MLX_ASR"
python -B app/asr.py register --source "$MLX_ASR" --expect-sha256 "$ASR_SHA256" --registry "$REGISTRY"
```

`up --source` 支持同样的参数。首次注册后请保存回执。以下 SDK 代码用原始摘要和已审核的注册 ID 重放，原始 MLX 布局传文件和 `metadata_root`，MLX ASR 布局传完整目录并省略 `metadata_root`。

```python
from faster_whisper import WhisperModel

with WhisperModel(mlx_file, metadata_root=hf_meta, registry=registry_dir,
                  expected_sha256=weight_pin, expected_id=registered_id,
                  device="cpu", cpu_threads=1) as model:
    print(model.model_id, model.compute_type)
```

### 导入 mlx-whisper 的 weights.npz 和 weights.safetensors

官方 `mlx-whisper==0.4.3` 在模型目录中依次查找 `weights.safetensors`、`weights.npz`，词元排名则从软件包的 `mlx_whisper/assets` 读取。为避免导入错误版本，AscendVox 要求每次只提供一个权重文件。把模型的 `config.json` 和对应的原装排名表放在它旁边，另用 `--metadata` 指向同一模型的完整 HF 元数据。请分别核实模型和软件包的来源、摘要与许可。多语模型使用 `multilingual.tiktoken`，英语模型使用 `gpt2.tiktoken`。缺少排名表时请向导出方索取，或从已经核验的适用版本取得。

```bash
python -B app/asr.py probe --source "$LEGACY/weights.npz" --metadata "$HF_META"
python -B app/asr.py register --source "$LEGACY/weights.npz" --metadata "$HF_META" \
    --expect-sha256 "$NPZ_SHA256" --registry "$REGISTRY"
```

若原始文件为 `weights.safetensors`，改用相应路径与摘要。也可以给 `--source` 传整个干净目录。Python 的 `WhisperModel` 和启动器支持相同的本地输入。用 `--expect-id` 或 `expected_id` 固定审核过的注册 ID。保留原始摘要和回执以区分规范化为同一注册的不同导出。

支持 `mx.savez`、`numpy.savez` 和 `numpy.savez_compressed` 的对应数值数组。ZIP 成员可以不压缩、使用 DEFLATE 或在归档内混用两种方式。成员是小端 NPY 1.0，类型限 FP16、U32 和 I64，分别用于浮点参数、打包矩阵和对齐头。按行存储。仅有一条非单例轴时，行列顺序等价。归档及展开后的总大小各不超过 10 GiB，最多 16,384 个成员。DEFLATE 单个成员展开后含头部不超过 256 MiB。导入器核对全局目录、局部文件头、成员长度、形状和 CRC，分块读取数据，不解压到磁盘，不解释 Python 字面量或对象。其他压缩算法、加密、条目重复、附带文件、符号链接、路径穿越和列主序矩阵会被拒绝。`source_format=mlx-whisper-npz` 的回执包括 `mlx.npz.crc32_verified` 以及 `mlx.npz.compression`，后者为 `stored`、`deflated` 或 `mixed`。Tiny FP16（167 个数组）及 4 位变体（297 个数组）两种本地重导路径得到相同的各自注册 ID 和快照。该复核未测推理速度。CRC 只能发现传输或存储损坏，仍要独立核对可信 SHA-256。

### 导入 MLX 分片目录

把 `model.safetensors.index.json` 和索引中列出的全部分片放在同一目录，不要保留未分片的副本。原始 MLX Whisper 仍需尺寸配置和唯一的 `.tiktoken`，另配独立 HF 元数据。MLX ASR 使用随包元数据。导入前根据可信清单分别核对索引、每一片、配置及词表。`--expect-sha256` 只能核对单个完整权重文件。以下示例假设已有经审核的注册 ID，首次独立登记时可省略 `--expect-id`。

```bash
python -B app/asr.py probe --source "$MLX_SHARDS" --metadata "$HF_META"
python -B app/asr.py register --source "$MLX_SHARDS" --metadata "$HF_META" \
    --expect-id "$MLX_ID" --registry "$REGISTRY"
python -B app/asr.py register --source "$ASR_SHARDS" --expect-id "$ASR_ID" --registry "$REGISTRY"
```

`up --source` 和 `WhisperModel` 同样传完整目录。Python 示例中的首个参数改为目录，省略 `expected_sha256`，原始 MLX Whisper 传 `metadata_root`，ASR 省略。带索引时不能单独选某一片或索引文件。两类布局都要求索引含 `weight_map` 和 `metadata.total_size`，逐项核对名称、所属文件与原始张量字节数。`total_parameters` 如有，按 MLX ASR 的口径排除位置表。最多 256 个本地文件，规范编号的每组必须齐全。缺片、重名、未列入索引的权重、目录跳转、符号链接、其他可执行模型代码或第二套元数据均会拒绝。

矩阵的打包码、尺度和偏移可以分别存入不同文件。导入器按各自文件内的偏移分块读取，每个矩阵最多同时打开三份源文件。多分片回执中的 `mlx.shards` 记录索引摘要、原始张量总字节数、跨片矩阵数 `split_affine` 和尺度摘要顺序。索引摘要只覆盖张量到文件的映射及索引元数据。改动某片的数据区可能保留同一个索引摘要，必须重做完整注册或用 `register --verify-only` 和经审核的 ID 重新核验。

### 格式与数值边界

- 只接受标准 Whisper 控制词元布局、标准的 99 或 100 个语言标识、完整的 50,000 条 BPE 合并规则和绑定的输出投影。英语模型保留英语提示策略。分别核对编码器和解码器深度，不将蒸馏模型按教师层数展开。
- 核对每个词元的 ID、合并顺序和拆分方式。完整词表与合并表的联合摘要若匹配已审核的 Tiny、Tiny.en 或 Large-v3 词表，直接使用相应排名表的长度与摘要。其他词表仍逐条还原排名。原始 MLX 每次均核对整个 `.tiktoken` 文件的长度和 SHA-256，保留多语版 ID 50256 的空词元。ASR 版核对随包词表，回执的 `tiktoken_verified=false` 表示没有独立的原始排名文件可对照。
- 控制词元 `<|endoftext|>` 必须出现在 `added_tokens` 的指定 ID。早期导出也将其重复写入 BPE 词表，Large-v3 和 Large-v3-turbo 的固定元数据只在 `added_tokens` 中记录。两种布局都保留原始文件内容。`tests/check_whisper_metadata.py` 复核三种词表布局和两套排名表。Large-v3 系列的这项检查仅覆盖元数据，未验证实际 MLX 权重。
- 原始 MLX 的 `alignment_heads` 为 I64 索引对，须适用于当前模型并与外部 HF 有效表一致。ASR 版使用随包配置。核验卷积的输出、核宽、输入通道，再换轴写入快照。学习得到的解码器位置表必须完整。源文件省略的编码器正弦位置表按 Whisper 公式生成，单独报告它与参考数学库的舍入误差。
- 打包矩阵按输出行沿输入维分组，每组 32、64 或 128 个值。U32 字内低位优先，5 和 6 位编码可跨字。每组有一个有限非零的有符号 FP16 比例和一个有限 FP16 偏移。先将无符号编码乘以比例并舍入到 FP16，再加偏移并舍入到 FP16。卷积、归一化、线性偏置和未打包的矩阵必须是 FP16。暂不支持逐层不同量化配置、MXFP 和其他量化模式。

`register` 会保留 `source_format`、原始摘要校验结果、输出权重摘要和注册 ID。`mlx.quantization` 报告矩阵数、分组数、负尺度数和尺度、偏移各自的摘要。单文件继续按打包权重在源文件中的顺序统计。多分片按规范输出张量名排序，适合核对同源重复分片，两种顺序的摘要可能不同。原装 FP16 文件的该字段为空。注册结果使用 FP16 存储，请预留还原后的空间。在目标硬件上另做校准、内存、速度及质量验收。

### 独立数值复核

仅复核时需要在隔离环境安装 Apple 的 `mlx==0.33.0` 和 Linux CPU 后端 `mlx-cpu==0.33.0`。以下命令用官方 `mlx.core.dequantize` 独立检查所有实际存储的参数值，用官方算子复算编码器位置公式。`--reference` 等三项可一起省略，提供时须是同源的未量化 MLX 版本及同版 HF 元数据。`--audio` 可选，用一条 30 秒内英语录音验证 SDK 从原输入重新注册并实际解码。

```bash
python -B tests/compare_mlx_weights.py --source "$MLX_ASR" --expect-sha256 "$ASR_SHA256" \
    --reference "$MLX_FP16/model.safetensors" --reference-metadata "$HF_META" \
    --reference-sha256 "$FP16_SHA256" --audio "$SHORT_WAV"
```

一组可复核的公开输入为 `mlx-community/whisper-tiny-asr-4bit` 的 `282762aa4ccd9e7cc995a294f3e5b56e65a2bd58` 修订，权重 SHA-256 为 `52d17a0b38826a4f0930deb57b02158c46ccc374d8604b6ceacdfc536b1a33f0`。对应 `mlx-community/whisper-tiny-fp16` 的 `c8c5417d20aca5049e6a6b07bede74a316618542` 修订，权重 SHA-256 为 `64a626bc42762297c27ca3d5ddb5b730b48cba6b031072fe33a9a4eae3dec211`。请按各版本的许可获取，复核脚本只读本地文件。

两份 Tiny 的原始 MLX FP16、4 位和 8 位导出，以及 ASR 多语 Tiny 的 4、5、6、8 位和 Tiny.en 的 4 位导出，共 11 份，均为 64 元素分组或未量化。存储参数经还原后与独立复算逐位一致。每份额外生成的 576,000 个位置值与上述 MLX CPU 公式有 770 个 FP16 值不同，最大绝对误差 0.00048828125，相对 L2 约 0.00001129。其他分组大小仅有合成验证。

**离线复核旧版容器。** 从已登记的原始 MLX Whisper Tiny 或 Tiny.en 的 `model.safetensors` 出发，以下检查在独立临时目录中用 Apple MLX 重新写出 `weights.safetensors` 和 `weights.npz`，分别用 Rust safetensors 和 NumPy 核对每个数组，并从原文件独立还原全部存储值。刻意改变临时归档中一个位，确认 CRC 校验失败。`--wheel` 可省略，提供时只静态核对 `mlx_whisper-0.4.3-py3-none-any.whl`，固定 SHA-256 为 `6b82b6597a994643a3e5496c7bc229a672e5ca308458455bfe276e76ae024489`，不安装或执行该包。`--check-cli` 和 `--audio` 可选，分别核对启动前检查与英语短音频 CPU 贪心解码。重导出测试不能证明某个第三方历史 NPZ 原件已经实载。

```bash
python -B tests/check_mlx_npz.py --source "$MLX/model.safetensors" --metadata "$HF_META" \
    --expect-sha256 "$MLX_SHA256" --expect-id "$MLX_ID" --wheel "$MLX_WHISPER_WHEEL" \
    --check-cli --audio "$SHORT_WAV"
```

**离线重分片复核。** 研究包中另装 `huggingface_hub==0.36.2` 和 `safetensors==0.7.0`。以下脚本仅面向已审核的小型单文件权重。每次预留约 200 MB 临时空间。原始 MLX Whisper 选择权重文件并另配元数据，ASR 选择单文件原装目录。两者都固定原始权重摘要和完整注册 ID。`--check-cli` 额外核对命令行、启动前检查和故意损坏的临时分片，`--audio` 比较同段英语语音的 CPU 贪心解码结果。

```bash
python -B tests/check_mlx_shards.py --source "$MLX/model.safetensors" --metadata "$HF_META" \
    --expect-sha256 "$MLX_SHA256" --expect-id "$MLX_ID" --check-cli --audio "$SHORT_WAV"
python -B tests/check_mlx_shards.py --source "$MLX_ASR" \
    --expect-sha256 "$ASR_SHA256" --expect-id "$ASR_ID" --check-cli --audio "$SHORT_WAV"
```

该复核使用 Hugging Face 的分片器与 Apple MLX 写入器在临时目录重排张量，逐项核对原始数据区和新分片的精度、形状及全部字节。每份量化样本至少有一个矩阵分布在三个文件。注册时重建原始 ID，随后用 Apple MLX 从原文件独立反量化并比较新快照。这种重分片验证只覆盖上述来源的本地导出。其他发布者的多分片包、识别质量和昇腾执行均需另测。

以下为还原权重相对对应 MLX FP16 对照的 L2 误差，排除生成的位置表。空项表示未实测。

| 模型 | 4 位 | 5 位 | 6 位 | 8 位 |
| --- | ---: | ---: | ---: | ---: |
| Tiny 多语 | 0.03250 | 0.01576 | 0.00776 | 0.00194 |
| Tiny.en | 0.03818 | | | 0.00234 |

### 排查 4 位模型的识别差异

对原始 MLX 布局、64 元素分组的 4 位权重，可把原文件和已注册结果一起交叉复核。下例使用上述多语 Tiny FP16 对照和 `mlx-community/whisper-tiny-4bit` 的 `064afea920b0373f8e19d51dc698bfbb91f501ff` 修订，后者权重 SHA-256 为 `5824e77a40eca4419c8e623abef0caae7015e7a63fa4aabe814f680704549d0f`。两个来源配同一份 `openai/whisper-tiny` HF 元数据，分别登记并保留各自回执。

```bash
python -B tests/check_mlx_q4.py --metadata "$HF_META" \
    --source "$MLX_Q4/model.safetensors" --expect-sha256 "$Q4_SHA256" \
    --registered "$Q4_REGISTERED" --expect-id "$Q4_ID" \
    --reference "$MLX_FP16/model.safetensors" --reference-sha256 "$FP16_SHA256" \
    --reference-registered "$FP16_REGISTERED" --reference-id "$FP16_ID"
```

1. **导入是否准确。** 脚本逐个张量对照 MLX CPU，另用独立的 U32 位移、显式两次舍入和跨边界标量样本复核。上述两份模型各有 37,184,640 个源文件存储值，导入后都与独立复算的 FP16 位型一致。两个快照采用相同的生成位置表、词表、语种提示和抑制规则。
2. **浮点版能否复现量化来源。** 用 MLX CPU 0.33.0 从上述 FP16 对照重新量化，与公开 4 位文件相比，36,431,232 个码中有 9,299 个不同，569,238 个尺度中有 49 个不同，偏移全部相同。不同导出版本或量化前的数值可能改变最后结果。仅凭模型名称和配置无法证实量化来源完全相同。
3. **识别是否适用。** 准确还原仍可能保留量化造成的质量损失。固定语种、提示、输入摘要、终止上限和解码参数，对照原始浮点模型逐条核验。分别报告字符或词错误率、未输出终止词元的条数和超时数。出现异常时应先在 CPU 和目标卡上重放相同的输入，再决定是否采用这份量化权重。

### 单独复现 MLX CPU 的编码器位置表

MLX 文件没有存储这张表。不同数学库产生的微小差异可能使接近并列的候选词元交换次序，继而改变后续输出。若需要区分位置表和存储权重的影响，可在上述 MLX CPU 0.33.0 隔离环境中，用研究包工具从已审核的默认注册派生一份对照。

```bash
python -B tools/prepare_mlx_positions.py \
    --source "$MLX_Q4/model.safetensors" --metadata "$HF_META" \
    --expect-sha256 "$Q4_SHA256" --registered "$Q4_REGISTERED" \
    --expect-id "$Q4_ID" --registry "$DERIVED_REGISTRY"
```

工具先重放原始导入并核对原 ID，然后只替换 `model.encoder.embed_positions.weight`。`origin` 保留原始导入回执，外层 `verified_source_sha256` 指向已审核快照的权重，`positions` 记录两张位置表的 SHA-256 和 FP16 差异数。再现同一对照时，同时指定 `--expect-positions-sha256` 和 `--expect-output-id`。先前的 Tiny 多语样本在 Linux x86-64 MLX CPU 0.33.0 上得到的位置表摘要为 `e2b88a37985b1091860530fba486dad109e1f7dd8ac6d70d97ca2eaad6930c57`。其他硬件或数学库应单独验证。

只要有一个存储位改变，派生快照就有新的注册 ID。用返回的 `root` 和 `model_id` 运行 `--registered` 或 Python 接口。默认导入逻辑和原始注册都保持不变，部署派生结果不需要 MLX。切换前，请对派生 ID 重新检查质量和终止情况，重新校准并验证设备。位置表一致不能保证不同推理后端输出一致。

## 导入 whisper.cpp 的 GGML

已持有 GGML 时，可只获取对应原模型的元数据。例如 OpenAI Tiny 多语版使用完整名称 `openai/whisper-tiny`，英文版使用 `openai/whisper-tiny.en`。短名称 `tiny` 指向另一种导出格式。自定义模型应使用训练时保存的同版元数据。请独立确认来源、授权和原文件 SHA-256。

```bash
python -B app/asr.py fetch openai/whisper-tiny --metadata-only --download --output "$METADATA"
python -B app/asr.py probe --source "$GGML" --metadata "$METADATA"
python -B app/asr.py register --source "$GGML" --metadata "$METADATA" \
    --expect-sha256 "$GGML_SHA256" --registry "$REGISTRY"
```

已有本地元数据可跳过第一步。把一个 GGML 文件与对应的配置文件一起放在干净目录中，也可通过 `--source "$DIR"` 或 `WhisperModel(directory)` 自动识别。导入器比较 GGML 的全部维度、逐项核对原始词元字节、标准滤波器系数、参数名和形状。GGML 不包含完整的 BPE 合并规则和生成策略，仍需同版元数据。不同权重文件会分别生成快照，只有规范化内容完全一致时才复用原有模型 ID。

文件类型支持 F32、F16、Q5_1（版本 1 或 2）及版本 2 的 Q4_0、Q4_1、Q5_0、Q8_0。暂不支持 GGUF、K 量化、附件式编码器或自定义滤波器。量化矩阵按 32 个元素一组还原为 FP16，卷积、偏置和位置表按其实际类型校验。请另外预留完整 FP16 的磁盘和运行内存，重新评测量化造成的识别差异。

已用公开的 Tiny 混合 F16、Q5_1、Q8_0 和 Tiny.en Q5_1 执行逐值复核。其余块布局仅有合成验证。需要独立复核数值时，在隔离的验证环境中使用 `gguf==0.17.1` 及 NumPy、safetensors 和 tokenizers 运行下例。这里使用该包的块解码函数，无需安装在推理镜像中。

```bash
python -B tests/compare_ggml.py --source "$GGML" --expect-sha256 "$GGML_SHA256" \
    --registered "$MODEL" --expect-id "$MODEL_ID"
```

## 合并独立 PEFT LoRA

先确认训练时使用的确切基座、词表和权重修订版，再注册基座。将一份 `adapter_config.json` 和对应的 `adapter_model.safetensors` 或 `adapter_model.bin` 放进单独目录。两种权重只放一种。合并工具在 CPU 上使用 NumPy，无需 PEFT，不执行模型目录中的代码。镜像启动器支持同名命令 `bash deploy.sh merge-adapter`。

`adapter_model.bin` 必须是 PyTorch 导出的未压缩小端 ZIP v3。导入器按已知指令识别浮点张量及其存储描述符，不调用 `torch.load` 或 pickle 反序列化。支持占用完整存储区的稠密行主序矩阵，以及不超过 33,554,432 个元素的二维列主序矩阵。裸 pickle、TorchScript、压缩条目、局部存储视图和自定义对象均不支持。若输入不符合条件，请训练方在原可信环境重新导出标准 safetensors。

```bash
python -B app/asr.py merge-adapter --registered "$BASE" --expect-id "$BASE_ID" \
    --adapter "$LORA" --check
python -B app/asr.py merge-adapter --registered "$BASE" --expect-id "$BASE_ID" \
    --adapter "$LORA" --expect-adapter-id "$ADAPTER_ID" --registry "$REGISTRY"
```

第一步检查基座、适配器结构和文件摘要，不做数值合并。核对输出的 `base_id` 以及由配置和权重共同确定的 `adapter_id` 后，保存到可信清单。将两者分别赋给 `BASE_ID` 和 `ADAPTER_ID`。标识可以发现文件被替换，无法证明训练时使用了这份基座。应由训练方确认来源和使用许可，回执中的 `training_base_provenance_verified` 保留为 `false`。

`adapter_file` 和 `adapter_format` 给出实际文件名和容器。ZIP 格式在检查和合并时都核对各存储区的 CRC。CRC 只能辅助发现损坏，仍须独立确认文件摘要。适配器身份绑定文件名、配置摘要和权重摘要。同一增量在两种容器中有不同的 `adapter_id`，不能套用另一份适配器的身份。合并后得到相同规范权重和元数据时，注册 ID 一致。

```python
from faster_whisper.ascend import merge_adapter

result = merge_adapter(base, adapter, registry,
                       expected_id=base_id, expected_adapter_id=adapter_id)
print(result["root"], result["model_id"], result["changed"])
```

单次接受一份标准 LoRA 或 RS-LoRA。矩阵支持 F16、BF16、F32。可选编码器和解码器的自注意力、交叉注意力与前馈层线性投影。以下 PEFT 配置片段选择第 0 和第 1 层的 Q/V 投影，再排除第 0 个解码器层的自注意力 V 投影。所有层从 0 开始计数。

```json
{
  "peft_type": "LORA",
  "r": 4,
  "lora_alpha": 8,
  "target_modules": ["q_proj", "v_proj"],
  "layers_to_transform": [0, 1],
  "layers_pattern": "layers",
  "exclude_modules": ["decoder.layers.0.self_attn.v_proj"],
  "rank_pattern": {"encoder.layers.0.self_attn.q_proj": 1, "v_proj": 2},
  "alpha_pattern": {"self_attn.q_proj": 3}
}
```

- `target_modules` 接受线性模块名称或点分后缀的列表，也接受 `all-linear`。后者不包含词表输出层。按层筛选时使用列表形式。`exclude_modules` 接受显式名称或后缀列表。
- `layers_to_transform` 接受单个整数或互异的层号列表。`layers_pattern` 可设为 `layers`、`encoder.layers`、`decoder.layers` 或由它们组成的列表。完全限定的目标名需与层筛选一致。
- `rank_pattern` 和 `alpha_pattern` 独立覆盖默认值。每个秩为 1 至 1024 的整数，alpha 为不超过 10⁹ 的正数。两张表均接受精确的点分后缀，前置 `^` 时须写完整模块名，如 `^model.encoder.layers.0.self_attn.q_proj`。可使用转义的点和末尾的 `$`。示例里编码器第 0 层 Q 的秩为 1，alpha 为 3，其他保留的自注意力 Q 的秩为 4，alpha 同为 3。矩阵形状逐个模块核验。
- PEFT 0.17.1 按第一个匹配项选值，保存配置时键顺序可能变化。在同一张表中，请勿用不同取值的规则覆盖同一模块。遇到冲突、未匹配的模块或规则、任意正则表达式、缺失矩阵、额外模块、DoRA、未声明的偏置修改或独立词表时，导入会失败。可在原训练框架合并后再导入完整权重。

请核对回执的 `defaults`、按实际秩与缩放分组的 `effective_settings` 和绑定各模块具体设置的 `target_settings_sha256`。顶层 `rank` 与 `scale` 各自仅在全部目标取值一致时返回数值，否则为 `null`。更改一条 alpha 规则可能保持所有矩阵形状不变，仍需重新核验适配器摘要。

合并以已注册的 FP16 权重为起点，以 FP32 分块计算 `W + (alpha / r) * (B @ A)`，RS-LoRA 的分母改为 `sqrt(r)`。检查有限值和可表示范围后再写为 FP16。若训练框架先在原始 FP32 权重上合并，或训练使用不同的量化基座，结果可能不同。回执中的 `changed` 表示注册身份是否改变。`numeric_changes` 是 FP16 数值发生变化的元素个数，`signed_zero_changes` 单独记录正负零之间的变化。即使 B 矩阵全零，浮点加法也可能把负零写成正零，从而得到新 ID。若 `numeric_changes` 为零，请检查适配器和合并精度。对新模型重新运行 `verify-model` 和校准，重新生成计算图。原注册目录保持不变。

### 合并训练中调整的偏置

导入器读取保存的配置，不需要额外开关。两类偏置可以分别使用，也可以同时使用。

| 训练设置 | 文件必须包含的内容 | 合并方式 |
| --- | --- | --- |
| `bias="none"`、`lora_bias=false`（默认） | 仅 A、B 两个矩阵 | 保留注册基座的偏置 |
| `bias="all"` | 全部已训练的基座偏置，包括非目标层的卷积、归一化和其他线性层。被 LoRA 包装的层使用 `base_layer.bias` | 用适配器中的值替换对应的基座偏置 |
| `lora_bias=true` | 每个目标层的 `lora_B.bias` | 在该层偏置上叠加 `scale × lora_B.bias`，每层缩放与其矩阵一致 |

同时使用时，先取全量训练值，再叠加 B 偏置，最后一次性从 FP32 舍入到 FP16。只声明了其中一项时，另一类向量不得出现。每个向量的长度必须与对应输出维度相符。`lora_bias=true` 要求所有目标本身带偏置，不能用于 Whisper 无偏置的 `k_proj`。回执中的 `base_bias_tensors`、`lora_bias_tensors` 分别统计两种向量，`bias_targets_sha256` 绑定每个模块所用的偏置类型。普通无偏置适配器的回执保持不变。

偏置适配器回执中的 `rank_one_policy=outer_product` 表示对秩为 1 的矩阵使用直接外积。遇到 `B=+0`、`A<0` 和原权重 `−0` 时，这样可保留原版 PyTorch 在该位置得到的 `−0`。某些矩阵库从 `+0` 开始累加，会产生 `+0`。两者数值相等，文件摘要和注册 ID 可能不同。为复现旧模型，只有 A、B 矩阵的适配器继续使用原先的矩阵乘法。跨环境迁移时请同时核对身份、数值及有符号零的变化。

暂不导入 `bias="lora_only"`。在 PEFT 0.17.1 和 0.18.1 的 Whisper 实例中，测试时为受包装的 `base_layer.bias` 写入已知改变量，保存后只留下 A、B 矩阵，重载没有还原对应偏置。请在仍能获取训练值的环境中合并并保存完整模型，或由训练方导出含全部基座偏置的适配器。仅手工更改配置无法恢复丢失的值。

### 独立复核合并结果

可在独立 CPU 环境使用已注册的 Tiny 或 Base 与 PEFT 交叉复核。验证栈使用 PEFT 0.17.1 或 0.18.1、Accelerate 1.12.0、Transformers 4.57.6、PyTorch 2.9.0。以下命令用合成增量核对逐模块设置、保存后重载、合并后的全部 FP16 张量及不兼容输入。`--check-patterns` 另用 32 层编码器和解码器的模拟模块名核对选择规则。此项验证不测识别效果或昇腾性能。

```bash
python -B tests/compare_peft.py --registered "$BASE" --check-patterns --check-torch-zip --check-bias
```

`--check-torch-zip` 让 PEFT 将每种增量分别保存成两种格式。只通过受限读取器导入 ZIP。检查两份适配器身份分离、错误摘要被拒绝、最终注册 ID 和权重摘要一致，再将全部 FP16 元素与 PEFT 合并结果比较。

`--check-bias` 增测偏置替换、B 偏置和两者叠加，并复现 `lora_only` 的保存与重载。可加 `--same-weights "$SECOND_BASE"` 在不同元数据、完全相同规范权重的两个已审核基座上重放这三组增量。该项检查先验证错用原 ID 被拒，再逐一按各自 ID 合并。两边应得到相同的权重摘要，并保留两种独立注册身份。仅用于验证迁移一致性，请勿据此推断训练方实际使用了哪个基座。

在 Tiny.en 配合 PEFT 0.17.1、Tiny 配合 PEFT 0.18.1 的 CPU 对照中，每个基座各测试 9 组增量。原有 6 组覆盖分层秩和 alpha、RS-LoRA、全线性层与零增量，旧注册 ID 均保持不变。新增 3 组分别替换 76 个基座偏置、叠加 24 个 B 偏置，以及替换 76 个基座偏置再叠加 20 个 B 偏置。每组中，两种容器都得到相同的注册 ID。18 次合并与 PEFT 的 FP16 对照共比较 679,688,064 个元素，逐位差异数为 0。另用同一模型的 OpenAI 和 CTranslate2 等权重登记重放全部 6 组偏置案例，均保留了各自的元数据和登记身份。其他权重、矩阵库和 CPU 上仍需复验浮点舍入差异。

## 蒸馏权重的时间对齐表

官方 Distil-Small.en 的一版生成配置沿用了 Small.en 的时间对齐表，19 项均指向学生模型不存在的第 6 至 11 层（从 0 开始）。导入器只在 12 层编码器、4 层解码器、标准纯英语词表和这份已核对表全部匹配时，明确改用解码器最后两层的全部 24 个头。`probe` 与 `register` 的 `warnings` 会报告该变化。其余越界表仍拒绝。此回退只涉及词级对齐，实际边界误差需要带时间标注的音频单独验收。
