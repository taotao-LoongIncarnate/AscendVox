# CosyVoice 2 多语言与流式验证集

面向尼日利亚和加纳的端到端示例、公开数据及自然语音对照见[西非试用指南](cosyvoice2-west-africa.md)。

[cv2_cases.py](../tools/cv2_cases.py) 在本地生成版本为 `cv2-cases-v1` 的原创测试句、离线订单、流式请求和成对验收清单。准备阶段只需要 Linux、Python 3.11+ 标准库和源码，不读录音、不加载权重、不联网。实际合成、评分和听审分开进行。验证集用于发现问题，样本量和语言分布不足以推断客户场景的总体质量。

## 选择范围

每一批独立编号、合成和评分。`quick` 用于接入检查，`full` 在相同配置下保留快速集的全部用例、声线分配和种子，增加边界样例。两次结果不能计作两个独立样本集。另有独立的 `west-africa` 验证集，使用相同文件格式和评分流程，题量见下节。

| 批次 | quick | full | 检查重点 | 内容评分 |
| --- | ---: | ---: | --- | --- |
| `content` | 4 | 8 | 中文、英语、日语、韩语的短句、否定、问句及句尾完整性 | 支持固定 ASR 回读，另核听 |
| `readings` | 4 | 12 | 负号、小数、闰日、时刻、单位、金额、前导零、版本、日语与韩语量词、多音字、英汉与日英混排 | 人工核听，部分有多种合理读法 |
| `style` | 3 | 8 | 粤语、四川话、上海话、东北话、强调与换气标签、情绪和轻声指令 | 由熟悉当地语言和语境的听评员核验 |
| `joins` | 2 | 5 | 多句叙述、重复问句、无内部标点的长句、引语、列举与收尾 | 支持固定 ASR 回读，另做接缝、音色和韵律复核 |

`cases.jsonl` 每行含稳定的 `id`、批次 `batch`、批内零基行号 `index`、语言、方言、模式、匿名音色槽、种子、难点 `focus` 与核听提示 `check`。用 `batch` 和 `index` 定位实际请求。`mul` 代表混排，`yue` 与 `wuu` 分别代表粤语和吴语。方言与情绪是测试目标，能接受指令不代表合成已达到预期。

- `scoring=asr` 共 6 或 13 条。中、日、韩按字符计 CER，英语按词计 WER。中文默认按原文，若使用繁简双报告，先按[冻结规则](cosyvoice2-accept.md#中文繁简评分选项)声明。转写正确也可能出现重音或发音错误。
- `scoring=manual` 共 5 或 16 条。`reading_example` 可用时给出独立预写的读法或去除控制标签的正文。先与[文本前端](cosyvoice2-text.md)对照，再核听音频。用户界面不应念出内部控制标记。
- `scoring=variants` 共 2 或 4 条。清单保留原文并提示部分可接受读法 `variants`。示例不穷尽当地习惯。事先确定业务允许的数字、时间、编号及金额读法，逐项核对数值和含义。不要从多个参考中挑最有利的字错率。

全部用例均要求人工复核。`automatic_reread` 只说明是否有合适的自动回读路径。`quality_approved` 始终为假。请单独保留 `readings` 和 `style` 的听审、失败记录与待解决问题，不得用另外两批的自动结果代替。

## 尼日利亚与加纳

使用 `--profile west-africa` 生成 18 条原创场景。下例从仓库根运行，`WORK` 是仓库外的私有工作目录，`names.json` 只含已授权声线名，格式见下节。声线提示和待测系统都由操作者另行提供。

```sh
umask 077
SUITE="$WORK/west-africa"
python -I -B -S tools/cv2_cases.py generate --profile west-africa \
  --voice-list "$WORK/names.json" --output "$SUITE"
```

| 批次 | 尼日利亚 `ng-` | 加纳 `gh-` | 评分范围 |
| --- | --- | --- | --- |
| `content` | 4 条，Yaba 公交提醒、Abuja 包裹确认、转账待处理、Ibadan 路标 | 4 条，Madina 小巴、Kumasi 取货确认、移动支付、Cape Coast 指路 | 英语 WER，另听人名地名、问句和否定词 |
| `joins` | 1 条，从 Enugu 出发的乘车提醒，途中询问是否在 Nsukka 下车 | 1 条，从 Accra 发货到 Tema，确认收件和替代交付条件 | 英语 WER，另听长句断句、接缝、音色及收尾 |
| `readings` | 1 条，车费 `₦2,350.50` | 1 条，退回移动钱包的 `GH₵85.25` | 多读法人工核听，核对奈拉与 kobo、塞地与 pesewa 的数值和币种，注意退款方向 |
| `style` | 4 条，`ng-pidgin`、`ng-yoruba`、`ng-igbo`、`ng-hausa` | 2 条，`gh-twi-akan`、`gh-ewe` | 每种仅一条能力探测，须由相应母语者先核对文字和语境，再判断发音、声调和可懂度 |

只有 `content` 与 `joins` 纳入自动回读。两国英语均用 `language=en`，每批按 `en` 分别冻结 8 对和 2 对。自动报告按语言合并两国结果，不能据此得出任一国家的独立质量结论。通过 `cases.jsonl` 的题号前缀和盲听分层 `en-NG`、`en-GH` 区分场景。人名、地名或 `trotro` 等本地用词可能被回读器拼错或分词不同，需要当地听评员核听。地域标签指用例场景，合成口音还受提示、模型和说话人影响。

金额题保留货币符号和原始数字，示例读法写在 `variants` 中。即使清单标为英语，也不要并入内容回读门槛。当地语言题统一使用 `mul` 占位，题号和听评提示注明具体语言。Twi 是 Akan 的一种，此探测不能覆盖其他变体。请按语言匹配母语听评员，跳过无法判断的题目，保留缺项。以上材料未经母语者审定，不能当作标准译文或模型已经支持这些语言的证据。场景没有真实交易、手机号或账户信息。

该验证集统一使用 `cross_lingual` 模式。采用当地英语提示时直接记录提示语言和地区，同语种合成不能计作跨语言成功。若要对比两国场景，先用相同声线生成整套，再以其他授权声线独立重复，避免把不同声线的差异归因于地区。

## 生成和校验

从仓库根运行。`WORK` 为已创建的自有私有目录，位于仓库外。推荐将授权声线名按顺序写入私有 UTF-8 JSON 数组 `names.json`，例如 `["demo-a","demo-b"]`。只写名称，不放提示、令牌或路径。也可重复使用 `--voice demo-a --voice demo-b`，注意命令行参数对本机其他进程可能可见。声线名必须在两套待测系统均已注册。

```sh
umask 077
SUITE="$WORK/cases-v1"
python -I -B -S tools/cv2_cases.py generate --profile full --voice-list "$WORK/names.json" \
  --seed 17 --output "$SUITE"
```

把输出的 `index_sha256` 单独保存在受保护记录中，下文用 `INDEX_SHA`。以下校验重建所有原始文件，核对套件版本、样本、顺序、参考和请求字段。不能用本次现场计算的摘要替代预先留存的值。

```sh
python -I -B -S tools/cv2_cases.py verify "$SUITE" --sha256 "$INDEX_SHA"
```

- 输出目录必须全新，目录权限 0700，文件权限 0600。输入输出禁止仓库内路径、目录跳转和符号链接。`index.json` 含覆盖数及文件摘要。声线名只写入私有请求文件，其他元数据使用 `v001`、`v002` 等代号。整个目录都应受保护。
- 按给定顺序循环分配声线，不复制句子。可提供 1 至本次用例总数个非重复名称。种子取 `(seed + 4 × 固定用例序号) mod 2⁶³`，为离线 EOS 重试留出三个后续值。若要同一句比较多音色，请分别生成单声线套件，统计时仍按同一文本分组。
- 使用[已授权的声线](cosyvoice2-voices.md)，把首个声线对应的授权参考 WAV 另备在 `$SUITE/prompts/v001.wav`，其余顺次放置。验收参考需单声道、16 至 96 kHz、0.5 至 30 秒，格式见[验收要求](cosyvoice2-accept.md)。禁止用其他声线代替缺失的参考。生成器不会复制录音，也不会检查授权或声线与参考是否匹配。
- 零样本模式要求提示文字与录音一致。跨语言模式需人工确认提示和目标确实使用不同语言。指令模式用同一声线只改变指令。录音注册的验证集不适用于只有嵌入的 SFT 声线。
- `*.offline.jsonl` 与 `*.stream.jsonl` 除 `stream` 开关外逐行一致。速度固定为 1，使用完整文本输入和分包音频输出。增量文本输入请另测[双向流](cosyvoice2-duplex.md)。若用于[调优](cosyvoice2-tuning.md)或[负载测试](tts-evaluation.md#建立可复现的负载)，另备未用于选型的独立验收材料。

## 离线对照

以 `content` 为例。先准备[验收规则](cosyvoice2-accept.md)，启用 `"orders": true`，各语种 `pairs` 必须等于 `index.json` 中 `batches.content.languages` 的计数。合成前运行 `freeze` 并独立留存计划摘要。示例使用新的输出路径以及同一份已核验的本地声线清单。

```sh
python -I -B -S tools/cv2_accept.py freeze "$SUITE/content.pairs.jsonl" \
  --policy "$WORK/content-rules.json"
python -B -m sdk.cosyvoice2 batch --model-dir "$BASE" --device cpu --voices "$VOICES" \
  --requests "$SUITE/content.offline.jsonl" --output-dir "$SUITE/content-offline-baseline" \
  > "$SUITE/content-base-order.json"
python -B -m sdk.cosyvoice2 batch --model-dir "$CANDIDATE" --device cpu --voices "$VOICES" \
  --requests "$SUITE/content.offline.jsonl" --output-dir "$SUITE/content-offline-candidate" \
  > "$SUITE/content-new-order.json"
```

`content.pairs.jsonl` 中第零行对应两侧各自的 `000000.wav`。保留完整订单与摘要，按[离线汇总步骤](cosyvoice2-accept.md)用同一份清单测量和复核。若有失败，保留缺项，不能移动其他行填补。`readings` 与 `style` 直接使用各自的 `*.pairs.jsonl` 进入[盲听](cosyvoice2-listening.md)、[说话人对照](cosyvoice2-speaker.md)和[韵律分析](cosyvoice2-prosody.md)。先按听评员语言能力分配材料，不能判断的题目须标记为无法评价。超出单卷容量时在合成前规划独立批次，保留完整覆盖记录。

## 流式接缝

`joins.stream-pairs.jsonl` 只含预定路径。先用它冻结意向，规则中的 `orders` 设为 `false`。计划允许在合成后补充 `seams`。在两套系统分别加载已注册相同声线的本地 [SDK](cosyvoice2.md)，各执行一次下面的函数。两侧可使用不同进程，无需同时加载。测量文件写入 `joins-stream-baseline` 和 `joins-stream-candidate`。

```python
from tools.cv2_cases import capture

def record_one_side(model, suite, side, index_sha):
    # side 只能是 "baseline" 或 "candidate"
    return capture(model, suite, "joins", side, sha256=index_sha)
```

每次检查 `failed` 及 `errors`，独立保存 `packets_sha256`。`packets.json` 为逐行实际包长、音频摘要或错误码。每条只尝试一次，不隐藏未发结束词元的失败，不发布截断音频。失败仍保留行号并继续验证后续请求。每行至多 4097 包，需 0.5 至 300 秒的 24 kHz 单声道 PCM16。该步骤包含录音和完整性检查开销，不能用于估算性能。

```sh
python -I -B -S tools/cv2_cases.py attach "$SUITE" --batch joins --sha256 "$INDEX_SHA" \
  --baseline-sha256 "$BASE_PACKETS_SHA" --candidate-sha256 "$NEW_PACKETS_SHA"
python -I -B tools/cv2_prosody.py "$SUITE/joins.measured.jsonl"
```

`attach` 核对两侧摘要、完整行号、实际 WAV、包长总和和计划，只在全部成功后创建 `joins.measured.jsonl`。每个接缝是下一包首样本的零基下标，不含总长。两侧边界独立，单包保留空数组并计入 `single_packet`。有单包时相应的接缝证据不足。不能从 HTTP 读取块、文本标点或固定切片推断生成边界。

后续测量、制卷和复核都使用 `joins.measured.jsonl` 与先前的冻结计划，不改原始意向文件。摘要可识别换包或改动，不能认证模型版本、真实生成过程和听评员身份。更换配置或补跑时保留原失败记录，换用新目录。

运行 `python -I -B -S tests/test_cv2_cases.py` 检查标准库路径。环境有 NumPy 时去掉 `-S` 可增测实际韵律工具。测试使用程序生成的非语音噪声和模拟分包，不提供实机时延、合成质量或真实听审结果。
