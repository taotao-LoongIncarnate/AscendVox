# 用 FLEURS 复核多语言转写

使用 [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/parquet-data)（Conneau 等，2022，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。准备器只读取固定版本的本地文件。请按许可署名，并在分享衍生数据时说明改动。代码库和交付包不含该数据集。

## 准备

在数据处理用的 Python 3.11 环境中安装 `pyarrow`、`soundfile` 和 `numpy`。回归使用 19.0.1、0.13.1、1.26.4。推理镜像无需安装 PyArrow。

从上方固定版本取所需的 `parquet-data/<代码>/validation-00000-of-00001.parquet`，放在外部目录，命名为 `<代码>-validation.parquet`。官方测试集用 `test` 代替文件名中的 `validation`。工具检查每个文件的长度和 SHA-256。下载网页、LFS 指针或不同版本都会被拒绝。

| 语种 | 代码 | Whisper | 推荐严格指标 |
| --- | --- | --- | --- |
| 普通话 | cmn_hans_cn | zh | 字错率 |
| 拉美西班牙语 | es_419 | es | 词错率 |
| 美式英语 | en_us | en | 词错率 |
| 日语 | ja_jp | ja | 字错率 |
| 粤语 | yue_hant_hk | yue | 字错率，先确认词表支持 |

```bash
python -IB tools/prepare_fleurs.py --source "$DATA" --languages zh es \
  --subset development --output "$WORK/dev"
python -IB tools/prepare_fleurs.py --source "$DATA" --languages zh es \
  --subset holdout --output "$WORK/held"
```

开发和留出分组按 `SHA256("fleurs-prompt-v1:" + 十进制句子编号)` 的大端整数模 5 划分。余数 0 进入留出集。使用原始数据的字段 `id`。相同编号的不同朗读留在同一侧，各组实际录音比例会变化。默认 `--subset all` 使用整个分区，`--limit-per-language N` 只取每语种前 N 条合格录音。限制条数适用于冒烟检查，避免将检查过的候选误用为盲测。完整复核时保留未使用过的官方 `--split test`。

## 订单与标注

工具将 16 kHz 单声道浮点 WAV 乘以 32768，取最近整数，遇半取偶，饱和到有符号 PCM16。无增益调整。按源文件顺序去除超过 30 秒的整条录音和重复 PCM，再按语种轮转。只评价单窗能力，长音频请另测。每份新目录中的 `provenance.json` 记录来源、变换、跳过情况、饱和样本数、时长样本数、分组数和两个清单的摘要。缺少此文件时准备尚未成功。

`order.jsonl` 仅提供音频、请求编号与指定语种，`refs.jsonl` 单独保存数据集的 `transcription` 及语种内的句子编号。冻结计划和评分时才向工具提供标注。向 [双端对照的 freeze 命令](whisper-bench.md) 添加下列参数。中西混合按字和词分别报告，保留重音和简繁差别。

```bash
--manifest "$WORK/dev/order.jsonl" --references "$WORK/dev/refs.jsonl" \
--corpus development --metric mixed --cer-languages zh \
--cluster-unit prompt --cluster-namespace fleurs.lang-prompt.v1
```

在第二个计划中替换订单和标注，再传 `--exclude-clusters "$WORK/dev-plan" "$WORK/dev/refs.jsonl"`。使用同一命名空间，核对 PCM、请求编号和句子分组。分组抽样反映源语句的重复性。公开表缺少可核实的说话人编号，不能据此断言说话人独立或多语翻译间独立。

## 同一来源句子的多语朗读

默认 `--prompt-scope language` 保持已有清单与 `fleurs.lang-prompt.v1` 分组。同一数字编号的不同语种在此模式下分别计簇。评估跨语种的来源相关性时，可在准备所有分区之前选用 `--prompt-scope source`。此时语种不同但来源字段 `id` 相同的录音归入同一簇。音频、请求次序、语种、参考文字和开发集划分保持不变。按数字编号合并只能反映潜在相关性，无法验证翻译语义或说话人身份。

```bash
python -IB tools/prepare_fleurs.py --source "$DATA" --languages zh es \
  --subset development --prompt-scope source --output "$WORK/source-dev"
python -IB tools/prepare_fleurs.py --source "$DATA" --languages zh es \
  --subset holdout --prompt-scope source --output "$WORK/source-held"
```

两个新计划均使用 `--cluster-unit prompt --cluster-namespace fleurs.source-prompt.v1`。在留出计划里传入新开发计划及新标注以核对排除关系，避免复用旧命名空间。核对 `provenance.json` 中的 `clusters`、`shared_clusters` 与 `compare --quality-draws 10000` 输出的 `paired_audit.overall.clusters`、`paired_audit.stratified.shared_clusters`。整体分层抽样保留每簇覆盖的语种组合，逐语种仍按本语种内的提示计簇。事后改变分组时只能单列敏感性分析，不能改写已冻结计划或将旧回执当成新盲测。
