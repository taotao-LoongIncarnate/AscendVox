# 多模型离线质量验收

模型升级、微调、蒸馏或量化后，先用同一套录音和固定的部署条件检查识别质量。工具只读本地原始 SDK 回执，每个模型使用自己的注册快照和词表校验。一次可比较多个候选。

## 准备每次测量

1. 按[评测指南](whisper-bench.md)分别注册每个模型，保留可信注册目录和完整模型编号。按模型分别冻结计划，建议开启 `--require-text-verification`。
2. 固定同一清单、顺序、参考文本文件、说话人或提示分组、排除记录、解码参数和预算。预先规定整体及逐语种上限和退化上限。模型自带的提示、词表与屏蔽集可以变化。多个版本要先分别验证支持目标语言。
3. 以同一版测量工具、同一提供方、SDK 代码、设备类型、部署方式、计算精度、线程数和加速选项，为每个计划各跑一次独立的离线 `run`，保留整个输出目录。不得把同一运行作为多个候选。CPU 参考、NPU 和 NVIDIA 各需独立一组。同一权重跨硬件对照继续用 `whisper_bench.py compare`。
4. 用可信本地 Python 3.11 或更高版本及 `tokenizers==0.22.2` 复核。保留注册时的依赖，例如重验 MLX 还需 NumPy。对先前版本的结果传入对应测量版本的 `tools/whisper_eval` 目录。工具只校验归档脚本摘要，执行当前安装的复核代码。同版测量时可省去 `--recorded-tools`。

## 比较两个 MLX 导出

下例的 `PLAN` 变量指向计划目录，`RUN` 指向 SDK 运行目录，`REG` 指向各自的单模型注册目录。`REFS` 是冻结时的参考 JSONL，`OUT` 应是源码、输入和注册目录之外的全新私有目录。经典 MLX 导出保留同目录原始配置和词表，并提供原注册使用的配套元数据目录。

```bash
python -IB tools/compare_whisper_models.py --app "$APP" \
  --baseline "$BASE_PLAN" "$BASE_RUN" "$BASE_REG" \
  --candidate "$Q4_PLAN" "$Q4_RUN" "$Q4_REG" \
  --source 0 "$MLX_FP16/model.safetensors" "$HF_META" \
  --source 1 "$MLX_Q4/model.safetensors" "$HF_META" \
  --references "$REFS" --recorded-tools "$ARCHIVE/tools/whisper_eval" \
  --quality-draws 10000 --quality-seed 1217 --output "$OUT"
```

- 多个候选重复传 `--candidate PLAN RUN REGISTERED`。基线编号 0，候选从 1 起依次编号。若整组使用原版 faster-whisper，在每个模型的注册目录后再传对应的第四个参数 `CT2` 转换目录。仅支持既有评测器能从注册模型核对的转换物。
- 默认按原始计划编号核对排除记录。若两个模型各自冻结了相同的开发集并据此排除重叠，请同时传 `--prior-plan "$BASE_DEV_PLAN" "$DEV_REFS" --prior-plan "$Q4_DEV_PLAN" "$DEV_REFS"`。多层排除链对每个不同的历史计划传一次。复核器重查指定计划的录音、请求编号和原先声明的簇互斥，保留每侧原始排除记录，并核对历史计划除模型外的设计一致。未提供的排除编号仍需完全一致。结果见 `sampling.verified_prior_designs`，不能推断未声明的历史数据也无交集。
- 可对任意编号传 `--source INDEX SOURCE [METADATA]`。使用支持 `verify_import` 的应用时逐块转换并重新计算摘要，核对原件与现有注册内容，不复制整套权重。核验不通过时立即失败。如果指定的历史应用没有该接口，才会在私有输出目录重建一个临时快照并清理，报告 `source.temporary_snapshot=true`，此时需预留一个模型的注册空间。自包含导出可传整个目录。只传单个权重文件时也记录本次文件摘要。文件来源及发布者可信性须另行核验。
- 省去来源参数仍需校验每个注册快照和原始回执。此时不会推测原件的量化格式。重建成功证明该导出能生成相同规范快照。另一个导出也可能生成同一快照。`dequantize_to_fp16` 表示导入时解量化，不能据此宣称设备按原始位宽运算或节省显存。

## 读报告

以 `model-quality.json` 作为完整性标记，按 `candidates` 中的摘要读取各 `candidate-001/comparison.json` 等报告。标记缺失时整组不可用。标准输出中 `baseline_measured` 及各候选的 `measured` 直接列出计划数、交付数、失败分类和完整分组的错误率，空值表示不可计分。报告留在本地，包含匿名计数、模型摘要和运行概况。

| 字段 | 如何解读 |
| --- | --- |
| `relation.kind` | `same_registration` 为同一快照独立重测，`weights_only` 为注册元数据一致且规范权重不同，`model_contract` 包括词表、前端、提示或其他元数据变化。均不能单凭此判定训练来源一致或差异完全由量化造成。 |
| `quality` | 按计划报告整体和逐语种 WER、CER 或混合错误率，退化量取候选减基线的百分点。逐条多次测量先取平均错误数。任一侧缺失时相关组无完整配对差值，另一侧的完整得分仍受绝对上限约束。 |
| `diagnostics` | 文本及词元变化只比较同一位置已成功交付的结果。解码词表摘要、词表大小或 EOS 边界不同时 `different_tokens` 为空。交集 `complete_clips_only` 只保留双方所有轮次均成功的录音，不能据此验收。音频交付与单条达标时长的交集按每次请求统计。 |
| `paired_audit` | 全量交付才写匿名 `paired.csv` 并按配对分组复算。优先看 `confidence` 与 `stratified`。95% 边际区间未对多语种或多个候选联合校正，抽样独立性需要结合语料审查。缺少分组、区间退化或上界越限时区间证据不足。 |

退出码 0 表示所有候选及基线的观测值通过冻结门限。加 `--require-intervals` 可同时要求区间通过。退出码 2 表示有实测失败或输入核验失败，检查完整性标记和各候选的 `issues`。退出码 3 表示未设质量门限，或要求区间时证据不足。未设 `--require-intervals` 时应额外查看 `confidence`。可用 `--quality-draws 0` 只核对计数。

该工具不验证物理卡身份、设备独占或未见语料，不据此推算速度、成本或批准上线。用开发集筛选多个候选后，锁定一个版本再到独立留出集验收。
