# CosyVoice 2 离线质量验收汇总

[cv2_accept.py](../tools/cv2_accept.py) 把同一份完整配对清单的内容回读、独立音色、韵律与盲听证据放在一起，逐语种检查预先声明的门槛。可额外核对原生离线订单与服务容量。最高状态为 `ready_for_review`，表示可以交由负责人复核。工具始终输出 `quality_approved=false`、`production_approved=false`、`stable_capacity_claimed=false`。

默认的 `freeze` 和 `review` 只依赖 Linux、Python 3.11+ 标准库及本仓库源码。启用中文繁简双口径需另备下述 OpenCC。`measure` 在本地调用已有评测器，使用相应 CPU 依赖及已核验的离线模型。三步均不下载文件、不访问服务。汇总工具不进入推理运行包。

## 1. 合成前固定分母

准备仓库外的私有工作目录 `WORK`，建议权限 0700。授权提示、清单、评分、答卷和报告均在本地妥善保管。用全新输出目录分别生成两套音频。先写清单再执行合成，保留失败行及其预定路径。两端的提示、输入、指令、语速、种子、重试策略、权重和采样条件需由实验负责人独立核实、留档。

`pairs.jsonl` 沿用[盲听清单](cosyvoice2-listening.md#准备清单)，每行一对。此时提示音必须已就位，双方输出 WAV 可以尚不存在。以下两条仅演示结构。

```json
{"id":"a01","language":"zh","reference":"请确认明天下午的安排。","prompt_wav":"prompts/one.wav","baseline":{"wav":"old/000000.wav"},"candidate":{"wav":"new/000000.wav"},"listen":{"voice":"v1","mode":"zero_shot"}}
{"id":"a02","language":"en","reference":"Your train arrives at noon.","prompt_wav":"prompts/two.wav","baseline":{"wav":"old/000001.wav"},"candidate":{"wav":"new/000001.wav"}}
```

- 一批 1 至 128 对，UTF-8 JSONL 最大 8 MiB，每行最大 1 MiB。`id` 唯一，`reference` 有有效计分内容。`zh`、`ja`、`ko` 按字符，`en` 按词。可加相应 `unit`。其他语言暂缺这套独立 ASR 计分路径，应单列未验证项，勿改标签凑数。
- 每行须提供 `prompt_wav`。使用 `control_prompt_wav` 时全表提供，且与目标提示不同。提示与对照为单声道 16 至 96 kHz PCM16 或归一化 float32 WAV，0.5 至 30 秒。合成音频为 24 kHz 单声道 PCM16 WAV，0.5 至 300 秒。每个文件最大 32 MiB。过短音频应保留失败记录。
- 所有 WAV 位于清单所在目录或其子目录，不允许 `..`、链接或重复输出路径。不同题目不可复用同一段输出，换 RIFF 头也会被发现。同题两侧允许独立文件的 PCM 完全相同，计入 `identical_pairs`，需排查是否重复引用。重编码、裁切和近似重复仍需人工复核。
- 可提供 `listen` 分层与指令。合成后只能在两侧的 `wav` 同级补充 `seams`。用交付给播放器的真实合成分包边界，填严格递增的右段首样本零基编号。没有接缝的样本单列一批。不要在此清单内放转写、向量或鉴权信息。

`rules.json` 明确每个语言的目标数和门槛。示例数值只用于检查流程，两条样本不足以评估产品质量。应在盲测前按独立业务验证集确定数值，固定要求后勿因结果差而重设门槛。

```json
{
  "orders": false,
  "capacity": null,
  "languages": {
    "zh": {
      "pairs": 1, "min_texts": 1, "min_raters": 2,
      "max_error_rate": 0.08, "max_asr_regression_pp": 1,
      "min_cosine": 0.5, "max_speaker_regression": 0.05,
      "max_clip_fraction": 0, "max_duration_change_pct": 10, "max_pause_growth_ms": 120,
      "min_rating": 3.5, "max_rating_regression": 0.25, "min_preference": 0.45, "max_issue_rate": 0.05
    },
    "en": {
      "pairs": 1, "min_texts": 1, "min_raters": 2,
      "max_error_rate": 0.12, "max_asr_regression_pp": 2,
      "min_cosine": 0.5, "max_speaker_regression": 0.05,
      "max_clip_fraction": 0, "max_duration_change_pct": 10, "max_pause_growth_ms": 120,
      "min_rating": 3.5, "max_rating_regression": 0.25, "min_preference": 0.45, "max_issue_rate": 0.05
    }
  }
}
```

```sh
umask 077
python -I -B -S tools/cv2_accept.py freeze "$WORK/pairs.jsonl" --policy "$WORK/rules.json"
```

把输出的 `plan_sha256` 另存于受控记录，后续用 `PLAN` 指代它。摘要覆盖策略、行顺序、ID、语种、参考文本、提示与对照文件内容、分层及两侧预定路径。`pairs` 必须与各语种实际清单行数完全相等。`min_texts` 按与盲听一致的规范化文本分组，同句不同音色不会增加独立文本数。冻结后删行、换音色、换文本、交换路径或改门槛会导致复核中止。

### 中文繁简评分选项

在第一次 `freeze` 之前决定是否把繁简差异计入中文回读门槛。只允许在 `languages.zh` 下增加 `asr_normalization`，例如 `"asr_normalization": "t2s"`。同批次不得看过分数后选择较低的一项。若事后变更，需作为新实验另存规则、重新冻结和测量所有证据，既有样本只适合作探索性对照。

| 值 | `groups.zh.asr` 内容 | `max_error_rate` 及 `max_asr_regression_pp` |
| --- | --- | --- |
| 省略或 `raw` | 原有单份 CER 及分母、双方错误数和回退百分点 | 按原文 |
| `raw_with_t2s` | `raw` 和 `t2s` 两份完整统计，`scored_as=raw` | 按原文 |
| `t2s` | 同样保留两份统计，`scored_as=t2s` | 按转简后的 CER 及回退百分点 |

双口径共用一次独立转写。对每条规范化后的中文参考与转写分别执行 OpenCC `t2s`，按各自总编辑数除以总参考字符数。两侧原文与简体的分母、错误数、比率均须齐全，任一空转写仍判失败。其他语种、独立文本数和人评规则不变。简化字可能合并不同词义，需回看原文与听感。单独运行 `cv2_asr_check.py --zh-opencc` 的结果缺配对绑定，不能替代 `measure asr`。

双口径各步均需隔离的 `opencc-python-reimplemented==0.1.7`。工具核对版本、实际导入位置及两个模块、配置、两份词典的组合摘要，冻结摘要包含转换器身份。缺依赖、版本错误或文件变更时终止，绝不改用原文评分。若已在评测虚拟环境安装固定版本，以下命令可直接用该环境的 `python -I -B`，去掉 `-S`。若依赖单独放在可信的只读目录 `OPENCC_DIR`，其中包含 `opencc/` 与对应 `.dist-info/`，可从仓库根使用下面的隔离入口。`PYTHON` 指向评测环境解释器，`rules-t2s.json` 为已加入中文规则的新文件。

```sh
cv2_accept_with_opencc() {
  "$PYTHON" -I -B -c 'import runpy, sys
sys.path.insert(0, sys.argv.pop(1))
runpy.run_path("tools/cv2_accept.py", run_name="__main__")' "$OPENCC_DIR" "$@"
}
cv2_accept_with_opencc freeze "$WORK/pairs.jsonl" --policy "$WORK/rules-t2s.json"
# 独立记录上一步的 PLAN_T2S，完成合成后复测
cv2_accept_with_opencc measure asr "$WORK/pairs.jsonl" --policy "$WORK/rules-t2s.json" \
  --expect "$PLAN_T2S" --model "$ASR" --output "$WORK/asr-t2s.json"
# 独立记录 ASR_T2S_SHA，仅核对内容回读时其余证据仍将列为缺项
cv2_accept_with_opencc review "$WORK/pairs.jsonl" --policy "$WORK/rules-t2s.json" \
  --expect "$PLAN_T2S" --asr "$WORK/asr-t2s.json" "$ASR_T2S_SHA" --output "$WORK/check-t2s.json"
```

正式复核时对下文所有命令使用同一入口、同一新规则与新计划，换用新输出文件名，补齐其余测量和盲听。未设置该字段的旧规则可继续核对紧邻上一版原文验收工具绑定的证据，要求其余评测代码、模型、计划、输入和证据文件摘要均吻合。显式添加 `raw` 也会改变规则摘要。

## 2. 对同一批最终输出生成证据

完成两端合成并补好接缝后，把输入保持为只读快照。先在本地分别准备 [Whisper small](tts-evaluation.md#本地-cpu-自动回读)、[WeSpeaker](cosyvoice2-speaker.md) 和[韵律分析](cosyvoice2-prosody.md)依赖。可切换不同评测环境运行以下命令，使用同一份源码。`ASR` 指向固定的模型目录，`SPEAKER` 指向已核验的 ONNX 文件。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -I -B tools/cv2_accept.py measure asr "$WORK/pairs.jsonl" \
  --policy "$WORK/rules.json" --expect "$PLAN" --model "$ASR" --output "$WORK/asr.json"
python -I -B tools/cv2_accept.py measure speaker "$WORK/pairs.jsonl" \
  --policy "$WORK/rules.json" --expect "$PLAN" --model "$SPEAKER" --output "$WORK/speaker.json"
python -I -B tools/cv2_accept.py measure prosody "$WORK/pairs.jsonl" \
  --policy "$WORK/rules.json" --expect "$PLAN" --output "$WORK/prosody.json"
```

独立记录每次输出的 `sha256`，下文分别称为 `ASR_SHA`、`SPEAKER_SHA` 和 `PROSODY_SHA`。每个测量文件包含评测器身份、依赖版本、聚合结果、计划摘要及最终输入摘要。测量前后重读同一清单和所有音频，输入摘要包含原始清单字节和两侧完整 WAV。因此包括接缝、换行和音频头在内的任何改动都需重测。先前单独运行各工具得到的聚合报告缺少样本绑定，即使数量和时长相同也只能记为 `unbound`。

按[盲听流程](cosyvoice2-listening.md#制卷)对最终清单制卷，独立保管 `KEY_SHA` 和原始解盲表。所有正式答卷锁定后再解盲。每份问卷覆盖同一批全部题目，听评员需能理解该批所有语言。可在冻结前规划多个互不重叠的语言批次，逐批单独复核。保留所有批次，包括失败批次。

## 3. 复核证据

```sh
python -I -B -S tools/cv2_accept.py review "$WORK/pairs.jsonl" \
  --policy "$WORK/rules.json" --expect "$PLAN" \
  --asr "$WORK/asr.json" "$ASR_SHA" --speaker "$WORK/speaker.json" "$SPEAKER_SHA" \
  --prosody "$WORK/prosody.json" "$PROSODY_SHA" \
  --key "$WORK/panel-01/keeper/key.json" "$KEY_SHA" \
  --ballots "$WORK"/returned/ballot-*.json --output "$WORK/acceptance.json"
```

任一项尚未具备时，省略相应选项即可生成缺项清单。先核对 `groups` 下的 `expected`、`missing_audio`、`distinct_texts` 和 `insufficient`，再查看 `failed` 和各指标。缺任一侧音频时保留全表分母和逐语言缺失数，不对已成功子集出具完整性结论。旧聚合、缺材料、错配分别标为 `unbound`、`missing`、`mismatched`。文件摘要不符、语种和计分分母矛盾、重复答卷等视为输入异常。

| 证据 | 每个语言独立检查 |
| --- | --- |
| 内容 | `max_error_rate` 为 CER 或 WER 比例，按总编辑次数除以总参考单位数。`max_asr_regression_pp` 限候选相对基线增加的百分点。任一侧出现空转写都判为失败，需排查漏读或回读器局限 |
| 音色 | `min_cosine` 检查候选最差整句。`max_speaker_regression` 限逐对基线减候选的最大值。可选 `min_margin` 需要对照提示。可选 `min_window_cosine` 用 3 秒窗口，要求每条候选至少两窗且无不可评分的低能量窗口 |
| 韵律 | `max_clip_fraction` 限候选极值样本占比。`max_duration_change_pct` 限各对时长差绝对百分比，`max_pause_growth_ms` 限最长内部停顿增加量。可选 `max_pitch_shift_st`、`max_contour_mae_st` 按半音计，任一对缺少有效数据都会阻止通过 |
| 接缝 | 可选 `max_seam_step` 限候选边界样本差除以 32768。`max_seam_excess_db` 限相对邻近差分的分贝增量。启用时每条候选都要有真实边界，后者还要求所有边界有足够上下文 |
| 盲听 | `min_raters` 为最低评审人数，未收齐或有跳题均记缺项。`min_rating` 和 `max_rating_regression` 分别检查自然度、内容、音色、韵律、情绪、停顿和接缝七项均分及其相对基线的下降。`min_preference` 按胜 1、平 0.5 计分，先题内平均、再按独立文本等权。`max_issue_rate` 对漏读、错读、重复等每一类分别按有效人题数计比例 |
| 听评分歧 | 可选 `min_preference_lcb` 检查固定小组逐文本 95% Hoeffding 区间下界，至少两个独立文本。可选 `max_disagreement` 检查同题两两偏好不一致占比，至少两人。区间不包含评审员抽样和多重比较的不确定性 |

### 订单和服务容量

- 在策略中指定 `"orders":true` 后，清单两侧各对应一份[原生离线订单](tts-evaluation.md#原生离线订单)的完整目录，行号和 `000000.wav` 等文件名一一对应。复核增加 `--baseline-order FILE SHA256 --candidate-order FILE SHA256`。核对两份独立 `tts-offline-v1` 的序号、文件名、帧数、完成与失败数、EOS 尝试和恢复、总时长。要使用已包含重试计数的版本，不能将同一份报告用于双方。即使遗留 WAV 仍在，失败行也不能被抹去。订单报告未绑定逐条音频字节，等长文件的来源仍需核实。
- 需要[服务容量](cosyvoice2-capacity.md)证据时，将 `capacity` 换为含 `mode`、`fixture_sha256`、`workload_sha256`、`min_level` 和 `limits` 的对象。模式取 `open_rps` 或 `closed_concurrency`，两个摘要应从事先核定的同条件试验设置中取得。`min_level` 指定要求达到的连续候选档，`limits` 可按 `cv2_capacity.POLICY` 字段覆盖容量默认门槛，空对象采用全部默认值。复核增加 `--capacity FILE SHA256`。程序重新审计各轮与窗口，忽略缓存排名。容量试验不含音频级配对，不能证明与当前质量批次来自同一次部署，也不能证明长期稳定容量。

### 状态与边界

`freeze` 和 `measure` 成功时退出 0。`review` 的 `ready_for_review` 退出 0。任一已知超限为 `rejected`，只有证据缺项时为 `incomplete`，两者都退出 1。输入、摘要、权限、环境或依赖异常退出 2，拒绝发布新文件。输出父目录须已存在，采用 Linux `renameat2` 无覆盖发布，文件权限 0600。

摘要用于发现内容变化，无法验证采集人的身份、冻结时机、听评员是否本人或推理过程是否公平。若只保留成功样本再冻结，工具无法推断原始缺失。正式验收须从原始订单核对分母、复核失败与重试、授权、近重复、盲听独立性及保留集覆盖，再另行决定发布。报告与摘要也应按私有材料保护。

运行 `python -I -B -S tests/test_cv2_accept.py` 验证标准库路径。在含 NumPy 及上述固定版 OpenCC 的隔离环境去掉 `-S` 可增测实际韵律入口与真实字形转换。测试只使用合成噪声、模拟评分与确定性时间线，不能据此推断模型质量或人员偏好。
