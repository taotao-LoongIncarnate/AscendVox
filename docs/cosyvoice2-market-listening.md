# 尼日利亚商户语义盲听

用四名独立听者检查 30 条合成短句。每人只听其中 15 条，先写下听到的原话，再说明业务含义。协调员可在英文离线页面中逐句核对听者与发布者的理解。这里的“原始”条件是未经电话编码的合成音。材料中没有真人原音，也不涉及真实交易。

## 生成一轮

在 Linux 源码目录使用已有 NumPy 和 SciPy 的 Python。沿用[商户语料准备](cosyvoice2-west-africa.md#尼日利亚商户记账和询价)的本地缓存和批量输出。下例中 `WORK` 是仓库外的私有工作目录。

```bash
umask 077
M="$WORK/ng-market"
python3 -IB tools/cv2_market_listen.py prepare "$M" \
  --metadata "$WORK/cache/sautiledger/metadata.csv" \
  --output "$WORK/ng-market-panel"
```

- 先用同一份 `offline.jsonl` 和获授权的声线合成整批。只放入这批合成文件，按订单原序使用 `$M/audio/000000.wav` 至 `000029.wav`，24 kHz 单声道 PCM16。不要混入提示音、真人对照或其他轮次的音频。
- 工具核对 CSV 固定摘要并重建 `$M/review.jsonl` 逐字节校验。音频按固定索引读取，忽略其他目录。每份 WAV 的摘要和按索引顺序拼接全部 WAV 字节的 SHA-256 记在密钥内。摘要用于追踪批次，无法证明音频确实来自该订单。更换模型或声线后，请重新合成并另建一轮。
- 输出目录必须尚不存在，父目录须存在。输入和输出使用仓库外无符号链接的本地路径。新目录权限为 0700，文件为 0600。保存命令打印的 `key_sha256`，可用 `sha256sum "$WORK/ng-market-panel/Key/key.json"` 复核。
- 两个条件分别保留合成 PCM 和模拟 8 kHz G.711 μ-law 编解码，均以 24 kHz WAV 嵌入。模拟不含实际网络丢包、运营商转码和听筒影响。每组按业务意图分配两种条件，顺序独立打乱。每人听其中一种条件 7 次，另一种 8 次。同一句的两个条件由不同的人听。

## 四个独立名额

| 仅交给指定听者的文件 | 本地语言经验 | 覆盖文本 |
| --- | --- | --- |
| `Study/Listen-A.html`、`Study/Listen-B.html` 各一人 | 熟悉尼日利亚皮钦语和英语混说，能辨认常用约鲁巴语词 | 前 15 句，经说话人核对的逐字稿 |
| `Study/Listen-C.html`、`Study/Listen-D.html` 各一人 | 熟悉约鲁巴语和英语混说 | 后 15 句，按发布者脚本合成 |

**每人只用自己的一页。** 协调员单独保管整个 `Key/`，里面有原文、发布方解析和逐项分配。不要把整包、其他听者的回答或协调页交给听者。所有文件按授权范围私下保管，禁止真实交易、录入个人资料或向公开服务上传。

可向听者提供以下英文操作说明。

> Open your assigned HTML file in a browser that can play audio and save downloads. Use headphones in a quiet place. Work alone. Play each clip once, write what you heard, then choose **Continue** to explain what you understood. Mark anything you’re unsure of. Use **Audio problem?** only if you could not hear the audio. To pause the study, choose **Save progress** between clips. Reopen the same file and choose **Restore a draft** before playing another clip. At the end, choose **Save answers** and return only the final JSON file privately to the organiser.

页面内每条只提供一次播放机会，完整播放后才能填写。进入下一步后原话锁定。数量及单位、单价、总价和其他金额分别保留自由文本，允许用原话，不提示数字或币种。未提到金额就选 **No amount**，拿不准可选 **Unsure**，不要补算。页面不自动保存。离线表单无法防止重新打开文件或修改答卷，协调员仍需确保各人独立完成，避免重复听。

## 协调员核对

在本地浏览器打开 `Key/Review.html`，用 **Open answers** 一次或分次加载本轮的最终答卷。每个名额一份。重复、草稿、其他轮次或票据顺序不符的文件会被拒绝。要换一份答卷时先点 **Clear**，再重选要保留的文件。**Save counts** 导出全轮覆盖统计，不受筛选影响，不含原话和业务自由文本。清空页面或关闭标签不会删除下载文件。

1. 先看两人各自听到了什么，再看行动、买卖方向、否定和更正对象。逐项对照数量、单位、每份价格与总价。结构化栏来自 CSV 的 `expected_parse_json`，显示的是发布者的理解。譬如发布者给出的总价可能是单价乘数量，合成脚本可能只说了单价。
2. **Source cautions** 集中显示需要澄清的条目和三个特殊来源。商户简写 `case01` 有歧义，发布方理解为 5,500 奈拉，保留当地人的其他解释。约鲁巴组全部只按脚本核对，`yo04`、`yo10` 的原录音价格与脚本不同。请勿据此推断真实价格。
3. 每种语言、每种条件各有 15 个位置。`missing` 为未收答卷，`unheard` 为未播放、播放中断或听不到音频，`played` 为按页面记录完整播放并作答。三者之和为 15。`uncertain` 是原话、含义、金额任一不确定的已播放条数，细项可重叠。`no_amount` 是明确报告没有金额，不能当作零元或漏答。`both_played` 只表示两种条件均有播放答卷。
4. 保留争议供当地复核。不同人听不同版本，每条每种条件只有一个观察。覆盖数不代表正确率，单个分歧也不能证明电话编码导致误解。工具不自动通过质量验收，本轮结果不外推到加纳。

## 署名与许可

[Agbolade, D. (2026), SautiLedger Market Speech](https://huggingface.co/datasets/dagbolade/sautiledger-market-speech/tree/652ce3efc538f117ee80803479412f07f57c4cb3)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本轮选取尼日利亚文本，折叠空白、规范化 Unicode，另行合成并制作电话模拟版本。各页保留署名、出处、许可地址和改动说明。数据许可不替代模型与声线的独立授权。
