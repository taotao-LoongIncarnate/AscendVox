# 尼日利亚和加纳语音合成试用

首轮按三个不同问题安排。面向用户的英语服务用本地地名和交易场景检查业务含义。用自然英语对话衡量回读器的识别误差。七种当地语言用于发现分词、时长和读音问题，逐种交给母语者听评。分词成功和能生成音频都不能证明语言支持。

## 业务文案与金额

```bash
umask 077
python -B tools/cv2_cases.py generate --profile west-africa \
  --voice a --seed 1111 --output "$WORK/markets"
```

按[试验集说明](cosyvoice2-cases.md)使用生成的四组订单。两国各 5 条英语题支持回读。按题号前缀 `ng-` 和 `gh-` 分开看误差，重点核对人名、地名、金额、退款方向和否定词。两条金额题与六条当地语言题需要人工复核。试验所用声线须单独取得授权，声线来源不会自动决定输出口音。

默认文本前端支持奈拉 `₦`、`NGN` 和塞地 `GH₵`、`GH¢`、`₵`、`GHS`。英语语境下，`₦2,350.50` 读作 “two thousand, three hundred and fifty naira and fifty kobo”，`GH₵85.25` 读作 “eighty-five cedis and twenty-five pesewas”。`₦0.05` 读作 “five kobo”。没有币种标记时不会从地名推断币种。多于两位的小数请先按业务规则处理。保留原文的模式（例如 `text_frontend=False`）不启用金额转换。带重音姓名可能使自动检测保留整句。对于英语业务文案，用 `text_language="en"` 明确按英语展开金额、日期和验证码。可在试听页选择 “Read numbers and dates in → English”。该设置保留人名和声调，不指定口音。若正文为皮钦语或当地语言，先与当地听者确认数字读法。

```python
from models.cosyvoice2.text import normalize

text = "Adé, your refund is ₦20.05."
assert normalize(text, language="en") == "Adé, your refund is twenty naira and five kobo."
with client.telephony(text, voice="a", mode="cross_lingual", text_language="en") as packets:
    for data in packets:
        send_to_gateway(data)
```

示例中的 `client` 是 [HTTP 客户端](cosyvoice2-client.md)，`send_to_gateway` 由业务侧接收裸 μ-law。校准、寻优和运行应使用相同的 `text_language`。

文本前端升级后，用原始、已授权的录音和文本[重新生成声线包](cosyvoice2-voices.md)，同时更新调用方保存的摘要。不要改动旧包头来绕过校验。旧的校准或部署选择也要按对应工具提示重新生成。

### 国际电话和移动支付标识符

英文前端识别明确的电话、账户及付款标签。以下均为虚构数据，仅用于听辨。

| 输入 | 标签后的预期读法 |
| --- | --- |
| `Dial *000*02#.` | star zero zero zero star zero two hash |
| `Phone number +233 012340567.` | plus two three three, zero one two three four zero five six seven |
| `Call +234 012 034 0506.` | plus two three four, zero one two, zero three four, zero five zero six |
| `Payment reference GH-0407.` | G H zero four zero seven |
| `Account number 00341207.` | zero zero three four one two zero seven |

电话格式支持 7 至 15 位数字，可带前导加号。保留调用者写入的组间停顿。使用 `Dial` 或 `USSD code` 标记星号开头、井号结尾的数字短码。不自动拨号。原样输入和增量输入需要自行展开。对必须逐位确认的号码，可改用[逐个核听的本地录音](cosyvoice2-telephony.md#使用核听过的数字录音)。

## 公开文本与订单

在独立的数据准备环境中安装 DuckDB（实测 1.4.4），并安装推理端的分词依赖。设备端执行订单无需 DuckDB。从仓库根目录运行，`WORK` 指向工作区外已有的私有目录。

```bash
python -B tools/cv2_west_africa.py --fetch --cache "$WORK/indices" \
  --model-dir "$MODEL" --voice a --count 3 --seed 1111 --output "$WORK/wa"
```

- [OpenSLR SLR70](https://openslr.org/70/) 的两份尼日利亚英语转录索引，共 3,359 条，标记 `ng-en`。录音地点包括拉各斯和伦敦。仅使用转录，不能由这些句子本身推断生成的口音。
- [Google WAXAL v3](https://huggingface.co/datasets/google/WaxalNLP/tree/bc7b22e6177b86aeb9a30f70ebc40b05fcdaf3cf/data/v3/metadata/manifest/tts) 的 TTS 测试划分使用 `cleaned_text`。尼日利亚有 `ng-hau` 豪萨语、`ng-ibo` 伊博语、`ng-pcm` 尼日利亚皮钦语、`ng-yor` 约鲁巴语。加纳有 `gh-ewe` 埃维语、`gh-fat` 芳蒂语和 `gh-twi` 特威语。
- `--fetch` 默认只取缺失的小型公开索引，启用原音对照时还会下载所选语种的测试音频分片。下载后按固定 SHA-256 校验。再用时可以离线运行。用 `--groups ng-en gh-twi` 等选取子集。只用 `ng-en` 时无需 DuckDB。省略 `--model-dir` 会跳过全量分词统计。
- 每组按原行 ID 与种子确定顺序，保留 24 至 120 字符、没有数字、链接和控制标记的去重文本。原文重音保留，空白合并。数字读法交由业务文案组覆盖。每组按 `--count` 抽取，按行固定随机种子。失败也要计入分母。
- `offline.jsonl` 和 `stream.jsonl` 可直接交给[文件推理或在线服务](cosyvoice2.md)。将离线 WAV 写入 `$WORK/wa/audio`，`review.jsonl` 记录输出文件、分组、来源行和参考内容。仅尼日利亚英语生成 `ng-en.asr.jsonl` 自动回读清单。评估本地语言时，先确认母语者能辨认内容，再看声线、韵律和时长。

### 尼日利亚五种语言的广播与口语转录

可用 [Axiveri WazobiaVoice](https://huggingface.co/datasets/Axiveri/wazobia-tts-cc/tree/6dfa17500a21bba7e53973bf6cfd4460a0225050) 的公开自动转录扩展文本覆盖。此模式只读取约 2.4 MB 的转录清单。不下载来源语音，不把录音用作音色。无需 DuckDB。

```bash
python -B tools/cv2_west_africa.py --wazobia --fetch --cache "$WORK/indices" \
  --voice a --seed 1111 --count 6 --model-dir "$MODEL" --latin-probe \
  --output "$WORK/wazobia"
```

默认依次选择英语、豪萨语、伊博语、皮钦语、约鲁巴语各 6 条。可用 `--groups ng-en ng-pcm` 单选或组合。输出目录结构沿用上节，来源行号从 0 开始，编号带 `wazobia-`。如只想生成订单，省略 `--model-dir`。原音对照开关只适用于 WAXAL。

[来源说明](https://huggingface.co/datasets/Axiveri/wazobia-tts-cc/blob/6dfa17500a21bba7e53973bf6cfd4460a0225050/README.md)指出转录来自 NaijaVox-2.0，部分有混语和错误。语料来源不均衡，尤其皮钦语集中在一份来源录音。该组用于发现分词、长句和发音难点。即使 NaijaVox 再次识别合成音频与输入逐字相同，也不意味着原始文案转录正确。做业务验收请另用人工核准文本与现场听写。未经复核的广播文本和合成结果不直接投放服务。许可为 CC BY 4.0，出处、变更、版本与摘要保存在 `index.json` 中。

### 比较拼写处理

在数据准备命令末尾添加 `--latin-probe`，可在不覆盖主订单的情况下导出 `latin.offline.jsonl` 和 `latin.stream.jsonl`。两侧的声线、种子、行号和参考原文相同。试验组执行 Unicode NFD 分解、移除组合标记，并把小写 ɗ、ŋ、ƒ、ɔ、ɖ、ɣ、ʋ、ɛ 分别写作 d、ng、f、o、d、gh、v、e。此处理可能丢失声调、词义和姓名区别，仅用于研究。服务不会自动改写。

将试验组输出至同目录的 `latin-audio/`。使用下面的语言回读命令时，把清单换成 `ng.latin.jsonl` 或 `gh.latin.jsonl`，即可在同一条参考下比较 `audio/` 原拼写和 `latin-audio/` 的合成结果。按来源 ID 配对，另外报告未完成的条数。原音对照仍使用 `*.natural.jsonl`。如果两组输入及配置完全相同，可让两个文件名复用一次合成结果。

### 核听姓名与配送地名

从源码运行。以下以加纳为例。将 `gh` 换成 `ng` 可生成尼日利亚版。每地 8 个地名、4 个人名，分别在句中和句末出现。前 24 条用原拼写，后 24 条用实验拼写。每对声线和随机种子相同。合成时不要再给模型配置词典，以免原拼写一侧也被替换。

```bash
D="$WORK/gh-names"
python -B tools/cv2_names.py --voice a --market gh --output "$D"
python -B -m sdk.cosyvoice2 batch --model-dir "$MODEL" --device npu:0 \
  --voices "$VOICES" --requests "$D/offline.jsonl" --output-dir "$D/audio"
python -B tools/cv2_listen.py prepare "$D/pairs.jsonl" --raters 4 \
  --ui-language en --review-page --output "$D/panel"
```

`mapping.jsonl` 对应每个专名、位置及原文。`hints.json` 是待核听的实验拼写，未经当地人确认。复制到单独的私有文件，修改希望复查的词条并删去其他词条，再给准备命令添加 `--lexicon` 和该文件路径，输出到新目录。只保留确实改变了专名的配对。听评页显示原文，协调员保存 [keeper 目录](cosyvoice2-listening.md)。要求当地听者补充是否会混淆收件人或配送点，确认后再考虑使用[私有读音词典](cosyvoice2-pronunciation.md)。若已知收件人或地址，优先采用当事人认可的读法。

## 尼日利亚五语回读

可在源码环境中复用 AscendVox 的 [NaijaVox-2.0 固定版本](https://huggingface.co/Axiveri/NaijaVox-2.0/tree/22b94de94e59419cc9d6e25e6eaeceb1f1c42d00)。使用该目录中的 `model.safetensors` 和全部六个 JSON 配置及分词文件。工具按项目原有模型锁校验，在评测机用 CPU FP32 和贪心解码运行。保持生成器和回读器独立。

```bash
python -B tools/cv2_asr_check.py "$WORK/wa/ng.naija.jsonl" \
  --model-dir "$NAIJAVOX" --recognizer naijavox
```

清单将英语、豪萨语、伊博语、尼日利亚皮钦语和约鲁巴语映射为 `en`、`ha`、`ig`、`pcm`、`yo`，均逐语种统计词错率。提示只含语言、转写任务与无时间戳标志。评测使用 NFC、大小写折叠与标点分词，保留声调和变音符号。超过 30 秒的音频在 22 至 29 秒之间寻找安静区切分，报告同时列出总窗口数。加纳本地语言不在这个模型的五语范围内。

[NaijaVox 训练表](https://huggingface.co/Axiveri/NaijaVox-2.0/blob/22b94de94e59419cc9d6e25e6eaeceb1f1c42d00/README.md)列出 WAXAL 及伊博语 TTS 数据，未提供逐条交集清单。回读器可能更熟悉原音。请将以下对照作为同一句话的错读诊断，另用[原创交易和配送场景](cosyvoice2-transactions.md)、独立录音和当地听评确认。

## 加纳语言回读

用 [KhayaAI DONDO Southern Ghana](https://huggingface.co/KhayaAI/w2v-bert-ada_ewe_fat_fra_gaa_nzi_twi_en/tree/dc36c0349660bf63a29b4596859e15e3daa00d46)，Apache 2.0。把该版本的六份 JSON 和 `model.safetensors` 下载到评测机单独目录 `$KHAYA`。模型文件约 2.42 GB，文件摘要见 [cv2_khaya.py](../tools/cv2_khaya.py)。离线模式使用 Transformers 自带的 Wav2Vec2Bert，CPU FP32，24 kHz PCM16 转单声道 16 kHz。按模型卡在特征之前加入一帧独热向量，贪心 CTC 解码整段输出。

| 数据组 | 回读代码 | 前缀位置 | 范围 |
| --- | --- | ---: | --- |
| gh-twi | tw | 2 | Asante Twi，仅用作特威语近似 |
| gh-ewe | ee | 5 | 埃维语 |
| gh-fat | fat | 7 | 芳蒂语 |
| 独立英语清单 | en | 6 | 非洲英语 |

三种本地语言的合成音清单为 `gh.khaya.jsonl`。有需要时在生成同一批订单时加 `--gh-controls`，可同时使用 `--ng-controls`。首次下载三种加纳语言的八个测试分片合计约 1.05 GB。模型说明以宗教文本朗读为主要训练来源，无法确认与 WAXAL 完全无交集。请勿据此推断其他特威语变体、方言或自由对话表现。

```bash
python -B tools/cv2_west_africa.py --fetch --cache "$WORK/indices" \
  --output "$WORK/ghana" --voice a --groups gh-ewe gh-fat gh-twi --count 3 --gh-controls
python -B tools/cv2_asr_check.py "$WORK/ghana/gh.natural.jsonl" \
  --model-dir "$KHAYA" --recognizer khaya
# 用同目录 offline.jsonl 合成并按清单顺序存入 audio/ 后，再执行配对检查
python -B tools/cv2_asr_check.py "$WORK/ghana/gh.pairs.jsonl" \
  --model-dir "$KHAYA" --recognizer khaya
```

## 当地录音对照

对尼日利亚四种 WAXAL 语言，准备订单时可另外加 `--ng-controls`。首次与 `--fetch` 一起使用时，下载所选语言的测试分片，四份共约 364 MB。口音对照在独立评测机完成。需安装支持 MP3 的 SoundFile、PyTorch、torchaudio 和 DuckDB。录音只放在本地评测目录，给合成服务的仍然只有 JSONL 文本订单。

```bash
python -B tools/cv2_west_africa.py --fetch --cache "$WORK/indices" \
  --output "$WORK/paired" --voice a --count 3 --ng-controls
python -B tools/cv2_asr_check.py "$WORK/paired/ng.natural.jsonl" \
  --model-dir "$NAIJAVOX" --recognizer naijavox
```

工具按 v3 清单 ID 找原音，先转为清单采样率，再按清单去直流和裁切，最后保存 24 kHz 单声道 PCM16。合成订单全部完成后，可对 `ng.pairs.jsonl` 执行相同回读。原音列为 `baseline`，合成列为 `candidate`。失败条目另计，保留完整分母。转换过程和对应分片摘要记录在 `index.json`。不加此选项时无需下载录音。

## 回读器对照

[EdAcc V1.0](https://doi.org/10.7488/ds/7914) 是自然英语对话。本试验在 [EdAcc 公开测试划分](https://huggingface.co/datasets/edinburghcstr/edacc/tree/d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66) 中固定了 12 条短录音及转录。源数据的加纳口音标记拼写为 `Ghanain English`。录音仅在评测机本地用作 ASR 对照。生成器使用另外注册的声线。不要把原始音频作为提示、上传至推理端或打进部署镜像。

```bash
python -B tools/cv2_edacc.py --fetch --voice a --output "$WORK/edacc"
python -B tools/cv2_asr_check.py "$WORK/edacc/ng.natural.jsonl" --model-dir "$WHISPER_SMALL"
python -B tools/cv2_asr_check.py "$WORK/edacc/gh.natural.jsonl" --model-dir "$WHISPER_SMALL"
```

要复现全大写转录的读法差异，可将 `--sentence-case` 加到准备命令并指定另一输出目录。它仅调整全大写合成输入的句首和代词 I，保留原音与全部回读参考。它不识别人名或首字母缩写，不建议对客户业务文本统一使用。

用 `offline.jsonl` 中同一组文字执行合成并将输出放至 `$WORK/edacc/audio` 后，改用 `ng.pairs.jsonl` 和 `gh.pairs.jsonl` 运行同一回读器。两侧共享逐行参考。对话存在停顿、重叠与转录约定差异，不能用自然录音的词错率直接抵扣合成结果的词错率。该子集不代表官方全量分数或全国口音分布。

### 尼日利亚英语的 31 组同文对照

[OpenSLR 70](https://openslr.org/70/) 的原声可以与独立声线合成的相同句子一起回读。两份索引按文件名去掉最后一段编号后分为 31 组，不推断说话人身份。每组取 6 至 17 个空格分词的句子，继续使用前述长度、字符和去重规则，用固定种子 1111 抽一句。自然录音不进声线库。

```bash
S="$WORK/slr70-pairs"
python -I -B tools/cv2_slr70.py --fetch --cache "$WORK/slr70-cache" --voice a --output "$S"
python -B tools/cv2_asr_check.py "$S/natural.jsonl" --model-dir "$WHISPER_SMALL"
python -B -m sdk.cosyvoice2 batch --device cpu --model-dir "$MODEL" --voices "$VOICES" \
  --requests "$S/offline.jsonl" --output-dir "$S/audio" > "$WORK/slr70-orders.json"
python -B tools/cv2_asr_check.py "$S/pairs.jsonl" --model-dir "$WHISPER_SMALL"
```

准备工具需要 NumPy、SciPy。首次运行通过 HTTP 分段请求取两个 ZIP 目录和选中的 WAV，校验压缩包目录、文件校验和与整组选段摘要。可复用已有的两份 TSV，或把官方原始 WAV 直接放进同一缓存目录，随后去掉 `--fetch` 离线运行。48 kHz 单声道原音经多相滤波降至 24 kHz，`natural.jsonl`、`pairs.jsonl` 使用同一份参考文本。可另用 `stream.jsonl` 评价在线速度。若要在昇腾设备合成，仅传订单，原音和评分文件保留在评测机上。

### 尼日利亚皮钦语的 20 组同文对照

使用 Rufai、Abeeb、Oduntan、Arulogun、Adegboro 和 Ajisafe 的 [Nigerian Pidgin ASR 1.0](https://huggingface.co/datasets/asr-nigerian-pidgin/nigerian-pidgin-1.0/tree/87c615091844ac1b44b91d8831683641b02df447) 测试划分，适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，参见[原始研究](https://arxiv.org/abs/2010.11123)。准备工具需要 DuckDB、NumPy 和 SciPy。首次取件约 195 MB，原音在评测机从 16 kHz 转到 24 kHz。复用缓存时去掉 `--fetch`。

```bash
P="$WORK/ng-pidgin"
python -B tools/cv2_pidgin.py --fetch --cache "$WORK/pidgin-cache" --voice a --output "$P"
python -B tools/cv2_asr_check.py "$P/natural.jsonl" --recognizer naijavox --model-dir "$NAIJAVOX"
python -B -m sdk.cosyvoice2 batch --device cpu --model-dir "$MODEL" --voices "$VOICES" \
  --requests "$P/offline.jsonl" --output-dir "$P/audio" > "$WORK/pidgin-orders.json"
python -B tools/cv2_asr_check.py "$P/pairs.jsonl" --recognizer naijavox --model-dir "$NAIJAVOX"
```

前 10 句涉及付款、订单、银行和移动支付等，后 10 句为一般话题。ID 以 `pcm-commerce-`、`pcm-general-` 区分，保留测试文件从零计的行号。合成仅使用原句和授权声线。输入的 `text_language=en` 沿用拉丁字母文本规则，回读使用 NaijaVox 的 `pcm` 语言标记。生成器没有专用的皮钦语选项。多种拼写和英语混说影响自动评分，请让熟悉当地用语的听者复核重点词和是否改变句意。

### 尼日利亚商户记账和询价

[Agbolade, D. (2026), SautiLedger Market Speech](https://huggingface.co/datasets/dagbolade/sautiledger-market-speech/tree/652ce3efc538f117ee80803479412f07f57c4cb3) 的尼日利亚部分共 30 句。内容包含记账、要求澄清、查询、纠正上一条记录和每日汇总。两组各一位说话人，均为手机朗读。

```bash
M="$WORK/ng-market"
python -B tools/cv2_market.py --cache "$WORK/cache" --output "$M" --voice a --fetch --recordings
python -B -m sdk.cosyvoice2 batch --device cpu --model-dir "$MODEL" --voices "$VOICES" \
  --requests "$M/offline.jsonl" --output-dir "$M/audio" > "$WORK/market-report.json"
for set in pcm.pairs yo.scripts
do
  python -B tools/cv2_asr_check.py "$M/$set.jsonl" --recognizer naijavox --model-dir "$NAIJAVOX"
done
```

- 只需要文本时去掉 `--recordings`，使用 `pcm.scripts.jsonl` 和 `yo.scripts.jsonl`。两种方式的订单相同。首次获取需要 `--fetch`，以后可从缓存离线生成。
- 前 15 句为尼日利亚皮钦语与约鲁巴语、英语混说。使用说话人确认的逐字稿，保留四句实际说出的开场白。传 `--recordings` 时，另用 NumPy 和 SciPy 将对应 15 条 16 kHz 原音重采样到 24 kHz。原音仅供回读对照。
- 后 15 句为约鲁巴语与英语混说，采用农业贸易朗读脚本。发布方披露说话人临场改词，`yo04` 和 `yo10` 实读价格与标注不同。`review.jsonl` 的 `source_price_warning` 标出这两行。该组只按脚本合成，不取原音，也不据此判断真实价格。
- 请当地评委分别核对数量、计量单位、单价与总价、是否在更正或询问。价格缺失时保留不确定性，不得把没有读出的金额补入订单。皮钦语和约鲁巴语的语码切换会给单语回读器带来误差。

语料适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，本工具做选行、空白折叠、NFC 规范化及可选重采样。保留 `index.json` 中的署名和出处。参见[录音同意说明](https://huggingface.co/datasets/dagbolade/sautiledger-market-speech/blob/652ce3efc538f117ee80803479412f07f57c4cb3/CONSENT.md)。声线仍使用独立授权的录音。

合成后可生成[四份独立听写和交易语义问卷](cosyvoice2-market-listening.md)，在原始合成音与 8 kHz μ-law 电话音之间交叉分配，每人 15 句。协调员可在离线页面按来源和业务含义核对分歧。

### 五种语言的同义文本

[Google Research FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) 的各语言测试划分使用共享句子 ID。下面的命令仅下载五个带摘要的 TSV，读取原始拼写，去重、合并空白并做 NFC 规范化，按 ID 对齐豪萨语、伊博语、约鲁巴语、斯瓦希里语和英语。英文来自美国，斯瓦希里语来自肯尼亚，两个对照均不能代表西非口音。按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 保留来源与改动说明。

```bash
F="$WORK/fleurs"
python -I -B tools/cv2_fleurs.py --cache "$WORK/fleurs-cache" --fetch \
  --model-dir "$MODEL" --output "$F" --voice a --count 6 --latin-probe
python -B -m sdk.cosyvoice2 batch --device cpu --model-dir "$MODEL" --voices "$VOICES" \
  --requests "$F/offline.jsonl" --output-dir "$F/audio" > "$WORK/fleurs-orders.json"
python -B tools/cv2_asr_check.py "$F/ng.naija.jsonl" --model-dir "$NAIJAVOX" --recognizer naijavox
python -B tools/cv2_asr_check.py "$F/en.asr.jsonl" --model-dir "$WHISPER_SMALL"
```

如需真人同句对照，首次生成目录时加 `--recordings ng`，或为包含美国英语和肯尼亚斯瓦希里语的五组加 `--recordings all`。分别下载约 2.09 和 2.71 GB。评测机需要 NumPy、SciPy、SoundFile，以及缓存盘约 0.8 GB 临时空间。可先将固定版本的 `data/<locale>/audio/test.tar.gz` 放到 `$WORK/fleurs-cache/<locale>/test.tar.gz`，与同目录的 `test.tsv` 离线使用。在线模式按语种校验完整压缩包，提取所选句后释放该包。多录音时固定取 TSV 的第一条，核对采样点数、转换为 24 kHz 单声道 PCM16 并保存到 `natural/`。合成订单保持不变，原音只用于评测。

```bash
python -B tools/cv2_asr_check.py "$F/ng.pairs.jsonl" --model-dir "$NAIJAVOX" --recognizer naijavox
# 加了 --recordings all 时也可做英语对照
python -B tools/cv2_asr_check.py "$F/en.pairs.jsonl" --model-dir "$WHISPER_SMALL"
```

每组使用相同的随机种子和声线。按 `review.jsonl` 复核语种和句子 ID，各语言单独报告完成率、时长与回读。斯瓦希里语保留给听评。可选的 `--latin-probe` 另生成 `latin.offline.jsonl`，仅改写尼日利亚三个语种。将对照音频写到 `latin-audio/`，用 `ng.latin.jsonl` 复核原拼写和简化拼写。若只合成变动行，保留原行号，并复用未改变的结果文件。

### 加纳英语的 40 组长句与音标

[Ghana Open Data 英语音频](https://huggingface.co/datasets/ghanaopendata/ghana-english-speech-ipa/tree/439d03c135608507b0e1430790f165d977c4dcaa)的验证集包含 40 条录音，合计约 535 秒。无需下载训练集。先在评测机准备 DuckDB、NumPy、SciPy、SoundFile 和 ONNX Runtime，首次运行取约 10 MB 数据和 365 MB 的 INT8 音素识别器。可用相同目录去掉 `--fetch` 复用。录音、模型、转录及评测输出均在工作区外。

```bash
G="$WORK/ghana-english"
python -B tools/cv2_ghana_english.py --fetch --cache "$WORK/gh-en-cache" --voice a --output "$G"
python -B tools/cv2_ghana_ipa.py "$G" --fetch --model-dir "$WORK/gh-en-ipa" --natural-only > "$WORK/ipa-original.json"
python -B -m sdk.cosyvoice2 batch --device cpu --model-dir "$MODEL" --voices "$VOICES" \
  --requests "$G/offline.jsonl" --output-dir "$G/audio" > "$WORK/gh-en-orders.json"
python -B tools/cv2_ghana_ipa.py "$G" --model-dir "$WORK/gh-en-ipa" > "$WORK/ipa-paired.json"
python -B tools/cv2_asr_check.py "$G/pairs.jsonl" --model-dir "$WHISPER_SMALL"
```

数据集和 [GhanaNLP 英语音素识别器](https://huggingface.co/ghananlpcommunity/ghana-english-phoneme-asr/tree/c3f32e3be3685e660a06b14f17474c26c990d281)均标明 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。保留全部验证行和原文标点，按行号配对。原音从 16 kHz 转为 24 kHz 单声道。合成使用另行注册的声线。数据集所附的自动音标仅在本地评测时读取，不作为合成提示。

- `natural_vs_label`、`candidate_vs_label` 分别是原音回读、合成回读与数据集音标的编辑距离，分母为 `label_units`。
- `candidate_vs_natural` 直接比较同一识别器处理两路 WAV 的结果，分母为 `natural_units`。按 `totals` 先汇总再相除。保留 `rows` 逐条复听，特别留意很短的解码序列和句首句尾。
- 数据集的音标与测量使用同系列识别器。录音切点、量化、重采样、口音和停顿都会造成差异，音标接近也不能证明合成像当地人。请结合词级回读和当地听者核对。

如果整段回读只剩一两个词，或短录音被转写成几百个词，可给 `tools/cv2_asr_check.py` 加 `--review-word-rate`。对 `en` 或 `pcm`，录音为 4 至 30 秒且整段识别每秒少于 1 词或超过 8 词时，在录音 35% 到 65% 范围内找能量最低的 20 ms 窗，在其中点拆成两段独立重读。原音与合成音都使用相同规则。是否拆分只看录音时长和识别词数。不会读取目标句决定如何切分，也不会在两个读法中选择错误数更少者。

新增统计 `rate_splits` 为处理条数。`review_errors` 与 `review_wer` 对这些条目一律用分段结果，其余用整段，分母保持不变。原始 `wer`、回退幅度和退出状态不变。极慢的语速、说话人切换或真正的重复也可能触发分段。请对照原音和音素结果检查。

### 加纳移动支付与英语、特威语混说

`tools/cv2_ghana.py` 从 [Tɛkyerɛma Pa](https://huggingface.co/datasets/PrinceAlhassanNasamu/tekyerema-pa-asr/tree/00d07a37dfd76d47945dd249f8e6f17838b6d3fb) 的测试划分准备 24 对样本。包括 [Ashesi University 和 Nokwary Technologies 的 Financial Inclusion Speech Dataset](https://github.com/Ashesi-Org/Financial-Inclusion-Speech-Dataset) 两组短句，分别为 Akuapem Twi、Asante Twi，各 4 句。另有 [Kennethdot 的英语与特威语混说](https://huggingface.co/datasets/Kennethdot/Ghana_English-Twi_Code-switching_Speech) 16 句，涉及支付、扣款、转账限额和授权失败。准备机安装 DuckDB、SoundFile、PyTorch 和 torchaudio。首次下载约 278 MB。

```bash
G="$WORK/ghana-payments"
python -B tools/cv2_ghana.py --cache "$WORK/ghana-cache" --fetch --voice a \
  --output "$G" --latin-probe
python -B -m sdk.cosyvoice2 batch --device cpu --model-dir "$MODEL" --voices "$VOICES" \
  --requests "$G/offline.jsonl" --output-dir "$G/audio" > "$WORK/ghana-payments.json"
for group in fisd_akuapem fisd_asante kasaspeech
do
  python -B tools/cv2_asr_check.py "$G/$group.pairs.jsonl" --model-dir "$KHAYA" --recognizer khaya
done
```

仅用短句时传 `--groups fisd_akuapem fisd_asante`，下载约 25 MB。两套语料分别适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 和 [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)。保留原作者及分组出处。按固定文件行号取样，保留原始标点和大小写，折叠空白并做 NFC 规范化。原音经 16 → 24 kHz 重采样，用 `*.natural.jsonl` 单独回读。未将录音用于复刻或微调。模型只接收订单文本和另行授权的声线。

三组都用 Khaya 的 Asante Twi 提示。对 Akuapem 和中途切换到英语的句子，回读不保证方言匹配。金额数字和大写缩写可能有多种正确转写。听评时重点核对金额、余额、转账方向、是否已扣款以及能否再次授权。可用 `*.latin.jsonl` 对比两种拼写，原始参考保持不变。

## 许可与数据留存

OpenSLR SLR70 和 WAXAL 尼日利亚子集（Media Trust）适用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，WAXAL 加纳子集（University of Ghana）适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[WAXAL 发布说明](https://huggingface.co/datasets/google/WaxalNLP/blob/bc7b22e6177b86aeb9a30f70ebc40b05fcdaf3cf/README.md)按数据提供方区分许可。EdAcc 的出处为 Sanabria、Markl、Carmantini、Klejch、Bell 和 Bogoychev（2025），The Edinburgh International Accents of English Corpus，University of Edinburgh，适用[原始许可 CC BY-SA 4.0](https://datashare.ed.ac.uk/server/api/core/bitstreams/bc7c247e-ae85-41cc-91a8-a1af06f4da29/content)。参见[语料论文](https://arxiv.org/abs/2303.18110)。

工具将来源、摘要、许可、处理说明写入输出目录。分享原文或其改编时保留这些信息，按来源对应许可处理署名、修改标注和相同方式共享。语料许可不等于说话者同意复刻声线。

## 自选当地读法

配套客户端 0.15.0 和服务可用 `text_language="en-GH"`（加纳）或 `"en-NG"`（尼日利亚）。SDK、表单、JSONL、Studio 和双向流共用读法。两者都把 `02/03/2027` 读作 3 月 2 日，须用四位年份。不同日期习惯混合时，请先转为 ISO 日期。两种模式只改变文字读法，音色与口音取决于模型和参考音。

`GHc 20.05` 表示 20 塞地 5 比塞瓦，`NGN 2.5k` 表示 2500 奈拉。千位简写须带明确货币前缀。当前加纳塞地建议使用 `GHS`。历史金额请在业务侧完成换算。带有 `Account No.`、`Ref:` 等标签的号码按位读，保留开头的零。`to` 等提示词之后的本地电话按所选国家处理。

在部署包用 `--batch examples/markets.jsonl` 配合参考录音和输出目录，可生成八条试听。交给当地听者复核姓名、日期和费用。关键交易数字可用已核听的固定录音。
