# 尼日利亚与加纳英语交易回读

[cv2_transactions.py](../tools/cv2_transactions.py) 用 16 条原创英语短句检查合成后的关键数值、币种及交易语义。每国 8 条，覆盖到账、拒付或待处理、退款、主辅币、千分位和小数、电话、一次性验证码、包裹追踪码和订单号。电话使用刻意虚构的全零开头，验证码与订单均为模拟数据。只用这些测试数据，不提供真实账户、号码或验证码。

## 生成与合成

在源码根目录运行。`WORK` 是仓库外的私有目录，`a` 是两侧均已注册的授权声线代号。生成和分类只用 Python 标准库，不联网。合成和回读需调用已有的本地模型。

```sh
umask 077
T="$WORK/txn-01"
python -I -B -S tools/cv2_transactions.py generate --voice a --output "$T"
python -B -m sdk.cosyvoice2 batch --model-dir "$MODEL" --device cpu --voices "$VOICES" \
  --requests "$T/orders.jsonl" --output-dir "$T/audio" > "$T/order-report.json"
```

- `orders.jsonl` 只含 SDK 请求。模式为 `cross_lingual`，速度 1，默认非流式，种子为 `17 + 4 × 零基行号`。生成时加 `--stream` 可得到同一组流式请求，改用已加载 SDK 的 `model.synthesize(**request)`，按顺序拼接返回的 PCM 包并保存完整 WAV。离线 `batch` 不接受流式订单。
- `references.jsonl` 单独保存手写读法、货币与最小单位整数或含前导零的完整标识符。参考独立于文本前端，不得把参考提供给识别器。前 8 行是尼日利亚，后 8 行是加纳。第零行音频为 `audio/000000.wav`，要求 24 kHz 单声道 PCM16。保留失败行原编号，不能按成功顺序重排。
- 留存生成摘要、订单报告、模型与声线条件。目标目录和结果文件均须新建。换模型或改为流式时换用新目录，避免混入前次输出。

### 单测 USSD 星号、井号和重复数字

可把上面生成订单的命令换为以下形式，后续合成、回读与听写命令相同。

```sh
T="$WORK/short-codes"
python -I -B -S tools/cv2_transactions.py generate --voice a --short-codes --output "$T"
```

这 16 条英语题使用虚构短码，只做语音合成和离线听辨，切勿拨号。两组各 8 条，包含连续 2 至 5 个零、多段星号、重复尾号和前导零。每行要求按完整顺序保留 `*`、`#` 和数字。参考读法由独立字符表展开。对比 `*000*17#` 与 `*0000*17#` 时，多一个零就是数值差异。人工听写可直接填符号，也可以填英文单词 star、hash 和逐位数字。未能判读时请勾选不确定。

`tx.reread` 和听写工具根据 `references.jsonl` 自动选择题组。单独传入外部转录时，用 `score --short-codes` 或 `tx.score(hypotheses, short_codes=True)` 指定题组。短码听写每份答卷仍有八句，两组各四句，原声和电话各占一半。

### 核对第一个星号后有几个零

准备 [facebook/wav2vec2-base-960h 指定版本](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) 的 `config.json`、`model.safetensors`、`vocab.json`。本机 CPU 需要 NumPy、SciPy、PyTorch 和 Transformers。该检查使用固定的 16 条英文文案，只在评测机运行。

```sh
python -IB tools/cv2_repeats.py "$T/audio" --model-dir "$WAV2VEC" > "$T/counts.json"
```

每句从第一个星号后开始，只改变开头连续的零，在 0 至 6 个零之间用 CTC 全句代价选出最低的一种。后续的数字和符号保持参考文本给出的顺序。分别检查 24 kHz 原声和 G.711 μ-law 往返音频。若将 [SpokenKeypad](cosyvoice2-telephony.md#使用核听过的数字录音) 逐键录音按相同行号存为 WAV，没有前导说明句，请另用 `--keys-only`。只复查第 11 和第 15 句时用 `--indices 10 14`。

`expected` 为参考数，`zeros` 为模型选出的数量，`margin` 为第二名减第一名的负对数似然差。平局或不足两个可行候选时返回空值。分差不能解释成正确概率。计数上限为 6，且约束了其他内容，仍需核听符号、后续码段和句意。参见[短码逐键复测](engineering-notes.md#cosyvoice-transactions)。

### 核对部署示例中的金额、日期和编号

用套件里的 `examples/markets.jsonl` 原序合成八条 WAV，保留从 `000000.wav` 开始的文件名。回到源码目录，在安装了上文依赖的评测环境运行下列命令。`AUDIO` 指向这一批的音频目录。

```sh
python -IB tools/cv2_market_values.py "$AUDIO" --model-dir "$WAV2VEC" > "$WORK/market-values.json"
```

同一行分别用三个声线或模式合成后才进入下一行时，追加 `--copies 3`。工具按顺序读取前 24 份文件。原声、8 kHz A-law 和 μ-law 分别记录。结果按 `index` 对应文件名，`copy` 从零开始。`pcm_sha256` 只对 WAV 中的原始 PCM 计算。

每句在四个候选中选取 CTC 代价最低的整句。候选由独立的读法和三个干扰项组成。例如把 3 月 2 日改成 2 月 3 日、把五分改为五十分或删掉编号开头的零。`target` 是参考候选胜出，`foil` 是干扰项胜出，`ambiguous` 表示并列或可行候选不足。优先核听 `foil` 和跨信道结论不同的句子。英文识别模型可能偏向较短的候选，也无法发现全部候选共同遗漏的错误。此处只做复核排序，不能据此确认收款金额或自动放行真实交易。

### 核对首次退款语音

将 `FIRST_WAV` 设为用 `examples/ng.json` 或 `examples/gh.json` 启动后显示的首份 WAV 文件。此检查适用于原样的示例文案。在评测机使用当前源码或带有 `--first-reply` 选项的套件。早期 r4 和 RC5.1 使用下方源码命令。推理机无需安装额外模型。

```sh
python -IB tools/cv2_market_values.py "$FIRST_WAV" --first-reply ng \
  --model-dir "$WAV2VEC" > "$WORK/first-ng.json"
```

加纳样例改用 `gh` 并另存报告。程序对原声、A 律和 μ 律分别做一次 CTC 推理。每个字段单独比较，检查预期金额与易混数字，以及人名、主币和辅币是否可能被省略或换成另一个样例里的词。声学识别器使用无重音符号的英语拼写 `ade`。不能据此判断 Adé 的重音和当地读法。

| 字段 | 如何阅读 |
| --- | --- |
| `results.<音频条件>.amount` | `other_amount` 表示该组中有另一个金额更匹配，先核听整数与小数 |
| `name`、`major_unit`、`minor_unit` | `omitted` 表示省略该词的候选更匹配，`other_market` 表示另一地样例中的候选更匹配 |
| `status`、`margin` | `target` 仅代表参考句在该组胜出。`ambiguous` 表示无法区分。分差不是概率 |

逐项比较时，其他词仍使用目标文本。口音、识别器词表以及候选长短可能影响排序。若开放听写和候选排序不一致，保留两种结果，将相应片段交给熟悉当地发音的人听辨。报告固定保留 `quality_approved=false`。

## 两种回读入口

复用本地 [Whisper small 或 NaijaVox](tts-evaluation.md) 实例。`recognize(pcm_bytes, "en")` 只接收音频和语言。默认读取 `T/audio`，也可以传 `wav_dir=路径`。下面的 `T` 是 Python 中的测试目录路径。

```python
from tools import cv2_transactions as tx

report = tx.reread(T, recognize)
print(report["counts"], report["markets"])
```

模拟[电话输出](cosyvoice2-telephony.md)时，保持原订单、声线、合成波形和识别器一致。安装 NumPy 与 SciPy 后执行以下比较。工具按服务的滤波器转到 8 kHz，分别解码，最后用多相滤波还原到回读器接受的 24 kHz。结果附带 `phone_codec`。对照各行的分类变化可定位带宽或压扩导致的疑点，实际链路还受网关转码和丢包影响。

```python
for codec in ("pcm_s16le", "mulaw", "alaw"):
    call = tx.reread(T, recognize, codec=codec)
    print(codec, call["counts"])
    for before, after in zip(report["rows"], call["rows"]):
        if before["status"] != after["status"]:
            print(after["id"], before["reason"], after["reason"])
```

已有逐句离线 ASR 文本时，直接调用 `tx.score({用例ID: 转写文本})`，或准备 UTF-8 JSONL，每行只含 `id` 和 `hypothesis`，例如 `{"id":"gh-change","hypothesis":"The balance left on the card is five pesewas."}`。按 ID 配对，不依赖转写顺序。重复或未知 ID 会报错，漏行按全表分母列入待复核。`cv2_asr_check.py` 也能直接读取 `references.jsonl` 做常规 WER，但其聚合报告不含逐句转写，不能反推交易字段。

```sh
python -I -B -S tools/cv2_transactions.py score --asr "$T/asr.jsonl" --output "$T/check.json"
```

## 核听与边界

查看 `rows` 中的 `index`、`id`、`status` 和 `reason`，再按 `markets.ng` 与 `markets.gh` 对照。`missing` 统计没收到转写的行，包括缺音频、音频无效和识别器异常。空转写另标 `unusable_asr`。报告不含逐句转写。命令返回 0 只代表处理完成，返回 2 表示输入或文件操作错误。

| 分类 | 含义与后续操作 |
| --- | --- |
| `numbers_match` | 约定句式内的金额和币种，或字母、前导零和数字顺序与参考一致。仍需听原音确认有无错读、跳读及识别器自行纠正 |
| `unit_uncertain` | 币种缺失、混淆、主辅币疑似错位或单位组合不明确。逐项核听 naira / kobo、cedi / pesewa |
| `content_mismatch` | 明确金额或完整码串不同、缺少目标值，或付款、退款、状态、否定词等关键措辞变化。优先回放确认资金方向和业务后果 |
| `needs_review` | 无法可靠解析、语境变化、缺失或识别异常。保留失败信息并交给熟悉当地英语的听评员 |

金额按整数最小货币单位比较，支持限定的英文整数、小数、常见千分位及明确主辅币组合。码串只认数字和逐位英语数词，不把 `oh`、`for`、`to` 或 `ate` 直接当数字。工具不尝试任意英语改写，也不能从 ASR 文本证明录音来源或单独判断合成器责任。对照订单、原声和参考，尤其核对 `not`、交易状态、金额小数、重复数字及首尾字母。全部结果均要求人工复核，`quality_approved` 始终为假。

运行 `python -I -B -S tests/test_cv2_transactions.py` 检查合成订单、独立参考、典型错读和回读接口。测试只使用固定文本、合成噪声和模拟识别器。

## 请当地听者直接听写

用上面的 16 份合成音频做离线英文听写。用 NumPy 和 SciPy 模拟 8 kHz 电话链路，默认 G.711 μ-law，也可选 `alaw` 或 `pcm_s16le`。原声与电话版本均封装为 24 kHz WAV，各句只改变音频路径。页面内嵌音频，不联网。不同试验的答案文件不能混用。

```sh
D="$WORK/ng-gh-values"
python -I -B tools/cv2_dictation.py prepare "$T" --codec mulaw --output "$D"
```

网络流量有限时，在 `prepare` 上加 `--mobile`。这样每句比较服务使用的 Ogg Opus 与 8 kHz 电话音。需要支持 Opus 编码的 soundfile，听者的浏览器须支持 Ogg Opus 和 WAV。G.711 在制作时先还原为 8 kHz 线性 PCM，再以 WAV 内嵌，页面播放时由浏览器适配声卡。汇总中宽带列为 `opus`，电话列为选定的 `--codec`。这版测的是编码后听写效果，页面大小和浏览器的播放时长不能用作链路时延或传输速率。若要测未编码原声，沿用默认方式。

1. 每个市场各做一轮。请不同的当地听者分别打开 `Listen-A.html` 到 `Listen-D.html` 中的一份。A、B 听同一组句子的互补版本，C、D 听另一组。每人听八句，常规交易组每个国家各两条金额、两条代码或号码，两种音频路径各占一半。先不提供参考文字。
2. 请听者填听到的金额和单位或完整号码，保留字母与前导零。听不清可勾选 Unsure。每份答卷下载一个 JSON，包含回答、播放次数和试验编号，不收集姓名。每轮文件单独私密保管。
3. 协调人保管 `Review.html` 和 `coordinator.json`。浏览器打开复核页，一次选取同一轮收到的所有答案，核对两条路径中的听写结果与原文。可筛选金额、码串或听不清的项目。换人或换市场后另开一轮。

可用标准库汇总同一轮的数值，命令中 `RESP` 指向只包含该轮答卷的目录。

```sh
python -I -B -S tools/cv2_dictation.py score --key "$D/coordinator.json" \
  --answers "$RESP"/*.json --output "$WORK/round-01.json"
```

结果中的 `missing` 列出未收到的分卷，`paired` 只统计原声和电话两份均收到的题目。自动分类只核对听写值，听者未写币种或不确定时需要复核。不同的人听原声和电话，不能用单轮分歧判断电话链路导致了错误。句意、否定词、声线与自然度另做[整句盲听](cosyvoice2-listening.md)。

## 两国英语混合流量

合成能听懂的几句和持续服务有不同的评测目标。用同一组文本和种子轮换全部声线，评估提示长度、长短句混排和并发对排队与卡顿的影响。用实际已注册的 ID 替换 `a` 和 `b`。每个声线合成 32 句，尼日利亚、加纳各 16 句。包含上面的 16 条交易、8 条日常短句、2 条长句、另外 4 条带金额的文案和 2 条带日期时间的预约。全部为英语跨语言合成，指定 `text_language="en"`。

```bash
M="$WORK/service-ng-gh"
python -I -B -S tools/cv2_transactions.py traffic --voice a --voice b --output "$M"
python -I -B -S tools/cv2_capacity.py run "$M/stream.jsonl" \
  --url "$URL" --token-file "$TOKEN_FILE" --fixture-id "$FIXTURE" \
  --workers 6 --warmup 4 --rates 1,1.5 --repeat 3 --rounds 2 \
  --buffer-ms 120 > "$WORK/mixed-capacity.json"
```

可用 1 至 8 个不同声线。每个声线都合成同一套句子，保持各句的种子。两个文件 `stream.jsonl` 和 `offline.jsonl` 仅流式开关不同。`schedule.jsonl` 中的 `index` 对应两个订单文件的行号，从零开始。`slot` 表示命令中声线的顺序。保存文件摘要、声线和模型配置，按[在线容量说明](cosyvoice2-capacity.md)准备参数和解读结果。建议先做低速短测，确认长句都能完成，再增加轮次或压力。不能把此组合当作客户实际流量分布。

在同样的 `offline.jsonl` 上，也可分别开启和关闭[多声线词元复用](tts-evaluation.md#多声线复用同一文案的解码)。把两次的语速、种子、声线、求解步数、合批和工作线程设为一致。先按文件序号比较每句的音频时长、回读和停顿，再计算整份订单的有效吞吐。使用相同脚本的多声线订单与完全不同文本的订单请分开报告。
