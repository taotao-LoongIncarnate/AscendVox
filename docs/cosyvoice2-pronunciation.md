# CosyVoice 2 客户读音词典

同一个人名、地名或品牌在多次合成中反复读错时，可以为当前部署指定替代拼写。默认关闭。先请目标地区的使用者提供读法，选取相同声线、种子和句子，分别试听原文和替代拼写。尼日利亚和加纳的不同语言可能对同一串字母有不同读法，建议按语言和服务场景维护独立词典。保留实际姓名的拼写、声调和授权范围。

## 先看送入分词器的文字

将下列 UTF-8 JSON 保存为仓库外的 `$WORK/lexicon.json`。以下都是虚构的演示词，不代表当地人名或地名的标准发音。

```json
{
  "VoxBay": "Vox Bay",
  "VoxBay HQ": "Vox Bay Head Office"
}
```

在源码根目录执行下列命令。此例只需要 Python 标准库。右侧填写期望模型读到的普通文字，模型仍可能读错。词典没有音标或 SSML 解析功能。

```bash
python -B -S - "$WORK/lexicon.json" <<'PY'
import sys
from models.cosyvoice2.pronunciation import load_lexicon
from models.cosyvoice2.text import normalize

lex = load_lexicon(sys.argv[1])
text = "VoxBay HQ received GH₵35.50."
spoken = lex.apply(normalize(text))
assert spoken == "Vox Bay Head Office received thirty-five cedis and fifty pesewas."
print(lex.sha256)
PY
```

上例检查的是已有句末标点的完整示例。只运行 `lex.apply(text)` 时，只做词典匹配。真实推理按[文本前端](cosyvoice2-text.md)的现有规则处理数字和标点，再应用词典，随后进行 BPE 分词和长句切分。因此新插入的声调标记不会使原句的数字处理失效。若原文已包含非英文拉丁字母或带有方言特征，原前端可能保留整句数字，启用词典不会强制改成英语金额读法。

## 合成、服务与部署

按[使用与迁移](cosyvoice2.md)准备模型、工作目录和授权声线 `demo`。将已审核文件的 SHA-256 小写十六进制值赋给 `LEXICON_SHA256`。比较时另生成一份省略词典参数的基线，使用不同的输出文件名。

```bash
python -m sdk.cosyvoice2 speak --model-dir "$MODEL" --voices "$WORK/voices.json" \
  --voice demo --mode cross_lingual --device cpu --seed 42 \
  --lexicon "$WORK/lexicon.json" --lexicon-sha256 "$LEXICON_SHA256" \
  --text 'VoxBay HQ received GH₵35.50.' --output "$WORK/with-lexicon.wav"
```

- `serve` 和 `batch` 也接受这两个参数。SDK 加载模型时传入 `lexicon=path, lexicon_sha256=pin`，可从 `model.lexicon_sha256` 读取生效的摘要。词典随实例加载一次。命令行和 SDK 都允许只传文件路径。传入摘要时也需要指定文件。
- [Docker 部署](../deployment/cosyvoice2/README.md)时，将 `lexicon.json` 放在宿主机声线目录，给 `deploy.sh up` 的推理参数添加 `--lexicon-sha256 "$LEXICON_SHA256"`。脚本通过原有只读挂载读取 `/voices/lexicon.json`。如命令尚未包含推理参数，在物理卡号和端口后先加一个 `--`。
- 服务端固定词典，客户端继续发送原文。完整字符串输入支持流式输出。增量输入时，显式指定 `text_language="en"` 或 `"zh"` 也会应用词典。默认的 `auto` 增量输入、`text_frontend=False`、提示词、指令和转换源音频不经过词典。请勿同时手动改写原文和在服务端再次启用同一词典。
- 增量输入先展开金额和数字，再匹配词典。若词典含有 `Vox Bay`，可依次发 `["Welcome to Vox", " Bay, ", "please pay GH", "₵35.50."]`。开头的普通词可以先送入模型。从可能的词条起，等待停顿或输入结束后才做最长匹配，以便保留完整名称和编号标签。给长句加上自然停顿，有助于尽早开始播报。
- 修改文件后重新加载实例。摘要覆盖原始文件字节，包括空白和换行。词典可能改变正文词元数和生成结果，校准和寻优请使用一致的文件，变更后重新评测。不要把客户词典随代码或镜像分发。

## 匹配规则

1. 从左到右，每一处匹配最长的合格词条。区分大小写，空格和组合附标按字符精确匹配。预组合和分解的重音字符在此阶段仍有区别。输出不再查词典。
2. 拉丁词不能在其他单词内部命中，连接词内的连字符和撇号通常阻止部分替换。汉字、假名和韩文允许在无空格文本内匹配，宜优先写出完整专名。
3. 保留模型控制标记。遇到 `<|…|>` 的整段跳过。保留网址、常见数字编码、带标签的订单号和验证码，仍可改写普通 `<strong>…</strong>` 范围内的正文。边界检验只能识别常见格式，不能用作隐私脱敏或交易准确性的依据。
4. 文件最多 1 MiB，包含 1 至 4096 个不同词条。原文最多 96 个字符，替代文字最多 160 个字符。只允许字母、组合附标、单个词间空格、连字符及直撇号或右弯撇号。不能插入数字、控制符、币种代码或常见货币和英文基数词。空项、重复键和摘要不符均报错。
5. 在[当地评测](cosyvoice2-west-africa.md)与[交易回读](cosyvoice2-transactions.md)中始终沿用原文参考，尤其核听姓名、金额及交易方向。词典不提供口音迁移，也没有自动判断读法优劣的功能。

## 用同一句录音比较候选拼写

有经授权的录音时，可先用 [cv2_alignment.py](../tools/cv2_alignment.py) 检查模型能否根据候选拼写预测原音中的语音词元。适合先定位难读的词，仍需用客户声线做对照试听。脚本只用 CPU 上的文本模型和语音分词器，不提取说话人向量，不复刻声音，也不会把推荐读法写回词典。

使用带语音分词器的本地完整模型，依赖与 CPU 推理相同。传入一份 `cross_lingual` 订单和一个或多个 `--lexicon`。录音目录按原始订单从 `000000.wav` 开始排列，每条 0.1 到 30 秒。第 0 和 5 行的例子如下。

```bash
python -B tools/cv2_alignment.py --model-dir "$MODEL" --recordings "$WORK/recordings" \
  --orders "$WORK/offline.jsonl" --lexicon "$WORK/lexicon.json" \
  --indices 0 5 > "$WORK/pronunciation.json"
```

也可以直接比较按行对齐的订单文件。用[加纳交易样本](cosyvoice2-west-africa.md#加纳移动支付与英语特威语混说)的两种拼写复测时执行以下命令。

```bash
G="$WORK/ghana-payments"
python -B tools/cv2_alignment.py --model-dir "$MODEL" --recordings "$G/natural" \
  --orders "$G/offline.jsonl" "$G/latin.offline.jsonl" > "$WORK/ghana-alignment.json"
```

- `rows[].scores` 按传入的订单文件顺序排列，然后依次为对第一份订单应用各个词典的结果。诸如个别姓名未命中词典时，文本词元未改变的计算会被复用。`distinct` 记录实际不同的分词数列数量。
- `nll_per_token` 是对同一条录音逐语音词元计算的平均负对数似然。越小表示模型在给定文本和之前真实语音词元时，越倾向于预测当前的真实词元。`eos_nll` 单列句末代价，两者都未套用采样截断。只有同一条录音在不同拼写下的分数适合直接比较。
- `in_duration_range` 表示原音长度落在正常合成允许的词元数量范围内。超出范围时，合成可能无法复现同样的时长。若任一拼写需分成多段，工具将行号归入 `segmented`，不跨越缺少时间标注的分段边界打分。
- 模型偏好、回读正确和当地人的实际听感可能不同。尼日利亚英语地名上，按最低代价选择候选曾使两个回读器都出现更多词错误。只给听评者看原始拼写，专名读音由使用者确认。
