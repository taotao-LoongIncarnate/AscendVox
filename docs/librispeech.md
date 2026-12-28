# 用 LibriSpeech 做多说话人对照

来源为 [OpenSLR 12](https://www.openslr.org/12/) 的 LibriSpeech，Panayotov 等，2015 年。Parquet 由 [OpenSLR 数据集仓库](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1) 提供，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。程序按说话人抽样，将单声道无损 FLAC 解码为同采样率 16 kHz PCM16 WAV，并分离请求和参考标注。原始 ID 的散列用于分组，无法保证匿名。原始录音、标注和转写须留在受控目录。

## 准备本地输入

在独立 CPU 环境使用 NumPy 1.26.4、PyArrow 19.0.1 和 SoundFile 0.13.1。以下为可选的联网取件和本地准备示例。三个源文件约 1.03 GB。建议预留 2 GB。工具只读本地文件，核对内容长度和 SHA-256 后才解析数据。

```bash
set -eu
umask 077
BASE=https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1
mkdir "$SOURCE"
curl --fail --location "$BASE/clean/validation/0000.parquet" --output "$SOURCE/dev.parquet"
curl --fail --location "$BASE/clean/test/0000.parquet" --output "$SOURCE/clean.parquet"
curl --fail --location "$BASE/other/test/0000.parquet" --output "$SOURCE/other.parquet"
python -IB tools/prepare_librispeech.py --source "$SOURCE" --output "$TRIALS" --exclude-dummy "$PREVIOUS_73"
```

在没有用过单说话人 73 条开发集的新项目中，可以省略 `--exclude-dummy`。此项只接受程序中固定的同一份样例 Parquet。使用时排除其全部说话人、录音 ID、PCM 和规范化文本。改变排除条件后，分母和清单摘要都可能不同。

## 追加独立的困难开发语音

`dev.jsonl` 是 `cal.jsonl` 和 `tune.jsonl` 的并集。两半虽然不共享录音，但共享全部说话人。对 `cal` 调优后在 `dev` 重跑只能检查更长订单的效果。需要额外开发集时可取相同版本的 `other/validation`，在新目录中一次生成四组。此操作额外下载约 318 MB。

```bash
curl --fail --location "$BASE/other/validation/0000.parquet" --output "$SOURCE/devother.parquet"
python -IB tools/prepare_librispeech.py --source "$SOURCE" --output "$NEW_TRIALS" \
  --exclude-dummy "$PREVIOUS_73" --additional-development
```

生成器先按原顺序完成前三组，再排除上述全部说话人、录音和重复内容，按每人四条的固定规则生成 `devother.jsonl` 与 `devother-refs.jsonl`。跨组核查使用同一说话人命名空间。该组与干净开发录音的录音条件不同，不能把分数差都归因于模型改动。沿用同一批测试录音时请说明既往使用情况。

## 抽样、隔离和复核

依次处理验证集、干净测试集和困难测试集。按固定种子 `av-whisper-v1` 和原始 ID 的 SHA-256 排序。先排除先前出现过的说话人，剔除重复 ID、规范化参考、PCM 和大于 30 秒的录音。每个说话人取相同条数，按轮次交错。较早分组的所有合格录音均参与去重，包含未被抽中的录音。不能满足配额时退出。只有写完 `provenance.json` 的新目录才能进行后续验证。

使用上述排除条件，验证集 39 位说话人各 4 条，共 156 条。前两轮写入 `cal.jsonl`，后两轮写入 `tune.jsonl`，两者是同一批说话人的不同录音。两份测试集分别为 40 人 640 条与 33 人 528 条，每人 16 条。不能将这些子集视为完整的官方排行榜成绩。

- 只把相应音频和 `SPLIT.jsonl` 交给推理进程。带 `-refs` 的清单只用于离线计分。模型调优限定在验证集之内。
- 按[评测说明](whisper-bench.md)使用 `--cluster-unit speaker --cluster-namespace librispeech.openslr12.reader.v1`。先冻结完整 `dev`，在冻结 `clean` 和 `other` 时传入 `--exclude-clusters "$DEV_PLAN" "$TRIALS/dev-refs.jsonl"`。最后一组也要排除 `clean`。分别报告真实交付、逐条 WER、总 WER、说话人分组重采样和时间口径。
- 这套录音来自英语有声书。真实会话噪声、方言、流式端点、其他语言和说话人身份的独立性仍需单独验证。

复核时对每一组分别使用 `compare --quality-draws 10000 --quality-seed 1217`，按事先约定替换参数。核对 `paired_audit.stratified.strata_sizes`。此处单语种、同源分组的三份结果应分别为 `[39]`、`[40]` 和 `[33]`。按说话人而非录音条数评估不确定性，结合 `quality_confidence` 和逐条合格时长报告。不得把调参后再次跑同一测试集记成新的独立验证。
