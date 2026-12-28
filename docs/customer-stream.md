# 一条录音试用流式识别

用本地已注册的模型、匹配的语言和一条短 WAV 试跑。建议先用 Tiny.en 和 3 到 10 秒的英语人声。默认只输出 SDK 版本、设备、采样点数、定稿分段数和词条数。词条计数不能证明识别内容正确。

在已核验的直通包根目录运行。需要 Linux ARM64、CPython 3.11、CANN 8.5.1 和一张已映射的空闲 910B3。保持安装时的 ASCENDVOX_HOME。只运行自己信任的脚本。

```bash
umask 077
bash start.sh verify
bash start.sh register --model /srv/models/whisper
```

将 register 返回的 registered 目录和完整 model_id 依次填入 REG、ID，脚本和录音改为实际绝对路径。已注册可直接复用。

```bash
REG=/path/to/registered-directory
ID='replace-with-full-model-id'
WAV=/srv/audio/short.wav
SCRIPT="$PWD/examples/stream_once.py"
bash start.sh python -- "$SCRIPT" --registered "$REG" --expect-id "$ID" \
  --audio "$WAV" --language en --device npu
```

可在命令末尾独立添加两个开关。

| 加入的参数 | 本机标准输出 |
| --- | --- |
| 无 | 一行 JSON 统计 |
| `--preview` | 同上，增加预览轮次和未能按词元预算完成的次数 |
| `--show-text` | 显示定稿更新，最后一行仍是统计 |
| `--preview --show-text` | 显示可替换预览和定稿更新，最后一行仍是统计 |

**只有明确允许本机显示识别内容时才加 `--show-text`。** 终端、重定向和日志采集都可能保存输出。脚本不写原音、字幕或词元文件。路径和报错也应在受信环境处理。

每行更新是一次整体变更。把 `append` 中的段按序追加一次，用 `replace_preview` 整体覆盖临时文字，空数组表示清空。预览不能追加到历史定稿。即使尾部没有新文字，最后一次更新也含 `final=true` 和空预览。检查进程成功退出并收到统计后再认定完成。

脚本按 16 kHz 单声道顺序读取，每包最多 1,600 样本，结尾调用一次 `flush`。采用声学 VAD、12 秒切窗、固定语言和单路贪心。预览首次等待 1.2 秒，常规间隔 3 秒，每次最多 48 个新词元。短句、静音或预览未完成时可能看不到临时文字。预览增加算力开销，弱音可能漏检，跨窗长句可能丢字或重复。按文件尽快读取，不能以此评估实时服务时延或并发。

## 独立 CPU 冒烟测试

需另有展开的运行包和匹配依赖。RELEASE 指向解开后含 app 和 examples 的独立验收包目录，WORK 指向可写的私有目录，沿用上方 REG、ID、WAV。准备 3 到 10 秒、16 kHz 单声道 PCM16 WAV，连续说话至少两秒。保留 examples 中的两个 Python 文件。首次在无卡环境使用时，可先用本地模型绝对路径 `$MODEL` 执行下列命令。将返回的 `root` 和 `model_id` 分别赋给 REG 和 ID。

```bash
python -B "$RELEASE/app/asr.py" register --source "$MODEL" --registry "$WORK/models"
```

```bash
PYTHONPATH="$RELEASE/app" WHISPER_REGISTRY="$WORK/models" \
  python -PBu -- "$RELEASE/examples/smoke_cpu.py" --registered "$REG" --expect-id "$ID" \
  --audio "$WAV" --language en --check-text
```

默认依次运行普通和预览计数两次。加 `--check-text` 后还会在内存中核对两种文本模式的定稿、段序和预览清空，不回显识别内容。直通包的 `start.sh python` 会检查设备，即使脚本请求 CPU。无卡请用上面的独立环境。
