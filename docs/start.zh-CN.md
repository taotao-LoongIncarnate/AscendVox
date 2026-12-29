# 五个模型的首次推理

[English](start.md) · [试听与流式演示](demo.zh-CN.md) · [昇腾直装与 Docker](installation.zh-CN.md) · [组件矩阵](components.zh-CN.md)

使用这份指南所在的源码树。CPU 示例需要 Linux x86-64、CPython 3.12、pip、venv 和带 Flite 滤镜的 FFmpeg。先运行 `ffmpeg -filters 2>&1 | grep flite`。为权重、包缓存、独立虚拟环境和注册目录预留空间。

## 选择模型与权重

| FAMILY | 公开模型卡 | 标注的许可 | 约需下载权重 |
| --- | --- | --- | --- |
| `whisper` | [Systran Tiny.en](https://huggingface.co/Systran/faster-whisper-tiny.en) | MIT | 78 MB |
| `cosyvoice2` | [FunAudioLLM CosyVoice 2](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B) | Apache-2.0 | 3.09 GB |
| `parakeet` | [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | CC BY 4.0 | 2.51 GB |
| `nemotron` | [Nemotron Speech Streaming EN](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) | NVIDIA Open Model License | 2.47 GB |
| `canary` | [Canary 180M Flash](https://huggingface.co/nvidia/canary-180m-flash) | CC BY 4.0 | 737 MB |

核对[锁定的版本与文件](../examples/checkpoints.json)和对应模型卡，确认用途、署名、再分发等条件。声音使用需有授权。这里使用 FFmpeg 的 Flite SLT 合成音，不采集真实用户的声音。

## 从公开发行下载

在本版源码根目录运行。将 `FAMILY` 改为表中的一个值。第三行只显示模型来源、版本、许可和字节数。

```bash
export FAMILY=whisper ROOT="$PWD"
export WORK="$(mktemp -d)/trial"
python3.12 -IBS "$ROOT/examples/checkpoint.py" "$FAMILY"
```

阅读并接受条款后，再执行下列命令。脚本从 [GitHub 发行页](https://github.com/taotao-LoongIncarnate/AscendVox/releases/tag/v0.1.0.dev2)获取 dev2 整包，按[文件名、字节数和 SHA256](../deployment/releases/v0.1.0.dev2.json)验证。在新环境中安装锁定的依赖，核验权重，生成样例，离开源码目录运行已安装的 SDK。

```bash
python3.12 -IBS "$ROOT/examples/first_run.py" "$FAMILY" --work "$WORK" --accept-model-terms
```

结果在 `$WORK/run/result.json`，CosyVoice 2 还会生成 `speech.wav` 和 `stream.wav`。

## 安装组件

若要在同一环境增删模型，下载组件包。以下示例在新环境安装 Whisper 和 Parakeet 的基础接口。推理依赖见[组件矩阵](components.zh-CN.md)。

```bash
export CACHE="$(mktemp -d)"
python3.12 -IBS tools/get_release.py --tag v0.1.0.dev2 sdk --directory "$CACHE"
tar -C "$CACHE" -xzf "$CACHE/AscendVox-sdk-0.1.0.dev2.tar.gz"
export REL="$CACHE/sdk" LEDGER=c21f4d1d99268013e86a15170b4696d2fe7e34493cafcf8f8877afd0f11a57eb
python3.12 -m venv "$CACHE/env"
"$CACHE/env/bin/python" -m pip install --no-index --find-links "$REL/components" -c "$REL/constraints.txt" ascendvox-whisper ascendvox-parakeet
(cd "$CACHE" && env/bin/ascendvox models)
```

在新环境验证组件和示例输出

```bash
export WORK="$(mktemp -d)/trial"
python3.12 -IBS "$ROOT/examples/first_run.py" "$FAMILY" --work "$WORK" --accept-model-terms \
  --release "$REL" --ledger "$LEDGER" --form components
```

### 离线准备

接受模型条款后，可在联网机的源码根目录准备下列文件。

```bash
export CACHE="$(mktemp -d)"
python3.12 -IBS tools/get_release.py --tag v0.1.0.dev2 "$FAMILY" --directory "$CACHE/public"
python3.12 -IBS examples/checkpoint.py "$FAMILY" --download "$CACHE/weights"
python3.12 -m venv "$CACHE/tools"
"$CACHE/tools/bin/python" -Im pip install packaging==24.2
"$CACHE/tools/bin/python" -IB tools/inference_stack.py cpu "$FAMILY" --download "$CACHE/deps"
```

首跑命令添加 `--weights "$CACHE/weights" --wheelhouse "$CACHE/deps"`。公开版另加 `--public-assets "$CACHE/public"`。即便 Canary 只有一个 .nemo 文件，`--weights` 仍填目录。中断可重复原下载命令续传。遇到摘要错误时先核实来源。使用其他权重请按[兼容格式](compatibility.md)导入。

## 复用已安装的 Python 和 CLI

下列命令承接自动下载的步骤。若指定了 `--weights`，把 `$WORK/model` 改成那个权重目录。保存 `ROOT`、`FAMILY`、`WORK` 三个值。

```bash
. "$WORK/venv/bin/activate"
export MODEL="$(python -IBS "$ROOT/examples/checkpoint.py" "$FAMILY" --verify "$WORK/model")"
export AUDIO="$WORK/samples/speech.wav"
cd "$WORK"
ascendvox models
ascendvox doctor "$FAMILY" --files --probe
python -IB "$ROOT/examples/infer.py" "$FAMILY" "$MODEL" "$WORK/samples" "$WORK/again"
```

执行对应模型的小节即可。下列示例来自固定 CPU 栈与合成样例。引擎、设备或权重变化可能导致标点、帧数和分块边界不同。这些结果只说明示例跑通。

### Whisper

```bash
ascendvox transcribe --family whisper "$MODEL" "$AUDIO" --language en --device cpu \
  --registry "$WORK/registry" --beam-size 1 --word-timestamps
```

预期 “Please open the window and turn on the light.”。SDK 示例含 9 个词和非空的窗口分段。其他模型见[权重导入](whisper-import.md)。

### CosyVoice 2

```bash
ascendvox synthesize "$MODEL" --device cpu --seed 42 --prompt-wav "$WORK/samples/reference.wav" \
  --prompt-text "$(cat "$WORK/samples/reference.txt")" --text 'Please open the window and turn on the light.' \
  --output "$WORK/one.wav"
```

播放 `one.wav`。CPU 样例为单声道 24 kHz、84,480 帧。SDK 流式示例另外收到两个 PCM 块。见[参考音准备](cosyvoice2-reference.md)。

### Parakeet

```bash
ascendvox transcribe --family parakeet "$MODEL" "$AUDIO" --device cpu
```

预期同一英文句子。SDK 示例重复输入两份录音，按原顺序返回两份批结果。

### Nemotron Speech

```bash
ascendvox transcribe --family nemotron "$MODEL" "$AUDIO" --device cpu
python -IB "$ROOT/examples/stream_nemotron.py" "$MODEL" "$AUDIO" --device cpu
```

应连续输出 JSON 行，最后一行 `final=true` 并包含完整句子。样例共 40,640 个采样点。早期增量可以是空文本。

### Canary

```bash
ascendvox transcribe --family canary "$MODEL" "$AUDIO" --language en --device cpu
ascendvox translate --family canary "$MODEL" "$AUDIO" --language en --target-language es --device cpu
```

前者给出英文原句。后者在此次样例中得到 “Por favor, abra la ventana y enciende la luz.”。SDK 也会检查两个批结果。使用联合包请单独记录[调度复验](validation.md#canary)。
