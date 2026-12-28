# AscendVox

[![SDK 测试](https://github.com/taotao-LoongIncarnate/AscendVox/actions/workflows/sdk.yml/badge.svg?branch=main)](https://github.com/taotao-LoongIncarnate/AscendVox/actions/workflows/sdk.yml)
[![MIT 许可](https://img.shields.io/badge/License-MIT-2463eb.svg)](LICENSE)
[English](README.md) · [快速上手](docs/quickstart.md) · [Python API](docs/sdk.md) · [910B3 实测](docs/ascend-910b3.md) · [下载](https://github.com/taotao-LoongIncarnate/AscendVox/releases)

**用同一套 Python 接口和命令行，在华为昇腾上做语音识别、流式转写、语音翻译和语音合成。** 按需安装模型，在本地保存权重和音频，也可先用 CPU 调试。

> **开发预览版 0.1.0.dev1**
> 下表五个系列的指定权重均已在昇腾 910B3 上实测。使用 Canary 时，建议先装[独立包](docs/quickstart.md#canary)。五模型联合包中 Canary 的[性能波动](docs/ascend-910b3.md#canary)仍在排查。

## 选一个模型

| 目标 | 模型 | 本轮真机权重 | 入口 |
| --- | --- | --- | --- |
| 录音转文字、词时间戳、语音译成英文 | **Whisper** | Tiny.en、Large-v3 Turbo | [第一段转写](docs/first-transcript.md) · [导入自有权重](docs/whisper-import.md) |
| 使用已获授权的参考音色合成语音 | **CosyVoice 2** | 0.5B | [第一个 WAV](docs/first-speech.md) · [流式合成](docs/cosyvoice2-duplex.md) |
| 多语种录音批量识别 | **Parakeet** | TDT 0.6B v3 | [文件转写](docs/quickstart.md#parakeet) |
| 连续输入英文音频并获取增量结果 | **Nemotron Speech** | Streaming EN 0.6B | [流式示例](docs/quickstart.md#nemotron-speech) |
| 语音识别和指定方向的翻译 | **Canary** | 180M Flash | [语音翻译](docs/quickstart.md#canary) |

模型支持的功能随权重变化。例如 Whisper 的英语专用权重只识别英语。请先核对[格式和执行条件](docs/compatibility.md)，按模型分别准备依赖环境。

## 无需下载模型即可试用

在 Linux 上用 Python 3.11 或 3.12 和较新的 pip，试试 CosyVoice 2 的金额读法预览。这一步无需加速卡、PyTorch 和参考音频。

```bash
git clone https://github.com/taotao-LoongIncarnate/AscendVox.git
cd AscendVox
export WORK="$(mktemp -d)"
python3.12 -m venv "$WORK/venv"
. "$WORK/venv/bin/activate"
python -m pip install -Cmodels=cosyvoice2 .
cd "$WORK"
ascendvox models
ascendvox preview --text-language en-NG --text 'Send ₦2.50 today.'
```

返回的 `reading` 字段应为 **Send two naira and fifty kobo today.**
这一步只输出文字。要合成声音，请按[合成指南](docs/first-speech.md)安装推理依赖并准备权重。

## 用 Python 转写

先在独立环境按 [Whisper 入门](docs/first-transcript.md) 设置 `WORK`、`MODEL` 和 `AUDIO`。下面的示例使用英文录音。

```python
import os
import ascendvox as av

result = av.transcribe(
    os.environ["MODEL"],
    os.environ["AUDIO"],
    device="cpu",
    model_options={"registry": os.path.join(os.environ["WORK"], "registry")},
    language="en",
    beam_size=1,
    word_timestamps=True,
)
print(result.text)
print(result.execution.model_id)
```

连续处理多条录音时可[复用常驻模型](docs/sdk.md#reuse-a-loaded-model)。切到 `npu:0` 前请先核对[昇腾运行环境](docs/deployment.md)。

## 安装与部署

- [按模型构建](docs/python-builds.zh-CN.md)　`-Cmodels=whisper` 选择打包源码，`.[whisper]` 选择运行依赖。默认构建包含 Whisper 和 CosyVoice 2。多个独立包安装在不同环境中，也可以一次构建所需的联合包。
- [Whisper 流式识别](docs/whisper-stream.md) · [批量文件](docs/whisper-orders.md) · [CosyVoice 2 服务](deployment/cosyvoice2/README.md) · [三种 NVIDIA 语音模型服务](docs/nvidia-speech.md#local-http)
- [CPU 离线镜像](deployment/cpu/README.md) · [昇腾部署](docs/deployment.md) · [从源码复建](docs/rebuild.md)
- [从原 Whisper 单模型版升级](docs/quickstart.md#upgrade-from-the-whisper-only-repository) · [faster-whisper 兼容接口](docs/python-whisper.md) · [版本变更](CHANGELOG.md)

## 真机结果怎么看

在 910B3 上，逐项与各自的模型实现同卡对照，独立包的 12 条常驻推理路径全部通过短测。联合包通过 9 条，其余 3 条均为 Canary。识别质量对照共使用 173 条公开录音，合计 25 种语言，各模型使用的子集不同。

[910B3 测量条件与结果](docs/ascend-910b3.md) · [CPU 与安装验证](docs/evidence.md) · [识别验收](docs/acceptance.md) · [合成验收](docs/cosyvoice2-accept.md)

[早期 144 路在线和 725.59 倍离线实测](docs/benchmarks.md)使用特定 NaijaVox 权重和两套负载。估算卡数前，请在实际环境用目标权重、通信协议和业务音频重测。

## 参与项目

[接入新模型](docs/adapters.md) · [贡献与测试](CONTRIBUTING.md) · [提交问题](https://github.com/taotao-LoongIncarnate/AscendVox/issues/new/choose) · [安全指南](SECURITY.md)

AscendVox 自研代码采用 [MIT 许可](LICENSE)。[第三方材料](NOTICE.md)沿用各自条款。权重单独获取，请确认个人音频、音色及生成内容的使用授权。
