# AscendVox

[English](README.md) · [首次推理](docs/start.zh-CN.md) · [试听与流式演示](docs/demo.zh-CN.md) · [Python SDK](docs/sdk.md) · [昇腾直装](docs/installation.zh-CN.md) · [公开下载](https://github.com/taotao-LoongIncarnate/AscendVox/releases) · [910B3 性能与部署](docs/profiles.md)

AscendVox 在昇腾上运行语音识别、流式转写、翻译与语音合成。模型权重和音频保留在本机。所有模型共用 Python SDK 和 `ascendvox` 命令，各自选择推理后端、算子和精度。

[下载 0.1.0.dev2 开发预览版](https://github.com/taotao-LoongIncarnate/AscendVox/releases/tag/v0.1.0.dev2) · [安装多个模型](docs/start.zh-CN.md#安装组件) · [常见问题](docs/profiles.md#faq)

## 按任务选择模型

| 目标 | 模型与示例权重 | 入口 |
| --- | --- | --- |
| 识别录音并取得词级时间戳 | Whisper Tiny.en · CT2 | [转写与窗口分段](docs/start.zh-CN.md#whisper)  · [单卡部署](docs/profiles.md#whisper) |
| 使用已获授权的参考音合成 | CosyVoice 2 · 0.5B | [整句 WAV 与分块 PCM](docs/start.zh-CN.md#cosyvoice-2)  · [单卡部署](docs/profiles.md#cosyvoice-2) |
| 批量转写多语种录音 | Parakeet TDT · 0.6B v3 | [双样本批处理](docs/start.zh-CN.md#parakeet)  · [单卡部署](docs/profiles.md#parakeet) |
| 增量输入英文语音 | Nemotron Speech Streaming EN · 0.6B | [原生流式](docs/start.zh-CN.md#nemotron-speech)  · [单卡部署](docs/profiles.md#nemotron-speech) |
| 转写或在支持的语种之间翻译 | Canary · 180M Flash | [英译西](docs/start.zh-CN.md#canary)  · [单卡部署](docs/profiles.md#canary) |

## 跑通第一个模型

使用 Linux x86-64。需要 CPython 3.12、pip、venv 和带 Flite 滤镜的 FFmpeg。checkpoint.py 显示模型卡、许可和权重大小。阅读并接受对应条件后再运行最后一行。脚本会在源码目录外建立新环境、下载校验文件并生成合成样例。

```bash
git clone --depth 1 --branch v0.1.0.dev2 https://github.com/taotao-LoongIncarnate/AscendVox.git
cd AscendVox
export ROOT="$PWD" WORK="$(mktemp -d)/trial" FAMILY=whisper
python3.12 -IBS examples/checkpoint.py whisper
python3.12 -IBS examples/first_run.py whisper --work "$WORK" --accept-model-terms
```

Tiny.en 的示例文本是 “Please open the window and turn on the light.”，结果包含词级时间信息。可以[改用其他模型或离线缓存](docs/start.zh-CN.md)，也可以[导入自己的权重](docs/compatibility.md)。

## 使用 Python

按[首次推理](docs/start.zh-CN.md)激活虚拟环境并设置绝对路径。识别结果同时给出实际运行的模型标识。

```bash
. "$WORK/venv/bin/activate"
export MODEL="$(python -IBS "$ROOT/examples/checkpoint.py" whisper --verify "$WORK/model")"
export AUDIO="$WORK/samples/speech.wav"
cd "$WORK"
```

```python
import os
import ascendvox as av

result = av.transcribe(
    os.environ["MODEL"], os.environ["AUDIO"], device="cpu",
    model_options={"registry": os.path.join(os.environ["WORK"], "registry")},
    language="en", beam_size=1, word_timestamps=True,
)
print(result.text, result.execution.model_id)
```

[复用已加载模型](docs/sdk.md#reuse-a-loaded-model) · [流式样例](examples/README.md) · [在线服务](docs/deployment.md) · [离线与批处理](docs/field.md)

## 单卡性能

单卡部署的兼容工具来自 `main`，原始安装包仍用 dev2。Whisper Large-v3 和 NaijaVox 离线部署前请先[检查 DHI 与编译器依赖](docs/installation.zh-CN.md#whisper-离线原生库检查)。[复核流式性能](docs/installation.zh-CN.md#复核流式性能)时请保留每轮的到达计划、拒绝数和逐连接时延。

[选择 910B3 配置](docs/profiles.md)可查看 Whisper 八套权重的在线与离线结果、语音合成质量取舍和三种 NeMo 模型的运行参数。下表来自独立部署，均为单卡、分开运行。通用 SDK 的默认配置另见[兼容性](docs/compatibility.md)。

| 模型 | 负载 | 结果 |
| --- | --- | --- |
| Whisper Medium | 192 路，2 × 120 秒 | 首次非空 P95 98.4 ms，最慢连接或窗口 110.7 ms |
| CosyVoice 2 | 2 × 2,048 条，常驻 | 132.36× 实时，UTMOS22 预测 4.223 |
| Parakeet v3 | 366 条，批宽 48 | 热态 5,294×，含进程启动 1,756× |

## 安装与部署

- [组件与兼容矩阵](docs/components.zh-CN.md)覆盖核心、五个模型和两个共享库。依赖冲突时分开建环境。整包和联合包都使用 `ascendvox` 发行名。
- [独立与联合构建](docs/python-builds.zh-CN.md)支持 `-Cmodels=whisper` 等选择。源码默认带 Whisper 和 CosyVoice 2。
- [ARM64 直装、Docker 与原生套件](docs/installation.zh-CN.md)提供具体命令。先用 `ascendvox doctor FAMILY --files --probe` 核验，再在已分配的设备上执行 `--npu`。
- [验证说明](docs/validation.md)列出功能与性能的验收口径。[历史真机记录](docs/ascend-910b3.md)仅适用于各自记录的版本。

## 参与和维护

[贡献指南](CONTRIBUTING.md) · [自动化测试](.github/workflows/sdk.yml) · [离线构建文档](docs/site/README.md) · [发布与回滚](docs/maintenance.md) · [安全](SECURITY.md) · [Whisper 早期工作](README.upstream.md)

项目代码采用 [MIT 许可](LICENSE)。[第三方声明](NOTICE.md)及各权重自己的条款仍然适用。发行物不含模型权重和用户录音。使用音频须有授权，合成可识别的声音前请取得本人同意。
