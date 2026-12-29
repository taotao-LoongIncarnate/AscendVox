# 试听与流式演示

[English](demo.md) · [首次推理](start.zh-CN.md) · [构建离线站](site/README.md)

在含音频的离线文档中打开本页即可播放。Markdown 与默认构建保留文字及分块信息。完整离线站可直接从本地文件运行，无需麦克风、账号、模型或远端服务。

## 怎样听

1. 输入是 Flite SLT 生成的 16 kHz 短句 “Please open the window and turn on the light.”。
2. 回放真实 Nemotron 推理记录。输入块上限为 1,280 个采样点，前几次可能没有文字。末块和完成事件可共用同一进度。播放器依据输入采样位置更新字幕，不能用于测量推理时延。
3. 对比合成参考音、CosyVoice 2 的 24 kHz 整句 WAV 和分块 PCM。分块提示按输出采样位置变化，两种生成方式可能听起来不同。

[回放轨迹和摘要](site/demo.json)来自锁定 CPU 栈与公开样例。参考音完全由软件生成。合成语音来源见 [Flite](https://github.com/festvox/flite) 和 [CMU ARCTIC](http://www.festvox.org/cmu_arctic/)。提供样例给他人时须遵守相应条款，参阅 [Flite 声明](../licenses/Flite.txt)。

## 在本机实时运行

完成 [Nemotron 首跑](start.zh-CN.md#nemotron-speech)后，在对应虚拟环境执行。每当 SDK 返回事件即输出一行，输入端按需送样，不额外等待。

```bash
python -IB "$ROOT/examples/stream_nemotron.py" "$MODEL" "$AUDIO" --device cpu
```

[Python 增量消费示例](demo.md#run-live-on-your-host)展示如何读取 16 kHz 单声道 PCM16。合成方向用 [infer.py](../examples/infer.py) 消费 `require="output"`，边核对边写入 PCM。需要逐步送进文本时使用 [CosyVoice 双向流](cosyvoice2-duplex.md)。Whisper 输出按窗口组织的分段，和原生流式有不同语义。
