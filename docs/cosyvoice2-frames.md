# 电话网关定长分包

[电话音频接口](cosyvoice2-telephony.md)返回 8 kHz 单声道音频，各次读取的字节数可以不同。[Python 客户端](cosyvoice2-client.md)的 `telephony_frames` 把这些字节整理成固定时长的媒体包。默认每包 20 ms，含 160 个采样。

## 每 20 ms 一个包

下例把到达提醒发给已有的网关发送队列。按实际注册的声线替换 `demo`，并选择网关协商好的编码。队列的 `put` 方法接收原始音频字节。

```python
from ascendvox_tts import TTSClient, telephony_frames

def announce(send_queue):
    client = TTSClient("http://127.0.0.1:8000")
    with client.telephony("Your parcel has arrived in Accra.",
                          voice="demo", mode="cross_lingual", codec="alaw") as stream:
        for packet in telephony_frames(stream, frame_ms=20):
            send_queue.put(packet)
        return stream.frames
```

在源码树中可以从 `sdk.tts_frames` 导入分包函数。直接传入 `client.telephony` 的结果时，分包函数读取流的编码和采样率。若输入是普通的 `bytes` 片段迭代器，须显式指定编码，例如 `telephony_frames(chunks, codec="mulaw")`。输入须已完成 8 kHz 编码，函数只调整包边界。

| 编码 | 20 ms 每包 | 每个静音采样的十六进制字节 |
| --- | ---: | --- |
| `mulaw` | 160 字节 | `FF` |
| `alaw` | 160 字节 | `D5` |
| `pcm_s16le` | 320 字节 | `00 00` |

## 尾包与中断

- `frame_ms` 可设为 1 至 120 的整数。每包有 `8 * frame_ms` 个采样。凑齐一包即返回，空片段忽略。
- 正常结束时，默认以对应编码的静音补齐最后一包。空流或刚好整包时不追加。允许短尾包的网关可用 `pad_final=False` 保留原长度。`stream.frames` 只计服务端返回的采样，不包括本地补齐的静音。
- 上游异常直接传给调用方，未满一包的剩余数据丢弃，已交付的整包无法撤回。PCM16 可在两个字节之间切分，但流结束时若仍缺半个采样，函数会抛出 `ValueError`。自定义数据源遇到截断时也应抛出异常，普通迭代结束会被视为完整。

## 发送节奏

分包函数不等待时钟。一次网络读取可能产出多包，发送端宜用有界队列和网关媒体时钟，每隔约定的时长发送一包。若使用 8 kHz 时间戳，每个完整的 20 ms 包推进 160 个单位。由网关负责协议头、播放缓冲和通话中断处理。多段话要连续拼接且无额外静音时，将同一编码的片段按顺序交给同一个分包迭代器，只在整段结束时补齐。
