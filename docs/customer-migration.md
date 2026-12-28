# 带长静音的词时间迁移 / Migrating word timestamps across muted intervals

`word_clock.py` 逐段输出原始录音上的起止毫秒及词数，不输出正文。最后一行的 `event` 为 `complete` 才表示整个迭代器已经成功消费。请保留 WAV 的文件头，让解码器完成重采样。裸数组必须已经是 16 kHz 单声道。

`word_clock.py` prints each segment's word count and boundaries in milliseconds on the recording clock. It prints no transcript. Treat the final `complete` event as the success marker. Pass a local WAV path so the decoder can resample from the file header. Bare arrays must already be mono at 16 kHz.

## 运行 / Run

`SCRIPT` 是套件内 `examples/word_clock.py` 的绝对路径。将 `WAV` 设为本地录音绝对路径。

Set `SCRIPT` to the absolute path of `examples/word_clock.py` in this kit. Set `WAV` to the absolute path of your local file.

在原版 1.2.1 的独立 CPU 环境使用本地 CTranslate2 导出。随后在独立的 AscendVox 环境使用同一导出生成的注册快照和已核对的模型 ID。脚本、模型及音频使用绝对路径，放在应用目录外。

Use the local CTranslate2 export in a separate upstream 1.2.1 CPU environment, then its verified AscendVox registration and trusted ID. Keep scripts, models and recordings outside the application. Use absolute paths.

```bash
"$FW_PY" -PBu -- "$SCRIPT" "$CT2_EXPORT" "$WAV" --upstream
PYTHONPATH="$RELEASE/app" "$AV_PY" -PBu -- "$SCRIPT" "$REGISTERED" "$WAV" --expected-id "$MODEL_ID"
```

直通套件需有受支持的 ARM64、CANN 和 910B3 环境。控制器会核实设备并持有命令锁。先根据部署说明完成模型注册，再从 DirectKit 目录运行。

DirectKit requires a supported ARM64 host, CANN and a 910B3. The controller checks the device and holds the command lock. Register the model first, then run from the DirectKit directory.

```bash
bash start.sh python -- "$SCRIPT" "$REGISTERED" "$WAV" --expected-id "$MODEL_ID" --device npu
```

## 选项与边界 / Options and limits

- 两端都显式请求时间词、词级对齐、贪心、零温度、独立窗口及 0.6 静音概率阈值。默认英语，30 秒切窗。可选 `--window 4` 和 `--language en`。AscendVox 另选 `feature_padding="faster_whisper"`。CPU 使用 FP32，昇腾示例使用 FP16。时间和文本可能不同。
- Both engines use explicit timestamp tokens, word alignment, greedy decoding, temperature zero, independent windows and a 0.6 no-speech threshold. Defaults are English and 30-second windows. Use `--window 4` or `--language en` as needed. AscendVox selects `feature_padding="faster_whisper"`. CPU runs use FP32. The NPU example uses FP16. Timings and text may differ.
- 词时间模式跳过 PCM16 全部相同的窗口。连续录音中，如果一整窗只有直流偏移，重采样后两侧仍保留对称的短暂波动，也可按静音跳过。该检查不设音量阈值，也不按重复文本删除片段。带底噪或单侧跳变的录音可试 `--vad`，请核对低音量语音和时间边界。两端的 VAD 可能选取不同区间。
- Word timing skips constant PCM16 windows. In continuous files it also recognizes a full-window DC offset with matching short resampling ripples at both boundaries. This check uses neither a loudness threshold nor repeated text. For background noise or one-sided transitions, try `--vad` and check quiet speech and timing. The two engines can select different regions.
- 已在 x86_64 CPU 验证两端脚本，包含直通版 Python 分发所用的 `-PBu --` 和应用路径。没有运行设备控制器或 NPU。词数只用于检查返回是否完整，不能替代识别质量或人工时间标注。
- The script was exercised on x86_64 CPU with both engines, including Direct's `-PBu --` invocation and application import path. Device checks, the controller and NPU execution were outside this test. Word counts alone cannot establish transcription or timing accuracy.
