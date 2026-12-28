# Choose a Whisper language prompt from two known languages

Use this example only when **each recording contains one of two known languages**. Both prompts must be available in the same registered multilingual model. This is closed-set routing. The router always picks one, even when Whisper's first choice lies outside the pair. Exclude other languages, mixed speech, silence and noise.

**本例仅适用于两种已知语种的闭集场景。** 每条录音只能包含其中一种语言。路由器一定会二选一，请勿用于其他语种、混合语音、静音或噪声。

## Fit once · 校准

Use a verified direct installation with an idle 910B3. Keep the same `ASCENDVOX_HOME`. Use the `registered` directory and complete `model_id` from registration. The example uses local FP16 weights with ND layout and no INT8 calibration. Run each command in the release directory.

For Hausa and Yoruba, put **at least eight distinct WAVs per language** directly in `train/ha/` and `train/yo/`. The script reads regular WAV files in filename order within each folder. It skips subfolders and rejects linked label folders and WAVs. Supply up to 4,096 files total. Prefer 32 or more per language from different speakers and microphones. Use 16 kHz mono PCM16 speech, 10 ms to 30 seconds per file. Reserve separate speakers, prompts and recordings for testing.

使用直装版、空闲 910B3 和同一份多语模型。将 `REG` 与 `ID` 换成注册时返回的路径和完整 ID。下例把豪萨语、约鲁巴语分别放在 `train/ha/` 和 `train/yo/`，每种至少 8 条不同录音，共不超过 4096 条。使用 16 kHz 单声道 PCM16 WAV，每条 10 毫秒至 30 秒。只读取每个目录下的 WAV，不递归，请勿使用软链接。另留独立测试集。

```bash
umask 077
WORK=$(mktemp -d "$HOME/ascendvox-router.XXXXXXXX")
VERSION=$(bash ascendvox.sh --help | awk 'NR==1 {print $2}')
SCRIPT="${ASCENDVOX_KIT_HOME:-$HOME/.local/share/ascendvox-kits}/$VERSION/DirectKit/examples/language_router.py"
REG=/absolute/registered/model-directory
ID='replace-with-full-model-id'
common=(--registered "$REG" --expect-id "$ID" --profile "$WORK/router.json")
bash ascendvox.sh direct python -- "$SCRIPT" fit "${common[@]}" \
  --pair ha yo --directory /absolute/data/train
```

Replace `ha yo` with your two language codes. To use an existing UTF-8 JSONL manifest, replace `--directory /absolute/data/train` with `--manifest /absolute/data/train.jsonl`. Each line needs exactly two fields. Paths can be absolute or relative to the manifest.

已有 UTF-8 JSONL 清单时，用 `--manifest /absolute/data/train.jsonl` 替换 `--directory` 及其路径。每行仅含以下两个字段，相对路径从清单目录起算。

```jsonl
{"path":"clips/ha-01.wav","language":"ha"}
{"path":"clips/yo-01.wav","language":"yo"}
```

Keep the returned `profile_sha256` separately from the private profile. Use a new filename for each fit. The SDK rejects duplicate or constant audio and requires fewer training errors overall with at most 5% errors per language. Passing this check gives no guarantee on new speech.

将成功返回的 `profile_sha256` 与私有档案分开保管。每次校准使用新文件名。SDK 拒绝重复或恒定波形，并要求训练总错误数下降，且每种语言的训练错误率不超过 5%。新录音的效果需另行验收。

## Detect without decoding · 只辨语

In the same shell, set `PIN` to the trusted digest from the fit. Reuse the same model, runtime and layout. The command performs one detection and skips transcription.

在同一终端中填入可信摘要，保持模型、运行环境和布局一致。以下命令只检测语种，返回开放检测首选 `decision.detected_language` 与闭集建议提示 `decision.prompt_language`。

```bash
PIN='replace-with-profile-sha256'
bash ascendvox.sh direct python -- "$SCRIPT" detect "${common[@]}" \
  --profile-sha256 "$PIN" --audio /absolute/data/unseen.wav
```

## Transcribe one unseen recording · 可选转写

To run detection and transcription in one call, use `transcribe` directly. Omit `--show-text` to keep the transcript out of terminal logs. Check the exit status, final JSON and `has_text`. Count a token limit error before the end marker as a failed transcript, even if detection succeeded.

需要转写时可直接执行下行，无需先运行 `detect`。去掉 `--show-text` 后仍会执行解码，终端不显示原文。检查退出码和 `has_text`。若解码达到词元上限仍未结束，即便辨语成功，也要计为转写失败。

```bash
bash ascendvox.sh direct python -- "$SCRIPT" transcribe "${common[@]}" \
  --profile-sha256 "$PIN" --audio /absolute/data/unseen.wav --show-text
```

- `decision.detected_language` is Whisper's unrestricted first choice. `decision.prompt_language` is the selected source-language prompt. Only `transcribe` passes it to the decoder and reports `decoder_language`. The script transcribes without translation.
- `decision.score` is a signed classifier output. Negative favors the first code, positive the second. A tie uses Whisper's higher-ranked choice within the pair. Both probability fields come from Whisper's unrestricted detection.
- Detection adds an encoder pass to transcription. Measure routing errors, transcription errors, missing results and latency separately against automatic and known-language baselines on held-out audio. This example handles one clip per call and does not support streaming.

`decision.score` 为负时偏向第一种语言，正时偏向第二种，平分时按两者的开放检测排名选择。两个概率字段均来自开放检测，不能当作路由准确率。本例仅处理单条短音频，不支持流式输入。请在独立数据上分别验收选语、转写、缺失结果和时延。
