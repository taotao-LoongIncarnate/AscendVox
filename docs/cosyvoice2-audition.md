# Choose approved voices line by line · 逐句选音

[Voice Audition](../examples/cosyvoice2-audition.html) · [r4 deployment](cosyvoice2-field-guide.en.md#try-the-r4-native-preview) · [Phone prompt review](cosyvoice2-gateway.md#serve-approved-ivr-lines-without-another-inference)

## Listen to a batch

Open `examples/cosyvoice2-audition.html` in a current desktop browser with folder selection. This page works with r4 orders. Selecting another results folder clears the previous audio and choices immediately, even if the new folder fails verification. Export the current selections first. Keep both the working directory and the exported speech private. The page makes no network requests.

1. **Prepare.** Register an ID for each authorised voice. Place a clear 3–10 second WAV recorded at 16 or 24 kHz on the ARM64 host. For the included examples the files are `accra.wav` and `lagos.wav`. The IDs are labels. Select cross-lingual synthesis to use audio only. For zero-shot, supply each recording's exact transcript. For voice direction, enter one instruction to apply across all lines.
2. **Write.** Keep the eight Ghana and Nigeria examples for a first trial, enter one sentence per line, or paste two spreadsheet columns separated by a tab. The first column gives the reading convention (`en-GH`, `en-NG`, `zh`, `en` or `auto`). The second contains the sentence. Each line uses the same seed across voices. Do not use real account data, one-time codes or customer identifiers.
3. **Run.** Choose the assigned logical card, the quality or throughput preset, or tuning for this order. For a disconnected host prepare the r4 assets before selecting the offline option. Keep token reuse off for a first reference. Click **Prepare files and command**. Save `voices.json` and `orders.jsonl` alongside the WAVs in a new `~/cv2-voices` directory on the host. Preserve filenames, contents and line endings. In the verified r4 kit, activate CANN 8.5.1 and run the generated Bash command. It checks both inputs and prints a new result path. Use one private directory per job.
4. **Listen.** Transfer that entire `result` folder to the listening computer. Choose it in **Listen & select**. You can close the page between generation and listening. Play the different voices for one sentence. Select one take, change the choice or leave the sentence undecided. A failed row keeps its original position. If the server reported failures, only successfully completed takes are offered for selection.
5. **Keep.** Export before closing the page or changing folders. Extract the TAR in a private location and run `sha256sum -c SHA256SUMS` inside `AscendVox-Takes`. A selected take keeps its exact WAV bytes. The output name is the sentence number minus one, padded to six digits. For example, the third line becomes `000002.wav`, even if the second line is omitted. `selections.json` maps each choice to the original file, line, voice, seed and digest.

The review folder includes a copy of the scripts. Do not send the reference recordings or the voice transcript manifest to reviewers. The selections archive contains speech and voice IDs. It omits the source scripts and prompt transcripts. The hashes help check identity and transfer integrity. They say nothing about permission to use the voice or the listener's understanding.

## 逐句挑选

在支持目录选择的新版桌面浏览器中打开 `examples/cosyvoice2-audition.html`。此页兼容 r4 订单。切换结果目录会立即清空旧音频和选择，即使新目录未通过校验。请先导出当前选择。无需安装插件或填写服务令牌。页面不联网。

1. **准备录音**。按需调整音色代号，默认 `accra` 和 `lagos`。在昇腾主机为每个音色放入同名 WAV，建议单人、清晰、3 至 10 秒，16 或 24 kHz。只使用授权有效的录音。零样本模式要填写每个录音的准确原文，指令模式使用统一指令。
2. **填写文案**。可直接试用八条加纳和尼日利亚英语例句，也可以一行一句，或粘贴用制表符分开的两列表格。第一列为 `en-GH`、`en-NG`、`zh`、`en` 或 `auto`，第二列为正文。每句在各音色间共用一个种子。不要放入真实账户、验证码或个人信息。
3. **首次合成**。选逻辑卡、推理预设或按本次订单寻优。首次建议关闭词元复用。断网主机先按 r4 说明准备素材，再勾选离线选项。点击“生成文件和命令”。在昇腾主机新建私有的 `~/cv2-voices` 目录，放入 `voices.json`、`orders.jsonl` 和同名 WAV。保留下载文件原名和换行。在确认空闲的 910B3 上激活 CANN 8.5.1，进入已校验的 r4 套件目录执行生成的 Bash 命令。
4. **挑选**。将命令打印的完整 `result` 目录传给获准审核的人员。它包含合成结果、正文、订单摘要和报告。保留提示音和带录音原文的清单在部署机。审核人员打开第二步，选择结果目录后可逐条比较、改选或跳过。若作业部分失败，失败行不参与选择，其他行的对应关系不变。
5. **保留原音频**。换目录或关闭页面前导出 TAR。在私有目录解压，进入 `AscendVox-Takes` 运行 `sha256sum -c SHA256SUMS`。文件名按文案次序从 000000 开始。跳过第二句时，第三句仍是 `000002.wav`。对照 `selections.json` 查看原始 WAV、音色、行号、种子和摘要。

导出包含实际语音和音色代号，不附文案及录音原文。请按敏感数据保管。金额、币种、收款人、付款状态和编号需要当地听者确认。固定电话菜单还需在对应的 G.711 格式下复听。选择偏好的声线不能替代受控盲听或授权管理。
