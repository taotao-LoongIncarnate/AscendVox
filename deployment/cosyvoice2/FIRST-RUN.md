# AscendVox · CosyVoice 2 | 910B3

## First start

This folder includes the runtime, CPython, offline packages and the official model. Use Linux ARM64 with a matching Ascend driver, CANN and one free device. Allow 6 GiB of free disk space before unpacking, in addition to the download. Run as a normal service account.

1. Place a clear 3–10 second recording of one consenting speaker at `$HOME/approved.wav`. Use 16 kHz or higher. [Prepare a recording offline](AscendVox-CosyVoice2/VOICE.html).
2. Open a terminal in the folder containing this guide. Set the logical card number for your environment.

```bash
bash launch.sh --card 0 --reference "$HOME/approved.wav"
```

3. Play the WAV shown after **First reply**. Leave this terminal running. On the same host, open [Studio](http://127.0.0.1:8787/studio). Copy the service token from the private file indicated at startup into **Service token**. Connect and select **demo**, **Cross-lingual** and **English**. Stop with Ctrl+C. Run the same command to restart.

Add `--once` for a single WAV followed by shutdown. To hear the Nigerian or Ghanaian example first, add `--first-request AscendVox-CosyVoice2/examples/ng.json` or `--first-request AscendVox-CosyVoice2/examples/gh.json`. Check names, amounts, currencies and payment direction with a local listener. For zero-shot synthesis, add `--transcript-file "$HOME/approved.txt"` with the exact words from the recording and select **Zero-shot** in Studio.

To check the installation without using a card, run `bash launch.sh --card 0 --diagnose`. The first start installs the bundled dependencies under your account. Use `--port 8788` if 8787 is busy. Keep access local or use a private tunnel. Keep credentials and recordings private.

For several callers submitting complete sentences and playing audio as it arrives, try `--preset playback` on the server. This gives the first chunk another 240 ms of audio on sufficiently long sentences and may increase initial latency. Use `--preset duplex` when text itself arrives in parts. Keep `--preset throughput` for bulk orders.

## Check the model input and send a second job

With the service running, choose **Ghana** or **Nigeria** in Studio. Select **Check reading** to see the exact target segments, including dictionary edits. This preview sends the script and reading convention to your service. Listen to the result to check pronunciation.

For eight files without restarting, open another terminal under the same account in this folder. The example uses the default port, token file and voice `demo`. Choose a fresh output folder for each job.

```bash
work="$(mktemp -d "$HOME/voice-orders.XXXXXX")"
bash launch.sh --client --batch AscendVox-CosyVoice2/examples/markets.jsonl \
  --workers 2 --output-dir "$work/results"
printf '%s\n' "$work/results/index.html"
```

Open the page to listen. If you need a different port, also pass `--port` to the client. If you chose a separate service state, add `--token-file` with the path it printed. On a busy system use a separate card for offline work.

## Review and generate eight example clips

From this folder, preview how English dates, prices and references will be read in Ghana and Nigeria. This command works offline without a device or a recording.

```bash
orders=AscendVox-CosyVoice2/examples/markets.jsonl
bash launch.sh --client --preview-order "$orders"
```

Stop the service first if it is running on the same card. For an offline job, run the following in the same terminal and open the resulting `index.html`. The command loads one engine for the entire job, writes individual WAVs and exits.

```bash
work="$(mktemp -d "$HOME/voice-orders.XXXXXX")"
bash launch.sh --card 0 --reference "$HOME/approved.wav" \
  --batch "$orders" --output-dir "$work/results" --preset throughput
printf '%s\n' "$work/results/index.html"
```

Create your own order in [the offline setup page](AscendVox-CosyVoice2/START.html). Choose **Offline batch** and **Paste text**. Use one `--batch FILE` per order with the same model and voice registry. To measure settings on a sample of your own rows, replace `--preset throughput` with `--tune-for order`. Allow extra time on the first run and use a new output directory.

When switching between speakers in a phone menu, select **Also prepare a phone menu with matched loudness** in the offline batch section. For an existing order, the command below creates playback copies and 8 kHz telephone files. Open `phone-menu/index.html` in the results folder. The original audio is preserved.

```bash
bash launch.sh --evaluate levels "$work/results/audio" --output "$work/results/phone-menu"
```

## 中文快速启动

本目录已包含 Python、离线依赖和官方模型。适用 Linux ARM64、已安装兼容驱动和 CANN 的昇腾环境。除下载文件以外，解包前建议保留 6 GiB 空间。使用普通服务账户，确认逻辑卡号和空闲状态。

将已获授权的单人清晰录音放到 `$HOME/approved.wav`，建议 3 到 10 秒、采样率至少 16 kHz。可用[离线录音工具](AscendVox-CosyVoice2/VOICE.html)准备录音。在本文件的目录运行上方命令。出现 **First reply** 后播放提示的 WAV。保持终端运行，在同一台主机打开 [Studio](http://127.0.0.1:8787/studio)，从私有文件复制服务令牌后连接，选择 **demo** 和跨语言合成。按 Ctrl+C 停服，原命令可重启。

多路同时提交完整句子、边合成边播放时，可在启动服务的命令中追加 `--preset playback`。句子足够长时，首段多提供 240 毫秒音频，起播等待可能增加。文字逐段到达时用 `--preset duplex`。批量离线合成仍用 `--preset throughput`。

只试一句可追加 `--once`。尼日利亚和加纳示例见上方两个 `--first-request` 参数。正式业务前请当地听者确认专名、金额、币种和收付款方向。为参考音提供逐字一致的 UTF-8 转写时，追加 `--transcript-file "$HOME/approved.txt"`，随后在 Studio 选择零样本合成。可用 `bash launch.sh --card 0 --diagnose` 检查启动条件，不调用设备。

服务运行时，选择 **Ghana** 或 **Nigeria**，点击 **Check reading** 核对实际分句与词典替换。只向本服务提交原文与读法选项。要继续合成八条样例，用同一账户在本目录另开终端执行上方 `--client --batch` 示例，无需重启。若已指定端口或自定义状态目录，客户端相应传入 `--port` 或用 `--token-file` 指定提示的文件路径。

在本目录执行上方 `--preview-order` 示例，可先离线查看加纳、尼日利亚八条英文业务文本的金额、日期和编号读法，无需设备。要生成音频，请先停止同卡服务，再在同一终端执行上方 `--batch` 示例。程序退出后打开提示的 `index.html` 逐条试听。每次运行用新的输出目录。

在[离线配置页](AscendVox-CosyVoice2/START.html)选择离线批量，粘贴多行文本生成自己的订单。相同模型和音色库可多次传入 `--batch 文件` 共用一次启动。把 `--preset throughput` 换成 `--tune-for order` 会先从本次订单抽样实测，首次耗时更长。

在离线批量配置里勾选“同时生成响度统一的电话菜单”，即可在音频生成后制作统一响度的副本。已有 WAV 时可单独运行上面的 `--evaluate levels` 指令。请在结果目录打开 `phone-menu/index.html` 试听。电话文件为 8 kHz 单声道裸音频，接入前核对运营商要求的编码。

## Reference · 相关文档

- [Python and HTTP client · 客户端](AscendVox-CosyVoice2/client/README.md)
- [Service operation and IVR · 服务和电话菜单](AscendVox-CosyVoice2/OPERATIONS.md)
- [Model card and license · 模型来源与许可](CosyVoice2-0.5B/START-HERE.md)
- [Other installation options · 其他安装方式](AscendVox-CosyVoice2/START-HERE.md)
