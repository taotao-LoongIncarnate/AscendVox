# AscendVox · CosyVoice 2

Open [START.html](START.html) locally to build the command, or follow the steps below to start a local speech service and listen to your first WAV. [中文快速启动](#中文快速启动) · [Offline inference, SDK and evaluation](OPERATIONS.md)

## Before you start

- Check the archive against the SHA-256 supplied separately by your provider. Extract into a new directory. Run commands beside `start.sh` on Linux with Bash, GNU coreutils and a private local filesystem supporting hard links and execution.
- **Full ARM64 kit** with `host/bin/python3.11` includes its own Python for native, Docker and ARM CPU use. No system Python or pip installation is needed. A kit without `host/` needs Python 3.11. The installed and CPU backends use your activated environment.
- Use **the same account** throughout. It needs device access and, for Docker, permission to use the daemon. Avoid switching users with `sudo`.
- For Ascend, use an idle 910B3 on ARM64 with a driver compatible with CANN 8.5.1 and readable `libascend_hal.so`. Replace `0` with your assigned card number.
- Confirm model rights and the speaker’s permission. Save 3–10 seconds of clear mono speech at 16 or 24 kHz in `~/approved.wav`. The reference needs at least 16 kHz, even for telephone output. To choose a cut or make a new recording, open [VOICE.html](VOICE.html) locally. Listen before saving and move the files to the service account’s home directory.

| Choose one backend | What to prepare | Card number |
| --- | --- | --- |
| `docker` (default) | Docker on the Ascend host. The first build needs the pinned CANN base image cached or accessible. | Physical |
| `native` | Activate CANN 8.5.1. Python 3.11 installs the bundled ARM64 wheels into private storage without pip. | Logical |
| `installed` | Activate CANN and a Python inference environment. The target stack uses PyTorch, torch-npu and torchaudio 2.9.0. | Logical |
| `arm-cpu` | Test the service on ARM64 with the bundled CPU libraries. No CANN or Ascend device required. | Unused |
| `cpu` | Bring a working CPU inference environment. Use the standard preset. | Unused |

## Optional local check

On a host with CANN, use `bash start.sh --backend native --card 0 --diagnose`. Replace the backend and card as needed. Include `--model` and `--reference` to check local paths. The report uses fixed labels for missing components. It never calls an accelerator, downloads weights or starts a service. Check card assignment and availability on the host before inference.

## Install and start offline in one command

If you received **install-cv2.sh**, verify it against the release checksum before running it. Keep the kit and CosyVoice2-0.5B archives beside the script with their original names. Bash, GNU tar and GNU coreutils are required. After copying the archives, leave 5 GiB free for a native installation. Use a new private destination.

```bash
bash install-cv2.sh --into "$HOME/cv2" --card 0 --reference "$HOME/approved.wav"
```

The script verifies each archive, extracts the kit and weights and starts the native service. Your own weights can replace the model archive with `--model /path/to/model`. Add `--backend docker` and put the matching image tar beside the installer for Docker. Allow another 4 GiB for the image copy plus Docker storage. For a local check without Ascend on ARM64, use `--backend arm-cpu --once`.

To extract only, run `bash install-cv2.sh --into "$HOME/cv2" --install-only`. Use the installed launcher for subsequent starts, including after an interrupted startup. It remembers the backend and locates a bundled model automatically. Pass any custom model, image, recording and service options again.

```bash
bash "$HOME/cv2/launch.sh" --card 0 --reference "$HOME/approved.wav"
```

For the remaining examples, change into `"$HOME/cv2/AscendVox-CosyVoice2"`. To install manually, use either of the following sections.

## Start with internet access

For a host with CANN, start with the native command below. Allow at least 3 GiB for CosyVoice2-0.5B and 1 GiB for the private dependencies. Docker needs additional image storage. The launcher saves the official model in `~/.local/share/ascendvox/cv2/model`.

```bash
bash start.sh --backend native --card 0 --download \
  --reference "$HOME/approved.wav"
```

On a Docker host, replace `native` with `docker` and use the physical card number. Inside an already configured Ascend container use `installed`. Repeat to resume a download. Omit `--download` on subsequent starts. For an existing local model, replace `--download` with `--model /path/to/model`. Add `--once` to exit after the WAV check. For **Zero-shot**, add `--transcript-file "$HOME/approved.txt"` with the exact spoken words in UTF-8.

## Start offline

If you already have the separate **CosyVoice2-0.5B** archive, check its SHA-256 and extract it beside the kit. From the kit directory, run

```bash
MODEL="$(cd ../CosyVoice2-0.5B/model && pwd -P)" &&
bash start.sh --verify-model --model-dir "$MODEL" &&
bash start.sh --backend native --card 0 --model "$MODEL" --reference "$HOME/approved.wav"
```

Otherwise, on a connected Linux machine, download to a new path. Use an ARM64 kit with the built-in interpreter, or activate Python 3.11 on the download machine. This step needs no NPU.

```bash
bash start.sh --download --prepare-only --model "$HOME/cv2-model"
```

Copy the complete model directory and verified kit to the target account. On a host with CANN, verify the copy and launch using local wheels.

```bash
bash start.sh --verify-model --model-dir "$HOME/cv2-model" &&
bash start.sh --backend native --card 0 --model "$HOME/cv2-model" \
  --reference "$HOME/approved.wav"
```

For offline Docker, verify the matching `ascendvox-cosyvoice2-arm64.tar` separately. Put the file in `image/` without unpacking it. Run the same launch command with `--backend docker` and your physical card number. Use `--image /srv/ascendvox/image` if the complete image directory is elsewhere.

For a different first sentence or a fine-tune with a trained speaker, see [Start with your own first sentence](OPERATIONS.md#start-with-your-own-first-sentence).

## Listen to the first reply

1. At **First reply**, play the indicated `first-*.wav` (24 kHz mono PCM16). Listen for “Welcome. Your voice service is ready.” Leave the terminal open.
2. Open [Studio](http://127.0.0.1:8787/studio) on the host. Privately copy the token from the indicated file into **Service token** without the word `Bearer`. Select **Connect**. Keep tokens out of commands, URLs and logs.
3. Choose **demo** and **Cross-lingual**. Select **Nigeria** or **Ghana** to set the local reading convention. Use **Check reading** for the model input, then **Generate speech**. Compare the original with the 8 kHz call preview.
4. Ask a local listener to check Chidi’s ₦12,450.75 payment and Ama’s GH₵35.50 refund, including the names, kobo and pesewas. Check local languages, accents and actual calls separately before rollout.

To start without a recording on the server, replace `--reference "$HOME/approved.wav"` with `--cosyvoice-api` and omit `--once` and `--first-request`. Once the service is ready, connect to Studio and select **Reference WAV**. Choose **Zero-shot** and transcribe the reference exactly, or choose **Voice conversion** and select both the source speech and the target voice. Preview each authorized WAV locally. **Generate speech** or **Convert voice** sends the files to this service for one request. No new voice is registered.

Choose **Forget token** when finished. Use `--no-studio` for API-only access. For remote use, put an authenticated HTTPS gateway in front of the loopback service and disable response buffering.

## Save a second WAV without installing anything

Keep the server running. In another terminal beside `run.py`, run the following with the same account. It uses the wheel, the example script in `client/` and the standard library. Set `--port`, `--token-file` and `--voice` for non-default settings. Choose a new path for each recording.

```bash
printf '%s\n' 'Ama, your refund is GH₵35.50.' |
  bash start.sh --client --text-language en --output "$HOME/refund.wav"
```

Select `--codec mulaw` or `--codec alaw` and a corresponding file extension for raw 8 kHz G.711. For customer text use a private UTF-8 file via `--file`. To run on another machine copy only `client/` and invoke `python3.11 -IBS client/say.py`. Use a trusted HTTPS endpoint with an explicit, securely provisioned `--token-file`.

For frequently repeated telephone menus, [review and export prompts](OPERATIONS.md#review-and-export-telephone-prompts) before callers connect. The sample includes three English menu options. Play the approved files directly on your phone system.

## Call from Python

See [the client guide](client/README.md) for HTTP, incremental text and telephone integration. Import [openapi.json](client/openapi.json) when generating a non-Python client.

For SDK development, use a separate Python 3.11 virtual environment with pip. In a second terminal on the same host, activate it beside `run.py`. The example uses the default port, state directory and voice.

```bash
python3.11 -IB -m pip install --no-index --no-deps client/ascendvox_tts-0.15.0-py3-none-any.whl
python3.11 -IB - <<'PY'
from pathlib import Path
from uuid import uuid4
from ascendvox_tts import TTSClient

state = (Path.home() / ".local/share/ascendvox/cv2").resolve()
client = TTSClient("http://127.0.0.1:8787", token_file=state / "token")
output = state / f"refund-{uuid4().hex}.wav"
client.save_wav("Ama, your refund is GH₵35.50.", output,
                voice="demo", mode="cross_lingual", text_language="en")
print(output)
PY
```

## Generate a batch without writing code

To turn a script into WAVs, open [START.html](START.html) locally. Choose **Offline batch**, then **Paste text**. Each nonblank line creates one clip using your recording. Save `orders.jsonl`, copy it to the indicated path on the server, then run the generated command. Open `index.html` in the output directory to hear the clips and check failed lines. To measure your own workload first, choose **Measure on this card** and **Sample my offline order**. For a small job, skip measurement to avoid extra startup time. For existing order files that use the same voices, enter one path per line. The engine loads once. Filter the result by order number.

## Operate and recover

- For live text, try **Live text** in `START.html`. For complete messages with streamed audio, choose **Measure on this card** with a registered recording and an idle card. See [how measurement works](OPERATIONS.md#measure-and-launch-in-one-command).
- Start with **standard** (10 steps). For a local pronunciation dictionary or a measured configuration, see [Operating the kit](OPERATIONS.md#replay-a-measured-configuration). On Ascend, compare `--preset quality` (10 steps with graphs), `--preset balanced` (6 fitted steps) and `--preset fast` (4 multistep solver steps) on the same scripts and voice. For concurrent clients also try `--preset throughput` (8 slots, 4 steps and fused BF16 decode). For the faster presets, listen closely to names, amounts and pauses on your own calls.
- If **startup fails**, check the first error, device access, card mapping and model path. If the port is busy, use `--port 8788` and update both URLs. For HTTP 401, reconnect using the active instance’s token file.
- For **permission or lock errors**, use a separate `--state` directory per instance outside the kit, owned by the service account (mode `0700`, token `0600`).
- To **upgrade**, stop with Ctrl+C. Keep the previous kit, image, model and state. Try the new kit separately with a fresh `--state`, an explicit `--model` and `--once`. To roll back, restart the previous kit with its original command and credentials.

## 中文快速启动

如果收到 **install-cv2.sh**，先按独立的校验清单确认脚本，把套件和独立模型的 tar 文件按原名放在脚本旁。准备 Bash、GNU tar 和 GNU coreutils。已有 CANN 的 ARM64 机器可用下列命令直接安装并启动。复制归档后为安装预留 5 GiB。目标目录必须是新目录。

```bash
bash install-cv2.sh --into "$HOME/cv2" --card 0 --reference "$HOME/approved.wav"
```

下次启动用 `bash "$HOME/cv2/launch.sh" --card 0 --reference "$HOME/approved.wav"`。已有自定义模型时，两次均加 `--model /模型目录`。离线 Docker 安装请备好配套镜像归档并加 `--backend docker`。已安装后在 `"$HOME/cv2/AscendVox-CosyVoice2"` 目录执行后续工具命令。固定电话菜单可用[听审与导出](OPERATIONS.md#review-and-export-telephone-prompts)选择已核听的录音。下方介绍手动安装流程。

可在本地浏览器打开 [START.html](START.html)，切换到中文，选择环境并复制启动命令。也可直接按以下步骤部署。

批量合成可在本地打开 [START.html](START.html)，选择“离线批量生成 WAV 和报告”和“粘贴文本”。每个非空行使用你的参考录音合成一条语音。保存 `orders.jsonl`，复制到服务器上填写的文件路径，再执行生成的命令。打开输出目录的 `index.html` 可试听并筛选失败行。若要实测后再选配置，选择“本卡实测”和“从本次离线订单抽样”。小订单建议跳过寻优，节省启动时间。 已有多份订单且共用音色时，每行填写一个文件路径。模型只加载一次，结果按订单序号筛选。

1. 用发布方另行提供的 SHA-256 核对压缩包，解压到新目录，在 `start.sh` 所在目录操作。完整 ARM64 包内含 `host/bin/python3.11`，无需另装 Python 或 pip。未带 `host/` 的包需自备 Python 3.11。准备 Linux ARM64、Bash、GNU coreutils、允许执行程序和建立硬链接的文件系统、一张空闲 910B3，以及兼容 CANN 8.5.1 的驱动。**用同一个有设备与 Docker 权限的账户准备和启动**，确保能读取 `libascend_hal.so`。不要临时用 `sudo` 切换账户。将经授权的 3–10 秒清晰单声道录音放在包外 `~/approved.wav`，建议 16 或 24 kHz。也可在本机打开 [VOICE.html](VOICE.html)，录制或剪选音频，核听后保存到部署账户主目录。
2. 可先用 `bash start.sh --backend native --card 0 --diagnose` 检查本机启动条件。也可带上本地模型和参考音路径。它不会启动服务、联网下载或调用设备。请独立确认卡号和空闲状态。已有 CANN 的主机首次联网启动用下面的命令。已配好完整推理环境的容器可将 `native` 改为 `installed`。Docker 宿主机可换为 `docker` 并使用物理卡号，首次构建需要能取得指定 CANN 基础镜像。模型预留至少 3 GiB，依赖预留 1 GiB。已有模型时用 `--model 目录` 替换 `--download`。

```bash
bash start.sh --backend native --card 0 --download \
  --reference "$HOME/approved.wav"
```

3. 离线部署可直接校验独立的 CosyVoice2-0.5B 模型包，与套件解压到同一父目录。进入套件目录执行 **Start offline** 第一段命令。如果没有模型包，按该节的后两段命令先下载、再复制并复验。离线使用 Docker 时，将配套的 `ascendvox-cosyvoice2-arm64.tar` 放入 `image/`，无需解包。已配置 CANN 可用 `native` 安装随包依赖，无需 pip。已有完整推理环境可选 `installed` 或 `cpu`。尚未接卡的 ARM64 主机可用 `--backend arm-cpu` 和标准预设做功能检查，速度较慢。本机 NPU 使用逻辑卡号。若已将整个镜像目录单独存放，可指定 `--image /srv/ascendvox/image`。
4. 看到 **First reply** 后播放提示路径下的 WAV。保持终端运行，在部署机打开 [Studio](http://127.0.0.1:8787/studio)，从受保护的令牌文件复制内容并连接。选择 **demo**、**Cross-lingual**，点 **Nigeria** 或 **Ghana** 自动设置读法。点 **Check reading** 查看分句后生成语音，核听人名、金额和收付款方向。在同一账户的第二个终端按 **Save a second WAV** 示例用 `bash start.sh --client` 免安装生成 WAV。Python 接入见 **Call from Python**。上线前请当地听者确认发音和电话效果。
5. 服务器上没有参考音时，把上面命令的 `--reference "$HOME/approved.wav"` 换成 `--cosyvoice-api`，省略 `--once` 和 `--first-request`。服务就绪后连接 Studio，选 **Reference WAV**。选 **Zero-shot** 时逐字填写参考音内容。选 **Voice conversion** 时分别选择源语音和目标音色。请先取得录音使用授权。可以先在浏览器本地试听，点击生成或转换才会发送文件，本次录音不会加入声线列表。
6. 边写边播按同时通话的峰值选择。两路、四路、六路可分别试用 `--preset duplex-2`、`--preset duplex-4` 和 `--preset duplex-6`，八路用 `--preset duplex`。首段越短，播放缓冲余量越少。请结合实际输入节奏和网络核对断音。完整文本输入后流式返回音频，可在 `START.html` 选择“本卡实测”，使用已授权录音和空闲卡，先试八条加纳和尼日利亚业务句或本地请求文件。
7. 如需指定首句，使用 `--first-request` 和一份与业务 API 格式一致的本机 JSON 文件，参见 [首次业务合成](OPERATIONS.md#start-with-your-own-first-sentence)。默认十步。昇腾可选 `--preset quality` 十步图、`--preset balanced` 六步拟合图或 `--preset fast` 四步多步法图。并发业务可试 `--preset throughput` 八路、BF16 融合解码、四步求解。减少步数后请用同一音色和脚本核听专名、金额及停顿。按 Ctrl+C 停止。升级时保留旧包和原状态目录，用独立 `--state` 加 `--once` 试跑新版。回滚时重新执行旧版原命令。
