# AscendVox · CosyVoice 2 · Online setup

[中文](#在线安装) · [Local command builder](START.html) · [Prepare a recording](VOICE.html) · [Operations and tuning](OPERATIONS.md)

Use Linux ARM64 with glibc 2.28+, Bash, working HTTPS certificates and an executable private filesystem with hard links. Allow 6 GiB of free space for the model, downloaded wheels, installed dependencies and working files. The distributed online archive supplies Python 3.11. Activate CANN 8.5.1 and confirm your assigned 910B3 is idle. Use its **logical** index. No system Python installation or Docker is needed.

Check the archive against the SHA-256 supplied separately. Extract in an empty directory with `tar -xf`. Run the following beside `start.sh`. To start with **Studio** and pick your WAV in the browser, run `bash start.sh --card 0 --cosyvoice-api`. Connect using the private token file shown in the terminal. Select **Reference WAV**, choose a recording and **Cross-lingual**, then select **Generate**. No recording is needed on the server at startup.

In Studio, select **Nigeria** or **Ghana** to choose an example with the local date convention. Select **Check reading** before generating audio to see exactly how the model splits the script and expands the prices. The check sends only the script and the reading convention to your service.

For an automatic first reply, save 3–10 seconds of clear, authorised speech at 16 or 24 kHz in `~/approved.wav` first.

```bash
sha256sum --quiet -c SHA256SUMS &&
bash start.sh --card 0 --reference "$HOME/approved.wav"
```

The launcher verifies the official CosyVoice2-0.5B snapshot and pinned ARM64 downloads, installs them privately, then saves a real 24 kHz WAV. Open the printed loopback Studio address on the host. Stop with Ctrl+C. Keep the same account and private state directory for subsequent runs. Recordings and text stay local.

- Add `--first-request examples/ng.json` for a naira refund or `--first-request examples/gh.json` for a cedi refund. Add `--once` to stop after the WAV. Use `--transcript-file "$HOME/approved.txt"` with the exact reference transcript for zero-shot speech.
- To fit settings to local traffic, run on an idle card with `--reference AUDIO --tune-for west-africa --once` or replace `west-africa` with a streaming JSONL file. This measures approximate candidates and starts the selected plan. Keep the printed report path and digest for reuse. See [Operations](OPERATIONS.md#measure-and-launch-in-one-command).
- On Ascend, compare the 10-step default against `--preset quality` (10 steps with graphs), `--preset balanced` (6 fitted steps) or `--preset fast` (4 multistep solver steps). For concurrent requests, try `--preset throughput` (8 slots, fused BF16 decode, 4 solver steps). Check names, amounts and pauses with a local listener before choosing.
- To download ahead of time, run `bash start.sh --prepare-only`. To use a model you already own, add `--model /absolute/path/to/model` on each run. This skips the official download. The local model should contain cosyvoice2.yaml. See the operations guide for import and calibration.
- Model sources default to Hugging Face then ModelScope. The default wheel search starts with PyPI, then uses Huawei Cloud and Tsinghua mirrors. Select `--source modelscope` to use ModelScope and the Chinese wheel mirrors. Override separately with `--wheel-source pypi`, `china` or `auto`.
- If a transfer fails, rerun the same command. Completed wheels and resumable model data remain in `~/.local/share/ascendvox/cv2` or your chosen `--state`. With no internet, supply both `--model DIR` and `--wheel-dir DIR`. The latter must contain the exact ARM64 wheel set listed in `runtime/wheels.sha256`. Use the full kit for Docker.
- Run `bash start.sh --diagnose` for a local check. For upstream-compatible requests and in-memory reference uploads, launch with `--cosyvoice-api` and see [the client guide](client/README.md).
- To test long leading silences, try `--trim-leading-ms 750` without a saved optimization. This caps how much initial quiet audio can be removed. Listen for soft consonants and measure stalls and time to first sound. The default is off.
- For frequent reference uploads on Ascend, try `--cosyvoice-api --npu-prompts`. This keeps the official speech tokenizer and CAMPPlus speaker encoder on the device in FP32. A trusted custom speaker encoder stays on the CPU. Omit `--npu-prompts` with CPU, a different speech tokenizer or a saved optimization plan.

To turn a script into WAVs, open [START.html](START.html) locally. Choose **Offline batch**, then **Paste text**. Each nonblank line creates one clip using your recording. Save `orders.jsonl`, copy it to the indicated path on the server, then run the generated command. Open `index.html` in the output directory to hear the clips and check failed lines. To measure your own workload first, choose **Measure on this card** and **Sample my offline order**. For a small job, skip measurement to avoid extra startup time. For existing order files that use the same voices, enter one path per line. The engine loads once. Filter the result by order number.

## 在线安装

打开 Studio 后选择 **Nigeria** 或 **Ghana**，示例会自动设置当地读法。点 **Check reading** 可检查分句、词典替换和金额展开。此时只向本服务提交正文和读法选项。

在 Linux ARM64 上激活 CANN 8.5.1，确认有空闲 910B3，按分配填写逻辑卡号。需要 glibc 2.28 及以上、Bash、有效 HTTPS 根证书和支持执行及硬链接的私有目录。建议留出 6 GiB。发布包自带 Python 3.11，依赖仅安装到当前用户的私有目录。

核对发布方另行给出的 SHA-256，用 `tar -xf` 解压到空目录。如果只在浏览器选录音，在 `start.sh` 所在目录运行 `bash start.sh --card 0 --source modelscope --cosyvoice-api`。用终端提示的私有令牌文件连接 Studio，选择参考录音和跨语言模式，点击生成。启动前无需把录音放到服务器。

要在启动时自动保存首句，先把 3 至 10 秒清晰、已获授权的 16 或 24 kHz 人声保存为 `~/approved.wav`，在 `start.sh` 所在目录运行以下命令。

```bash
sha256sum --quiet -c SHA256SUMS &&
bash start.sh --card 0 --source modelscope --reference "$HOME/approved.wav"
```

启动器校验官方 CosyVoice2-0.5B 和固定版本的依赖，保存首句 24 kHz WAV。在部署机上打开终端显示的本地 Studio 地址，按 Ctrl+C 停止。录音和文本留在本机。后续使用同一账号和工作目录。

批量合成可在本地打开 [START.html](START.html)，选择“离线批量生成 WAV 和报告”和“粘贴文本”。每个非空行使用你的参考录音合成一条语音。保存 `orders.jsonl`，复制到服务器上填写的文件路径，再执行生成的命令。打开输出目录的 `index.html` 可试听并筛选失败行。若要实测后再选配置，选择“本卡实测”和“从本次离线订单抽样”。小订单建议跳过寻优，节省启动时间。 已有多份订单且共用音色时，每行填写一个文件路径。模型只加载一次，结果按订单序号筛选。

- 加 `--first-request examples/ng.json` 或 `--first-request examples/gh.json` 试听尼日利亚或加纳退款播报。加 `--once` 生成首句即退出。零样本复刻需提供与录音一致的 UTF-8 文本文件 `--transcript-file "$HOME/approved.txt"`。
- 空闲卡上可用 `--reference AUDIO --tune-for west-africa --once` 实测选配置并保存首句。内置八条尼日利亚与加纳英语业务句，也可换成流式请求 JSONL。搜索会比较近似方案，按输出的目录和摘要复用。详见[操作说明](OPERATIONS.md#measure-and-launch-in-one-command)。
- 默认十步。昇腾可选 `--preset quality` 十步图、`--preset balanced` 六步拟合或 `--preset fast` 四步多步法。并发业务可另试 `--preset throughput`，八路、BF16 融合解码、四步求解。请当地听者用同一声线和脚本核听专名、金额及停顿。
- 仅准备模型和依赖可运行 `bash start.sh --source modelscope --prepare-only`。自备模型每次加 `--model /绝对路径/模型目录`，跳过官方模型下载。目录应包含 cosyvoice2.yaml。导入和校准见操作指南。
- 指定 `--source modelscope` 时，模型使用魔搭，依赖使用华为云和清华镜像。省略时优先使用 Hugging Face 和 PyPI，可单独用 `--wheel-source pypi`、`china` 或 `auto` 指定依赖源。
- 中断后重跑原命令，复用已完成的依赖包和可续传的模型数据。默认目录为 `~/.local/share/ascendvox/cv2`，可用 `--state` 指定。离线时同时提供 `--model DIR` 和 `--wheel-dir DIR`，后者须包含 `runtime/wheels.sha256` 所列的完整且唯一一组依赖。Docker 部署请使用完整版。
- `bash start.sh --diagnose` 仅检查本机。需要原版表单接口及随请求上传参考录音时，启动加 `--cosyvoice-api`，见[客户端指南](client/README.md)。
- 开头静音较长时，可在未加载寻优结果的服务上试用 `--trim-leading-ms 750`。该值限定每句最多移除的前导低能量时长，默认关闭。需对照首个有效声音的播放时间、卡顿和轻声起音。
- 频繁上传参考音时，可在昇腾上试用 `--cosyvoice-api --npu-prompts`，将官方 FP32 语音分词器和 CAMPPlus 声纹编码器常驻设备。已核准的自定义声纹编码器仍在 CPU 上运行。使用 CPU、其他语音分词器或已保存的寻优方案时，省略 `--npu-prompts`。

## Deployment without internet access on the NPU host / 昇腾主机断网部署

Use the **same kit** on both machines. On a connected Linux computer with Python 3.11+ (x86_64 works), run the following from the verified kit. Use an empty, private directory outside the kit on a filesystem supporting hard links. Allow 4 GiB there. This step only downloads and checks the official snapshot and ARM64 wheels. It does not install anything or run a model. Rerun it after an interrupted transfer.

在两台机器使用**同一份套件**。在可联网、有 Python 3.11 及以上版本的 Linux 电脑上解包并核对摘要，x86_64 也可。准备套件之外、支持硬链接、有 4 GiB 空间的私有目录，在套件下执行下方命令。仅下载并校验固定版本的官方模型与 ARM64 依赖，无需安装软件或占用昇腾设备。中断后可重跑。

```bash
umask 077
bash start.sh --prepare-assets "$HOME/cv2-assets"
```

After the 44 wheels and 13 model files pass verification, transfer the whole `cv2-assets` directory and the original kit archive through your approved channel. Keep both private and observe model and dependency licences. Copy only the assets, never your running service's state directory. On the ARM64 host, check the kit archive digest, extract into a new directory, and run the following there. Select the assigned logical card. Use an authorised recording on that host.

看到 44 个依赖和 13 个模型文件校验通过后，按许可经获批渠道转移整个 `cv2-assets` 目录和原始套件归档。不要复制既有服务的状态目录。目标机用独立目录解压已核对摘要的套件。激活 CANN，将卡号改成分配的逻辑编号，使用目标机上的授权录音。

```bash
set -e
umask 077
sha256sum --quiet -c SHA256SUMS
parts="$HOME/cv2-assets"
bash start.sh --verify-assets "$parts"
bash start.sh --local-assets "$parts" --card 0 --reference "$HOME/approved.wav" --once
```

`--verify-assets` reads all 57 files locally. Use it again after moving or updating assets. `--local-assets` selects the native backend, official model directory and local wheels. It does not repeat the entire model check before every launch. To keep Studio running remove `--once`. For custom weights use the regular `--model DIR --wheel-dir DIR` path.

`--verify-assets` 在本地逐个核对 57 个文件，转移或更新后需重新校验。`--local-assets` 固定选择原生后端、本地依赖和官方模型路径，每次启动省去整套模型复验。去掉 `--once` 可保留 Studio 服务。使用自有权重请走常规 `--model DIR --wheel-dir DIR` 路径。
