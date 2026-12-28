# Try CosyVoice 2 without a recording · 免录音试用

For internal technical evaluation with the RC2 kit and the matching official CosyVoice2-0.5B model. You can verify installation, listen to a greeting and try a short call menu before collecting a recording. Use an approved local voice for production.

本包供内部技术验证，配套 RC2 和同版官方模型。无需提供客户录音即可检查安装、收听欢迎语和试听电话菜单。正式业务请换用已获授权并通过当地核听的音色。

## First run · 首次部署

In a new private directory on Linux ARM64, place the verified trial archive, `install-cv2.sh`, RC2 kit tar and model tar together. Activate CANN in this terminal and replace 0 with a free, assigned device index. Use a fresh installation path. For system requirements, see the RC2 quickstart.

在 Linux ARM64 的新私有目录放好核验过的试用包、安装脚本、RC2 套件和离线模型。先在本终端启用 CANN，再把 0 换成分配到的空闲设备编号。安装路径必须是新目录。运行环境条件见 RC2 手册。

```bash
umask 077
tar -xf AscendVox-SFT-Trial.tar
bash CV2-Speakers/start.sh ./install-cv2.sh --into "$HOME/cv2" --card 0
```

**Already installed?** Extract the trial archive once. Start or restart an existing RC2 installation with this command. If your installation path differs, replace `$HOME/cv2` in every command.

**已装好 RC2** 只需解包试用包一次。按下方命令启动或重启。若安装目录不同，请在各条命令中替换 `$HOME/cv2`。

```bash
bash CV2-Speakers/start.sh "$HOME/cv2/launch.sh" --card 0
```

## Listen · 收听

At **First reply**, play the indicated WAV. Expect “Welcome. Your voice service is ready.” Leave the service running. Connect to [Studio](http://127.0.0.1:8787/studio) on the host using the private token file as described in the kit. Select **Fine-tuned (SFT)** and **英文女**. Choose **English** for number reading. The English voices are general examples. Check local names, accents, currencies and telephone audio with local listeners.

看到 **First reply** 后播放所示 WAV，确认英文欢迎语。保留服务终端，按套件说明在主机上连接 [Studio](http://127.0.0.1:8787/studio)。选择 **Fine-tuned (SFT)** 和 **英文女**，数字处理选择 **English**。英文示例未针对当地口音专门训练。姓名、口音、货币和电话音质需当地听众复核。

| Studio voice ID | Language |
| --- | --- |
| 英文女 · 英文男 | English |
| 中文女 · 中文男 | Mandarin |
| 粤语女 | Cantonese |
| 日语男 | Japanese |
| 韩语女 | Korean |

In a second terminal in the same directory, run the following to save a WAV or build a private, offline menu review page. Use a fresh output filename each time. For a custom service port or state directory, pass `--port` and `--token-file` as described in the kit.

另开终端，在相同目录运行下面的命令，保存 WAV 或生成离线听审页面。每次使用新文件名。如果更改了服务端口或状态目录，按套件说明指定 `--port` 和 `--token-file`。

```bash
printf '%s\n' 'Ama, your refund is GH₵35.50.' |
  bash "$HOME/cv2/launch.sh" --client --voice 英文女 --mode sft \
    --text-language en --seed 1111 --output "$HOME/refund.wav"
bash "$HOME/cv2/launch.sh" --evaluate prompts --port 8787 \
  --requests CV2-Speakers/menu.jsonl --output "$HOME/menu.html"
```

Stop the service with Ctrl+C. To switch to a local, authorised recording, follow the RC2 guide and start `launch.sh` directly with `--reference`. These seven embeddings support SFT only. Keep the extracted folder for repeat trials.

按 Ctrl+C 停止服务。改用授权录音时，按 RC2 手册直接给 `launch.sh` 传入 `--reference`。以上七个预设向量仅用于 SFT。后续试用需要保留解包目录。

## Source · 来源

AscendVox converted the seven published speaker embeddings from [FunAudioLLM CosyVoice-300M-SFT](https://huggingface.co/FunAudioLLM/CosyVoice-300M-SFT/tree/fbb71de2afe387ed854eebd80b9f3d078c6b9869) into one model-bound safetensors file. The only source for the vectors is `spk2info.pt`. The model card lists Apache 2.0 and includes a disclaimer about academic demonstrations. Both the original card and the license are included. Verify speaker rights before any further use.

向量只来自上述固定版本的 `spk2info.pt`。AscendVox 将七个预设向量转为绑定目标模型的 safetensors 格式。随附原始模型卡与 Apache 2.0 许可。模型卡同时注明学术演示用途。其他用途需独立核实音色授权。
