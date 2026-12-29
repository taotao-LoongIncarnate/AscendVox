# AscendVox CosyVoice 2 运行包

适用 Linux Arm64、Ascend 910B、兼容 CANN 8.5.1 的宿主驱动及 Python 3.11。服务使用独立的 CosyVoice 2 适配器。镜像基于 AscendHub 的 `8.5.1-910b-ubuntu22.04-py3.11`，按 digest 固定，使用 PyTorch、torch-npu、torchaudio 2.9.0。请先完成目标机的设备、模型和音质验收。回环测试和锁文件校验不能证明实际设备表现。

## 小包在线部署

已有 CANN 的 ARM64 主机可直接使用[在线版快速指南](ONLINE.md)。运行时与离线包共用代码、模型摘要和依赖锁。用户解压后在套件目录执行 `bash start.sh --source modelscope --reference "$HOME/approved.wav"`，默认走原生昇腾。音色须获授权。下载和安装均在服务账号的私有工作目录内完成，首次安装可通过 `--prepare-only` 单独进行。该版本不含 Docker 部署入口。

维护者先用不带依赖目录的 `package.py` 构建纯代码包，记录其输出摘要。使用[下载工具](../../tools/kit_python.py)取得两份固定 SHA256 的 ARM64 Python 归档。构建机需要 zstd，已有这两份归档时可使用 `--offline` 只做校验。以下命令均在仓库根目录执行，输出指向仓库外新路径。

```bash
CODE_SHA256="$(python3 -B -S deployment/cosyvoice2/package.py --output /srv/out/cv2-code)"
printf '%s\n' "$CODE_SHA256"
python3 -IBS tools/kit_python.py /srv/out/arm64-python
python3 -B -S deployment/cosyvoice2/kit.py --online \
  --package /srv/out/cv2-code --expect "$CODE_SHA256" \
  --python-archives /srv/out/arm64-python --output /srv/out/cv2-online.tar.xz
```

将第二条命令输出的归档 SHA-256 单独交给接收人。归档内 `START-HERE.md`、`START.html` 对应该安装模式。

## 直接使用预构建镜像

如果收到的目录包含 `image.json` 和 `ascendvox-cosyvoice2-arm64.tar`，请将发布方独立提供的目录摘要赋给 `RELEASE_SHA256`。在 Linux Arm64 目标机执行以下步骤。校验器使用 Python 标准库，加载过程无需联网。

```bash
python3 -I -B -S /srv/trusted/verify.py /srv/out/image --expect "$RELEASE_SHA256"
cd /srv/out/image
bash deploy.sh load
bash deploy.sh up /srv/tts/model /srv/tts/voices /srv/tts/secrets/token 0 8000
```

需要浏览器试听时，在上面 `up` 命令末尾添加 `-- --studio`，在部署机打开 `http://127.0.0.1:8000/studio`。静态页面无鉴权，默认关闭。声线和合成接口仍需要令牌。远程访问请使用己方 HTTPS 网关并关闭音频代理缓冲。

`load` 仅加载镜像并核对 Docker 返回的镜像 ID、操作系统与架构。`up` 也会在镜像缺失时自动加载。挂载说明见下文。预构建镜像使用已验证的目标平台 wheel 文件生成，交付前还需在真实目标主机验证驱动、模型加载和音频输出。单独查看清单或执行 CPU 模拟均不能替代此步骤。

## 在源码工作区外装配

从仓库根目录执行以下任一命令。输出须为新目录，建议使用专用构建账户。默认只装配代码和锁文件，适合自备 Python 环境的用户。打包过程不加载模型，也不安装目标架构的轮子。

```bash
CODE_SHA256="$(python3 -B -S deployment/cosyvoice2/package.py --output /srv/out/cv2-code)"
printf '%s\n' "$CODE_SHA256"
python3 -B -S deployment/cosyvoice2/package.py --output /srv/out/cv2 --wheelhouse /srv/arm64-cp311
python3 -B -S deployment/cosyvoice2/package.py --output /srv/out/cv2-online --download
```

- Docker 构建需完整轮子。可重复 `--wheelhouse` 指定缓存，只有显式使用 `--download` 才从 PyPI 补缺。同名文件摘要不匹配会立即失败。
- 运行模块由 `deployment/layout.json`、`app/SHA256SUMS` 和装配白名单共同限定，校验仓库已登记的总清单摘要后逐项复核。仅带入核心组件、CosyVoice 2、相关 SDK、服务、离线、评测和转换入口。模型、声线、令牌、历史推理包、研究材料和测试数据留在包外。
- 公共依赖取自 `deployment/image/wheels.in`、`dependencies.json`、`requirements.lock` 的一致子集，新增依赖锁为 `extra-wheels.sha256`。包内 `wheels.sha256` 和 `requirements.lock` 保存完整目标依赖。只接受匹配架构和 CPython 3.11 的 wheel，包括兼容的稳定 ABI 和纯 Python 包。

装配成功打印 `SHA256SUMS` 的 SHA-256。通过可信渠道单独传递这串发布摘要，接收方先用**可信副本**中的校验器比对。若仅运行包内校验器且没有外部摘要，只能发现文件变化，无法证明来源。保持包目录只读，所有命令的输入输出均使用包外绝对路径。

```bash
python3 -I -B -S /srv/trusted/verify.py /srv/out/cv2 --expect "$RELEASE_SHA256" --wheels
cd /srv/out/cv2
bash deploy.sh verify
bash deploy.sh local --help
```

### 跨架构组装 OCI 归档

以下方案可以在 x86_64 构建机执行。需要 Python 3.11 以上及 `packaging`，无需 Docker 服务、特权模式或 ARM 指令模拟。准备完整轮子包后，在仓库根目录运行下列命令。首次通过 HTTPS 取得固定摘要的公开 CANN 镜像，建议为专用工作目录预留 7 GB，另为运行包预留约 250 MB。

```bash
python3 -B deployment/cosyvoice2/oci.py build --work /srv/out/build-arm64 \
  --package /srv/out/cv2 --expect "$RELEASE_SHA256"
```

如已有 Whisper `tools/build_release.py --image` 使用的完整 CANN 缓存，可在全新工作目录构建时追加 `--base-cache /srv/cache/cann`。这里的路径对应 Whisper 的 `--cache`，按 SHA-256 命名存放镜像配置与六个压缩层。此模式只读本地缓存，逐项检查长度和摘要。缺项、符号链接或损坏均会终止构建，整个过程不访问镜像仓库。运行依赖和模型清单仍按各自版本独立核验。不可与 `--replace` 合用。

成功后只分发 `/srv/out/build-arm64/image/` 及独立的目录摘要。将新打印的摘要记为 `IMAGE_RELEASE_SHA256`。用下列命令检查 Docker 与 OCI 两份索引、配置、所有压缩层摘要及解压后各层的 diff ID。命令只读取归档。

```bash
python3 -B -S deployment/cosyvoice2/oci.py verify /srv/out/build-arm64/image \
  --expect "$IMAGE_RELEASE_SHA256"
```

生成器验证 wheel 的 CPython、架构、依赖关系、RECORD 与 ELF，将 Python 包直接写入独立依赖层，并将应用和启动清单放入末层。它不执行目标 wheel，也不生成 pip 的命令行包装器。应用入口是 `python3.11 -m sdk.cosyvoice2`。此路线与 Dockerfile 共用基础镜像、轮子锁、启动脚本和运行模块。两者的分层与镜像 ID 不同。

基础层下载中断可在同一工作目录重试。如需迭代，用新目录重新装配轮子包，取得新的 `NEXT_PACKAGE_SHA256`。下列操作会**替换指定摘要的本地构建产物**，只用于专用工作目录，勿对已分发目录执行。运行期间不要同时读取或部署这份产物。

```bash
python3 -B deployment/cosyvoice2/oci.py build --work /srv/out/build-arm64 \
  --package /srv/out/cv2-next --expect "$NEXT_PACKAGE_SHA256" \
  --replace "$IMAGE_RELEASE_SHA256"
```

替换前核对旧发布摘要和基础层内容，仅重写基础层后的数据。普通校验错误会回滚。断电或进程被强杀时可能留有 `previous.tail`，此时应保留现场并使用新工作目录重新装配。

## 同镜像寻优

完成运行包验证并准备模型和输入之后，可用 `bash deploy.sh optimize` 在与服务相同的镜像中校准和实测。见[输入与输出说明](../../docs/cosyvoice2-optimize.md#同镜像测量和启动)。测量容器禁用网络，不使用服务令牌。选中配置、独立验证质量并核对外部摘要后，用 `bash deploy.sh up` 并传入 `--optimization-sha256`。将第二个目录参数改为刚生成的 `optimized` 目录。引擎与声线由结果统一加载，勿再传手工配置。

## 一键启动

宿主机需有 Bash、Python 3、Docker 和运行目标设备的权限。准备三个独立的包外路径。

| 路径示例 | 内容 |
| --- | --- |
| `/srv/tts/model` | SDK 可识别的本地 CosyVoice 2 模型目录，包含已核验的前端 ONNX |
| `/srv/tts/voices` | 获准使用的参考音频以及 `voices.json`。每个音频路径相对于该目录 |
| `/srv/tts/secrets/token` | 非空可打印 ASCII Bearer 令牌文件，建议 0600。不在命令行传递令牌的值 |

例如将 `{"demo":{"prompt_text":"这是参考录音。","prompt_wav":"prompt.wav"}}` 写入 `voices.json`。录音及对应文本请自行替换。确认独占授权的物理卡号后执行，末两项依次为物理卡号与宿主端口，默认是 0 和 8000。

```bash
bash deploy.sh up /srv/tts/model /srv/tts/voices /srv/tts/secrets/token 0 8000
```

使用轮子包时，脚本复核完整包并构建镜像，首次构建需要已缓存或可拉取的固定 CANN 基础镜像。Docker 构建步骤使用 `--network=none`，pip 从本地轮子离线安装并逐项核验哈希。仅构建可用 `bash deploy.sh build`，输出包含本次镜像 ID。使用预构建镜像时，脚本自动选择加载路径。

如需传递推理配置，指定卡号和端口后用 `--` 分隔。以下命令在一张空闲卡上使用图模式。先在只读声线目录准备 `warmup.jsonl`，每行一个带有已注册声线和授权文本的完整 HTTP 合成请求。启动时先完成预热，随后才开放服务。首次编译可能耗时数十秒。请让编排系统为启动留出时间。省略 `--warmup-requests` 时首个客户请求需承担未预热的编译开销。

```bash
bash deploy.sh up /srv/tts/model /srv/tts/voices /srv/tts/secrets/token 0 8000 -- \
  --profile graph --flow-graph-frames 256 512 --concurrency 2 --max-batch 2 \
  --warmup-requests /voices/warmup.jsonl
```

启动参数仅允许指定推理、合成并发、排队、超时和预热选项。声学图 FP16、声学合批和运行时 W8A8 需另行做质量与性能对照。使用已测寻优计划时，可传递 `--tuning /voices/tuned.json --tuning-sha256` 和该计划的实际摘要，省略手写的引擎配置。注意容器和测量时的设备、依赖版本、CPU 可用核数及线程数必须匹配。

在独立的推理进程里可以追加 `--npu-base-format` 测试冷启动。此选项在任何模型加载之前配置 torch_npu，影响整个服务进程，重启不带该参数的服务即可取消。调优和部署的格式选项必须相同。若以手工参数试验连续合批，在 `--profile graph --max-batch 2` 或更大批宽时加 `--continuous`。详见[推理设置](../../docs/cosyvoice2.md)。

使用带有已核准训练音色表 `spk2info.pt` 的完整微调模型时，声线目录可以是空目录。SDK 从只读模型目录加载训练音色，客户端使用相应的声线名和 `sft` 模式。套件的 `bash start.sh --backend docker --model /srv/tts/model --model-speaker NAME` 会自动准备单独的临时挂载目录并试合成第一句话。

声线目录也可只放一个[预处理声线包](../../docs/cosyvoice2-voices.md) `voices.safetensors`，启动参数中加 `--voice-pack-sha256` 和通过独立渠道确认的实际摘要。常规启动时要求 `voices.json` 与 `voices.safetensors` 二选一。声音材料和预热文件均只读挂载。

脚本按 ID 启动前台容器，挂入指定卡、Ascend 管理设备和只读驱动目录，模型、声线和令牌也为只读挂载。容器使用调用者 UID、GID 与组权限。容器内使用逻辑 `npu:0`，上线前核对物理卡映射与驱动兼容性。容器内服务和寻优默认都使用四个 OpenMP、MKL 线程，OpenBLAS 单线程。CPU 配额或线程设置变化时重新测量。

HTTP 只发布到宿主 `127.0.0.1`，所有 API 要求 Bearer。显式启用 `--studio` 时，静态试听页面可匿名访问，合成与声线接口仍需鉴权。跨机接入需另配 TLS、鉴权和限流。以下示例在同机用 Python 检查就绪状态，不输出令牌。

```bash
python3 -I -B -S - <<'PY'
from pathlib import Path
from urllib.request import Request, urlopen
key = Path("/srv/tts/secrets/token").read_text("ascii").strip()
request = Request("http://127.0.0.1:8000/health", headers={"Authorization": "Bearer " + key})
with urlopen(request, timeout=5) as response:
    print(response.read().decode())
PY
```

查询 `GET /v1/voices` 确认声线 ID。向 `POST /v1/tts` 发送 UTF-8 JSON，例如 `{"voice":"demo","text":"欢迎使用语音合成。","stream":true}`。响应为 24 kHz 单声道 PCM16LE，必须收到分块结束标志才算完整。按 Ctrl-C 让服务停止接收请求并等待清理。驱动内同步调用不能强行中断。

## 本地使用与验证

`deploy.sh local` 使用当前主机的 Python 和已安装依赖，执行 `python3 -B -m sdk.cosyvoice2`。非 Arm64 主机请自备对应架构的 CPU 环境。以下命令中的订单文件每行一个请求，需显式填写布尔字段 `stream`，输出目录必须为新目录。

```bash
bash deploy.sh local inspect --model-dir /srv/tts/model
bash deploy.sh local batch --device cpu --model-dir /srv/tts/model \
  --voices /srv/tts/voices/voices.json --requests /srv/tts/orders.jsonl --output-dir /srv/tts/results
cd app
python3 -B tools/cv2_convert.py --help
python3 -B -m benchmarks.tts --help
python3 -B -m evaluation.tts_quality --help
```

源码回归使用 `python3 -B -S tests/test_cv2_package.py`。可另用 `python3 -B -S tests/test_cv2_http.py --stage /srv/out/cv2` 验证独立包的模拟回环服务。开源参考实现的许可见 `licenses/`。模型、CANN、第三方依赖和声线授权需另行核对。

## 发音与电话系统

- 客户词典以 `lexicon.json` 放入声线挂载目录，`optimize`、`up` 的选项中分别带 `--lexicon-sha256 "$LEXICON_SHA256"`。校准、寻优与运行应使用同一份经审核文件。优化输出不复制词典，使用输出目录作为新的声线目录时要自行放置同名文件。词典是 UTF-8 JSON 字典，如 `{"VoxBay":"Vox Bay"}`。
- 手机应用可用 `X-Audio-Format: opus` 获取 Ogg Opus，或直接调用 `client.save_opus`。见[低带宽传输](CLIENT.md#use-less-bandwidth-on-a-mobile-link)。
- `POST /v1/tts` 默认输出 24 kHz 单声道 PCM16LE。需要电话音频时可添加 `X-Audio-Format: mulaw` 或 `X-Audio-Format: alaw` 直接接收 8 kHz G.711 字节流。若要 8 kHz PCM16LE，使用 `X-Audio-Format: pcm_s16le`。转发服务应保留请求头、响应中的采样率及音频格式，不缓冲分块。
