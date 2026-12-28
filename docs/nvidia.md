# 原版 faster-whisper CUDA 对照准备与复核

目标是让两端按同一份冻结计划独立跑完，再用原始记录同时复核质量、耗时和整机成本。这里提供的是可执行的准备步骤。本版本的原版依赖在 CPU 上核对过版本和依赖关系。真实 CUDA 运行、整卡独占、生产容量和实际价格仍需现场证据。

## 先准备独立的原版环境

从与 NPU 应用同版本的完整构建树根目录执行。保留 `tools/`、`app/`、`deployment/nvidia/` 和 `tools/whisper_eval/paired_quality.py`。每端可以使用不同本地路径。评测输出都放在构建树外的全新私有目录，命令不会启动模型下载。原版解释器和 AscendVox 解释器须隔离，避免导入同名兼容模块。

[原版清单](../deployment/nvidia/upstream-linux-py312.in)适用于 Linux x86_64、CPython 3.12。它固定了 faster-whisper、CTranslate2、tokenizers、PyAV、NumPy、ONNX Runtime 及其 Python 依赖。原版推理端无需安装 PyTorch 或昇腾运行库。转换和冻结计划另用[准备环境](whisper-bench.md#准备环境)。GPU 主机须另外提供兼容驱动、CUDA 12 的 cuBLAS 和 cuBLASLt、cuDNN 9 等动态库。记录实际基础镜像摘要或系统包清单。Python 轮子锁不覆盖这些系统库。以下流程只需在可信制备机填充一次轮子目录。

在同平台制备机提供已批准来源的 wheel。受限网络可以直接接收已经核准的完整目录。若获准访问内部包仓库，也可在制备机执行第一条下载命令。不要把认证信息写入脚本或日志。

```bash
umask 077
B=tools/whisper_bench.py
N=tools/nvidia_preflight.py
APP="$PWD/app"
P=/private/paired-01
W=/private/upstream-wheels
# 仅用于能访问已授权包仓库的制备机。已具备固定 wheel 时跳过。
python3.12 -m pip download --only-binary=:all: --dest "$W" -r deployment/nvidia/upstream-linux-py312.in

python3.12 -IBS "$N" wheels --wheels "$W" --output "$P/lock"
```

`wheels` 仅读取本地文件，要求每个固定版本恰好一个 wheel。它核对文件名、目标平台、发行元数据、RECORD、包内摘要和 ELF 架构，并输出 `requirements.lock` 与 `SHA256SUMS`。自建清单无法认证来源。用独立可信的发布摘要核对制备材料，保留经核准的锁摘要。目标主机接收轮子和清单，在独立环境离线安装。下例的两个摘要来自可信渠道。

```bash
set -euo pipefail
umask 077
printf '%s  %s\n' "$TRUSTED_LOCK" "$P/lock/requirements.lock" \
  "$TRUSTED_INVENTORY" "$P/lock/SHA256SUMS" | sha256sum -c -
(cd "$W" && sha256sum -c "$P/lock/SHA256SUMS")
python3.12 -m venv "$P/upstream"
FW="$P/upstream/bin/python"
"$FW" -IB -m pip --isolated --disable-pip-version-check install --no-index \
  --find-links "$W" --only-binary=:all: --require-hashes -r "$P/lock/requirements.lock"
"$FW" -IB -m pip --isolated --disable-pip-version-check check
"$FW" -IBS "$N" stack --output "$P/python-inventory"
```

默认 `stack` 只核对 Python 发行版本、主包路径和关键文件的安装 RECORD。它不会主动加载推理后端或查询 GPU。输出 `metadata_only` 即使退出 0，也没有证明设备可用。请用可信的新环境，旧解释器的启动脚本可能执行额外代码。

在已授权的独占设备环境中只暴露一张目标卡，再选择设备查询。预检进程可初始化 CUDA 驱动，读取驱动 API、设备名称、显存总量、计算能力、CTranslate2 支持的计算类型和库版本。它不创建模型、不执行推理、不改可见设备列表。禁止将此查询当作推理成功证据。

```bash
"$FW" -IBS "$N" stack --cuda --compute-type float16 --output "$P/cuda-inventory"
```

若出现 `missing_package` 或 `wrong_package_version`，查看 `components` 并核对 wheel 目录。若出现 `cuda_libraries_unavailable`，核查动态库版本和加载目录。若出现 `single_cuda_device_unconfirmed`，核查目标卡可见性、驱动和 CTranslate2。预检记录无法证明物理分区、MPS、功耗和其他任务的影响。另行保留分配记录。切勿把完整主机环境、账号、账单和原始回执贴到公开日志。

## 在推理前核对计划

先在准备机完成[转换及留出集冻结](whisper-bench.md#nvidia-与昇腾的同批对照)。保存冻结命令返回的 `plan_id` 作为 `PLAN_ID`，通过独立可信渠道交给两端。CUDA 端只需要 CT2 完整目录、计划和音频清单及对应 WAV。标注只留在准备和复核机。下例用 `M` 指向按原顺序排列的清单，`P/ct` 应同时包含 `lineage.json` 和 `model/`。

```bash
"$FW" -IBS "$N" plan --expect-id "$PLAN_ID" --plan "$P/held-plan" \
  --converted "$P/ct" --manifest "$M" --output "$P/plan-check"
```

命令核对冻结 ID、留出集声明、双边绝对与增量上限、原版特征填充、CT2 字节和逐条 PCM。它不替代注册张量或标签复验。单次在线计划不得充当严格网格。线上预检将 `--plan "$P/held-plan"` 换成 `--sweep "$P/grid"`，用冻结的 `sweep_id` 作为 `--expect-id`。此时还核对全部档位和各次到达日程。每档至少两个不同种子，每次至少 1800 秒。

新建贪心 SDK 计划时建议使用 [`--decode-steps 224`](whisper-bench.md#对齐两个引擎的解码步数)。在本版原始引擎组合上，统一 Python 参数可能让较长的输出提前到达原版 CTranslate2 的搜索上限。复核双方任务是否按预期结束，并记录 `generation_budget`。这项设置针对 SDK 调用，既有计划保留其原有参数。

## 两端独立执行

保持相同计算类型、工作实例数和 CPU 线程请求。部署方式按实填写。下例假设两个原生环境，`AV` 指向 AscendVox 的 Python，`REG` 指向对应完整注册目录。请在各自机器运行相应一条，保留退出码、完整输出目录和失败记录。两端对同一模型、清单和计划的本地路径可以不同。

```bash
# 原版 CUDA
"$FW" -IB "$B" --app "$APP" run --provider faster-whisper --device cuda \
  --deployment native --compute-type float16 --cpu-threads 4 --workers 1 \
  --manifest "$M" --plan "$P/held-plan" --model "$P/ct" --output "$P/cuda"

# AscendVox NPU
"$AV" -IB "$B" --app "$APP" run --provider ascendvox --device npu \
  --deployment native --compute-type float16 --cpu-threads 4 --workers 1 \
  --manifest "$M" --plan "$P/held-plan" --model "$REG" --output "$P/npu"
```

## 在无卡机器从两份原始记录复核

使用本地已安装 tokenizers 0.22.2 的独立复核环境。设 `L` 为冻结时的原始标注。完整保留两侧 `request.json`、`receipt.json`、`completed.json`、逐单记录及相关目录。预检摘要、汇总图表或自报设备名称都不能替代实测原始文件。复核不同版本的存档时，另传 `--recorded-tools` 指向实测版本的 `tools/whisper_eval`，只读取文件摘要。

```bash
"$AV" -IB "$N" --app "$APP" review --expect-id "$PLAN_ID" --plan "$P/held-plan" \
  --converted "$P/ct" --manifest "$M" --references "$L" --registered "$REG" \
  --baseline "$P/cuda" --candidate "$P/npu" --quality-draws 10000 --quality-seed 1217 \
  --output "$P/offline-audit"
```

`review` 先重查输入，再调用原有双端比较程序，核对实际设备回执、模型绑定、CT2 张量、词元回译、逐条错误及质量门槛。完整报告见 `paired/comparison.json`。默认独立复算配对计数，`--quality-draws` 大于 0 时还输出配对重采样。点估计通过不代表置信区间足够，需查看 `quality_confidence` 和采样分组。这里只复核离线订单，在线结果请按[双端网格](whisper-bench.md#短句在线筛选)复核。

## 价格依据

复制[空白模板](../deployment/nvidia/price-template.json)到私有目录，按同一计价日期、币种和整机口径填写真实条件。日期使用 `YYYY-MM-DD`，币种为三位大写代码。部署类型取对应回执中的 `native`、`container` 或 `passthrough`。每端填写每整机小时单价、最低计费秒数和向上取整单位秒数。建议另存含税情况、区域、主机规格、折扣、闲置、最低消费和附加费用口径。

- 假设单价保留 `source=scenario`，两边的 `evidence_sha256` 都留空值 `null`。
- 报价或账单使用 `source=quote` 或 `source=invoice`，分别填写两份原件的 SHA256。在上面的 `review` 命令追加 `--price-evidence "$CUDA_PROOF" "$NPU_PROOF"`。工具只在本机核对文件内容摘要，不复制原件，也无法判断原件真伪。
- 两类都追加 `--prices "$PRICE_FILE" --prices-sha256 "$APPROVED_PRICE_SHA"`，使用经确认的价格记录摘要和全新的输出目录。保留原件及价格记录供私有复核。逐任务配对成本按两端在相同定稿位置均达标的有效音频计算。未覆盖的运营开支不在估算中。
- 需要比较异精度或不同并行配置时，另开一次复核，提供价格记录及 `--host-economics`。该结果标记为探索性整机场景，不提供速度比值。

各命令在 `summary.json` 中记录本次执行的范围及结论。退出 0 表示所选检查完成，1 表示材料、运行条件或回执无效，2 表示软件或设备检查未通过、原始对照不合格或命令参数错误。以该次完整报告为准，不使用中断后留存的部分文件。所有命令均不授予生产许可。
