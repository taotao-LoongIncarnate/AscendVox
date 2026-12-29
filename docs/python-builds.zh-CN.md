# 按模型构建、安装和验收 Python 包

[直接安装发行组件](components.zh-CN.md) · [组装候选目录](maintenance.md#build-a-candidate) · [昇腾与 CPU 依赖锁](installation.zh-CN.md)

[English](python-builds.md) · [统一 SDK](sdk.md) · [模型与权重](compatibility.md) · [原生部署](rebuild.md)

所有安装方式都使用 `import ascendvox`、`python -m ascendvox` 和 `ascendvox` 命令。推理模型、权重、服务和昇腾运行环境分别准备。

| 交付目标 | 传给 Python 构建器的参数 | 安装结果 |
| --- | --- | --- |
| 只用 Whisper 识别 | `-Cmodels=whisper` | 一份含公共 SDK 的识别包 |
| 只用 CosyVoice 2 合成 | `-Cmodels=cosyvoice2` | 一份含公共 SDK 的合成包 |
| 录音识别、原生流式和翻译 | `-Cmodels=parakeet,nemotron,canary` | 一个联合包，每个共用库只放一份 |
| 识别与合成一起部署 | `-Cmodels=whisper,cosyvoice2` | 一个联合包，也是本版省略参数时的默认组合 |
| 单独升级某个模型 | `-Ccomponent=模型名` | 一个有独立版本的模型组件，依赖对应版本的公共组件 |
| 单独交付公共功能 | `-Ccomponent=core` | SDK、CLI 和空的模型列表 |
| 单独交付共享算法 | `-Ccomponent=fastconformer` 或 `-Ccomponent=transducer` | 依赖公共组件，无新命令或模型注册项 |

一次选一种构建方式。使用英文逗号列出完整的模型集合。单模型包和联合包都以 `ascendvox` 为发行名，在一个环境中选择其中一个。若模型有各自的升级节奏，把公共组件和各模型组件安装到同一环境。请为这两种安装方式分别建立环境，避免覆盖彼此的文件。

**未选中的模型可以没有源码。** 如果明确选择的模型缺文件、摘要不符、依赖的共享库缺失，或者公共文件校验失败，构建会报错。默认组合也遵循这条规则。接入新模型不会改变现有默认组合。

## 构建一个可直接安装的包

以下命令从可信源码根目录开始，在 Linux 上使用 Python 3.11 或 3.12。把输出放到源码树外。离线环境可通过受信任的本地 wheel 目录预装构建工具。

```bash
OUT="$(mktemp -d)"
python3.12 -m venv "$OUT/builder"
PY="$OUT/builder/bin/python"
"$PY" -m pip install build==1.2.2.post1 hatchling==1.27.0
MODELS=whisper
"$PY" -B -m build --no-isolation -Cmodels="$MODELS" -o "$OUT/dist" .
python3.12 -IBS tools/check_dist.py --models "$MODELS" "$OUT/dist"
```

把 `MODELS` 换成所需组合即可。每次使用新的输出目录。所得 wheel 和源码包都固定了组件选择。使用已校验的源码包再构建时无需重复指定模型，也不能改成另一组模型。联合包的版本带有本地标识，适合按文件安装。独立版本的组件更适合按包名升级。

只复制这次构建所需的源码时，可先取得文件清单。保留相对路径和文件内容。

```bash
python3.12 -IBS tools/check_dist.py --models "$MODELS" --inputs > "$OUT/paths"
mkdir "$OUT/source"
tar -cf - -T "$OUT/paths" | tar -xf - -C "$OUT/source"
```

安装下例中的 wheel 即可查看模型和使用本地服务客户端。要在本机运行推理，先按对应模型的入门页选择 PyTorch 和硬件环境，再给 wheel 路径附加 `[whisper]` 等扩展依赖。构建参数选择源码，方括号选择运行依赖。请在源码目录以外验证实际安装。

```bash
python3.12 -m venv "$OUT/app"
BIN="$OUT/app/bin"
"$BIN/python" -m pip install --no-index "$OUT/dist/"*.whl
(
  cd "$OUT"
  "$BIN/python" -m pip check
  "$BIN/ascendvox" models
  "$BIN/python" -IB - <<'PY'
import ascendvox as av
print(av.list_models())
PY
)
```

## 独立发布模型组件

| 模型 | 安装所需组件 |
| --- | --- |
| Whisper | `core whisper` |
| CosyVoice 2 | `core cosyvoice2` |
| Parakeet | `core fastconformer transducer parakeet` |
| Nemotron Speech | `core fastconformer transducer nemotron` |
| Canary | `core fastconformer canary` |

若只需构建一个组件，使用 `"$PY" -B -m build --no-isolation -Ccomponent=whisper -o "$OUT/whisper" .`。要一次生成并验证模型组件及其全部内部依赖，使用下面的命令。只有验收通过的任务才会保留交付目录。

```bash
"$PY" -B tools/sdk_jobs.py --component parakeet --output "$OUT/parakeet"
JOB="$OUT/parakeet/001-component"
python3.12 -IBS tools/sdk_jobs.py --component parakeet --verify "$JOB"
python3.12 -m venv "$OUT/separate"
"$OUT/separate/bin/python" -m pip install --no-index "$JOB/dist/"*/*.whl
"$OUT/separate/bin/python" -m pip check
```

跨主机交接时复制整个 `$JOB` 目录。验收方在相同版本的可信源码上执行 `--verify`，只需要 Python 标准库。模型组件与所需共享库的版本和清单必须匹配。更新后重启应用并检查 `ascendvox doctor --files`。该命令还会检查推理依赖，如果没有可用的推理引擎会返回非零状态。卸载模型后，保留其他模型还在使用的共享库。

## 让每个模型独立验收

```bash
ALL=whisper,cosyvoice2,parakeet,nemotron,canary
python3.12 -IBS tools/sdk_jobs.py --models "$ALL" --plan
"$PY" -B tools/sdk_jobs.py --models "$ALL" --output "$OUT/jobs"
```

任务表可交给不同的 CI 工作进程。每项使用 `tools/check_sdk_builds.py` 和该行指定的 `--models` 或 `--component`。关闭同批任务的失败取消。上例第二条命令在本机逐项运行，失败时继续检查其余任务，最终返回非零状态。查看 `summary.json` 中的 `passed` 和 `directory`。只有选中失败模型的交付需要等待修复。联合包按原模型列表验收，不能静默删去其中的模型。

```bash
"$PY" -B tools/check_sdk_builds.py
"$PY" -B tools/check_sdk_builds.py --models whisper,cosyvoice2 --matrix
"$PY" -B tools/check_sdk_builds.py --all-combinations > "$OUT/releases.json"
```

依次检查默认组合、指定组合及组件、完整集成矩阵。五个模型对应 31 种非空组合和 8 个组件。完整矩阵用于集成回归，单个模型发版只运行对应任务即可。把可信的历史构建报告传给 `--previous`，可以拒绝同名归档的内容变化。随包摘要可发现内容变化，确认来源仍须从可信渠道核对。

在已装好模型及其推理依赖的环境中，运行 `"$APP_PY" -IB tools/check_models.py whisper --installed` 验证安装后的代码。`APP_PY` 为该环境解释器的绝对路径。联合安装时对每个模型分别执行。详情见[隔离模型测试](python-builds.md#test-an-installed-model-without-a-source-checkout)。跳过的用例和 CPU 测试不能证明昇腾设备上的精度或性能。

用 `"$PY" -IB tests/test_sdk_isolation.py parakeet` 检查故障隔离，可把最后一个参数换成任何已接入的模型。测试只复制所选源码与构建工具，再放入一份损坏的模型描述文件。公共组件、所选模型组件和单模型包必须能在独立目录复验，涉及损坏模型的三个任务必须报错且不留下交付物。测试还会拒绝错交的包和篡改后重算摘要的归档。完整检出时，`"$PY" -B tools/check_research.py --sdk-builds` 会对默认列表中的第一个模型执行这项测试，并运行集成矩阵。

新增模型时按[适配器约定](adapters.md)登记任务和执行路径，独立维护清单、版本、运行依赖与第三方声明。共用算法只指定一个组件持有，模型继续自行选择专属算子、图、缓存和调优策略。参阅[新模型接入步骤](python-builds.md#add-a-family)。
