# 组件与兼容矩阵

[English](components.md) · [独立与联合构建](python-builds.zh-CN.md) · [首次推理](start.zh-CN.md) · [发布与回滚](maintenance.md)

## 每个虚拟环境选一种形态

| 发布目录 | 安装内容 | 用途 |
| --- | --- | --- |
| `standalone/FAMILY/` | 含一个模型及所需库的 `ascendvox` 整包 | 单模型直接部署 |
| `components/` | 核心、模型组件及共享库，各自独立发行 | 分别安装、删除或升级模型 |
| `bundle/` | 含指定组合的单个 `ascendvox` 包 | 固定组合统一交付 |

三种方式都使用 `import ascendvox` 和 `ascendvox` 命令。整包、联合包与核心占用同一发行名。只把一种形态交给 pip，不要在同一环境混装或改名。以下安装直接使用构建出的发行目录，无需 PyPI 上存在本项目。

## 版本关系

下表对应当前源码构建。dev2 下载包仍含 `ascendvox-whisper` 0.1.0.dev3。安装时以包内的 `compatibility.json` 为准。

| 发行名 | 版本 | 依赖的项目组件 |
| --- | --- | --- |
| `ascendvox` | 0.1.0.dev2 | 核心、注册和 CLI |
| `ascendvox-whisper` | 0.1.0.dev4 | 核心 |
| `ascendvox-cosyvoice2` | 0.1.0.dev4 | 核心 |
| `ascendvox-parakeet` | 0.1.0.dev8 | 核心、FastConformer、transducer |
| `ascendvox-nemotron` | 0.1.0.dev8 | 核心、FastConformer、transducer |
| `ascendvox-canary` | 0.1.0.dev8 | 核心、FastConformer |
| `ascendvox-fastconformer` | 0.1.0.dev8 | 共享编码器实现 |
| `ascendvox-transducer` | 0.1.0.dev4 | 共享解码器实现 |

组件元数据用 `===` 约束核心和所需共享库的精确版本。共享库不自行注册模型或提供 CLI。每次发布生成的 `compatibility.json` 列出版本、依赖、扩展、文件名和摘要，`constraints.txt` 适用于拆分组件。各自产生的源码包含标准项目元数据。仓库的 PEP 517 后端负责按选择构建。

## 校验和增删

`REL` 指向候选目录，`LEDGER` 取自独立可信渠道，是 `SHA256SUMS` 文件本身的 SHA256。下列操作适用于完整候选。子集在校验时也要提供构建时的 `--models` 或 `--component`。任何一步失败都应停止。

```bash
printf '%s  %s\n' "$LEDGER" "$REL/SHA256SUMS" | sha256sum --check --strict -
(cd "$REL" && sha256sum --check --strict --quiet SHA256SUMS)
python3.12 -IBS tools/release_sdk.py --verify "$REL"
```

保持已核验目录只读。下例先装 Parakeet 和 Canary，删除 Parakeet 及没有其他使用者的 transducer，再按当前清单恢复全部代码。只有明确不再有依赖方时才可删除共享库。

```bash
export WORK="$(mktemp -d)"
python3.12 -m venv "$WORK/env"
. "$WORK/env/bin/activate"
cd "$WORK"
python -Im pip install --no-index --only-binary=:all: --find-links "$REL/components" \
  -c "$REL/constraints.txt" ascendvox-parakeet===0.1.0.dev8 ascendvox-canary===0.1.0.dev8
python -Im pip check
ascendvox models
python -Im pip uninstall -y ascendvox-parakeet
python -Im pip uninstall -y ascendvox-transducer
python -Im pip check
python -IBc 'from ascendvox.registry import verify_installation; print(verify_installation())'
python -Im pip install --no-index --only-binary=:all: --find-links "$REL/components" \
  --require-hashes -r "$REL/locks/components.lock"
python -Im pip check
ascendvox models
```

最后一条安装命令恢复本版所有模型的代码，不安装张量框架。完整卸载时依次删除模型、空闲库、核心。请勿手工删除共享包目录。

## 真实推理环境

| 项目 | Linux x86-64 CPU | Linux ARM64 昇腾 |
| --- | --- | --- |
| Python | CPython 3.12 | CPython 3.11 |
| Whisper | torch 2.9.0+cpu | torch 与 torch-npu 2.9.0 |
| CosyVoice 2 | torch 与 torchaudio 2.7.1+cpu | torch、torchaudio 及 torch-npu 2.9.0 |
| Parakeet、Nemotron Speech、Canary | torch 2.7.1+cpu | torch 与 torch-npu 2.9.0 |
| 主机 | CPU 开发及验证 | 910B3，CANN 8.5.1 和匹配驱动 |

按[安装步骤](installation.zh-CN.md)拉取锁定的依赖。模型组件提供 `[cpu]` 与 `[ascend]`，整包或联合包提供 `[FAMILY-cpu]` 与 `[FAMILY-ascend]`，同时保留 `[FAMILY]` 兼容用法。CPU 专用 wheel 和昇腾的 wheel 不可替换。

Whisper CPU 和使用 2.7.1 的模型必须分开运行。多模型需要兼容的栈，将所有选中的锁文件合并交给同一次 pip 解析，随后逐个验证。注册可见仅说明代码已装入。升级时先保留旧环境、旧清单和配置，以新环境完成真实请求后再切流。见[回滚](maintenance.md#rollback)。
