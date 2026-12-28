# 获取和核验官方 CosyVoice 2 模型

[下载工具](../tools/cv2_fetch.py)只获取一套已固定版本的公开推理文件。无需 Hugging Face 或 ModelScope 账户，无需安装模型框架。工具不读取模型中的可执行代码。使用自有微调权重、量化模型或已登记声线的目录时，请走[本地导入](cosyvoice2-import.md)。

## 从联网机准备文件

使用 Linux 和 Python 3.11 以上版本，选择仓库外、仅部署人员可写的父目录。请预留至少 3 GiB 可用空间。首次下载指定尚不存在的模型目录，工具会自行创建。下载可在 x86_64 联网机完成，再将核验后的目录原样交给离线 ARM64 设备。

```bash
mkdir -p /srv/models
MODEL=/srv/models/CosyVoice2-0.5B
python3 -I -B -S tools/cv2_fetch.py fetch --model-dir "$MODEL"
python3 -I -B -S tools/cv2_fetch.py verify --model-dir "$MODEL"
```

以上命令从源码根目录执行。若使用装配后包含下载工具的运行包，请从其 `app/` 目录执行。先通过可信渠道确认工具或运行包来源。模型目录以权限 0700 创建，文件为 0600，将其交给目标服务账户时请确保该账户能读取。推理时可只读挂载。

### 选择公开源

| 参数 | 行为 |
| --- | --- |
| `--source huggingface` | 默认使用 [FunAudioLLM/CosyVoice2-0.5B](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/eec1ae6c79877dbd9379285cf8789c9e0879293d) 的固定提交 |
| `--source modelscope` | 只从 [iic/CosyVoice2-0.5B](https://modelscope.cn/models/iic/CosyVoice2-0.5B) 的提交 `6e3aa301f53582fa2de88625f89a29cb80d0fba1` 获取网络文件。该源缺少根目录的空对象 `config.json`，工具写入精确的两字节 `{}` 并同样核对官方摘要 |
| `--source auto` | 首次尝试 Hugging Face，失败后切换到 ModelScope。同一次下载中后续文件优先沿用最近成功的来源，仍可切回。两端使用同一张长度和 SHA-256 清单 |

```bash
python3 -I -B -S tools/cv2_fetch.py fetch --source auto --model-dir "$MODEL" \
  --timeout 120 --retries 2
```

`--timeout` 是每次网络操作的超时秒数，范围 1 至 600。`--retries` 是首次尝试后的额外轮数，范围 0 至 5，默认 2。仅支持固定的 HTTPS 地址和受限的官方重定向，不接受用户提供的下载链接、访问令牌或替代摘要。工具不保存或打印带签名的临时地址。启用代理时使用 Python 标准 HTTPS 代理机制。受限网络可选择单一公开源，或在另一台获准联网的主机上完成下载。

### 断点续传与失败处理

1. 进度和错误摘要写到标准错误。意外断开、超时或按下 Ctrl+C 后，可对同一路径重跑 `fetch`。进度保存在同级目录 `.CosyVoice2-0.5B.cv2-download/`，其中名称随实际目标名变化。请不要在此目录另放文件或改名。
2. 已完整且通过 SHA-256 的文件会复用。部分文件按字节位置重新请求。服务器忽略 Range 并返回合法完整响应时从头读取该文件。摘要不符、响应范围错误或内容不完整不会发布到最终目录。
3. 同一目录同时只允许一个写入者。工具先检查剩余空间并预留 16 MiB，完成后重读全部文件核对长度和 SHA-256，用 Linux `renameat2(RENAME_NOREPLACE)` 一次性发布。父目录须存在，路径中不得包含符号链接或 `..`。使用支持目录锁和原子重命名的文件系统，运行库需要提供 `renameat2`，例如 glibc 2.28 及以上。
4. 目标已存在时，只执行本地核验。即使目标为空、已损坏或多出其他版本文件也不会覆盖。请改用新目标名，或由目录所有者核对原有内容。出现权限或锁错误时，检查目录归属以及同一下载是否仍在运行。
5. 成功时退出码为 0，标准输出为 JSON。核验或网络失败返回 1，参数错误返回 2，主动中断返回 130。不会自动删除他人文件或改动全局安装。

## 离线复验

`verify` 不创建文件或发起网络请求。对照下表确认模型身份。请在联网机和离线设备上各核验一次。使用独立的、受信任的工具副本复验可以发现传输中的修改。

| 字段 | 预期值 |
| --- | --- |
| `model_id` | `cv2-69953e5dfbdd4a2f7057bfc5ecf6e45ebc3647c93c1068b99a9d98823b0cec5c` |
| `revision` | `eec1ae6c79877dbd9379285cf8789c9e0879293d` |
| `files` | 13 |
| `bytes` | 3,085,857,547 |
| `action` | 新发布为 `published`，只核验为 `verified` |

清单包括三份张量检查点、两份 ONNX 前端、主配置和识别官方版本所需的七份配置与词表文件。省略 BlankEN 初始化模型、批量分词图、TensorRT 图、演示素材和训练文件。不下载声线，使用前需自行准备已获授权的提示录音与对应文字。

已存在的目录可以额外带有与该官方提交逐字节一致的 `README.md`。工具不会下载它或将其计入 13 份推理文件。其他额外文件、符号链接、硬链接和设备文件会被拒绝。对已添加 `spk2info.pt` 或包含自定义内容的模型，请使用 [SDK 导入检查](cosyvoice2-import.md)。

完成离线安装后，在推理环境执行以下命令，核对模型结构与权重数值。文件完整性检查不能代替语音合成和设备验收。

```bash
python3 -B -m sdk.cosyvoice2 inspect --model-dir "$MODEL" --analyze
```

接下来可按[使用与迁移说明](cosyvoice2.md)注册声线、生成第一条音频。部署前请核实模型及相关材料的使用与分发许可。

## 开发复核

```bash
python3 -I -B -S tests/test_cv2_fetch.py
python3 -I -B -S tests/test_cv2_fetch.py --stage /srv/out/cv2
```

单元测试仅使用临时合成文件和模拟 HTTP 响应，独立核对固定清单能否计算出 SDK 的官方模型身份。

2026-12-26 的联网复核分别从空目录使用 Hugging Face 和 ModelScope 准备模型，两份目录均通过离线校验，SDK 均识别为上表版本。用 Hugging Face 下载的测试副本模拟三份配置缺失和 `llm.pt` 尾部 1 MiB 缺失，改用 ModelScope 恢复后身份保持一致。两个源也都通过了 `campplus.onnx` 末尾 1 MiB 的 HTTP 206 续传检查。使用装配后的 Python 代码在 CPU 上运行 `inspect --analyze`，ModelScope 副本的三个组件合计 639,174,467 个独立 FP32 参数。
