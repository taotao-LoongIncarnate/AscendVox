# CosyVoice 2 私有声线包

同一台机器多次启动、多个离线任务或多台同版本推理实例可以共用一次提取的提示特征。先在 CPU 把获准使用的声线清单转换为独立的 `.safetensors` 文件，后续进程直接注册包中的全部声线。读取声线包无需再次访问提示录音和转写。推理仍需完整本地模型、词表和匹配的软件环境。

**声线包和原始录音按同一级别保护。** 文件内含可恢复的声线 ID、提示文字词元、语音词元、梅尔谱及说话人向量。即使没有原始波形和转写字符串，持有者也可能还原内容或复刻音色。仅在授权用途、设备、人员和期限内使用。建议使用加密存储和私有只读挂载。不要放入源码、模型目录、镜像层、工单、日志或公开缓存。授权撤销后停止相应实例，处理包及其备份，使用剩余获准声线重新制包并启动新进程。

## 一次制包

从源码根目录或已装配运行包的 `app` 目录执行。准备已安装[本地推理依赖](cosyvoice2.md)的 CPU Python 环境、可信的 `MODEL` 目录，以及仓库和模型之外的私有 `WORK` 目录。Linux 文件系统需要支持硬链接。将清单放在 `$WORK/source/voices.json`，录音也放在该目录或其子目录。示例只说明结构，请用已授权的录音、实际说出的文本和不含身份信息的声线代号替换。

```json
{
  "demo": {"prompt_text": "愿你今天一切顺利。", "prompt_wav": "prompt.wav"},
  "second": {"prompt_text": "", "prompt_wav": "other.wav"}
}
```

```bash
umask 077
mkdir -m 700 "$WORK/ready"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -I -B tools/cv2_voices.py --model-dir "$MODEL" \
    --voices "$WORK/source/voices.json" --output "$WORK/ready/voices.safetensors"
```

工具检查本地模型、词表和已固定摘要的 ONNX 前端，只启动 CPU 文本分词与声学特征提取。使用与 [SDK](cosyvoice2.md) 注册一致的提示文本规范化规则。自有前端按模型检查流程提供独立核实的 `--campplus-sha256` 和 `--speech-tokenizer-sha256`，仅使用可信来源。模型不需要可写权限。

制包命令默认使用一个 PyTorch CPU 线程。与直接注册音频做精确对照时，将 `--threads N` 设为原进程的 `torch.get_num_threads()` 值（1 至 64），固定 PyTorch 版本、主机指令集和重采样库。线程数可能影响 Mel 计算中的浮点舍入。独立制包和不同推理路径的 PCM 可能存在微小数值差异。

声线包还绑定文本前端版本。升级包含验证码、电话号码或交易编号新规则的前端后，从授权的原始清单和音频重新制包。保留旧包供旧实例回滚。不同提取线程数可能使声学特征末位变化，做新旧版本复测时须固定提取线程数。

成功时终端只输出格式版本、模型 ID、声线数量、文件大小和整包 `sha256`。通过独立的受保护记录保留该摘要，部署时将原值赋给 `VOICE_SHA256`。摘要是 64 位小写十六进制。仅从待验证文件现场计算摘要无法证明来源。目标文件必须新建，默认权限为 0600，不覆盖已有结果。更新时用新目录或新文件名，完整验证后再切换实例。

### 材料限制

- 清单采用 UTF-8 JSON 对象，最大 1 MiB，每包 1 至 128 条。每条只能有 `prompt_text` 和 `prompt_wav` 两个字段。声线代号为 1 至 256 个可打印字符，不能全为空白。重复键、Unicode NFC 规范化后的重复名称均拒绝。
- 建议使用清晰自然、无背景音乐的 3 至 10 秒参考音。支持前端可读取的本地音频，推荐标准 WAV。单文件最大 64 MiB，0.1 至 30 秒，16 至 192 kHz，最多 8 声道。非常用采样率请先转为 16 或 24 kHz。路径相对清单目录，也可用该目录内绝对路径。
- 提示文本最长 4,096 字符，规范化后最多 1,024 个文本词元。零样本合成需要与录音严格对应的非空提示文字。只有参考音时可填空字符串，用于跨语种或指令合成。制包不会把普通录音变成训练得到的 SFT 说话人。
- 输入输出都应使用普通本地路径，不包含 `..` 分量、冒号、反斜线、符号链接或多硬链接的输入文件。所有材料放在仓库外。包还须位于模型目录外，文件名以 `.safetensors` 结尾。加载时不能开放组和其他用户权限，可用 0400 或 0600。只把 `ready` 目录交给授权的推理实例，原清单和音频另行保管。

## 在推理进程加载

引擎加载时仍检验完整模型及 ONNX 文件。用声线包或 SFT 表的已有声线合成时，不创建 CPU 声学前端会话。首次直接注册录音、转换源音频或使用调优器评分时才重新校验前端文件并打开会话。请保留只读的完整原模型及依赖。这部分初始化耗时在首次调用中单列，适合在服务就绪前完成。

命令行的 `speak`、`batch`、`serve` 及 `tools/cv2_tune.py` 均支持 `--voice-pack PATH` 和可选的 `--voice-pack-sha256 HEX`。与 `--voices` 互斥。同一部署只选择一种注册方式。生产环境建议始终指定独立确认的摘要。下面给出 CPU 单句示例。

```bash
python -B -m sdk.cosyvoice2 speak --model-dir "$MODEL" --device cpu \
  --voice-pack "$WORK/ready/voices.safetensors" --voice-pack-sha256 "$VOICE_SHA256" \
  --voice demo --text "请确认明天下午的安排。" --output "$WORK/result.wav"
```

Python 进程可直接使用 `model.load_voice_pack(path, *, sha256=None)`。先验证整包，再一次性加入当前实例。返回新增声线数。包中任意一个 ID 已注册时整包拒绝，原注册表不受影响。模型自带的 SFT 表也占用 ID。

```python
from pathlib import Path
from sdk import open_cosyvoice2

def load_for_service(model_dir, voice_dir, expected_sha256):
    model = open_cosyvoice2(model_dir, device="cpu")
    try:
        count = model.load_voice_pack(
            Path(voice_dir) / "voices.safetensors", sha256=expected_sha256
        )
        return model, count
    except Exception:
        model.close()
        raise
```

调用者在服务结束时执行 `model.close()`。若已经在某个实例注册过声线，可直接从该实例导出，无需回到原始录音。

```python
from pathlib import Path

def export_selected(model, target_dir):
    return model.save_voice_pack(
        Path(target_dir) / "voices.safetensors", names=["demo", "second"]
    )
```

`model.save_voice_pack(path, names=None)` 返回整包 SHA-256。省略 `names` 表示当前全部已注册声线，也可能包括模型内置的 SFT 声线。传入名称列表时必须非空、不重复且全部已注册。准备在同一模型的新实例加载时，建议只导出新注册的授权声线，避免内置声线重名。导出不会改写模型的 `spk2info.pt`。

[Docker 部署](../deployment/cosyvoice2/README.md#一键启动)将独立的 `ready` 目录作为声线目录只读挂载。该目录必须在 `voices.safetensors` 和 `voices.json` 中二选一。使用包时在启动命令的 `--` 分隔符之后追加 `--voice-pack-sha256 "$VOICE_SHA256"`。确保运行用户可读私有文件。不要为解决权限问题向所有用户开放读取。

## 文件检查与更新

| 检查 | 失败时处理 |
| --- | --- |
| 完整模型身份 | 使用与制包相同的 `model_id`。权重、量化格式、前端文件、配置、词表或内置说话人表改变时，按新模型重新制包 |
| 前端版本 | 绑定 `frontend.py`、`text.py` 和 `reading.py` 的文件内容和提示特征接口版本。代码变化后重新制包。跨机器复制时独立核对依赖和发行版本 |
| 文件与结构 | 整包上限 64 MiB，头部上限 256 KiB。读取同一份稳定的本地字节，检查元数据、行数、类型、形状、偏移、缺项、未知字段、重名、截断和内部内容摘要。遇到损坏从可信副本恢复或重新生成 |
| 提示特征 | 每行包含 UTF-8 名称字节、文本与语音的 int32 词元、FP32 梅尔谱和 192 维说话人向量。语音词元最多 750 个，每个对应 2 帧 80 维梅尔谱。检查词元范围、有限值及非零向量。仅嵌入的 SFT 声线要求文本和语音词元均为空 |
| 可信来源 | 外部 SHA-256 不符时拒绝加载。包内摘要可发现意外损坏，不能认证发送方。整个声线包读写使用 safetensors，不执行 pickle 或模型目录中的代码 |

## 离线复核

```bash
python -I -B -S tests/test_cv2_voices.py
python -I -B tests/test_cv2_voices.py
python -I -B tests/test_cv2_voices.py --stage "$STAGE"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -I -B tests/test_cv2_voices.py --model-dir "$MODEL" --voices "$WORK/source/voices.json"
```

第一条只用标准库核对清单、路径和文件限制。第二条用合成张量验证序列化、注册冲突和损坏拒绝。第三条对复建包根目录下的 `app` 模块和工具运行相同检查。最后一条使用本地授权录音在独立临时目录内提取特征、导入并复写，比较整包字节。可同时指定 `--stage`。把临时目录放在有权限保护的本地磁盘上。上述检查只覆盖特征注册和存储，正式交付前仍需在目标设备验证推理及[盲听质量](cosyvoice2-listening.md)。

## 流式声学前缀缓存（试验）

一段提示音会在多个请求的每一跳反复参与 Flow 求解。对常用声线可显式缓存已完全确定的连续分块。以下示例仅用于带语音提示的授权声线。在模型空闲、接收请求之前建立缓存。

```python
from sdk import open_cosyvoice2

with open_cosyvoice2(model_dir, device="cpu", flow_prompt_frames=150) as model:
    model.load_voice_pack(pack, sha256=expected_sha256)
    size = model.cache_flow_prompts("demo")
    for audio in model.synthesize("Please call tomorrow.", mode="cross_lingual",
                                  voice="demo", stream=True):
        play(audio)
    print(size, model.execution_counts()["flow_prompt"])
    model.cache_flow_prompts()
```

`size` 只统计驻留表字节，执行计数的键为复用帧数和实际批宽。调用时一次传入所有常用声线，省略名称时清空。缓存只在进程内生效，不写入声线包，也不保留生成文本或生成音频。更换模型、精度、步数或权重时重新创建实例。CLI 的 `serve` 和部署脚本可加 `--flow-prompt-frames 150 --cache-voice demo`，多个声线重复指定 `--cache-voice`。不能与已保存的调优方案或一键优化包叠加。

- 默认关闭。官方模型每块 50 帧，150 帧要求提示至少 78 个语音词元，含 3 个前瞻。仅含说话人嵌入的声线无法使用。启用声学图时帧数需小于最大档位，另需为各个可用规格分配后缀图和工作空间。
- 6 步、150 帧时每个声线约需 99.2 MiB FP32 或 49.6 MiB FP16，步数增加时占用成比例增长。额外计算与图空间需要实测。
- 当一组中有终包、未缓存声线或请求超出图档位时，使用原完整求解。只在整个分组都是可复用的中间包时命中。浮点计算形状变化可影响音频采样点。
- [前缀复用说明](engineering-notes.md#cosyvoice-graphs)显示 CPU 首跳求解缩短，910B3 单行未见稳定收益。在昇腾部署建议保留默认设置。
