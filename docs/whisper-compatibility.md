# Whisper 公共模型兼容矩阵

原有 34 个固定版本，完整注册 5 份，张量目录 17 份，CT2 前导 12 份。另列第 35 项 Axiveri/NaijaVox-2.0，完整注册 F16（en ha ig pcm yo）。此表记录本地导入检查进度，未测推理质量或设备性能。

每行链接指向清单固定的提交。短名称选择 CT2，使用 HF 权重时请传完整仓库名。这份清单每个版本只有一个权重文件。客户多分片导出的复核见[模型导入说明](whisper-import.md)。

- **完整注册**核对原始文件、结构、权重转换结果和已登记快照。精度标记指源文件存储类型。
- **张量目录**核对 safetensors 全部张量名称、精度、形状和偏移。数字为张量数。未读权重数据区。
- **CT2 前导**只读取 26 字节，确认二进制 v6、WhisperSpec 修订 3 及声明的变量数。未遍历实际张量，带 \* 的结构和 Mel 维度取自配对 HF 配置。
- **仅元数据**核对配置、词表、提示和对齐头。**仅清单**表示尚未检查该版本的任何输入文件。

结构按编码层数、解码层数和隐藏宽度列出。词元数包含控制词元和时间戳。语种数表示可构造的提示数量，具体训练范围和任务能力请核对模型卡，尤其是蒸馏模型。

| 仓库 | 短名称 | 编码 / 解码 · 宽度 | Mel | 词元 / 语种 | BPE 合并 | 对齐头 | 核验范围 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| [Systran/faster-distil-whisper-large-v2](https://huggingface.co/Systran/faster-distil-whisper-large-v2/tree/fe9b404fc56de3f7c38606ef9ba6fd83526d05e4) | distil-large-v2 | 32 / 2 · 1280\* | 80\* | 51865 / 99 | 49,999 | 原表 20 | CT2 前导 446 |
| [Systran/faster-distil-whisper-large-v3](https://huggingface.co/Systran/faster-distil-whisper-large-v3/tree/c3058b475261292e64a0412df1d2681c06260fab) | distil-large-v3 | 32 / 2 · 1280\* | 128\* | 51866 / 100 | 50,000 | 原表 20 | CT2 前导 446 |
| [Systran/faster-distil-whisper-medium.en](https://huggingface.co/Systran/faster-distil-whisper-medium.en/tree/80ddfce281f77766d8943d63109199fc8145dfa5) | distil-medium.en | 24 / 2 · 1024\* | 80\* | 51864 / 1 | 50,000 | 原表 16 | CT2 前导 350 |
| [Systran/faster-distil-whisper-small.en](https://huggingface.co/Systran/faster-distil-whisper-small.en/tree/ef77d90526ccd62cde3808ee70626a01e5cf83e4) | distil-small.en | 12 / 4 · 768 | 80 | 51864 / 1 | 50,000 | 原表 24 | 完整注册 F16 |
| [Systran/faster-whisper-base](https://huggingface.co/Systran/faster-whisper-base/tree/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66) | base | 6 / 6 · 512\* | 80\* | 51865 / 99 | 49,999 | 原表 8 | CT2 前导 212 |
| [Systran/faster-whisper-base.en](https://huggingface.co/Systran/faster-whisper-base.en/tree/3d3d5dee26484f91867d81cb899cfcf72b96be6c) | base.en | 6 / 6 · 512 | 80 | 51864 / 1 | 50,000 | 原表 5 | 完整注册 F16 |
| [Systran/faster-whisper-large-v1](https://huggingface.co/Systran/faster-whisper-large-v1/tree/b07c8d4be0be90092aa01a29c975077acb8d15c9) | large-v1 | 32 / 32 · 1280\* | 80\* | 51865 / 99 | 49,999 | 原表 9 | CT2 前导 1044 |
| [Systran/faster-whisper-large-v2](https://huggingface.co/Systran/faster-whisper-large-v2/tree/f0fe81560cb8b68660e564f55dd99207059c092e) | large-v2 | 32 / 32 · 1280\* | 80\* | 51865 / 99 | 49,999 | 原表 23 | CT2 前导 1044 |
| [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3/tree/edaa852ec7e145841d8ffdb056a99866b5f0a478) | large, large-v3 | 32 / 32 · 1280\* | 128\* | 51866 / 100 | 50,000 | 原表 10 | CT2 前导 1046 |
| [Systran/faster-whisper-medium](https://huggingface.co/Systran/faster-whisper-medium/tree/08e178d48790749d25932bbc082711ddcfdfbc4f) | medium | 24 / 24 · 1024\* | 80\* | 51865 / 99 | 49,999 | 原表 6 | CT2 前导 788 |
| [Systran/faster-whisper-medium.en](https://huggingface.co/Systran/faster-whisper-medium.en/tree/a29b04bd15381511a9af671baec01072039215e3) | medium.en | 24 / 24 · 1024\* | 80\* | 51864 / 1 | 50,000 | 原表 18 | CT2 前导 788 |
| [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120) | small | 12 / 12 · 768\* | 80\* | 51865 / 99 | 49,999 | 原表 10 | CT2 前导 404 |
| [Systran/faster-whisper-small.en](https://huggingface.co/Systran/faster-whisper-small.en/tree/d1d751a5f8271d482d14ca55d9e2deeebbae577f) | small.en | 12 / 12 · 768\* | 80\* | 51864 / 1 | 50,000 | 原表 19 | CT2 前导 404 |
| [Systran/faster-whisper-tiny](https://huggingface.co/Systran/faster-whisper-tiny/tree/d90ca5fe260221311c53c58e660288d3deb8d356) | tiny | 4 / 4 · 384 | 80 | 51865 / 99 | 49,999 | 原表 6 | 完整注册 F16 |
| [Systran/faster-whisper-tiny.en](https://huggingface.co/Systran/faster-whisper-tiny.en/tree/0d3d19a32d3338f10357c0889762bd8d64bbdeba) | tiny.en | 4 / 4 · 384 | 80 | 51864 / 1 | 50,000 | 原表 8 | 完整注册 F16 |
| [distil-whisper/distil-large-v2](https://huggingface.co/distil-whisper/distil-large-v2/tree/d40498c230e09709e98baad30dc0a6de44c67400) | – | 32 / 2 · 1280 | 80 | 51865 / 99 | 49,999 | 回退 20 | 张量目录 F16 × 539 |
| [distil-whisper/distil-large-v3](https://huggingface.co/distil-whisper/distil-large-v3/tree/8d451f7dd78e428d06b6b2f4ee2b2b43f24932f5) | – | 32 / 2 · 1280 | 128 | 51866 / 100 | 50,000 | 原表 20 | 张量目录 F16 × 539 |
| [distil-whisper/distil-large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5/tree/728a7691f3ff1d3d971528d3203a6e9559165d41) | – | 32 / 2 · 1280 | 128 | 51866 / 100 | 50,000 | 原表 20 | 张量目录 F32 × 539 |
| [distil-whisper/distil-large-v3.5-ct2](https://huggingface.co/distil-whisper/distil-large-v3.5-ct2/tree/9793ccc07920e0f830e1dba0343efcdf0ef8c903) | distil-large-v3.5 | 32 / 2 · 1280\* | 128\* | 51866 / 100 | 50,000 | 原表 20 | CT2 前导 446 |
| [distil-whisper/distil-medium.en](https://huggingface.co/distil-whisper/distil-medium.en/tree/6e61418885eaf4d5cc9f64e508e80ac5b4c052b7) | – | 24 / 2 · 1024 | 80 | 51864 / 1 | 50,000 | 回退 16 | 张量目录 F16 × 419 |
| [distil-whisper/distil-small.en](https://huggingface.co/distil-whisper/distil-small.en/tree/9e4a67ca4569c30be43a3fe7fba1621e504f0093) | – | 12 / 4 · 768 | 80 | 51864 / 1 | 50,000 | 替换 24 | 张量目录 F16 × 287 |
| [mobiuslabsgmbh/faster-whisper-large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo/tree/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf) | large-v3-turbo, turbo | 32 / 4 · 1280 | 128 | 51866 / 100 | 50,000 | 原表 6 | 完整注册 F16 |
| [openai/whisper-base](https://huggingface.co/openai/whisper-base/tree/e37978b90ca9030d5170a5c07aadb050351a65bb) | – | 6 / 6 · 512 | 80 | 51865 / 99 | 50,000 | 原表 8 | 张量目录 F32 × 245 |
| [openai/whisper-base.en](https://huggingface.co/openai/whisper-base.en/tree/911407f4214e0e1d82085af863093ec0b66f9cd6) | – | 6 / 6 · 512 | 80 | 51864 / 1 | 50,000 | 原表 5 | 张量目录 F32 × 245 |
| [openai/whisper-large](https://huggingface.co/openai/whisper-large/tree/4ef9b41f0d4fe232daafdb5f76bb1dd8b23e01d7) | – | 32 / 32 · 1280 | 80 | 51865 / 99 | 50,000 | 原表 9 | 张量目录 F32 × 1259 |
| [openai/whisper-large-v2](https://huggingface.co/openai/whisper-large-v2/tree/ae4642769ce2ad8fc292556ccea8e901f1530655) | – | 32 / 32 · 1280 | 80 | 51865 / 99 | 50,000 | 原表 23 | 张量目录 F32 × 1259 |
| [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) | – | 32 / 32 · 1280 | 128 | 51866 / 100 | 50,000 | 原表 10 | 张量目录 F16 × 1259 |
| [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | – | 32 / 4 · 1280 | 128 | 51866 / 100 | 50,000 | 原表 6 | 张量目录 F16 × 587 |
| [openai/whisper-medium](https://huggingface.co/openai/whisper-medium/tree/abdf7c39ab9d0397620ccaea8974cc764cd0953e) | – | 24 / 24 · 1024 | 80 | 51865 / 99 | 50,000 | 原表 6 | 张量目录 F32 × 947 |
| [openai/whisper-medium.en](https://huggingface.co/openai/whisper-medium.en/tree/2e98eb6279edf5095af0c8dedb36bdec0acd172b) | – | 24 / 24 · 1024 | 80 | 51864 / 1 | 50,000 | 原表 18 | 张量目录 F32 × 947 |
| [openai/whisper-small](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d) | – | 12 / 12 · 768 | 80 | 51865 / 99 | 50,000 | 原表 10 | 张量目录 F32 × 479 |
| [openai/whisper-small.en](https://huggingface.co/openai/whisper-small.en/tree/e8727524f962ee844a7319d92be39ac1bd25655a) | – | 12 / 12 · 768 | 80 | 51864 / 1 | 50,000 | 原表 19 | 张量目录 F32 × 479 |
| [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) | – | 4 / 4 · 384 | 80 | 51865 / 99 | 50,000 | 原表 6 | 张量目录 F32 × 167 |
| [openai/whisper-tiny.en](https://huggingface.co/openai/whisper-tiny.en/tree/87c7102498dcde7456f24cfd30239ca606ed9063) | – | 4 / 4 · 384 | 80 | 51864 / 1 | 50,000 | 原表 8 | 张量目录 F32 × 167 |
| [Axiveri/NaijaVox-2.0](https://huggingface.co/Axiveri/NaijaVox-2.0/tree/22b94de94e59419cc9d6e25e6eaeceb1f1c42d00) | – | 32 / 32 · 1280 | 128 | 51868 / 102 | 50,000 | 回退 320 | 完整注册 F16（en ha ig pcm yo） |

BPE 合并数为 49,999 的版本缺少首条空格与字母 t 的合并规则，导入保留原始提示编码。对齐头标记为“回退”时源模型没有指定头表，标记为“替换”时已识别出不适用于学生模型的教师头表。两种情况都使用解码器后半层的全部头，均需另行评估时间戳精度。

## 已核验的完整注册

下列 ID 绑定规范权重及实际配套配置，不能跨版本套用。

| 仓库 | 注册 ID |
| --- | --- |
| Systran/faster-distil-whisper-small.en | `wsp-cb54f041ad8ec2184d320857bf0f2213a194578389a57cb605456062bf8e2585` |
| Systran/faster-whisper-base.en | `wsp-0de67034026cb1a9f77d33e5d67de8a5fdfe5b96c110e70f3b121bb84ca03331` |
| Systran/faster-whisper-tiny | `wsp-0f52050cd5879b10d89b5284d5d5983d3af3de8781a7554c889880f1063f3209` |
| Systran/faster-whisper-tiny.en | `wsp-e1cd7d592e6f4d4b71dd7b4490e74b3abdcaeca176b5f3003dbc7e9b651bf03b` |
| mobiuslabsgmbh/faster-whisper-large-v3-turbo | `wsp-54ccb55f3f3fa593e2a7380c2471f444fa8075731c95a4fafdd1add42617058b` |
| Axiveri/NaijaVox-2.0 | `lv3-c2470485aaa2059688d4806419a4d91ca349644e8d6db29061343b5341c4cf1a` |

[离线复核及分片测试](whisper-import.md#复核公共模型兼容矩阵)
