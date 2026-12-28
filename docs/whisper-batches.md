# 注册模型的通用批处理

适用于已注册的 Whisper 模型，包括纯英语、不同尺寸、蒸馏和由 CT2 转出的检查点。默认命令沿用原有路由。显式传入 `--batch-size` 时使用一个通用 eager 执行器，支持完整的 30 秒输入窗口。不要和 direct、DHI、短句原生图、FC1 校准或另一份选择文件混用。

## 运行订单

在装配后的应用目录运行。先按[导入说明](whisper-import.md)得到注册目录。从订单文件所在目录解析音频路径。每条最长 30 秒，单声道 16 kHz PCM16，使用小端 PCM 或 WAV。下列示例的目录和文件名仅用于说明，运行前请换成自己的输入。输出必须使用全新目录。

```json
{"request_id":"sample-1","language":"en","path":"a.wav"}
{"request_id":"sample-2","language":"en","path":"b.wav"}
```

```bash
python asr.py offline --registered "$REG" --manifest "$ORDER" --run "$OUT/plan" --device 910B3 --batch-size auto --check
python asr.py offline --registered "$REG" --manifest "$ORDER" --run "$OUT/auto" --device 910B3 --batch-size auto
python asr.py offline --registered "$REG" --manifest "$ORDER" --run "$OUT/b3" --device 910B3 --batch-size 3
```

`--check` 只核对文件与计划，自动选宽会延后到实际执行。显式批宽为 1 至 32。自动模式按当前可用内存、权重大小、注意力矩阵、临时缓冲、解码上下文和 KV 尺寸估算，CPU 上限 4，910B3 上限 16。它使用保守估算，不能保证吞吐最优或绝不会内存不足。无法读到可用内存或空间偏紧时只送一条，理由写入 `metadata.json`。显式宽度失败会报错。CPU 调试时改为 `--device cpu`，可用环境变量 `ASCENDVOX_CPU_THREADS` 调整线程数，默认 4。私有解码权重缓存预算为 `ASCENDVOX_CPU_CACHE_MIB`，默认 128，设 0 可关闭。

大于 1 的批宽按音频长度降序调度，最后一批按真实行数执行。每行保留原语言前缀、序号、采样数和 PCM 摘要。可在输入行增加 `pcm_sha256` 固定数据。输出 `outputs/000.jsonl` 按输入顺序返回，坏输入或缺少终止词元会在对应行标错并阻止完整订单吞吐计分。再次传入 `--manifest` 可在同一模型进程内执行多笔订单。`summary.json` 记录实际批宽分布、阶段耗时及每笔订单的冷、热数据。阶段计时不含全程所有开销。客户验收应使用完整订单时间并另外报告首次启动。

## 用实测决定宽度

用单独的代表性验证清单，至少两段不同录音，编号唯一，每段应能识别出非空文本。保留独立的最终测试集，不参与选宽。先在空闲单卡上运行，示例需要至少四行验证数据。

```bash
python asr.py tune-batch --registered "$REG" --device 910B3 --validation-manifest "$VALID" \
  --batch-sizes 2 4 --repeats 2 --run "$OUT/tune"
python asr.py offline --registered "$REG" --device 910B3 --manifest "$ORDER" --run "$OUT/chosen" \
  --selection "$OUT/tune/selection.json" --selection-sha256 "$PIN"
```

`PIN` 使用第一条命令返回、由操作人员独立保管的摘要。省略 `--batch-sizes` 会按机器内存和清单长度生成候选。工具强制加入宽度 1，先升序、再降序，每次启动单独的模型进程，先预热一笔订单，再跑 1 至 10 笔热订单。默认每个候选含两次冷启动与四笔热订单，需预留运行时间。单次进程时限由 `--timeout` 指定，默认 3600 秒。

验证全部输入、模型加载、实际批宽、输出、结束顺序和计时。宽度 1 的文本或词元不稳定时整个选择失败。候选只要出现输出差异就不晋级。每个方向的热态总时间均须比宽度 1 缩短超过 2%，配对多数、汇总用时和中位数也要通过复核。没有合格收益时保留宽度 1。2% 是本工具的噪声保护阈值，没有统计显著性含义。

选择文件只用于相同版本、模型、设备类型和运行配置下的离线 eager。它不能代替识别质量验收，不能复用于在线服务或推断其他模型的容量。软件升级、分布变化或共享负载变化后应重新选宽。运行目录包含本地转写和日志，请按原始数据的敏感级别保管。

## 一起测量批宽和解码结束检查间隔

注册模型的普通离线 eager 路径默认每一步读取一次整批结束标记。设备速度高、主机等待时间长时，减少这类读取有机会缩短订单耗时。设置间隔 `K` 后，先结束的行持续输入结束标记，返回时只取首次结束之前的词元。最后一行结束后最多额外算 `K−1` 步，仍受模型词元上限约束。长尾和小批次可能因此变慢。注册模型的在线 eager 也能手动指定相同间隔。校准、原生固定图和 DHI 保持原路径。

```bash
python asr.py tune-batch --registered "$REG" --device 910B3 --validation-manifest "$VALID" \
  --batch-sizes 1 2 4 --eos-intervals 2 4 8 --repeats 2 --run "$OUT/joint"
python asr.py offline --registered "$REG" --device 910B3 --manifest "$ORDER" --run "$OUT/checked" \
  --selection "$OUT/joint/selection.json" --selection-sha256 "$PIN"
```

`PIN` 来自本次联合实测。省略 `--eos-intervals` 维持原选宽流程。带选项且不写值时测 1、2、4、8，另可显式请求 16。工具总会加入逐步检查对照。上例共有 12 组候选、24 次独立进程启动和 72 笔订单。若只想测单条，请用 `--batch-sizes 1`。手工排查可为 `offline` 指定 `--eos-interval 4`，省略 `--batch-size` 时宽度为 1。手工选项不能与选择文件混用。

每组在正序、逆序都要通过原有文本、完整词元及计时检查。间隔大于 1 时还须比同宽逐步检查减少主机读取次数，同时胜过同宽对照和选出的逐步检查方案。每个方向热订单总耗时均须缩短超过 2%。没有证据就保留逐步检查。

联合选择文件按“批宽 x 间隔”记录独立运行标识。每个候选的 `decoder_work` 表示一个方向的工作总量，含预热，反向必须完全相同。`host_eos_checks` 只计读取整批结束标记的显式同步。它不涵盖其他同步、传输或内核调用。`decoder_steps` 是批次解码步数之和，`tail_steps` 为末行结束后的额外步数。`row_steps` 按每批实际行数展开，`valid_row_steps` 包括每行首个结束标记，`tail_row_steps` 只计整批均已结束的额外工作。上述计数会与每笔订单的词元数、录音时长排序和尾批宽度重新核对。

## 在目标设备自动比较编码器和解码器

需要验证算子时给 `tune-batch` 加 `--operators`。先按上节选批宽和结束检查间隔，再用该组合重新测一次普通路径，依次试验固定缓存解码、融合注意力、合并 QKV 投影及各自的组合，最后倒序重复。910B3 在设备上捕获增量解码图，CPU 仅调试静态缓存和合并投影。不指定间隔时只测 1。可通过 `--batch-sizes 1` 只调单条。单卡试验期间请勿引入其他工作负载。

```bash
python asr.py tune-batch --registered "$REG" --device 910B3 --validation-manifest "$VALID" \
  --batch-sizes 2 4 8 --eos-intervals 4 --operators --repeats 2 --run "$OUT/auto-kernels"
python asr.py offline --registered "$REG" --device 910B3 --manifest "$ORDER" --run "$OUT/verify-kernels" \
  --selection "$OUT/auto-kernels/selection.json" --selection-sha256 "$PIN"
```

示例至少需要八条验证录音。当前 910B3 版本共启动 34 个独立进程，第一阶段为 4 个批宽、2 个间隔的正反两轮，第二阶段为 9 组算子的正反两轮。使用命令输出中经独立保管的摘要作为 `PIN`。版本 4 至 6 的选择文件在 `selected` 保存批宽和间隔，在 `operators.selected` 保存算子组合，复用时不能附加手工覆盖选项。新对照必须复现前一阶段入选配置的运行标识和输出。每个候选都要与串行对照逐条核对原文和词元。组合还须分别胜过两个单项，全部比较沿用双向 2% 用时门槛和配对多数规则。若收益不足、输出变化或候选进程失败，未通过的候选不会晋级。对照异常、证据损坏或安装变化时停止选择。

910B3 的 `--operators` 使用第 5 版选择文件。原有 6 种组合之外，增加单独的 `prefill-graph` 和分别配合 `fused`、`packed` 的两个候选。正反两遍共增加 6 个独立进程。捕获前缀能否入选还要看它相对同一编码器的逐步图是否两遍都节省超过 2% 的热单时间。只要输入或输出不一致、图捕获失败、额外收益不足，就不能依靠这一项加速胜出。原选择名称 `fused-graph` 指融合注意力加逐步解码图，和命令行单独设置编码器整图的 `--encoder-attention fused-graph` 含义不同。工具保留第 4 版的六项或四项复核，仍须核实对应的原始运行包和摘要。CPU 使用原有四项配置。

当机器和剩余时间允许时，可以把示例中的 `--operators` 替换成 `--extended-operators`。它只接受 910B3，写出第 6 版选择文件。第二阶段从 9 组扩大至 20 组，正反各一次。上例共启动 56 个进程。第一阶段与原有 9 组的顺序和门槛保持不变。

| 组件 | 第 6 版实测范围 |
| --- | --- |
| 编码器 | 原路径、fused、packed、fused-nd、packed-nd |
| 解码器 | 原路径、graph、prefill-graph、cross-graph |

各行各列交叉配对。启用 ND 的候选还要同时胜过相同编码和解码算法的默认布局。启用增量交叉注意力的候选还要同时胜过相同编码器的逐步图、预填充图。各项比较都要求正反方向分别节省超过 2% 的热单时间、逐单胜率过半、整体用时和中位数降低。对照输出变化、运行失败或关键对比缺失时，依赖该对照的版本不能入选。模型不支持某一组合时，不应把它当作实测收获。需要用相同的应用包和独立音频另做复核。

这是分阶段的实测搜索，未穷举每种算子对应的最佳批宽。目标是预热后交付完整订单的时间，首次调用和短期进程的开销需另测。使用独立清单和原始调优目录执行 [audit-eager](whisper-bench.md) 时会逐批重建尾批、图回放、读回次数和选择结果。原始目录有缺失或失败的进程时不能通过完整复核。

## 双端口在线合批

已有两端服务回放记录时，按[在线尾延迟复核](online-tail.md)检查每条录音的到达时刻、逾期、队满拒绝和尾窗。

```bash
python asr.py online --registered "$REG" --device 910B3 --batch-size 4 --ports 18080 18081 --run "$OUT/live"
python asr.py verify-model --registered "$REG" --device 910B3 --batch-size 4 --manifest "$VALID" --run "$OUT/verify"
```

上面两条命令分别运行。服务启动后按原来的 HTTP 协议发送本机请求，在运行目录创建 `STOP` 文件并等待退出，再开始独立验证。在线批宽上限 20，可指定 `auto` 按内存估算，CPU 自动上限 4、910B3 自动上限 8。两个端口共享一个模型线程，先到先服务，取出当前就绪的请求后立即执行。默认不额外等待。队列默认最多 20 条，重复的活动请求 ID 返回 409，队满返回 429，排队 30 秒超时返回 504。每条请求最长 30 秒，不使用原生短句路径的首词协议。

注册模型可通过 `online` 或 `start` 的 `--queue-capacity 32` 单独调整两个端口共享的待处理请求上限（20 至 64）。显式设置仅支持通用 eager，批宽未给定时为 1。上限只计算等待中的请求，另有一批可能在执行。每条 30 秒的 16 kHz 单声道 PCM16 原始数据占 960,000 字节，64 条等待数据约占 58.6 MiB，另需预留连接、解码、预取与设备内存。批宽上限、预取深度、连接限制与超时保持不变。回放检查启动、停止时的计划以及实测峰值 `peak_queue`。加大队列可能减少拒绝，同时增加尾部时延。比较时把 429、逾期、客户端积压和尾窗全部计入。

`online` 和 `start` 支持显式 `--batch-wait-ms 2`，整数 0 至 20 毫秒，默认 0。首次到达的请求已经排队的时间包含在预算内。批满、进入排空、等待可能触发队列超时时都会提前取批。该值限制主动等待，不保证操作系统唤醒或总排队耗时。宽度 1 没有合批机会。退出文件的 `counts` 中，`fill_attempts` 是实际等待过的取批次数，`fill_waits` 为等待调用数，`fill_ns` 是这些等待轮次累计的纳秒数。未发生的计数可省略。不要将观察到的排队时间再加一次到端到端时间。

也可单独指定 `--eos-interval 4`，允许 1、2、4、8、16。必需的宿主检查和额外解码步分别记录在 `decoder_work`。核对每种物理宽度的预填充、解码和回放，预热单列。建议固定排队容量，独立比较立即取批、短等待、延后结束检查和两者组合，并对重复同到与独立到达分别测量。较小的单条负载可能仅增加等待。

`verify-model` 只接受明确的整数批宽，离线按该宽度分组，随后两个在线端口逐条核对相同 PCM。报告区分设置的上限和实际执行的批宽。串行验证只能证明单条一致性，真实在线合批率须额外施加并发负载。

在普通在线执行器中也可显式请求 `--encoder-attention fused` 或 `--encoder-attention packed`，使用独立的模型实例验证。可与 `--decoder-mode graph --warmup` 一起给 910B3 使用。每个允许的批宽都先用一批静音检查所有编码层，`warmup.encoder_work` 单独记录，退出时 `encoder_work` 仅统计实际请求。未预热时无预热记录。合并 QKV 会额外占用权重存储，设备图也占用内存。仅在本机核对原始文本、词元、尾批和排队时延后再选用。离线选择文件依然不能用作在线容量证据。

## 按层测量编码器 FC1

`inspect` 的 `operator_trials` 列出可实测的候选。当前只在完整 30 秒窗口、单条、单卡、FP16 存储的注册 eager 路径试用 FC1 静态 INT8。对 910B3，标准 Tiny、Base、Small、Medium、Large 各编码宽度，以及相同编码结构且解码器层数不超过编码器的蒸馏变体，可以进入候选检查。实际运行必须检测到已支持的设备、算子、层布局、当前权重及运行栈。CPU 通过 `torch._int_mm` 独立测试，不能把它的选择用于 NPU。这项调整不会改变短句引擎、整批 DHI 或原生图的准入范围。

准备训练、对照、验收三份互不重叠的订单。训练订单至少含两个不同的 PCM，程序从中再留出部分录音检查逐词元一致性。生产试验请多取有代表性的长度、语种、信噪比和说话人。以下命令中的输出目录须不存在。

```bash
python -B app/asr.py select --device 910B3 --registered "$REGISTERED" \
  --calibration-manifest "$TRAIN" --validation-manifest "$VALIDATION" \
  --repeats 3 --run "$OUT/operators"
PIN=$(sha256sum "$OUT/operators/selection.json" | cut -d' ' -f1)
python -B app/asr.py verify-model --device 910B3 --registered "$REGISTERED" \
  --manifest "$HOLDOUT" --run "$OUT/acceptance" \
  --selection "$OUT/operators/selection.json" --selection-sha256 "$PIN"
```

选择过程包括逐层相对误差、正反序计时、整体编码器收益、独立音频的贪心词元和完整订单用时。没有层获益、回退或绕过任一测量调用时，该候选不获选。安装快照在 `applied.json`，实际命中与回退计数在 `calibration-final.json`。验收时要求每次都命中同一组层。显式选择的加速方案若无法再执行，会报错，保留现场后可改回 `--engine eager` 并移除选择文件参数。普通校准试验仍可记录原因后使用原生精度。不要把此文件与 `tune-batch` 生成的离线批宽选择混用。

## 试验全窗编码器注意力

注册模型的普通离线 eager 路径支持显式 `--encoder-attention fused` 或 `--encoder-attention packed`。默认关闭。保留完整 1,500 个位置，不对音频进行额外截短。前者只用于 910B3，后者将 Q、K、V 投影权重合并到当前模型独占的 FP16 张量中，在 910B3 使用同一融合注意力算子，在 CPU 使用 SDPA 复核布局。要求头宽 64、标准隐藏层尺寸、80 或 128 个 Mel 通道。910B3 还要求可识别的标准编码器。请先用 `inspect` 和 `offline --check` 检查计划。二者均不测设备。

可与显式批宽和 EOS 检查间隔组合。不能与已选策略、校准、SDK、固定图或原生执行器混用。实际调用失败会报错。核对 `summary.json` 中的 `encoder_work`，确保执行层数、各宽次数、总行数及合并投影字节数对应本次计划。用相同数据和批序与默认路径核对文本和词元，分别记录首次启动、热订单和设备开销。摘要中的算子资格不代表质量或速度已经通过。

### 对照同批重复录音

在单张 910B3 上可以显式传 `--encoder-attention flash`，用 `torch_npu.npu_fusion_attention` 做无掩码编码器自注意力。仅适配已核对形状的 FP16 整窗，使用 BSH 布局，查询向量只缩放一次。它不会打包投影、改变进程布局或捕获整个编码器。默认路径和 `--operators` 选择范围保持不变。离线复核时传入同名选项，回执会区分 `flash` 与使用 `npu_fused_infer_attention_score` 的 `fused`。

相同录音在同一批的不同位置可能出现微小数值差异，遇到接近的候选词就可能改变文本。使用重复录音诊断时应检查两端请求、各行位置、真实尾批、单路对照，以及同批和不同批宽下的词元、文字和标注得分。测量吞吐时仍用独立、不重复的评测清单。上述选项用于复查算子差异，不能保证任意批宽或模型逐位相等。

## 固定解码缓存与单步图

`--decoder-mode static` 在 CPU 或 910B3 使用固定地址的自注意力和交叉注意力缓存。`--decoder-mode graph` 仅供 910B3 试验，按实际批宽各捕获一次单词元解码步骤。两者要求注册的普通 eager、FP16、无时间戳、每头 64 维、完整音频窗口。默认仍为动态缓存。显式请求捕获失败会报错，去除该参数可以回滚。预填充和逐步选择复用包内同一实现，不从磁盘读取计算图。

`--decoder-mode prefill-graph` 是 910B3 上的显式实验选项。在上述单步图之外，每个实际批宽再捕获一张预填充图。每批传入新编码结果和全部提示词元。首次捕获后，用 NaN 填充两类缓存，回放一次，检查所有 KV 有限、首词元与普通预填充相同且位置复位。检查失败即终止。图的输入、缓存和流常驻，额外占用显存。冷启动和不同批宽的首次调用可能更慢，建议先测试少量宽度。`prefix_captures`、`prefix_checks` 各宽度各一次，`prefix_replays` 每个实际批次一次。校验回放不计入业务批次。普通批宽搜索不试此项。启用 `--operators` 后按上文的第 5 版规则验证额外收益。

在 910B3 上可显式指定 `--decoder-mode cross-graph`，沿用同一预填充图，仅在捕获单词元解码图时为当前模型的交叉注意力调用 `torch_npu.npu_incre_flash_attention`。要求未加掩码、连续 BNSD、每头 64 维、1500 个音频位置及 FP16，查询缩放一次。每层每个实际批宽预热三次、捕获一次。回执按宽度区分首次捕获所在阶段与后续回放，`cross_dispatches` 记录捕获时实际调用次数，回放次数另计。任一层未命中会终止。普通预填充和自注意力沿用原路径。该试验可能改变接近并列的词元，较小批宽也可能变慢。应与 `prefill-graph` 使用相同的宽度、输入、前端和 EOS 间隔配对测量。只有预设扩展搜索才考虑此项。

`--decoder-mode step-graph` 在前述交叉注意力图基础上再修改增量自注意力。每个模型进程只合并一次该模型的解码器 Q、K、V 投影，仍在 FP16 中缩放查询，按当前位置更新当前批宽的独立键值缓存。布尔掩码标记全部未来位置。每步的掩码由第一层从实际加法掩码转换，各层共用。仅在 910B3 普通 eager FP16 的单词元图中启用，既有预填充和其他模式不变。

回执新增 `self_mask`、`self_kernel`、`self_projection_bytes`，各物理宽度的 `self_dispatches` 与 `cross_dispatches` 分别记录每层三次预热和一次捕获。字节数为解码器层数乘以 `6 × 隐藏宽度 × (隐藏宽度 + 1)`，不含临时张量和缓存。不同模型不可共享这些参数，手工指定的算子未执行时直接失败。此模式仅供配对验证，未纳入自动选择。以相同输入和批次顺序先对照 `cross-graph`，再独立核验每个宽度的输出、截止时间和质量。

每笔请求重置自身缓存，重算交叉缓存。每个物理宽度独占存储，额外常驻的 KV 字节数等于该宽度乘以 `decoder_trial.kv_bytes_per_row`。若启用在线 `--warmup`，所有宽度都要分配。设备图和临时张量还会占用额外空间，请先以小批宽验证。实际执行层数、物理宽度、预填充、捕获和回放分别从计划、`decoder_work` 与 `fixed_decoder.slots` 核对。预热的回放在 `warmup` 下单列，正式请求在 `live` 下。此处的 `live` 也用于离线有效订单。需要核验真实音频与模型上的数值偏差，固定布局可能改变浮点求和顺序。

### 整个编码器的设备图试验

在 910B3 上指定 `--encoder-attention fused-graph` 或 `packed-graph`，每个实际批宽分别捕获一次完整编码器。两个选项分别沿用融合注意力、合并 QKV 后的融合注意力。解码图仍由 `--decoder-mode` 独立控制。两种编码器图都是显式试验项，自动选型不会静默开启。若失败，保留诊断目录，使用不带 `-graph` 后缀的相应模式重新运行。

需要单独测试卷积和内存布局的影响时，用 `--encoder-attention fused-nd` 或 `packed-nd`。两项沿用对应的注意力实现，只请求普通布局，编码器不捕获整图。结果包含布局请求和实际逐层计数，不应出现编码器图回执。用同一批录音、新进程、相同前端和解码模式，分别比较带与不带 `-nd` 后缀的首单与后续订单。此选项仅供单独运行的 910B3 进程显式选择。

在实际执行上述四种模式的独立 CLI 进程中，模型加载前会设置 `torch.npu.config.allow_internal_format=False`，避免 torch-npu 2.9 将卷积派发到无法被图捕获的 aclop Conv2D。该设置在进程内生效，不影响外部服务、SDK 和其他独立运行。此版本的配置只写，`format_request` 表示设置请求。图捕获是否成功仍须检查实际回放证据。使用 `--check` 只生成计划。若要换回普通模式，请使用新的 CLI 进程。

每个批宽使用独立输入和输出存储。首次捕获后，分别用另一份不同的输入和原输入回放，与普通前向逐元素比较，检查输出全部有限。测试每次先清空输出为 NaN，捕获、检查和真实业务回放计入单独字段。复核 `encoder_work.graph`，每个批宽有一次 `captures`、两次 `checks`，`replays` 数量须对应实际批次数。在线预热会预留全部支持宽度，首次捕获和校验记在 `warmup.encoder_work` 下。图池、固定张量和临时内存会增加常驻开销，先从小批宽开始，在目标设备上分别测量首次启动、进程总耗时与热订单。

### 特征计算试验

以下试验只作用于显式选择的通用 eager CLI 进程。注册模型保持原有 80 或 128 维滤组、16 kHz PCM16、400 样本 Hann 窗、160 样本步长、30 秒整窗、每条音频独立动态范围。固定原生和 Python SDK 保持各自前端。默认值仍为 `full`。

- 以 `ASCENDVOX_EAGER_FRONTEND=compact-stft` 启动进程，CPU 按同一批最长音频一次分配补零数组，直接做 FP32 STFT，并从每条自身末尾的静音帧恢复到 3000 帧。核对时以 `compact` 为参照。
- 以 `ASCENDVOX_EAGER_FRONTEND=npu-dft` 启动独立 910B3 进程，在主机补足波形，设备以 FP32 正弦、余弦投影、功率与 Mel 投影计算全窗。要求关闭矩阵 HF32，当前只接受 FP16 模型。每行特征按 3000 帧计。不同求和顺序会改变部分特征末位，可能改变词元。该路线不与 CPU 预取叠加。
- 使用 `tools/whisper_bench.py audit-eager` 时给出同名 `--eager-frontend`。按订单重建分组与帧数。设备调用异步，`features_ms` 表示发起后到特征返回的主机时间，下一次同步包含尚未完成的计算。比较时至少合计 `features_ms` 与 `transfer_ms`，再核对全部请求的语音质量、完整进程、热订单和尾批。在目标卡上先对照独立提取和真实音频，不凭微测启用。

## 同一录音在不同批次中的一致性

当在线回放和串行参考出现差异时，可从同一版本的 **stage** 在独立进程内运行以下诊断。模型注册、词表、设备、前端和解码参数应与要排查的服务相同。输入使用普通离线 JSONL 清单，至少选两条不同的录音。行号从 0 开始。请选有代表性的正常片段和发现差异的片段，勿只测试静音。

```bash
python -IB "$STAGE/tools/probe_whisper_batches.py" \
  --registered "$MODEL" --expect-id "$MODEL_ID" --device 910B3 \
  --manifest "$MANIFEST" --rows 0 1 --batch-sizes 2 4 8 \
  --encoder-attention fused --decoder-mode prefill-graph \
  --frontend npu-dft --eos-interval 4 --trace --output "$WORK/row-check"
```

测试对每条录音先做一次单行推理，再测试整批复制、循环混排、倒序重复整批复制，最后逐条回到单行。无需材料时可用两条本地 16 kHz 单声道 PCM16 WAV 和配套模型在 CPU 演练，改用 `--device cpu --frontend compact` 并去掉编码与解码算子参数。输出目录必须新建在源码、stage 和注册目录之外。

- `agreement.json` 的 `serial_pairs` 将每一行与其初始单行结果配对。`within_pairs` 把批内相同录音与该批首次出现的位置配对。`repeat_pairs` 回到相同宽度、顺序和内容后复核同一行。分母不同且有交集，禁止相加作为请求总数。
- 三类计数分别记录原文、词元和结束标志差异。任一差异或缺少结束标志时保留报告并退出 2。未成功完成时不能以缺失报告推断一致。全部通过仅指所选输入与该进程内的特定单行路径一致，不能代替原版框架对照或服务回放的参考。
- 可选的 `--trace` 在特征、卷积、首层注意力投影前后、各编码块与末端记录逐行精确摘要，在内存中比较。打包投影会绕过分开的 Q、K、V 模块。`groups[].first` 给出最早观察到差异的阶段，`after_encoder` 表示编码输出相同但最终结果有异。中间数值差异单独计数，不据此判词错。注意力与其他运算在不同宽度下可能改变累加次序。全编码图请去掉 `--trace`，图重放不能可靠触发逐层钩子。
- 输出不含输入音频、转写、词元序列和中间张量。保留的模型标识、输入组合摘要与设备元数据仍应私下保存。诊断有额外同步和复制，不能将用时纳入性能、稳定性或容量报告。

### 预计算禁用词元

在单独的 `--decoder-mode mask-graph` 试验中，每个持有模型及缓存的进程为每种物理批宽预建一行布尔词表掩码，由该批宽内各行共享。每步以负无穷屏蔽禁用词元，再按原有 argmax 与行级结束标志更新输入。提示后的首个词元继续使用原有两组限制。该路径复用 step-graph 的增量注意力，要求 910B3、FP16 和支持的模型结构。

执行记录的 `token_mask` 为 `bool_masked_fill_argmax`。每次实际捕获应有 4 次 `mask_dispatches`，包括三次预热和一次录制。回放通过原有逐步计数检查，不能用 4 代替真实解码步数。明确指定不支持的配置会报错。自动寻优的既有候选集合不受此试验影响。
