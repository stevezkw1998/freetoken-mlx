# 哪些基线能放在同一张表

[基准与参与路径](RESEARCH.zh.md) · [运行与验证](README.md) · [源码索引](sources.json)

## 1. 严格匹配权重和计算

以下均指 **Qwen1.5-MoE-A2.7B 基座**。上游文档常以 Chat 为例，Chat 和基座不共用性能或精度数据。计划锁定 24 层，每层 60 个路由专家，每个 token 选择 4 个，保留共享专家，`norm_topk_prob=false`。不改专家数、路由归一化、激活精度或采样方式。关闭草稿模型。Q4 与 BF16 分组。

| 快照 | 原始分片 | 24×60 个路由专家 | 单个专家 |
|---|---:|---:|---:|
| [mlx-community 全局 affine Q4，group 64](https://huggingface.co/mlx-community/Qwen1.5-MoE-A2.7B-4bit/tree/11aaad5b454a361ae33f19fb47b72bc74b3c3b55) | 2 个，8,501,948,780 B | 12,960 个张量，7,007,109,120 B | 4,866,048 B |
| [Qwen BF16](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/tree/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9) | 8 个，28,632,144,944 B | 4,320 个张量，24,914,165,760 B | 17,301,504 B |

**CPU 验证**。`prepare_inputs.py headers` 只取 HTTP Range 头部。`audit_headers.py` 在临时文件中复原 JSON 头、核对索引和分片边界，调用上游实际读取器的索引逻辑。没有权重内容，不能证明实机算子或完整模型性能。

| 对照 | 实际路径和可比范围 | 证据与局限 |
|---|---|---|
| stock MLX-LM / FreeToken resident | 同一快照的常驻参照。只在 48+ GiB Q4 或 64+ GiB BF16，保留自动安全判定 | FreeToken 经 `ft generate --backend mlx` 的 CLI 解析和加载。resident 若回退到 offload 就停止。两条常驻路径影响相似，可用于区分 CLI 额外成本与真正的驱逐开销。 |
| [vLLM-Metal](https://github.com/vllm-project/vllm-metal/blob/23112426d13b0443c841b757376ae10f5d1a4e04/docs/moe_offload.md) | 原版 [safetensors 读取与投影缓存](https://github.com/vllm-project/vllm-metal/blob/23112426d13b0443c841b757376ae10f5d1a4e04/vllm_metal/safetensors_offload.py)，匹配 Q4 与 BF16。官方支持编号专家 | 验过 12,960 和 4,320 个字节区间。用公共生成循环，替代依赖只限日志和整数向上取整。没有调度器、paged attention 或完整服务。每个专家对应三个投影槽。 |
| [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX/blob/022f1f90a5797d56ace082342f348bbe4ede607f/rapid_mlx/registry.py#L218) | 直接支持编号式 Q4、共享专家和不重归一化的 top-4。[读取器](https://github.com/raullenchai/Rapid-MLX/blob/022f1f90a5797d56ace082342f348bbe4ede607f/rapid_mlx/offset_reader.py) 按分片取 9 个部分，跨层 LRU 最接近 FreeToken | 验过 Q4 12,960 个位置。[原版补丁](https://github.com/raullenchai/Rapid-MLX/blob/022f1f90a5797d56ace082342f348bbe4ede607f/rapid_mlx/disk_stream_patch.py) 装在懒加载的 MLX-LM 模型上，只预求值非路由部分。每次 miss 都可能重新解析索引和分片头，保留这笔成本。单独核对峰值，不能把 LRU 的逻辑大小当作全部驻留量。未测完整 Rapid 服务。 |
| [StreamLX](https://github.com/srcterm/streamlx/blob/a4e63fd4eeb22c9ce2c907e89d889a58a03ef961/streamlx/integrate.py) | 原生层接口预期堆叠张量。新适配器映射编号式 Q4，复用其池、逐层 LRU、I/O 和计算。每层 4 或 8 槽 | 适配后验证了 Q4 12,960 个位置。相邻编号的同一投影分量共有 12,744 对，只有 2 对符合顺序物理连续，另有 9 对跨分片。按编号合并读取会取错数据。逐行传给上游，仅允许 I/O 计划器合并真实连续区间。标注为适配版。 |
| [MLX-VLM](https://github.com/Blaizzy/mlx-vlm/blob/a1d023773434adafc01e065689e3ad566d53497d/mlx_vlm/moe_offload.py) | 可识别上述两组专家名称，另写逐层文件。原始值与新布局分开验证 | 合成 Q4 的 216 个张量内容逐项相同，真实 `repack → patch_model → ExpertStore` 发生驱逐和元数据重载。使用 MLX-LM 公共主干，未运行多模态服务。列为不同布局的次级对照。 |
| [mlx-moe-offload](https://github.com/huckiyang/mlx-moe-offload/blob/df04c001b8fc4ace51730dd6877ef01b4cf53bff/mlx_moe_offload/run.py) | [重打包器](https://github.com/huckiyang/mlx-moe-offload/blob/df04c001b8fc4ace51730dd6877ef01b4cf53bff/mlx_moe_offload/repack.py) 能识别编号式 Q4 | 固定的 `run.main` 与 MLX-LM 在合成模型上可复现报错。写出 `resident-0001.safetensors`，加载器查找 `model*.safetensors`。独立加载原始主干再替换专家可得到相同输出，但从 LRU 移除后 [底层映射](https://github.com/huckiyang/mlx-moe-offload/blob/df04c001b8fc4ace51730dd6877ef01b4cf53bff/mlx_moe_offload/offload.py) 仍持有同一已求值数组引用。不能认定实际缓存严格受限，不列入主表。 |

**容量按字节配对**。55 个 Q4 专家为 267,632,640 B，96 个为 467,140,608 B，192 个为 934,281,216 B。BF16 仅开放 55 个即 951,582,720 B。逐层池的 96 槽至少保证每层 4 槽，全局 LRU 可以跨层再分配。相同总字节不保证相同命中率。主比较双方统一 LRU，FreeToken 的 SLRU 另列敏感性实验。固定容量排除临时计算栈、共享层、KV、异步在途和系统文件缓存，这些须另看进程与系统指标。

实际适配还要处理两个容易漏掉的细节。Rapid-MLX 把十进制 GB 乘回 10⁹ 后向下取整，朴素换算会让 55 槽少 1 字节，最多只能完整保留 54 个专家。适配器现在先做可逆换算，再断言上游实际预算完全相同。StreamLX 在预填充的大批量读取中另计 `sweep_experts` 与 `sweep_resident`。普通 miss 可以为零，验收同时核对批量计数与真实的 preadv 调用及请求字节。

### 小模型中发现的数值问题

在 Linux CPU 的真实 MLX 0.32.5 路径上生成两个交错分片，2 层、每层 12 个专家、top-4、隐藏维 128。仅路由专家使用 affine Q4，主干为 FP16。结构用来逼出跨分片取错、路由错误和缓存驱逐，规模和全局量化细节与公开快照有别。

- stock、FreeToken resident、FreeToken offload、vLLM-Metal 组件、StreamLX 适配器的测试前向输出最大绝对差为 0。32 个贪心 token、固定历史 top-1 与目标分数、合成小窗口 PPL、合成选择题和 Apple 短测试的输出均匹配。另用未替换生成逻辑的 CLI 测了 auto 和 offload。
- Rapid-MLX 的 216 个读取部分逐个与独立原文件读取匹配。与 stock 比较，7 个输入位置的全词表 logits 最大绝对差为 0.001953125，32 个强制位置的目标对数概率最大差 0.00390625。贪心、固定历史 top-1 和 Apple 短测试均为 32/32 相同。
- [Rapid-MLX 的逐项求和](https://github.com/raullenchai/Rapid-MLX/blob/022f1f90a5797d56ace082342f348bbe4ede607f/rapid_mlx/qwen2_moe_forward.py) 与 stock 的向量归约路径不同。`rapid_probe.py` 在常驻模型中保留原版 `switch_mlp`，只按选中顺序累加四项。此时上述两项最大差都归零。仅说明该夹具可由归约顺序解释，不能据此认定真实 BF16 分歧已解决。
- 第二个 Q4 夹具增加到每层 60 个专家，按公开头部的模式保留 FP16 嵌入，同时量化头部、共享专家、路由器及注意力。相同 7 个输入位置，以上六条路径 top-1 全部一致。前五条路径全词表 logits 完全相同。两层、隐藏维 128 仍与真实模型有别。
- Linux CPU 的 MLX GatherMM 无法执行这里的 BF16 基线。vLLM-Metal 组件单独逐项比对了 2×12×3 个 BF16 投影的内容与 dtype。FreeToken 的非分组路径可以在 CPU 上执行，见下方独立对照。

### Hugging Face 专家卸载的直接验证

[PR 50717](https://github.com/huggingface/transformers/pull/50717) 在检查时仍开放。`transformers_probe.py` 针对 [固定提交](https://github.com/huggingface/transformers/blob/3a11816051e8c708256e8690b5e8e96dad6fb68d/src/transformers/integrations/experts_offload.py) 做了两层验证。

1. 用真实分片头暴露形状给原版注册器。BF16 的 4,320 个投影都能登记，缓存计划每个专家 17,301,504 字节。全局 Q4 的打包形状会被这条浮点路径拒绝。这里没有读取真实权重。
2. 让 PyTorch 常驻、该 PR 的磁盘卸载和 FreeToken 非分组 MLX CPU 路径读取**同一对合成 BF16 分片**。2 层、12 选 4、8 槽 786,432 字节，关闭预取。上游 `from_pretrained(..., experts_offload=...)` 和 `generate` 均实际执行。两种内核 `batched_mm` 与 `grouped_mm` 的记录一致。每次完整探针对应 456 次读取、14,942,208 逻辑字节、138 次驱逐。该值是存储器自身的请求量。

PyTorch 常驻和卸载的 32 个贪心输出一致，固定历史的 32 个 top-1 也一致，目标对数概率最大绝对差约 0.00198。对比 FreeToken，固定历史仍为 32/32 相同，最大差约 0.00502，但自由生成第 19 个位置首次分叉，后续合计 9/32 不同。该步候选 218 和 183 的 FreeToken logits 依次为 0.56640625 和 0.55859375，送给采样器的 BF16 对数概率都变成 −5.03125。PyTorch 的 logits 为 0.5703125 和 0.5546875。并列分数值得在实机中单独检查。这条合成证据不能解释 M4 Pro 原始数据第 8 步的真实 logits 排序反转。

## 2. 已有的真实 Apple 结果

以下为**归档实测复算**。`audit_existing.py` 读取校验过的原始记录，按 31 / (末 token 时间 − 首 token 时间) 重算 32 token 的解码速率。不同 Mac、不同提交、不同历史和不同内存口径均分开。脚本不会生成新的硬件记录。

### M4 16 GiB，vLLM-Metal 对照

[原始档案](https://github.com/stevezkw1998/freetoken-mlx/tree/5ffe44105dfca1a21514bf80df63eb5b106832ad/benchmarks/m4/metal/results) 有 12 个预定回放进程，10 个完成，共 5/6 对。额外记录包含 7 次未启动及 1 次压力预检停止，不能按独立试验累计。预定 6 个 greedy 进程均未启动。归档使用 [c867ff5a](https://github.com/vllm-project/vllm-metal/tree/c867ff5a1cd5e5e1b04178bf3f21cd49bdcfdc64)，五个实际引入文件与 [23112426](https://github.com/vllm-project/vllm-metal/tree/23112426d13b0443c841b757376ae10f5d1a4e04) 的 Git blob 完全一致。这个核对没有扩展到整个 vLLM 服务。

按真实启动顺序列出全部完成的配对。FT 为 FreeToken，VM 为 vLLM-Metal 组件。百分比为 FT / VM − 1。读字节来自进程归属计数器。

| 轮次、输入、先运行者 | FT / VM tok/s | FT / VM TTFT s | 速率变化 | 峰值物理占用变化 | 峰值 RSS 变化 | 读字节变化 | 启动前分片驻留 FT / VM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 英文 FT | 7.204 / 5.369 | 2.356 / 2.414 | +34.19% | −4.75% | −9.73% | −2.22% | 30.0% / 31.3% |
| 1 中文 VM | 6.514 / 5.222 | 1.943 / 2.217 | +24.74% | −6.73% | +7.96% | −5.40% | 22.9% / 28.5% |
| 1 代码 FT | 5.699 / 5.705 | 4.956 / 4.276 | −0.11% | −7.92% | −24.38% | +7.58% | 0.0% / 22.8% |
| 2 英文 VM | 7.653 / 6.522 | 2.399 / 2.414 | +17.33% | −7.64% | −12.23% | +0.14% | 0.0% / 15.4% |
| 2 中文 FT | 5.477 / 5.258 | 2.158 / 2.067 | +4.17% | −5.40% | −45.70% | +6.48% | 0.0% / 4.4% |

FT 55 个 SLRU 整专家槽对 VM 165 个 LRU 投影槽，保留的权重字节相同。两方均为零命中，因此这组结果无法支持缓存替换策略优势。FT 五对的进程物理占用峰值和 MLX 峰值都较低，RSS 有一对较高，读字节有三对较高，代码输入还缺反向试验。**不汇总为普遍加速或 SSD 带宽优势。**

同一强制历史下双方 160 个位置的自然 top-1 全部相同，但所选 token 对数概率最大绝对差为 0.015625。代码第 26 个位置双方都更偏好 330，历史强制 1946。可见回放完全相同也不能代替自由生成验证。

### 常驻、oMLX 和官方 FreeToken-metal

- [M4 上早期的 Q4 试跑](https://github.com/stevezkw1998/freetoken-mlx/blob/5ffe44105dfca1a21514bf80df63eb5b106832ad/benchmarks/m4/README.md) 四次启动、三次完成，第一次英文因内存压力中止，未跑 stock。[更早的 BF16 stock OOM](https://github.com/stevezkw1998/freetoken-mlx/blob/5ffe44105dfca1a21514bf80df63eb5b106832ad/README.md#L110-L120) 是另一组记录。OOM 没有可计算的 tok/s，混合 BF16 主干 / Q4 专家也无法与整模 Q4 等同。
- [16 GiB 对照档案](https://github.com/stevezkw1998/freetoken-mlx/tree/522573626f12215bcc2e6f75c8e69263e4179081/benchmarks/replication/results) 使用单英文固定历史，每臂 3 个新进程。M4 报告中从 192 降到 55 槽，物理占用中位数 2.565→1.976 GiB，7.487→7.485 tok/s。M1 Pro 原始日志复算为 2.645→1.987 GiB，9.456→9.246 tok/s。相同总容量的 [oMLX 库](https://github.com/jundot/omlx/tree/6581c2b4ccdc914665674c2d2575adae214b8942) 每层 8 槽，2.774 GiB、8.692 tok/s，TTFT 1.455 秒，快于 FT192 的 1.609 秒。单独开启 oMLX 的 F_NOCACHE 后为 7.369 tok/s。同一次干预实验的 FT 数据应留在该组。
- [M5 Pro 48 GiB 原始记录](https://gist.github.com/eatingDream/11e3d42bd8f201140db5cd48189e66d0/c9dbde2c0c6575c6e277db88a049f386c4351c5a) 和 [贡献说明](https://github.com/stevezkw1998/freetoken-mlx/issues/2#issuecomment-7949882028) 中，3 次固定英文回放中位数为 stock 142.962、resident 143.065、offload 19.838 tok/s。进程物理占用峰值中位数分别为 8.467、8.451、1.950 GiB。另一次贪心检查只覆盖该提示的 32 个 token。offload 启动前分片页面几乎全驻留，不能称为冷 SSD。内存充足时应优先常驻。
- [官方 FreeToken-metal v0.0.2](https://github.com/FlashML-org/FreeToken-metal/tree/2569f221843762823a22cc1395446f097780d09a) 的 [BF16 第 0 层对照](https://github.com/stevezkw1998/freetoken-mlx/tree/5ffe44105dfca1a21514bf80df63eb5b106832ad/benchmarks/m4/expert-replay) 有 24 个进程、384 个阶段、216 项比较。页面已驻留且实测读字节为零。普通四专家计算在 8 和 24 槽的 FT-MLX 配对优势只有 4.0% 和 1.8%，24 槽全命中的四对均由官方实现胜出。它是组件实验。[当前支持表](https://github.com/FlashML-org/FreeToken-metal/blob/b7769b7da6d8db6f6b8ee514fb49f68964f6aa42/docs/models.md) 也未建立本模型端到端支持。

### M4 Pro 64 GiB，BF16 暂不计时

[首次 greedy 比对](https://github.com/stevezkw1998/freetoken-mlx/issues/2#issuecomment-8001029582) 第 8 个位置首次分叉。[后续诊断](https://github.com/stevezkw1998/freetoken-mlx/issues/2#issuecomment-8015917390) 复算在相同 32 token 历史下第 **8 和 29** 个位置 top-1 不同，16 个位置的已舍入目标对数概率不同，最大差 0.3125。第 8 步，候选 12299 与 429 的 stock logits 为 18.875 和 18.75，offload 为 18.625 和 18.75。两种分组路径记录的 top-1 和分数一致，证据不足以把问题单独归因于 grouped GEMV。

应先按[原有质量包](https://github.com/stevezkw1998/freetoken-mlx/issues/2#issuecomment-8016605293) 冻结的 8 个续写、216 个 token 和 0.01 nats 容差处理独立结果。本次 WikiText 与 ARC 补充诊断不能替代该验收。已有 256 GiB Qwen4 请求仍只限授权的只读预检，权重须已在本地，不下载、不加载、不测速。新工具的 256 档只描述另一台独立测试机上的 Qwen1.5。

## 3. 其他候选的边界

以下为**源码评估**，除特别说明外，没有新运行成绩。

| 项目 | 核实的机制 | 何时可以比较 |
|---|---|---|
| [llama.cpp 转换器](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/conversion/qwen.py) 与 [Qwen2MoE 图](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/src/models/qwen2moe.cpp) | 识别同一家族。[llama-bench](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/tools/llama-bench/llama-bench.cpp) 分开测随机 pp 和 tg。CPU 真实二进制通过自制 F32 GGUF 的 pp32、tg32 各两样本检查 | 从同一 BF16 源生成 GGUF，记录转换提交、量化和校验和，单列新格式质量。`-ncmoe` 管 CPU 放置，未在此 bench 查到 `--moe-cache-mib`。要比较直接 I/O，另测支持 [MoE cache](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/docs/moe-cache.md) 的实际入口，验证 [F_NOCACHE 分支](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/src/llama-moe-cache.cpp) 和真实读取。 |
| [llama.cpp per-layer fork](https://github.com/alexschiltmans/llama.cpp-per-layer-experts/blob/a66501a998a307b432eb69080f7efee427a1da04/README.md#L64) | macOS，CPU-MoE + GPU cache + 直读可配 expert-major sidecar。披露数据使用侧文件，单主机和裁剪版 Qwen3.8-Flash-Next-Coder cut240 | 裁剪后各层专家数不同。需等同一模型、原始专家数和格式。 |
| [MLXcel](https://github.com/lablup/mlxcel/blob/c97a5bcc07967d8443dc6abea74ac4a711ef6b28/src/models/qwen4_exp_stream.rs) | 确有 Qwen3.8 Flash Next 的 SSD 专家流式实现。[编号式布局](https://github.com/lablup/mlxcel/blob/c97a5bcc07967d8443dc6abea74ac4a711ef6b28/src/lib/mlxcel-model-spec/src/expert_layout.rs) 和 [Qwen2 MoE 模型](https://github.com/lablup/mlxcel/blob/c97a5bcc07967d8443dc6abea74ac4a711ef6b28/src/models/qwen2_moe.rs) 另有实现 | 可先评估同权重常驻基线。尚无证据把这条 SSD 路径直接用于 Qwen1.5。 |
| [tayoun/flash-moe](https://github.com/tayoun/flash-moe/blob/089cb24b88f6b60c1d99842ec7052fa0a0146009/README.md) | 其 M4 16 GB 的 11.5 tok/s 声称基于 Qwen3.5-35B 和 K=6，早期 M3 Max 是 K=4。[原配置](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit/blob/1e20fd8d42056f870933bf98ca6211024744f7ec/config.json) 为 256 选 8 | 未独立复现。只有恢复 K=8、同量化、同质量后才可进同模型表。 |
| [danveloper/flash-moe](https://github.com/danveloper/flash-moe/blob/3601d41882a346d85041f7955c66429d248e8cd9/metal_infer/infer.m) 与 [SwiftMoE](https://github.com/jpurnell/swiftMoE/blob/27f86860a6ba4807cdb76c2850e6e66a910f5b55/README.md) | 前者为 397B 专用读取和 Metal 路径，K=4。后者提供可配置的模型与合成夹具 | 暂未建立同一 Qwen1.5 快照、路由和完整生成的证据。 |
| [mlx-od-moe](https://github.com/kqb/mlx-od-moe/blob/45fa63b4a022e9bc770d7ee97d349db9aed9b055/mlx_od_moe/od_moe_layer.py#L224) | mmap、缓存与预测预取，所查路径将 top-k 权重重新归一化 | 首先还原 Qwen1.5 的无重归一化路由。 |
| [Splash](https://github.com/incoai/splash/blob/9b9c018a3c98277a1c245917b24a96858ec18f5a/runtime/model/ExpertStore.cpp) 与 [mlx-serve](https://github.com/ddalcu/mlx-serve/blob/1762b3471b8b193db00d36e916c408eac3db3fb8/src/sdk/weights/streamed/expert/io.zig) | 均有实际专家存储或 I/O。[Splash 模型表](https://github.com/incoai/splash/blob/9b9c018a3c98277a1c245917b24a96858ec18f5a/docs/models.md) 和 [mlx-serve 模型表](https://github.com/ddalcu/mlx-serve/blob/1762b3471b8b193db00d36e916c408eac3db3fb8/docs/models.md) 有较新混合稀疏架构 | 可跟进 Qwen3.6 等新架构。`qwen2` 与 `qwen2_moe` 要分开判定。 |
| [Jakevin/moe-offload](https://github.com/Jakevin/moe-offload/blob/e986f5748e9fd46afdb69d181abdd35497686360/README.md)、[TurboQuant](https://github.com/nathannorthcutt/turboquant-mlx/blob/69d9aa0002f3fc46755c9a0c794e13cff04c2c13/README.md)、[Strata](https://github.com/niko1221/strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/README.md) | 分别使用 Qwen3.8 Q2 重包、定制量化读取、跨设备的 RAM/SSD 分级放置 | 可比较布局代价与容量，不混用 Q4 编号专家数据。必须报告重包时间、额外空间、量化和实际 K。 |
| [Coachwhip](https://github.com/1picassoai/coachwhip/blob/66e8e9b48d4b19b7dc0b6e4eff69a8d986a478c6/README.md) 与 [vLLM-MLX](https://github.com/waybarrios/vllm-mlx/blob/1e9ab4bc74f7d8793ed0e76e752a72027fb289ca/docs/guides/moe-top-k.md) | 前者当前示例为 Qwen3.6 的低比特 GGUF，后者可覆盖 top-k。与 vLLM-Metal 属不同项目 | 内存常驻或降低 K 都不能证明相同工作量下的 SSD 效率。 |
| [Hugging Face 文章](https://github.com/huggingface/blog/blob/02b44c58f5e3aca9658b12c6d04a134bd960fa0d/moe-expert-streaming.md) | 实际指向 [开放 PR 50717](https://github.com/huggingface/transformers/pull/50717)。[固定实现](https://github.com/huggingface/transformers/blob/3a11816051e8c708256e8690b5e8e96dad6fb68d/src/transformers/integrations/experts_offload.py#L296) 含编号式浮点专家、单独量化 bank 和外部 expert source | 所查 [主线](https://github.com/huggingface/transformers/tree/f49b28caecaa62d8ada68f639d06aad8b2aea7b6) 未合入它。上方 CPU 夹具已验证 BF16 加载，原始全局 MLX Q4 的打包形状不兼容该浮点路径。 |

正式比较另需记录操作系统、芯片、SSD 类型、功耗模式、温度、系统可用内存、文件页缓存、进程读字节、提示长度、生成长度和主机上的其他负载。冷启动与真正的冷盘读要分开，进程计数器也不能直接换算物理 NAND 读量。
