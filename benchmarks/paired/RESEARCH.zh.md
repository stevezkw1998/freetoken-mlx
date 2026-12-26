# FreeToken-MLX 可参加的基准与可复现的基线

2026-12-26 UTC · [项目基线 5ffe4410](https://github.com/stevezkw1998/freetoken-mlx/tree/5ffe44105dfca1a21514bf80df63eb5b106832ad) · [复现实验说明](README.md) · [上游版本和许可线索](sources.json)

**先做同权重的 MLX-LM 质量与效率对照，再把 SiliconBench 作为外部验证目标。** 最有用的新对照是 Rapid-MLX 的原生按编号读取和 StreamLX 的分层池。vLLM-Metal 已有真实的 M4 配对数据，值得补齐缺失的反向顺序和逐词质量检查。模型能全部放进内存时，优先与 stock MLX-LM、FreeToken resident 比。内存受限时，单独比较 SSD 专家读取实现，保留所有拒绝、OOM 和不完整记录。

本次新增验证在 Linux x86-64 完成。云端读取了模型元数据、分片头、分词器与公开记录，运行了真实上游客户端、评分代码、合成小模型和 CPU 程序。没有加载完整 Qwen 权重，没有新增 Apple GPU 硬件成绩，没有提交榜单或联系维护者。下面三类证据分别标为**归档实测**、**CPU 验证**和**源码评估**。

## 1. 入选顺序

| 顺序 | 平台与独立性 | 跟当前模型的交集 | 参与路径、成本和价值 |
|---|---|---|---|
| 1 | [Apple MLX-LM](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/BENCHMARKS.md) 和 [EleutherAI lm-eval](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f) 的公开协议 | Qwen1.5-MoE 原始 Q4、BF16。可保持同一 tokenizer 和权重 | 现有适配器可在独立 Mac 上跑。先验证小样本，扩大后公开版本、原始日志及失败。独立工具，可复现性高，无需报名。 |
| 2 | [SiliconBench 论文](https://arxiv.org/abs/2609.19169)、[实时站点](https://ranranhaoranzhang.com/siliconbench/) 和 [上游代码](https://github.com/WindChimeRan/SiliconBench/tree/f82eafc4bf45fb460f778081682b7226291ddceb) | 当前在榜模型无直接交集。上游有 Qwen3.6-35B-A3B-4bit 档案 | 科研价值高，已接通原版单请求客户端。争取新模型轨道，或先实现已入选 MoE 的完整后端。需要可复现服务、全量工作负载、精度和贡献审查。 |
| 3 | [mlx-Chronos 社区榜](https://igurss.github.io/mlx-chronos/) | 能否发布先取决于引擎登记、真实服务和版本识别 | 先讨论登记，再独立代码 PR、实机密封结果和结果 PR。已跑原版校验器，当前不可提交 FreeToken。 |
| 4 | [LLMCheck](https://github.com/Humanoid-Intel/llmcheck-data/blob/4e573a6a3991a852058222cb98c7fb10a2e72941/CONTRIBUTING.md) 与 [mac-llm-bench](https://github.com/enescingoz/mac-llm-bench/blob/5e9194811173ce32a2be067f781a67da153af734/CONTRIBUTING.md) | 可申请自定义运行时和模型。未见可直接并入的同模型分数 | 对外复现入口，成本低于新服务框架。先有合规的 Mac 多次运行记录，再按各自模板贡献。 |
| 5 | [llama-bench](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/tools/llama-bench/README.md) | 支持同模型家族，经 GGUF 转换后另列 | 成熟的跨格式参照。可私下跑工具，不属于统一评审榜单。已用真实 CPU 二进制验证输出。 |
| 6 | [MLPerf Client 2.5](https://mlcommons.org/2026/12/mlperf-client-v2-5/) | Qwen3.6-35B-A3B 是可选实验项目。当前 Qwen1.5 无对应项 | 标准组织的评审有价值，当前工程和资格成本最高。先做执行路径可行性研究。 |

前五项的公开代码和规则里未见必须支付的本地运行费。第三方收录仍由维护者决定，设备、数据许可和可选的外部托管成本另计。MLCommons 的会籍、参与条件和费用须按提交轮次确认。本文没有承诺任何官方资格。

### 为什么最先接 Apple

[项目支持边界](https://github.com/stevezkw1998/freetoken-mlx/blob/5ffe44105dfca1a21514bf80df63eb5b106832ad/README.md#L140-L165) 是本地文本生成、batch 1、`qwen2_moe`。没有现成的 MLX OpenAI 服务。比较固定在 [MLX-LM 4cfc6478](https://github.com/ml-explore/mlx-lm/tree/4cfc6478473b0668ede3eb0cc93f2a9181a15052)，与所查 vLLM-Metal 依赖一致。当前上游 [Qwen2 MoE](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/qwen2_moe/)、[吞吐](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/benchmark.py)、[评估](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/evaluate.py) 和 [困惑度](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/perplexity.py) 也已核对。不要把这两个提交或项目默认安装的版本混用。

- 调用了原版 `mlx_lm.benchmark.main`。保留随机输入、预热和推理循环，统一预加载模型、prefill 步长 4、batch 1、seed 0，并额外记录逐 token 到达时间。32+32 是短诊断，2048+128 对应官方常用长度。为控制内存，不启用自动调整 wired memory 的辅助函数。结果标为本地改编协议。
- [WikiText-2 raw test](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) 按固定哈希顺序取 16 个独立窗口，每窗 33 token，给定真实前缀评分 32 个目标。合计 512 个位置。保存 FP32 log-softmax 下的目标对数概率、top-1 和前两名间距，逐窗比较 NLL，再用原生 `eval_ppl` 交叉检查。这里的留出指公开 test 划分，无法保证预训练未见过。
- [ARC-Easy test](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy) 固定前 16 题，模板依照 [任务定义](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/arc/arc_easy.yaml)。向原版 `MLXLM.loglikelihood` 传入 64 个 `Instance`，保留原始与按选项字符数归一化的预测。两组都是敏感性诊断，样本不足以发布通用准确率。
- [MMLU-Pro](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/mmlu_pro/) 包含 14 个学科、5-shot CoT 和长生成。完整评估需单独制定显存、超时和数据预算。固定版参数是 `--tasks mmlu_pro --batch-size 1 --no-apply-chat-template`。当前基座模型没有对话微调保证，任务得分和数值一致性应分开回答。未运行 MMLU-Pro，16 GiB 协议禁止此类长任务。

### SiliconBench 的具体接入门槛

论文研究了九个 Apple 服务引擎，包含 Qwen3-0.6B、Qwen3.5-0.8B 与 Gemma 4 E4B 等模型。在线项目后来覆盖的硬件和模型更多。固定源码的 [Qwen3.6 档案](https://github.com/WindChimeRan/SiliconBench/blob/f82eafc4bf45fb460f778081682b7226291ddceb/models/qwen3.6-35b-a3b-4bit.sh) 指向 `mlx-community/Qwen3.6-35B-A3B-4bit`。现有 FreeToken-MLX 不支持该架构。不能把 Qwen1.5 数据放入这条记录。[问题 #20](https://github.com/WindChimeRan/SiliconBench/issues/20) 提过超内存 MoE，检查时未见该轨道已获接纳。

`audit_suites.py` 按固定提交检查了 243 份结果 JSON，其中 209 份含并发分组，共 615 个测试单元，包含复测和被替换的数据。169 个单元至少有一个失败请求。559 个标有精确服务端 usage 可用，18 个为否，38 个未标明。Qwen3.6 目录有 32 份分组文件、84 个单元。这些是档案盘点，不能当作实时榜单、成功率或独立样本数。

用两套真实分词器处理全部 100 条 chat。Q4 输入为 21 到 3,485 token，BF16 为 31 到 3,495。把每题允许的输出也计入上下文后，两套模板在 512、1,024、2,048、4,096 token 上限下各覆盖 36、66、75、100 条。当前协议用 512 上限，不能据此声称全量覆盖。

`silicon-panel` 先按上游的 short / medium 与输出 64 / 256 分成四组，再各取首条能放入 512 的输入。零起算索引 0、6、8、13 的 Q4 输入和输出上限分别为 325+64、49+256、72+64、209+256。预先固定哈希，四轮交换顺序，每个进程再以新 KV 重复一次。六个贪心核验进程加上 32 个正式进程，一共 38 个。选择不看运行结果。

1. **已验证的桥接**。固定 [上游客户端](https://github.com/WindChimeRan/SiliconBench/blob/f82eafc4bf45fb460f778081682b7226291ddceb/scripts/benchmark.py) 和 [输入版本](https://huggingface.co/datasets/windchimeran/SiliconBench/tree/3e9fa20c6fc6de333c5cb40e5da46d001194443c)。本地单次回环接口仅接受已约定的 `/v1/chat/completions` 请求，温度 0，禁用思考，核对实际 prompt 和生成 token 数。Q4 首题模板为 325 token，上限 64，同题 BF16 模板为 335，直接拒绝混用。客户端用真实 CPU 小模型和不等长 SSE 块测试过。没有用完整模型生成过这道题。
2. **尚缺的覆盖**。100 条 chat 都是单用户输入。100 条 agent 中 99 条含工具字段，共 484 条工具调用消息和 511 条工具回复。当前模板不能无损表达，受限入口会拒绝。还需要完整服务生命周期、健康检查、超时、模型与版本、自报精确 usage 和并发能力。先协商单并发轨道，不能把串行数据标成并发。
3. **上游工作**。先取得对型号和工作负载的共识，再按 [脚本目录](https://github.com/WindChimeRan/SiliconBench/tree/f82eafc4bf45fb460f778081682b7226291ddceb/scripts/)、[配置](https://github.com/WindChimeRan/SiliconBench/blob/f82eafc4bf45fb460f778081682b7226291ddceb/scripts/config.sh)、[运行矩阵](https://github.com/WindChimeRan/SiliconBench/blob/f82eafc4bf45fb460f778081682b7226291ddceb/scripts/run_all_apple.sh) 和 [站点生成器](https://github.com/WindChimeRan/SiliconBench/blob/f82eafc4bf45fb460f778081682b7226291ddceb/site/generate.py) 加入真实启动与停止脚本、模型描述、版本和结果解析。由维护者审查，合入后按 [站点说明](https://github.com/WindChimeRan/SiliconBench/blob/f82eafc4bf45fb460f778081682b7226291ddceb/site/README.md) 生成。没有向外发起请求。
4. **精度**。[正确性评估](https://github.com/WindChimeRan/SiliconBench/tree/f82eafc4bf45fb460f778081682b7226291ddceb/correctness/) 采用 GMRID_v3 八类、1,147 个样例、零样本及 5-shot 的 weighted F1。原版 [评分脚本](https://github.com/WindChimeRan/SiliconBench/blob/f82eafc4bf45fb460f778081682b7226291ddceb/correctness/scripts/score_f1.py) 依输入 ID 交集评分，并把 OOV 类纳入 macro。用自造八类标签测试，8/8 全对时 weighted=1、macro=8/9。去掉一个响应后，7/8 有输出，weighted 仍为 1。上线时必须同时校验唯一 ID、缺失、额外响应、请求错误和解析失败。这里的 1 是评分器控制值。

### Chronos 能否直接参加

[登记表](https://github.com/igurss/mlx-chronos/blob/83b2c9a957e24583a08b8fc94dead23e8cb70330/mlx_chronos/engines.py) 只有 `omlx`、`rapid-mlx`、`vllm-mlx`、`mlx-lm`、`mlx-serve`、`ollama`、`lmstudio`。固定版本验证器拒绝 `freetoken-mlx`、`generic` 和 `openai`。运行同一个 MLX-LM 库不会自动取得其引擎身份。`chronos_probe.py` 逐一复核 22 个已入档对象。现行协议 5 接受版本 4 和 5。21 个版本 3 档案若今天作为新记录会被拒绝。唯一的版本 5 对照通过原版 `submit --dry-run`，它属于已公开的 MLX-LM 记录。

按 [贡献说明](https://github.com/igurss/mlx-chronos/blob/83b2c9a957e24583a08b8fc94dead23e8cb70330/CONTRIBUTING.md) 先开功能讨论，代码和结果分开提交。新引擎应有独立名称、真实进程/端口探测、运行版本和模型识别。版本须由 server API、运行探针或进程包提供。使用 [协议](https://github.com/igurss/mlx-chronos/blob/83b2c9a957e24583a08b8fc94dead23e8cb70330/mlx_chronos/protocol.py) 与 [提交验证器](https://github.com/igurss/mlx-chronos/blob/83b2c9a957e24583a08b8fc94dead23e8cb70330/mlx_chronos/submit.py) 核对 arm64 Apple M、供电和低电量模式、Foundation 持续热状态采样及压力和交换统计。热状态至少两次、无采集错误，最大间隔不超过 max(1 秒, 2.5 × 采样周期)。交换增长达到 0.5 GB 是压力提示，不足以判定 OOM。

正式档位包括 5×100 每次至少 80，或 1×1000 至少 800。温度 0、top_p 1、不设最少输出，预热和正式请求不能失败。必须读取真实 `usage.completion_tokens`，保存未经编辑的密封 JSON。通过本地 dry run 后仍需审查。本仓库 32 token 的诊断不能转成 Chronos 成绩。

### MLPerf Client 的实际工程门槛

以 [2.5 版本规则](https://github.com/mlcommons/mlperf_client/blob/d728dde01c4d15307513e74244191eb4d2d302b0/rules/MLPerf_Client_Rules_v2.5.md) 和 [发布说明](https://mlcommons.org/2026/12/mlperf-client-v2-5/) 为准。[未标版本的文件](https://github.com/mlcommons/mlperf_client/blob/d728dde01c4d15307513e74244191eb4d2d302b0/rules/MLPerf_Client_Rules.md) 仍反映较早规则。提交对象是可集成的软件执行路径、配置、依赖库、复现配方、代表性设备的准确率和性能日志，经同行审查后随应用分发。外部贡献需遵循 [仓库 CLA 要求](https://github.com/mlcommons/mlperf_client/blob/d728dde01c4d15307513e74244191eb4d2d302b0/CONTRIBUTING.md#L7)。

- 当前 Mac 路径是 [CIL/IHV 的 MLX 和 Swift 实现](https://github.com/mlcommons/mlperf_client/blob/d728dde01c4d15307513e74244191eb4d2d302b0/src/CIL/IHV/MLX/src/README.md)。[Qwen3.6 实验配置](https://github.com/mlcommons/mlperf_client/blob/d728dde01c4d15307513e74244191eb4d2d302b0/data/configs/vendors_default/llm/experimental/qwen3.6-35b-a3b/macOS_MLX_GPU.json) 使用规定的 GPU 包与迭代配置。要接入需要实现对应接口、模型装载与打包，并证明数值准确性。Python CLI 外接 HTTP 不足以替代该执行路径。
- 基本 LLM 包含 Phi 4 Mini Instruct 和 Qwen 3 8B，覆盖创作、内容生成、结构化文本、代码分析、摘要及规定的 Agent 流程。MMLU / IFEval loose 无思考门槛分别是 58/35 和 69/54，Tiny 豁免条件要分别核对。Qwen3.6 35B A3B 为可选实验模型，门槛 80/76，实验项不计入官方 tested by MLCommons 分数。
- [官方设备要求](https://mlcommons.org/benchmarks/client/) 包括 Apple M 系列、macOS Tahoe 26、内存至少 16 GB、空闲磁盘至少 200 GB，推荐 400 GB。最低配置不保证能装下该 MoE。
- [工作组](https://mlcommons.org/working-groups/benchmarks/client/) 和 [会籍政策](https://mlcommons.org/get-involved/) 需要单独确认。旁听 affiliate 身份没有自动提交权。未查到固定的个人 Client 报名费。[通用提交规则](https://github.com/mlcommons/policies/blob/45b8b625425295cdde53c4b969149ea6c4c4d084/submission_rules.adoc#L258) 涉及提前八周登记、会议出席、CLA 和主备联系人，Client 轮次如何适用须由工作组确认。未付费、申请会籍或提交。

### 其他独立渠道

| 项目 | 实际证据和限制 | 建议 |
|---|---|---|
| [LLMCheck](https://github.com/Humanoid-Intel/llmcheck-data/blob/4e573a6a3991a852058222cb98c7fb10a2e72941/data/benchmarks.json) | 620 行，其中 sourced 73、community 247、estimated 300，FreeToken 0。LLMCheck 数据采用 CC BY 4.0，来源 [llmcheck.net](https://llmcheck.net/) | 排除全部估算。只比较模型文件、输入深度、芯片和版本匹配的原始测量。按 issue 模板提供原始输出和环境，普通解码、关 speculative、预热后中位数 3 次、512/8192 深度与 TG128。自定义非锚点模型待确认。 |
| [mac-llm-bench](https://github.com/enescingoz/mac-llm-bench/blob/5e9194811173ce32a2be067f781a67da153af734/bench_mlx.sh) | 123 份原始 JSON，122 份 llama.cpp 的版本是 unknown，仅 1 份 mlx-lm | 真实接电 Mac，速度必做，HumanEval+ 可选。先添加 runtime 和生成器支持，按模板提交机器结果，不手改生成文档。 |
| [AlexHiesch](https://github.com/AlexHiesch/apple-silicon-llm-bench/blob/56bf48ba9a06282e2d494ea2b16d8ec83c6a6d08/benchmark.py#L1227) | README 口径 791。结果目录 211 个 CSV、2,328 行含复测，多引擎 M3 Max 64 GB。缺失用量时可回退估算 | 用作工作负载设计参考，过滤估算行。未见明确公开准入流程或根目录许可，避免搬运数据。 |
| [odysa](https://github.com/odysa/mlx-inference-bench/blob/93247964205f0895311534ed40a6e354c1c44049/bench/client.py) | 仅两条 Qwen3-8B、128/64、并发 1/4 的 smoke 记录，支持 HTTP，缺少 usage 时可重新分词 | 作为回归客户端，关闭回退后再比较。未见统一登记榜。 |
| [MTP benchmark](https://github.com/mganesh1610/apple-silicon-mlx-mtp-benchmark/tree/d5533a5d52cb939aa0e5907bb2a230aa9700092b) | 两份 JSON，有 M5 Pro 48 GB、Qwen4 的 speculative 场景 | 等出现相同模型、草稿和接受率口径再单独研究，不能作为常规单步解码基线。 |

继续阅读 [基线与归档复算](EVIDENCE.zh.md)。
