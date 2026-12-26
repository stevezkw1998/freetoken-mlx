# Two proposed upstream discussions

These drafts have not been sent. They contain no submissions or benchmark scores. Re-check the relevant source revision before opening a discussion.

## SiliconBench

**Proposed title** · Would a single-request, memory-constrained MoE track fit SiliconBench?

FreeToken-MLX can run the Qwen1.5-MoE-A2.7B base model using numbered experts from the original safetensors files. We would like to compare stock MLX-LM, resident loading and expert offload on the same model revision and machine. The base model differs from models already in the serving matrix. Its chat behavior needs separate evaluation.

A local prototype exercises the pinned streaming client on loopback and checks backend token usage against actual generated IDs. It rejects tool histories. We have tested transport with a synthetic CPU model and tokenized all 100 chat prompts. The current 512-token pilot budget can cover 36 chats with their full generation allowances. Our four-case pilot is for local integration only. We have no new Apple GPU results to submit.

Would a separate concurrency-one track be in scope, or should we wait until a currently listed MoE model and the complete agent workload are supported? If a separate track is useful, which model and accuracy controls would you require? We propose keeping model revisions, runtime versions, exact usage, early stops, failures, power mode, swap, memory and page-cache conditions alongside per-request measurements. A future adapter would include service lifecycle scripts and fixtures before any results.

Reference material includes the [project](https://github.com/WindChimeRan/SiliconBench/tree/f82eafc4bf45fb460f778081682b7226291ddceb), [client](https://github.com/WindChimeRan/SiliconBench/blob/f82eafc4bf45fb460f778081682b7226291ddceb/scripts/benchmark.py) and [prior discussion](https://github.com/WindChimeRan/SiliconBench/issues/20).

## mlx-Chronos

**Proposed title** · Engine identification requirements for a FreeToken-MLX integration

We are considering a separately identified FreeToken-MLX server. It would use MLX-LM components with a different expert loading and caching path. Today the project exposes local generation and a narrow test adapter. It does not yet have a production server or a registered Chronos backend.

The pinned registry has no generic backend, and the validator rejects the proposed engine ID. Would you welcome an engine-only change once the server exists? Which probes should identify the server process, package version, model revision, active backend and offload settings? We can expose a distinct engine name, version and active model, provide precise usage on streaming completions and include regression fixtures for missing or mismatched identity.

We would keep engine code and sealed results in separate changes. Any future result would come from an eligible, directly monitored Apple Silicon host with the required protocol, full thermal and swap evidence, successful warmup and runs, unmodified JSON and a passing dry run. No alias, hand-edited record or CPU result would be submitted.

Reference material includes the [contribution guide](https://github.com/igurss/mlx-chronos/blob/83b2c9a957e24583a08b8fc94dead23e8cb70330/CONTRIBUTING.md) and [engine registry](https://github.com/igurss/mlx-chronos/blob/83b2c9a957e24583a08b8fc94dead23e8cb70330/mlx_chronos/engines.py).
