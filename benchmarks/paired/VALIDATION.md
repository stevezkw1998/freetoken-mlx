# Research and validation log

**Review date** · 2026-12-26 UTC. [FreeToken-MLX base](https://github.com/stevezkw1998/freetoken-mlx/tree/5ffe44105dfca1a21514bf80df63eb5b106832ad). The [source ledger](sources.json) covers 35 public upstream projects. It records repository-level license hints and notice filenames. Follow the applicable file, model and dataset terms before reusing material. No third-party source or raw datasets have been added here.

## Decision record

| Stage | Check | Outcome |
|---|---|---|
| 1 · Scope | Reviewed FreeToken CLI and offload behavior, benchmark rules, submission gates, model loaders and source manifests | Ranked [opportunities](RESEARCH.zh.md) by exact artifact match, independence, engineering effort and credible participation. Prioritized Apple MLX-LM with lm-eval and the SiliconBench client. |
| 2 · Public evidence | Recomputed the M4 series, M1 and M5 replay statistics and M4 Pro BF16 differences. Cross-checked old and current [vLLM-Metal components](https://github.com/vllm-project/vllm-metal/tree/23112426d13b0443c841b757376ae10f5d1a4e04) | Only five of six planned M4 Q4 replay pairs completed. Preserved the negative case, missing reverse order, pressure stops and unstarted jobs. The imported upstream blobs match. [Detailed evidence](EVIDENCE.zh.md) |
| 3 · Data and layout | Re-fetched pinned tokenizers, test splits, public prompts, all ten headers and twelve sparse source sets into clean directories | All inputs verified. The Q4 index has 12,960 expert leaves and the BF16 index 4,320. The StreamLX adapter avoids incorrect coalescing of adjacent expert IDs. No full model payload was fetched. |
| 4 · Numerical and storage controls | Generated two sharded Q4 models and a separate BF16 CPU model. Compared loader results, greedy IDs, forced scores, reduction order, expert bytes and eviction | Found and fixed a decimal-GB roundtrip error for Rapid-MLX. Separated StreamLX's prefill sweeps from ordinary cache misses. Isolated a small reduction-order effect and a BF16 sampler tie. |
| 5 · Independent tools | Executed the real SiliconBench client and scorer, Chronos validation and dry run, llama-bench CPU binary, MLX-LM benchmark and evaluation methods, and the pinned unmerged Transformers offload code | Confirmed local integration boundaries. A synthetic missing-response control retained perfect weighted F1 on the scorer's intersection. Chronos rejected unregistered IDs. No result was submitted. |
| 6 · Safety and integrity | Exercised refusal paths, malformed inputs, duplicate and reordered attempts, drift across rounds, process failures and paired output divergence | Speed summaries require every planned pair. Diagnostic quality comparisons remain readable on differences. Runs require attended Apple Silicon. |

## Checks performed in Linux x86-64

- CPython 3.12.16. Isolated MLX CPU, Chronos and PyTorch CPU environments passed `uv pip check` with 94, 20 and 39 packages respectively. The arm64 macOS 15 target resolved 96 packages in a cross-platform installation dry run. Nothing has been installed or measured on a Mac.
- The [full test command](README.md#reproduce-the-cpu-checks-on-linux) exercised 30 tests with all optional local inputs. Standard-library mode exercised 16 and skipped the 14 integration tests. Upstream MLX-VLM and mlx-moe-offload emit resource warnings for unclosed metadata files in temporary fixture directories. Their integration tests explicitly check both the working and unsupported paths.
- Tests used real MLX CPU operators, generated fixtures and the production FreeToken dispatch and imports. Only test-local platform and memory readings stand in for unavailable hardware. No synthetic sensor or timing record qualifies as a hardware result. The on-disk runner rejects Linux before opening a model. A CPU result cannot establish Metal operator coverage, unified memory behavior, physical SSD throughput or thermal stability.
- Existing M4 Metal archive tests passed 24/24. The earlier `test_mlx*.py` group ran 32 tests, of which 30 passed. The two tests in `test_mlx_quantize_experts` require Apple Silicon. Both errors also occurred on a clean checkout of the base commit. This group concerns quantization, separate from the new CPU loader tests.
- Original `benchmarks/m4/metal/verify.py --allow-incomplete` regenerated `trials.csv` byte for byte. Original `benchmarks/m4/audit.py` and `benchmarks/m4/expert-replay/analyze.py --verify` ran. The [M1 archive](https://github.com/stevezkw1998/freetoken-mlx/tree/522573626f12215bcc2e6f75c8e69263e4179081/benchmarks/replication/results) passed its SHA256SUMS and both replay files ran through its own summarizer. Optional archive inputs for `audit_existing.py` have independent digest checks.
- Distinct upstream versions have different module layouts. The project declares MLX-LM 0.31.x. The archived component comparison uses [4cfc6478](https://github.com/ml-explore/mlx-lm/tree/4cfc6478473b0668ede3eb0cc93f2a9181a15052). With that pin and separately with 0.31.3, the FreeToken CLI and the 60-expert Q4 shape test ran successfully. At [bd0c171d](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/qwen2_moe/) the activation moved to [layers.common](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/layers/common.py). FreeToken's old import, vLLM-Metal's switch-layer imports and Rapid-MLX's block lookup fail independently. Keep the comparison pin until components are ported and checked.

## Additional CPU probes

The following commands assume the Linux lab paths from the [operator guide](README.md). They require separate environments and fresh output directories. They are optional, CPU-only checks of different technical paths.

### Hugging Face Transformers

[PR 50717](https://github.com/huggingface/transformers/pull/50717) was open when checked. The script rejects a different commit. It calls the actual layer registrar against frozen public shapes. Synthetic BF16 tensors then pass through local resident and offloaded loading, generation and forced-history scoring, with a second process calling FreeToken on those same files. CPU storage counters are logical reads.

```bash
HF_SRC="$LAB/transformers-experiment"
HF_PIN=3a11816051e8c708256e8690b5e8e96dad6fb68d
git init -q "$HF_SRC"
git -C "$HF_SRC" remote add origin https://github.com/huggingface/transformers.git
git -C "$HF_SRC" fetch --no-tags --depth=1 --filter=blob:none origin "$HF_PIN"
git -C "$HF_SRC" sparse-checkout set --no-cone /LICENSE /pyproject.toml /src/transformers/
git -C "$HF_SRC" switch --detach "$HF_PIN"
uv venv --python 3.12 "$LAB/torch"
TP="$LAB/torch/bin/python"
uv pip install --python "$TP" --index https://download.pytorch.org/whl/cpu \
    -r "$P/requirements-torch-cpu.txt"
uv pip check --python "$TP"
for kernel in batched_mm grouped_mm; do
    "$TP" -B "$P/transformers_probe.py" --source "$HF_SRC" --data "$D" \
        --mlx-python "$PY" --kernel "$kernel" || exit 2
done
```

### llama-bench

Use a CPU-only build from [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/tools/llama-bench/). The checked run used CMake 4.5.1, Ninja 1.13.2 and 2,389 source blobs verified against the pinned Git tree, with a small external CMake project adding the upstream library and benchmark subdirectory. A full checkout can also supply those same sources. The binary must identify the pinned commit. No performance numbers from this synthetic setup are treated as Apple measurements.

```bash
B="$LAB/gguf-build"
L="$B/upstream"
PIN=9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe
mkdir "$B"
git init -q "$L"
git -C "$L" remote add origin https://github.com/ggml-org/llama.cpp.git
git -C "$L" fetch --depth=1 --no-tags origin "$PIN"
git -C "$L" switch --detach "$PIN"
test "$(git -C "$L" rev-parse HEAD)" = "$PIN" || exit 2
uv venv --python 3.12 "$LAB/gguf"
GP="$LAB/gguf/bin/python"
uv pip install --python "$GP" cmake==4.5.1 ninja==1.13.2 numpy==2.4.6 \
    pyyaml==6.0.5 requests==2.34.2 sentencepiece==0.2.3 tqdm==4.70.2
export PATH="$LAB/gguf/bin:$PATH"
cat > "$B/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.18)
project(external_bench_check C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_subdirectory(upstream)
add_subdirectory(upstream/tools/llama-bench)
CMAKE
cmake -S "$B" -B "$B/out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF -DGGML_METAL=OFF -DGGML_CUDA=OFF \
    -DGGML_BLAS=OFF -DGGML_VULKAN=OFF -DGGML_CCACHE=OFF -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_SUBPROCESS=OFF -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_BUILD_NUMBER=0 -DLLAMA_BUILD_COMMIT="$(git -C "$L" rev-parse --short=8 HEAD)"
cmake --build "$B/out" --target llama-bench --parallel 2
"$GP" -B "$P/gguf_probe.py" --source "$L" --binary "$B/out/bin/llama-bench"
```

The probe creates a two-layer F32 GGUF in a temporary directory, runs PP32 and TG32 with two repetitions, one thread and zero GPU layers, checks sample counts, then discards it. A real comparison needs separately fingerprinted GGUF conversion, quantization and quality review.

## What is still open

A real independent machine must verify operator and adapter compatibility, AC, thermal and memory probes, worker supervision, Apple timing, storage behavior, sustained stability and all full-checkpoint scores. BF16 remains a quality investigation. The [two proposed discussions](DRAFTS.md) have not been sent. A qualifying service, owner approval for external engagement, independent review and all relevant project rules remain necessary before any submission.

## Optional frozen-input integration test

Use the Linux CPU environment from the [operator guide](README.md#reproduce-the-cpu-checks-on-linux). This probe creates a **randomly initialized two-layer model** with the public Q4 tokenizer and its full 151,936-entry vocabulary. It copies allowlisted, hash-checked tokenizer files to a temporary directory, uses the matching dense quantization pattern, and discards all model arrays after the check. No public checkpoint tensor, output text, throughput or model score appears in the JSON.

```bash
"$PY" -B "$P/frozen_probe.py" --data "$D" --phase quality
"$PY" -B "$P/frozen_probe.py" --data "$D" --phase apple
"$PY" -B "$P/frozen_probe.py" --data "$D" --phase silicon --silicon "$FT_TEST_SILICON"
```

The same entry accepts `pilot`, `replay`, `apple-long` and `silicon-panel`. The panel requires the same `--silicon` argument. Each phase takes one paired pass using stock MLX-LM and FreeToken by default. A real model run needs separate admission and complete scheduled rounds. All hardware runs and their verification should use the same code revision.

The probe invokes the normal workload and input validators. It reports exact field agreement in `equal_fields`. A false field is a discrepancy to investigate, even if both implementations finish successfully. Evaluate `repeats_stable` only when `samples_per_arm` is two. With one observation (pilot and quality) the equality check against the first row is tautological. An exact match demonstrates that the adapter can handle those inputs in this synthetic configuration. It says nothing about the accuracy or speed of the public model.
