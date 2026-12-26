# Paired FreeToken-MLX experiments

[中文研究结论](RESEARCH.zh.md) · [Baseline evidence in Chinese](EVIDENCE.zh.md) · [Research log](VALIDATION.md) · [Pinned sources](sources.json) · [Unsent upstream proposals](DRAFTS.md)

Start from the repository root. Use a clean checkout and a new lab directory outside the tree. This is an opt-in research harness for **Qwen1.5-MoE-A2.7B base**. It never downloads a model for a run, changes the normal installation, launches a public server, purges file caches, changes system limits or submits results. The two integrations are [Apple MLX-LM](https://github.com/ml-explore/mlx-lm/tree/4cfc6478473b0668ede3eb0cc93f2a9181a15052) with [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f) and the [SiliconBench client](https://github.com/WindChimeRan/SiliconBench/blob/f82eafc4bf45fb460f778081682b7226291ddceb/scripts/benchmark.py). All scores from this protocol are local diagnostics.

## First look, no model, no third-party dependencies

Use CPython 3.12 and Git. Plans include the exact snapshot revision, capacity, model and order of workers. A plan never measures hardware.

```bash
P=benchmarks/paired
python3 -B -S "$P/run_paired.py" plan --ram-gib 16 --baseline metal --slots 55
python3 -B -S "$P/run_paired.py" plan --ram-gib 48 --baseline rapid --slots 96 --phase replay
python3 -B -S "$P/run_paired.py" plan --ram-gib 64 --weights bf16 --baseline stock --phase quality
python3 -B -S "$P/run_paired.py" plan --ram-gib 256 --baseline stock --phase apple-long
python3 -B -S "$P/audit_existing.py"
python3 -B -S -m unittest discover -s "$P" -p 'test*.py' -v
```

The last command skips opt-in integration tests. Run all of them on Linux as described below. `audit_existing.py` recomputes archived M4 evidence, including failed and incomplete runs. Pass `--metal "$FT_TEST_METAL"` to verify imported source blobs, `--m1 DIR` for the [M1 branch results](https://github.com/stevezkw1998/freetoken-mlx/tree/522573626f12215bcc2e6f75c8e69263e4179081/benchmarks/replication/results), `--m5 DIR` for the [public M5 files](https://gist.github.com/eatingDream/11e3d42bd8f201140db5cd48189e66d0/c9dbde2c0c6575c6e277db88a049f386c4351c5a) or `--bf16 DIR` for the two public [M4 Pro ZIPs](https://github.com/stevezkw1998/freetoken-mlx/issues/2). Pinned digests are checked before analysis. Do not execute scripts from result archives.

## Prepare the lab

Choose **one** lock per environment. Linux x86-64 uses MLX CPU. The Darwin lock targets arm64 macOS 15+ and has only been resolved from Linux. Keep both isolated from the project's default environment. The pinned MLX-LM matches the vLLM-Metal component under study. The code imports FreeToken directly from `python/`. Review source and license terms before installing dependencies or fetching the public inputs. Source checkouts are separate and retained at their recorded commits.

```bash
P=benchmarks/paired
LAB="$PWD/../ft-paired-lab"
UP="$LAB/sources"
D="$LAB/inputs"
mkdir -p "$LAB"
uv venv --python 3.12 "$LAB/mlx"
PY="$LAB/mlx/bin/python"
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) LOCK="$P/requirements-linux.txt" ;;
    Darwin-arm64) LOCK="$P/requirements.txt" ;;
    *) echo "Unsupported host" >&2; exit 2 ;;
esac
uv pip install --python "$PY" -r "$LOCK"
uv pip check --python "$PY"
"$PY" -B "$P/prepare_sources.py" --fetch-into "$UP" metal streamlx rapid silicon
for setname in quality silicon metadata headers; do
    "$PY" -B "$P/prepare_inputs.py" "$setname" --data "$D" || exit 2
done
```

The fetch step needs access to public GitHub and Hugging Face files. Pass only the required targets to save space. Omit `--fetch-into "$UP"` to preview the pins. The script creates new subdirectories and refuses to overwrite them. `quality` retrieves the two test splits, `silicon` retrieves the chat and agent inputs, `metadata` retrieves indexes and tokenizers, and `headers` retrieves only the exact HTTP ranges occupied by the ten safetensors headers. Provider checksums or frozen local SHA-256 values are verified. The hardware runner uses only `quality` and `silicon` data when requested. No source, input text, weights or third-party result logs are bundled.

## Reproduce the CPU checks on Linux

Run in the same shell after preparation. Use a clean directory per source set, including the optional survey targets below. The tests use generated two-layer models. The FreeToken platform and memory checks are stubbed **only** in the CPU fixtures. Production admission has no bypass. The tests exercise the installed MLX CPU operators, the FreeToken CLI, the actual upstream client on loopback, real cache eviction and the offline scorers.

```bash
"$PY" -B "$P/prepare_sources.py" --fetch-into "$UP" vlm huck chronos llmcheck mac alex odysa mtp
export HF_HUB_OFFLINE=1 FT_PAIRED_CPU=1 FT_TEST_DATA="$D"
export FT_TEST_METAL="$UP/vllm-project_vllm-metal"
export FT_TEST_STREAM="$UP/srcterm_streamlx"
export FT_TEST_RAPID="$UP/raullenchai_Rapid-MLX"
export FT_TEST_SILICON="$UP/WindChimeRan_SiliconBench"
export FT_TEST_VLM="$UP/Blaizzy_mlx-vlm"
export FT_TEST_HUCK="$UP/huckiyang_mlx-moe-offload"
"$PY" -B -m unittest discover -s "$P" -p 'test*.py' -v
"$PY" -B "$P/audit_headers.py" --data "$D" --metal "$FT_TEST_METAL" \
    --rapid "$FT_TEST_RAPID" --streamlx "$FT_TEST_STREAM" --vlm "$FT_TEST_VLM"
"$PY" -B "$P/audit_suites.py" --sources "$UP" --data "$D"
"$PY" -B "$P/rapid_probe.py" --source "$FT_TEST_RAPID"
"$PY" -B "$P/audit_existing.py" --metal "$FT_TEST_METAL"
uv venv --python 3.12 "$LAB/chronos"
CH="$LAB/chronos/bin/python"
uv pip install --python "$CH" -r "$P/requirements-chronos.txt"
"$CH" -B "$P/chronos_probe.py" --source "$UP/igurss_mlx-chronos"
```

The Chronos check replays public submissions, including the pinned CLI's local dry run for a pre-existing control. It never generates a synthetic submission. See [additional CPU probes](VALIDATION.md) for the unmerged Transformers change and llama-bench. A failing upstream probe is evidence of an integration issue. Do not replace missing usage counts with chunk counts, estimated lengths or re-tokenized output.

## Dedicated test Mac only

Use a separate, attended Mac with stable AC power, low power mode off, no competing load, no sensitive background work and the exact RAM tier. Start with the smallest applicable pilot. On any refusal, pressure warning or unexpected behavior, stop and keep the evidence. Do not disable safeguards, force a resident fallback or automate retries. MLX memory limits and polling cannot guarantee the OS will always stay responsive.

Use the **existing local** [Q4](https://huggingface.co/mlx-community/Qwen1.5-MoE-A2.7B-4bit/tree/11aaad5b454a361ae33f19fb47b72bc74b3c3b55) or [BF16](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/tree/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9) base snapshot. Set `Q4` or `BF16` to its directory. The commands below assume the lab setup above. A candidate with extra tokenizer assets, code, configs, modified shards or the wrong router is refused. If a local snapshot also contains unrelated assets, the following optional step creates a new allowlisted **symlink** directory without changing the original. Every file must still pass the run-time checks. Substitute `bf16` and `"$BF16"` together if needed.

```bash
"$PY" -B - "$P" q4 "$Q4" "$LAB/q4-files" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from paired_protocol import fileset
src, dst = map(Path, sys.argv[3:5])
paths = {s: (src / s).resolve(strict=True) for s in fileset(sys.argv[2])}
if any(not p.is_file() for p in paths.values()):
    raise SystemExit("missing local file")
dst.mkdir(exist_ok=False)
for name, path in paths.items():
    (dst / name).symlink_to(path)
PY
Q4="$LAB/q4-files"
```

### One experiment at a time

Use the following shell function after the lab setup. Pass a unique label, the actual RAM size in GiB, and a **single** phase. A new folder is required. `--baseline` names the other arm. FreeToken offload is always included. `verify` checks the ordered attempts even when a trial stops early. A failure in either command returns nonzero.

```bash
run_ft_pair() {
    local label="$1" ram="$2" phase="$3" out
    shift 3
    out="$LAB/$label"
    [ ! -e "$out" ] || return 2
    "$PY" -B "$P/run_paired.py" run --ram-gib "$ram" --phase "$phase" \
        --out "$out" --data "$D" "$@" || {
        if [ -d "$out" ]; then
            "$PY" -B "$P/run_paired.py" verify --out "$out" --data "$D"
        fi
        return 2
    }
    "$PY" -B "$P/run_paired.py" verify --out "$out" --data "$D"
}
```

Choose one line for the independent machine in use. Inspect its results before moving on. Select commands individually.

| RAM | First experiment |
|---|---|
| 16 GiB | `run_ft_pair m16-vm-pilot 16 pilot --model "$Q4" --baseline metal --slots 55 --source "$UP/vllm-project_vllm-metal"` |
| 48 GiB | `run_ft_pair m48-stock-pilot 48 pilot --model "$Q4" --baseline stock --slots 96` |
| 64 GiB | `run_ft_pair m64-bf-quality 64 quality --model "$BF16" --weights bf16 --baseline stock --slots 55` |
| 256 GiB | `run_ft_pair m256-stock-pilot 256 pilot --model "$Q4" --baseline stock --slots 96` |

Only use 16 GiB for Q4 offload pilot or short replay with 55 or 96 slots. Use the existing BF16 quality acceptance procedure separately before drawing conclusions about BF16. The 256 GiB plan here is limited to this model family and grants no permission to run unrelated workloads.

| Follow-up on an eligible host | Example |
|---|---|
| Q4 fixed history with native numbered-expert loading | `run_ft_pair m48-rapid-r 48 replay --model "$Q4" --baseline rapid --slots 96 --source "$UP/raullenchai_Rapid-MLX"` |
| Q4 per-layer pool, same total bytes | `run_ft_pair m48-stream-r 48 replay --model "$Q4" --baseline streamlx --slots 96 --source "$UP/srcterm_streamlx"` |
| Q4 held-out likelihood | `run_ft_pair m48-quality 48 quality --model "$Q4" --baseline stock --slots 96` |
| Resident CLI control | `run_ft_pair m48-resident 48 apple --model "$Q4" --baseline resident --slots 96` |
| Upstream long shape | `run_ft_pair m256-apple 256 apple-long --model "$Q4" --baseline stock --slots 96` |
| One SiliconBench request, then inspect coverage | `run_ft_pair m48-chat 48 silicon --model "$Q4" --baseline stock --slots 96 --silicon "$UP/WindChimeRan_SiliconBench"` |
| Four preselected chats in balanced rounds | `run_ft_pair m48-panel 48 silicon-panel --model "$Q4" --baseline stock --slots 96 --silicon "$UP/WindChimeRan_SiliconBench"` |

For a full matched Q4 comparison use 96 slots across all arms on the **same machine**, with one label per baseline, phase and capacity. A second series at 192 slots doubles all expert budgets. The 55-slot arm is comparable to the earlier capacity but other protocol details differ. `--ft-policy slru` is a separate Q4 sensitivity test. Preserve every attempt, including failed and unstarted jobs. Never compare results across different weights, quantization layouts, prompt histories, router settings, chips or page states as a single speedup.

## Protocol and interpretation

All jobs use batch 1, one request at a time, prefill chunks of 4, 24 layers with 60 routed experts per layer, the original shared expert, unnormalized selected probabilities and four active experts. Every job starts a new process. Each performance phase also repeats with the same model and a new KV cache in that process. Balanced phases run four matched rounds per key, with the starting arm reversed twice. No automatic retry or trimming occurs.

| Phase | Work and admission | Total workers |
|---|---|---:|
| `pilot` | Three raw prompts, 13/10/25 input IDs, greedy 32 counting EOS. Q4 on all eligible arms or BF16 diagnostics only. | 6 |
| `quality` | 16 disjoint WikiText-2 test windows, 512 scored positions, 16 ARC-Easy test questions with 64 choices. Independent of greedy agreement. 48+ GiB Q4, 64+ GiB BF16. | 4 |
| `replay` | Three Q4 forced traces, 32 tokens each, new KV on repeat. Includes six greedy checks. | 30 |
| `apple` / `apple-long` | Upstream random prompt 32+32 on 48+ GiB, 2048+128 on 64+ GiB. Q4, seed 0, one warmup and one timed trial per process, six greedy checks. | 14 |
| `silicon` | First frozen Q4 chat, 325 input IDs and up to 64 generated IDs. One diagnostic pair plus six greedy checks, 48+ GiB. | 8 |
| `silicon-panel` | Cases 0, 6, 8, 13, selected before inference by prompt length and maximum output. Single-turn, greedy, EOS stops, six greedy checks, Q4 on 48+ GiB. | 38 |

- Only the CLI's load stopwatch and generation boundary are instrumented for paired measurements. The tests also invoke the production `ft generate --backend mlx` parser, loader and generation routine. The resident arm requests `auto` and must select resident. The component arms share an MLX-LM backbone. They do not represent the full serving stacks.
- `metal` uses [vLLM-Metal](https://github.com/vllm-project/vllm-metal/blob/23112426d13b0443c841b757376ae10f5d1a4e04/docs/moe_offload.md) with three projection slots per expert. `rapid` uses the [Rapid-MLX disk stream patch](https://github.com/raullenchai/Rapid-MLX/blob/022f1f90a5797d56ace082342f348bbe4ede607f/rapid_mlx/disk_stream_patch.py) on lazy Q4 weights, 48+ GiB only. `streamlx` maps numbered Q4 rows to [StreamLX](https://github.com/srcterm/streamlx/blob/a4e63fd4eeb22c9ce2c907e89d889a58a03ef961/streamlx/pool.py) without merging noncontiguous rows. It needs `os.preadv` and 96 or 192 slots. It reports ordinary cache hits and misses separately from prefill sweeps. Compare byte budgets and request-level measurements across cache types. Projection hits and full-expert hits have different denominators.
- The retained budget excludes shared weights, temporary buffers, KV, the allocator and the OS file cache. Loads have a separate clock. Decode uses `(N - 1) / (last - first)` for model token timestamps. Apple also retains its own prompt and generation metrics. The Apple workload uses a preloaded object and disables automatic wired-limit adjustment. Loopback TTFT ends on the first nonempty content chunk. Its decode denominator ends at the client's completion time, with real backend token usage, never SSE chunk count.
- The HTTP bridge binds to loopback, accepts a nonce-protected single request and closes. It rejects tools, unexpected bodies and missing or approximate usage. Output IDs and content are hashed. No agent track, model registration, general service, paper replication or leaderboard score is claimed.
- Each performance series requires exact paired output and stable repeat histories. A quality comparison preserves numerical differences even when greedy decoding diverges. Forced histories may have different natural top-1 predictions. Review those separately. WikiText PPL, per-window NLL, FP32 target log probabilities, margins and raw/length-normalized choice scores are diagnostic. The small samples provide no standalone accuracy claim.
- The first request is fresh **in process state**. Full SHA-256 verification touches file pages before testing. The harness records pre/post page residency via `mincore`. It makes no cold-SSD claim. Process-attributed Darwin disk reads, logical preadv bytes and actual physical NAND traffic are distinct. Only the first two are available here. Process peaks and whole-machine observations cover both requests and appear in both state views. Request disk deltas and MLX peaks have narrower boundaries. Do not add RSS, physical footprint, MLX usage and system memory together.
- The verifier recomputes manifests, event order, attempt hash links, prompt and continuation hashes, cache limits, timing denominators, sensor validity and summaries. This catches accidental changes and protocol drift. The files are unsigned local evidence. Exit 2 includes refusals, unsafe or incomplete runs and divergence. Only complete repeated phases have speed aggregates, split by prompt and state, with per-pair differences and ratios. Use the original attempts to distinguish a pressure stop, an explicit OOM marker, a timeout and an unknown process failure.

### Resource gates

The runner requires native Apple Silicon, Metal GPU, the selected tier, AC power, normal thermal and pressure state, and seven one-second-spaced checks before each child. It checks during checkpoint hashing and waits 45 seconds between workers. The nominal polling interval during work is 250 ms plus probe overhead. Admission needs at least 55% free by the macOS pressure command, and available RAM covering the MLX limit plus headroom. Limits are 8/4 GiB for 16 GiB machines, 12/8 for larger Q4 hosts, and 36/8 for BF16. The MLX cap must fit within 90% of the recommended working set. The allocator cache cap is 32 MiB. Safety checks reject missing readings, non-normal pressure or temperature, power changes, free percentage at or below 30, loss of headroom and swap growth from the initial reading (64 MiB at admission or 256 MiB while running). A single child is supervised at a time. Keep operator oversight throughout.
