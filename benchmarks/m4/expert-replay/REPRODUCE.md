# Verify the M4 BF16 expert replay

Run the following commands from `benchmarks/m4/expert-replay` in a checkout or an extracted GitHub source archive. The timing archive was recorded on an Apple M4, 16 GiB, macOS 26.6.2, with Python 3.12.13 and MLX 0.32.3. All reported times belong to that experiment.

## 1. Audit the public record offline

Use Python 3.9 or newer. No package installation, model, Apple device, network access or accelerator is needed. The first command checks the publication manifest. On Linux, `sha256sum -c SHA256SUMS` also works.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B -S analyze.py --verify
python3 -B -S -m unittest discover -s tests -q
```

The verifier reconstructs the 24 workers, six counterbalanced blocks, 384 windows and 12 adjacent process pairs from [raw events](raw/). Each process pair contributes multiple cases and phases to the 216 rows of [pairs.csv](results/pairs.csv). The tests independently simulate both LRU update rules. Each arm used 8 or 24 retained experts at 16.5 MiB apiece. The brief English trace is a prefix of the long English trace and is excluded from the 96-position primary result. `serial_en32` has units of time per single-expert request. Other times refer to one position with four routed experts. See [the original frozen protocol in Chinese](PROTOCOL.md) and [English results](README.md).

The [original freeze](freeze.json) lists 17 digests. The 15 distributed inputs and worker files retain their original bytes. The other two digests refer to locally generated `evidence/routes.json` and `evidence/reference.npz`. [Public routes](evidence/public-routes.json) keep input and expert IDs, with activation bits and route scores omitted. [Recorded errors](evidence/recorded-errors.json) give relative L2, maximum row relative L2 and maximum absolute error in that order. Offline checks compare recorded scalar diagnostics and digest references. They cannot recalculate errors from withheld vectors or prove their contents. See [data terms](NOTICE.md).

Each `raw/s*-b*-*/stdout` contains one JSON event per line. The unmodified formal streams are bound to the [original digests](raw/original-sha256.json). In `record.json` the four process counters are physical footprint, lifetime maximum footprint, cumulative disk bytes read and sampled RSS in bytes. Before publication machine-local roots in command arguments and preflight stack traces were replaced with placeholders. The original digest list also covers local-only artifacts. `SHA256SUMS` covers the distributed files. The post-run analyzer uses stable summation for identical CSV reconstruction across Python versions.

## 2. Build a clean Apple Silicon environment

Requirements are an Apple Silicon Mac compatible with the [pinned wheel](https://github.com/FlashML-org/FreeToken-metal/releases/tag/v0.0.2), Git, uv, a local Python 3.12 interpreter and the existing [BF16 snapshot](evidence/model.json). The setup script fetches source at the recorded upstream commits and installs pinned dependencies in a new directory. It does not fetch model weights. Use a new path outside this repository. Treat the output as local scratch space.

```sh
BASE="$(mktemp -d)"
sh prepare_mac.sh --dry-run "$BASE/env"
sh prepare_mac.sh "$BASE/env"
. "$BASE/env/environment.sh"
export DEST="$BASE/check"
zsh reproduce.zsh --dry-run
zsh reproduce.zsh --inputs-only
```

The default model location is the Hugging Face Hub cache for `Qwen/Qwen1.5-MoE-A2.7B` at `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`. For a non-default cache, export `MODEL` pointing to that immutable snapshot directory before the dry run. Preserve the Hub links to the content-addressed blobs. The checks require all eight original shard headers and the tokenizer, with the selected 180 projection matrices read from the first shard.

The dry run checks source, binary and header pins without importing MLX. The input check then hashes 1,038,090,240 bytes of real expert projections, reconstructs the three routes twice, runs both real cache pilots, and regenerates the independent CPU FP32 reference. Private data goes under `DEST`. It fails closed on a hash mismatch, including hardware-dependent floating-point differences. The initial setup and input checks were exercised in fresh environments on the recording Mac.

## 3. Collect new measurements

Run only when the machine is idle enough for serial GPU work. Set `DEST` to another new directory. The wrapper repeats validation before launching any formal workers.

```sh
export DEST="$BASE/new-run"
zsh reproduce.zsh --run
"$V" -B "$DEST/frozen/analyze.py" --raw "$DEST/raw" --out "$DEST/results" --verify
```

The local path reads the regenerated FP32 reference and the new workers' actual arrays to recompute numerical errors. It verifies accuracy gates and repeat consistency. The archived timings stay unchanged. A different host may produce different results or fail the exact input digest checks. Keep failures and interrupted blocks separate.

The original run used the same frozen worker and block commands. The convenience wrapper and publication verifier were prepared afterward. The original logs include [two preflight failures](preflight/) caused by a missing standalone shard index and an import collision. Both were corrected before the freeze. The experiments use pre-existing Qwen weights in a single routed layer. The official [model registry](https://github.com/FlashML-org/FreeToken-metal/blob/2569f221843762823a22cc1395446f097780d09a/python/ftmetal/models/register.py#L121-L164) excludes the complete Qwen2MoeForCausalLM architecture. No full-model timing can be inferred from this entry point.

## Interpretation and follow-up

Both workers touched the same bytes and token routes under equal retained-byte budgets. The official service resolves four requests together and uses its own read policy. The MLX adapters admit experts individually. Report their hit counts alongside elapsed time. The measured page-cache residency was 100% at both ends of every window, and process-attributed disk read deltas were zero. The native service's aligned read requests are a different metric. Every worker used a throwaway warm-up, though some first-position overhead can remain. [real96.csv](results/real96.csv) includes a sensitivity check excluding the first position of each input.

A useful follow-up is to compare equal four-expert admission semantics under independently observed file-page states, then compare complete inference only with a checkpoint that both engines actually support. The grouped arm keeps eager loading to isolate its forward path. It does not exercise the full performance profile.
