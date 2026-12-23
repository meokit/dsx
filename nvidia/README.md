# dsx: the NVIDIA runner

The current default model is T16 v1. [Current state](../docs/current-state.md) records integrated kernels,
configuration switches, benchmark provenance and the open static-residency decode check. Without `--features cuda`,
GPU subcommands such as `gen`, `eval` and `cmp` are absent; the CPU reference and GGUF tools remain available.

DeepSeek-V4.1-Flash(-1017) inference for one machine: 2x RTX 3090, i7-12700K, 128 GB DDR4-3200 (or one RTX 5090).
Rust + CUDA uses the cudarc driver API; `CUDA_ARCHS` selects fatbin targets, default sm_86 and sm_120.
Config, readers, block formats, the CPU reference and the server are in [`../core`](../core) (re-exported as `dsx::model`, `dsx::server`, ...). Plan and
numbers: ../DESIGN.md, ../FINDINGS.md, ../bench/RESULTS.md.

## Build

```bash
cargo build --release -p dsx --features cuda    # CUDA_ARCHS=86 for RTX 30xx (default 86,120); binaries in ../target/release
cargo test --release                            # CPU tests (core: formats, numerics, server; CPU expert kernels)
cargo test --release -p dsx --features cuda     # + GPU kernel tests (gemv vs CPU decoders, top-k, handshake)
```

### Experimental long-prompt index scoring

Set `DSX_PP_INDEX_TC=1` for BF16 tensor cores on SM80+ with 32 index heads of width 128.
For RTX 5070 Ti, build with `CUDA_ARCHS=120a` and set `DSX_PP_INDEX_TC=mx` at runtime
to use block-scaled MXFP4. The MXFP4 path repacks already rounded queries and keys in
temporary GEMM storage. The persistent key cache stays BF16. Short passes (under 128
queries), insufficient scratch or a build without SM120a fall back to the BF16 path
on supported GPUs. Decode and speculative verification retain their existing kernels.

Both modes change floating-point reduction order and can change close top-k rankings.
Leave the variable unset for the original scalar path. To compare scores on device 0,
run `CUDA_ARCHS=120a cargo test --release -p dsx --features cuda --test gpu_index_score`.

### Two-GPU expert transfers during prefill

With attention TP and one auxiliary GPU, `DSX_PP_PEER_IO=push` converts the
expert inputs directly into peer FP16 storage. The auxiliary GPU queues its FP32
sum into the main GPU's idle attention workspace. If that space is too small,
the main GPU reads the peer sum directly. Set `DSX_PP_PEER_IO=1` to always use
that direct read. Leave it unset to stage both transfers through pinned RAM.
These settings do not change the attention projections or the decode path.

`DSX_STREAM_MAIN_W` separately weights the main GPU's link when distributing
streamed experts. A lower value gives the auxiliary GPU more work. Resident
experts stay in place. Changing ownership can change floating-point sum order.
On dual 5070 Ti we tested `DSX_STREAM_MAIN_W=0.65` with `DSX_PP_PEER_IO=push`
and `DSX_PP_INDEX_TC=mx` at 9,728 tokens per chunk.

### Single-token attention TP

With `DSX_ATTN_TP=1`, set `DSX_TG_PUBLISH=1` to send the new window row,
optional compressed KV row and selected indices from the main GPU in one
P2P kernel. The existing fork event orders the peer reads. A stale mirror
still uses the full copy path. Off by default. This changes the transfer
path only and keeps the activation format and reduction order.

On two RTX 5070 Ti cards with a 9950X and a USB4 Halo expert worker,
four short greedy requests with adaptive single-token decode averaged
19.74 ms/step with the original transfers and 18.94 ms/step with publication.
These are interleaved internal step timings (3,068 steps across four modes),
including the test-only direct-output variants. With timing probes disabled,
two 384-token requests in separate baseline and optimized server runs
measured 51.53 and 52.78 aggregate decode tok/s (+2.44%) with identical
streamed outputs. Long contexts and concurrent requests remain untested
for this change.

#### Pipelined TP output projection

Set `DSX_TG_PIPE=1` with `DSX_ATTN_TP=1` to publish groups of eight
O-A outputs from both GPUs during GEMV. The secondary GPU writes its O-B
results directly to the main GPU in groups of eight. Each group is one
32-byte contiguous peer write. O-B still waits for both O-A halves,
and the downstream consumer waits for both O-B shards. This opt-in path
leaves prefill, multi-token verification and expert placement unchanged.
It supersedes `DSX_TP_PUSH` for these two projections only.

For the 2,560 × 8,192 O-B shard, [the SM120a microbenchmark](../bench/tp_ob.cu)
measured 27.8 µs for the existing Q8 GEMV and 27.7 µs for the fastest
specialization. We kept the original local kernel. With KV publication
enabled, interleaved CUDA event measurements on two RTX 5070 Ti cards
showed 3.94 → 3.43 ms per generated token across all 40 output projections
(1,532 short-context steps). This includes stream waits and merge work.
With per-layer timers off, two 512-token greedy responses measured
52.52 → 54.23 decode tok/s in separate server runs with byte-identical
streamed choices. This is one paired run with short prompts.

### Experimental prefill attention TP

With two GPUs, `DSX_ATTN_TP=1`, `DSX_PREFILL_REUSE_BUFFERS=1` and the batched
server's auxiliary prefill workspace, enable `DSX_PP_HEAD_TP=1` to split
encoder attention over 32 heads and four output groups per device. Each GPU
computes Q-B through O-A locally. The peer sends rounded FP16 inputs for O-B
to the main GPU. The main GPU still runs the indexer and O-B. During attention,
peer MoE scratch holds a tiled query, window, indices and compressed KV snapshot.

The original path handles decoder visits, spans below 256 tokens, active LoRA,
verification, missing scratch and histories that do not fit. With a 9,728-row
workspace, 199,229,440 bytes fit in the auxiliary output buffer, or 194,560
compressed rows at 1,024 bytes each. This limit applies when the peer needs
a copy of history on the main device. Larger contexts can use both paths.

Use `DSX_PP_HEAD_TP=check` for a short numerical comparison. This runs both
paths, reports differing O-B values and maximum absolute error per eligible
layer, and continues with the staged output. It synchronizes and downloads
full activations, so disable it for speed measurements.

## Commands

| | |
|---|---|
| `dsx ref --model DIR --ids ...` | CPU reference forward, token by token, exact model.py semantics (FP8/FP4 checkpoint dir, or a GGUF + `--engram DIR`) |
| `dsx cmp --model M --ids ...` | GPU decode next to the CPU reference, per-token logit diff; `--no-ref -n N` decodes greedily; `--main-gb/--aux-gb/--arena-gb` place experts |
| `dsx gen --model GGUF --engram DIR --ids @file -n N` | chunked prefill, then decode; `--check` reruns the prompt token by token and compares; `--bench-verify T` / `--check-verify T` time / check T-token verify passes |
| `dsx eval --model GGUF --engram DIR --eval DIR` | KL / top-1 / perplexity on Lucebox's eval set (`--decode`: token by token; `--from N`: positions N+) |
| `dsx spec --model DIR --ids ...` | DSpark (the checkpoint's draft stack) acceptance on the CPU reference |
| `dsx merge FIRST_SHARD OUTPUT` | join split GGUFs and verify tensor bytes |
| `dsx split INPUT PREFIX --shards N` | split a GGUF and verify tensor bytes |
| `dsx score --model GGUF --tokenizer FILE --request JSON --continuation TEXT` | use `dsx score --help` for request/continuation teacher-forced scoring arguments |

Debug: `DSX_DUMP=dir` (per-layer residual streams, ref vs GPU), `DSX_ROUTES=1` (expert picks), `DSX_PROF=1` (time per section),
`DSX_SYNC_MOE=1` (old host-synchronous expert path), `DSX_MOE_DEVICE=1` (device-driven expert kernels in the sync path),
`DSX_OLD_MOE=1` (VRAM experts keep their GGUF blocks and run moe_gu / moe_down instead of the repacked int8-mma kernels).
Placement experiments: `DSX_GPUS=0,2`, `DSX_AUX_ADAPTIVE=1/0`, `DSX_AUX_STREAM=1/0` (other GPUs' share of prefill's
expert stream), `DSX_STREAM_MAIN_W=x` (the main GPU's weight in that split, default 2), `DSX_ADAPT=N`, `DSX_ADAPT_AUX=N`
(in-flight swaps on other GPUs), `DSX_DECAY=x` (usage decay per token, default 0.97), `DSX_ROUTE_BIAS=x` (selection
bonus for VRAM experts; changes the model's routing). Profiling: `DSX_EVPROF=1` (GPU event times per decode stage).
Sensitivity: `DSX_NOISE=A-B:REL` (Gaussian noise on layers A..B's routed expert outputs in prefill).

## Layout

Implementation filenames below are under `nvidia/src/`. The `../core/src/` entry points to the shared core from this README’s directory.

| file | |
|---|---|
| `../core/src/` | `gguf.rs`, `safetensors.rs` (mmap readers), `formats.rs`, `numerics.rs` (block decoders: Q8_0, Q2_0, PTQ1_0, Q3_K, Q6_K, FP8 32x32, FP4; fake quant; RoPE + YaRN), `model.rs` (config, weight handles, the CPU reference forward), `dspark.rs` (draft stack reference), `server/` |
| `server/real.rs` | the GPU engine behind the server (prefix reuse, snapshots) |
| `cpu/` | AVX2 expert kernels (with AVX-VNNI or AVX-512 VNNI where the CPU has it), pinned thread pool, per-layer CPU MoE |
| `gpu.rs` | CUDA boundary: contexts, buffers, hugepage host memory, launches, cuBLAS, stream flag ops |
| `kernels/` | `dsx.cu` (dense path, attention, compressor, indexer, router, prefill helpers), `moe.cuh`, `expert_fast.cuh` (repacked VRAM experts, int8 mma, T tokens), `topk.cuh` |
| `gpumodel.rs` | GPU decode: GPU roles by measured link, dense half on the main GPU, experts on every GPU and the CPU, sync-free per-layer handoff |
| `gpumodel/prefill.rs` | prefill: encoder for every token, decoder dependency cone, grouped expert GEMMs |
| `experts.rs` | VRAM expert stores (residency table) and the hugepage RAM arena |
| `handoff.rs` | mapped-memory exchange + CPU expert worker thread |
| `topk.rs` | GPU radix top-k / candidate blocks for the sparse indexer |

## Prefill checkpoint

The [October 25 profile](../bench/results/2026-10-25-prefill/README.md) measures about 1,008 tok/s for fresh 8K prompts
with an 8K chunk and 256K context allocation. Its four prefill options remain off by default. `prefill-bench` records
cold and warm full-prompt passes with state reset between rounds; `t16-prefill-audit` compares the new kernels
against their unchanged references. Both require the `cuda` feature.
