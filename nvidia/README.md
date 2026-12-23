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
| `gpumodel/prefill.rs` | prefill: encoder for every token, bounded decoder replay or full dependency cone, grouped expert GEMMs |
| `experts.rs` | VRAM expert stores (residency table) and the hugepage RAM arena |
| `handoff.rs` | mapped-memory exchange + CPU expert worker thread |
| `topk.rs` | GPU radix top-k / candidate blocks for the sparse indexer |

## Prefill checkpoint

The [October 25 profile](../bench/results/2026-10-25-prefill/README.md) measures about 1,008 tok/s for fresh 8K prompts
with an 8K chunk and 256K context allocation. Its four prefill options remain off by default. `prefill-bench` records
cold and warm full-prompt passes with state reset between rounds; `t16-prefill-audit` compares the new kernels
against their unchanged references. Both require the `cuda` feature.

### Four-stream Attention experiments

The Linux two-GPU batch path has two optional switches, both off by default.

* `DSX_BATCH_OA4=1` groups four O-A projections per GPU into a single
  Q8 launch for four-row batches. The peer receives only its half of each
  input row. Both GPUs keep the original output stride and split-K reduction.
* `DSX_BATCH_OA4=8` enables the grouped path and computes eight output
  channels per block for 1024 × 4096 Q8R groups. It reuses input loads
  across channels while preserving the split-K reduction order. Other
  group shapes keep the existing grouped kernel. Both 1 and 8 support
  direct peer placement with `DSX_BATCH_MERGE=2`. In a two-run interleaved
  test on dual 5070 Ti cards, O-A time over 40 layers fell from 2.393
  to 1.488 ms per four-row step. Internal decode throughput increased
  from 95.40 to 97.09 tokens/s.
* `DSX_BATCH_SKIP_EMPTY=1` requires `DSX_BATCH_SPARSE=1`. Each sparse tile
  checks its 32 indices together. A fully masked tile emits a zero partial
  with the usual maximum sentinel and skips QK and PV. This preserves the
  index stride and merge order, including for ragged batches. The vote
  still costs time when all tiles are populated.

These experiments use the split-and-merge approach also explored by
[FlashInfer](https://docs.flashinfer.ai/api/attention.html), sparse decoding
in [FlashMLA](https://github.com/deepseek-ai/FlashMLA), and the idea of
mapping a group of projections to one grid described in the
[CUTLASS grouped scheduler guide](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html).
The kernels use DSX's existing CUDA code and require no new dependencies.

For comparisons, keep `DSX_BATCH_STAGE` fixed. Bit 0 copies Q to the peer,
bit 1 stages the window, and bit 2 stages indices. The dual 5070 Ti test
host normally uses 3. The separate `DSX_Q8R4=1` option changes summation
order. Compare outputs with the same Q8R4 setting.

With `DSX_Q8R4=1`, set `DSX_Q8_QUAD_ROWS=4` to specialize eligible Q8R4
projections for exactly four tokens on both GPUs. Values 1, 2 and 4 specify
output rows per warp. Other values retain generic dispatch. The generic
kernel already shares weights across tokens. Specialization unrolls the
token loop and removes tail checks for complete tiles. On dual 5070 Ti
with Halo and `DSX_BATCH_OA4=1`, the four-row variant reached 87.82
aggregate internal decode tokens/s vs 84.02 generic (two short-context
rounds, 384 output tokens per stream). Other batch sizes are unchanged.

### Four-stream sparse attention and Halo

`DSX_BATCH_PREFIX` on the NVIDIA host is a bitmask, default 0.
Bit 0 reduces each GPU's sparse tile and merge grids to cover the longest
visible top-k prefix assigned to it. The index buffer keeps its original
pitch. Bit 1 bypasses scoring when all keys fit and the candidate mask
cannot exclude any. Candidate selection and cache updates still run.
Use `DSX_BATCH_PREFIX=1` for the short-context four-stream experiment.
With four 60-token prompts and 384 generated tokens per request, this
changed internal aggregate TG from 86.02 to 89.10 tokens/s over two
rounds. Once a device has a row with a full top-k list, its grid is full.

Set `DSX_HALO_TUNE4=1` on the Halo worker to enable the optional four-row
T16 batch dispatch in a rebuilt HIP library. It selects the unroll factor
and lane mapping from quantization, distinct expert count and number of
active expert/token pairs. It does not drop routes. The default is off.

With remote session KV, `DSX_BATCH_STAGE=11` adds bit 3 to stage 3.
It allocates a BF16 peer ring for every compressed layer of each remote
slot. Continuous decode copies only the newly written row (1 KiB for
head dimension 512). A slot change outside multi-row decode, reset or
position discontinuity forces a full copy. Bit 3 requires bit 1 to have
an effect. The mirror consumes window × head_dim × 2 bytes per remote
slot per compressed layer. The default remains unchanged.

`DSX_HALO_FUSE4=1` on a Halo worker built with DSX_BATCH and DSX_FUSED
uses one cooperative launch for 1–6 GPU experts when every expert has
exactly one active row in a four-row request. Two bits per expert select
the input row. Repeated hits, larger groups and unavailable cooperative
launches use the staged implementation. This option is off by default.
It takes precedence over DSX_HALO_TUNE4 for eligible launches.

`DSX_HALO_MULTI4=1` is an additional opt-in for gfx1151. With FUSE4 it
sizes the cooperative grid by T16 format and expert count. It also
enables a grouped cooperative kernel for Q3 experts with repeated hits
(2–6 experts, or one expert serving all four rows). This kernel loads
each GEMV weight tile once per expert and computes the active rows
together. It uses a two-row specialization when possible. Q4 repeated
hits stay on the staged path. Cooperative launches are capped by device
occupancy and fall back to staged execution on launch failure.

Across two passes of 33,253 calls each, average warm submit-to-finish
time fell by 2.7–2.8% relative to FUSE4 alone. These tests used real
T16 weights, historical expert and active-row counts, and synthetic
row masks. All output buffers matched byte for byte.
A separate six-burst four-client HTTP run showed no overall decode
gain (98.95 to 98.93 tokens/s). MULTI4 remains off by default.

### Combined short-context client benchmark

On the dual 5070 Ti + Halo system, six rounds of four simultaneous
streaming requests (60 prompt tokens and 128 generated tokens each)
delivered **91.51 aggregate decode tokens/s** and **61.04 output tokens/s**
including prompt processing. P95 time to first token was 2.954 s. All 24
measured requests completed with zero cached prompt tokens. The host used
`DSX_Q8R4=1 DSX_Q8_QUAD_ROWS=4 DSX_BATCH_OA4=1 DSX_BATCH_PREFIX=1 DSX_BATCH_STAGE=11`
and the peer used `DSX_HALO_FUSE4=1`. These results cover short prompts only.

### Overlap query copies and sparse attention

`DSX_BATCH_OVERLAP` is an opt-in bitmask, default 0. Bit 0 copies the
remote query range after RoPE while the primary updates KV and indices.
It requires query staging (bit 0 of DSX_BATCH_STAGE). Bit 1 schedules
remote slots first, so peer attention can run while local slots update
their KV. The original row offsets are retained. Full index staging
disables bit 1 because copying all indices would race local updates.
The primary waits for the peer before the output projection.

In a six-round four-client short-prompt comparison with the settings
above, aggregate stream decode rose from 92.09 to 96.62 tokens/s with
`DSX_BATCH_OVERLAP=3`. Sampled sparse attention results matched bitwise
for identical inputs. End-to-end generated text varied between runs.

`DSX_BATCH_MERGE` selects the four-row sparse attention output path.
It defaults to 0. Mode 1 folds inverse RoPE and FP8 rounding into the
split reduction. Mode 2 also writes heads 32–63 directly to the second
GPU's O-A input when TP, grouped O-A and sufficient staging space
are available. Otherwise mode 2 uses mode 1. Other batch sizes and
LoRA use the original path. The existing stream join still precedes O-A.

With the overlap settings above, two instrumented four-row runs averaged
94.05, 91.28 and 97.26 aggregate tokens/s for modes 0, 1 and 2 respectively
(excluding probe steps). Mode 2 reduced median step time from 41.88 to
40.32 ms but increased p95 from 44.74 to 45.52 ms. All 600 sampled mode 2
O-B outputs matched the original path byte for byte on replay of the
same inputs. This check covers only the attention block.

With probes removed, mode 2 and dynamic expert scheduling sustained
98.95 aggregate decode tokens/s across six four-client HTTP bursts
(60 input and 128 output tokens per request, zero cache hits). Including
prefill and queueing, throughput was 65.75 output tokens/s. Median TTFT
was 2.69 s. One mixed burst (97–2365 input, 96–192 output) reached 70.57
decode tokens/s. Setting `DSX_BATCH_ADAPT=0 DSX_PEER_BALANCE=0 DSX_PEER_SUM=0`
together reduced short decode to 63.99 tokens/s. Neither configuration
consistently reproduced identical text at temperature zero. Request
arrival order and slot assignment were uncontrolled.

With the same HTTP workload and `DSX_BATCH_OA4=8`, four-client
aggregate decode reached **101.20 tokens/s** across six bursts
(99.44–102.02 per burst). Throughput including prefill was 67.09
tokens/s, with median/p95 TTFT of 2.661/2.699 s. The mixed burst
reached 71.80 decode tokens/s. All 44 requests completed. As with the
original grouped kernel, none of 12 repeated temperature-zero comparisons
matched in full. The HTTP runs used separate processes and did not
force identical generated tokens.

### FlashInfer Cake on SM120

The [native plugin and setup guide](cake/README.md) enable mixed FP8 window
and FP4 compressed KV storage via `DSX_CAKE_LIB`. This is an opt-in build
for the dual SM120 continuous-batch server. It requires no Python runtime.
Use the H32 PP head split and H64 decode with the existing O-A tile of 8.

The table compares separate HTTP runs on dual 5070 Ti + 9950X + Halo.
Short decode uses six four-client bursts (60 prompt and 128 output tokens
per client). The mixed burst uses 97, 575, 1265 and 2365 prompt tokens.
Rates are aggregate tokens/s. TTFT is the median in seconds.

| Path | Short TG | Short incl. PP | Mixed TG | Mixed TTFT | Mixed incl. PP |
|---|---:|---:|---:|---:|---:|
| DSX BF16 storage | 101.20 | 67.09 | 71.80 | 6.385 | 40.13 |
| Cake H64 only | 108.83 | 71.85 | 78.32 | 16.647 | 24.05 |
| Cake H32 PP split + H64 TG | 108.42 | 71.83 | 77.81 | 6.846 | 40.57 |

With four 512256-token slots, the VMM budget for history and index pages
after subtracting PP buffers fell from 6368 to 2720 MiB. These are capacity
estimates from the allocator. The HTTP runs above did not fill those slots.
Generation trajectories and slot assignments varied. Packed storage matched
the previous emulated quantization on synthetic tests. Attention arithmetic
differs and no task-level quality parity is claimed.

### Cake mixed KV, single-stream TP and interleaved TG (TG80)

Dual RTX 5070 Ti, Ryzen 9 9950X and one USB4 Strix Halo peer, DeepSeek
V4.1 Flash 1214 T16. Same server binary, fresh state per layout, no
prompt cache hits. Each workload had 127,999 input tokens across 14
prefill passes. Rates below use summed server pass times for PP and
exclude each first output token for TG (64 tokens generated per slot).

| Workload | BF16 PP tok/s | Cake PP tok/s | PP change | BF16 → Cake TTFT (s) | BF16 → Cake TG tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 128K | 2517.63 | 2520.66 | +0.12% | 51.022 → 50.946 | 26.72 → 27.35 |
| 4 × 32K | 2463.84 | 2530.67 | +2.71% | 52.034 → 50.672 | 79.16 → 88.20 |

One run per layout, Cake first. This compares the entire attention and
storage path. All ten long requests returned their retrieval keys.
The 7,999-token prompt plus 256 generated tokens crossed the single-step
mirror limit at 48.95 tok/s with Cake and 48.81 with BF16. During a
separate 7,999-token prefill, the server generated 78 tokens for the
ongoing request with Cake and 80 with BF16. Maximum client gaps on the
ongoing request were 0.994 and 0.961 seconds respectively.
See [Cake setup](cake/README.md) for the opt-in configuration.

A separate diagnostic run (TG81) compared 189 TP steps against an H64
replay on the primary packed cache. All 7,560 layer outputs matched
bitwise across 5,120 values each. This checks TP against the same Cake
layout, not numerical equivalence with the BF16 baseline.

### Grouped encoder prefill (TG83 and TG84)

For the four-slot VMM setup above, opt in with

```sh
export DSX_LAYER_PREFETCH=1 DSX_PP_TILES=3 DSX_PP_HC_BF16=1
```

Each non-final group visits layers 0 through 20 in order. At each
layer DSX processes the tiles in causal order and keeps the SSD prefetch
buffer until the final tile drains. This shares SSD reads across tiles.
Expert uploads to GPUs and MoE execution still happen per tile.
Interleaved TG can run at each tile boundary. The last decoder cone
uses the original prefill path.

With a 9,728 row tile and 512K context, two BF16 HC tiles fit in the
existing float residual workspace. The third shares the decoder mask
buffer with the extra FP32 mix coefficients and a single unrounded
embedding vector per row. Non-final groups skip saving decoder masks.
The grouped path adds no persistent GPU allocation. The scheduler
reduces the tile count when there are too few rows or insufficient
scratch. Images and loop adapters use the original path.

Unset DSX_PP_HC_BF16 for the FP32 active tile plus BF16 parking path.
Set DSX_PP_HC_CHECK=1 on that path to check discarded bits. Unset
DSX_PP_TILES or set it to 1 to disable grouping.

One run per configuration on the TG80 hardware with Cake, 127,999
uncached input tokens in each workload. PP rates use summed server
pass durations. GB counts come from the layer prefetch reader.

| Workload | Original PP tok/s | BF16 parking | Native BF16 | Original → native GB | Original → native TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 128K | 2520.66 | 2704.51 | 2961.29 | 543.55 → 255.30 | 50.946 → 43.395 s |
| 4 × 32K | 2530.67 | 2655.03 | 2959.93 | 540.38 → 253.49 | 50.672 → 43.323 s |

Original, parking and native completed in 14, 7 and 6 passes respectively.
All retrieval checks passed. In a separate 32K arrival test on native
BF16, an ongoing request delivered 181 client deltas in 17.298 seconds.
The longest gap over the ongoing response was 1.057 seconds.

### Sharing routed expert uploads across tiles (TG85)

Set `DSX_PP_MERGE_MOE=1` with native BF16 grouped prefill, VMM, TP,
two streaming GPUs and `DSX_PP_PEER_IO=push`. This opt-in path finishes
the attention tiles in causal order and stores their mix coefficients.
Router and shared expert projections stay tile-sized. The engine groups
the routed rows from all tiles by expert, then gathers and scatters using
the row number in the whole group. A hot expert with more picks than
the GEMM workspace allows still splits into multiple launches and may
require another upload. Decoder tails keep the existing route.

Main uses the idle attention projection buffer for FP16 gathered inputs
and the end of Q for FP32 sums. Aux borrows about 576 MiB more from the
expert pool during PP with three 9,728-token tiles. Small route arrays
also expand. TG can run between attention tiles, but cannot interrupt a
merged MoE operation. Unset the flag before startup to revert.

| Workload | Separate → merged PP tok/s | Merged TTFT | Estimated separate → merged staged weight GB |
| --- | ---: | ---: | ---: |
| 1 × 128K | 2961.29 → 3031.79 | 42.394 s | 340.14 → 134.39 |
| 4 × 32K | 2959.93 → 3000.59 | 42.746 s | 317.64 → 126.32 |

One run each against TG84 on the same hardware. Stage counts cover the
four 29,184-row encoder groups only. The separate estimate replays the
merged run's routes and residency once per tile. These are scheduled
weight bytes, excluding activations, resident experts and bus overhead.
They are not PCIe hardware counters. During a separate 32K arrival,
the ongoing request delivered 180 deltas in 17.016 s. Its longest gap
was 0.858 s. All retrieval checks passed.

### Late decoder profile (TG86)

Set `DSX_PP_TAIL_PROFILE=1` for synchronized timings on final passes
without interleaved TG or verification. These are diagnostic runs with
16 output tokens per slot, separate from the 64-token TG85 measurements.

| Workload | Layer 21–39 total | Through attention post | Exposed prefetch wait | Other including MoE |
| --- | ---: | ---: | ---: | ---: |
| 1 × 128K | 3.112 s | 0.251 s | 1.929 s | 0.933 s |
| 4 × 32K | 3.105 s | 0.955 s | 0.867 s | 1.284 s |

The 128-token window includes the query itself. Current PP starts with
2,432 rows per long request at layer 21 and removes 128 at each layer,
ending at 128 rows for layer 39. In both runs the late layers read about
40 GB more expert data than the encoder alone. Most of the single-slot
time is exposed prefetch latency. Shortening local computation can expose
more of that latency. The [SGLang bounded replay approach](https://www.lmsys.org/blog/2026-09-10-deepseek-v41/)
would cap each layer at 128 rows and change the attention boundary.
TG86 retained the full dependency cone. The current default is described below.

### Decoder bounded replay and expert reads

The NVIDIA backend defaults to decoder-side bounded replay on the 40-layer
V4.1 Flash configuration with a 128-token window and the last compressed
KV source at layer 20. This follows the
[SGLang tail-only approach](https://www.lmsys.org/blog/2026-09-10-deepseek-v41/).
The encoder runs over the full input. In the last prompt pass, each
finishing request contributes up to 128 rows to every decoder layer.
The engine masks local positions before the replay boundary while
preserving original RoPE positions, sparse candidate indices and compressed
KV. Short incremental continuations with fewer than 128 fresh rows retain
the prior window. Normal decode, all-logit evaluation and verification
are unchanged. Loop and draft configurations keep the original cone.

This approximation can change logits and answers. Retrieval checks are
smoke tests only. Set `DSX_DECODER_REPLAY=0` to use the full cone. Restart
with a fresh state directory when comparing modes to avoid prefix reuse.

With `DSX_LAYER_PREFETCH=1`, an eligible GGUF final pass uses double-buffered
prefetch through layer 20. Once its uploads finish, one existing buffer
is reused on layers 21–39. Each router determines which experts are
needed before the engine gathers missing weights from NVMe. This changes
I/O scheduling without pruning any additional experts. Use
`DSX_REPLAY_READS=full` to retain bounded replay with whole-layer prefetch.
The full reader is also the fallback if direct I/O is unavailable.
The `routed reads` line reports selected matrix payloads, excluding sector
padding. Add it to the encoder prefetch line for that pass. Tail profiling
reports these blocking reads separately as `routed_us`.

TG87 used one process per reader, native BF16 grouped prefill with merged
experts, and a 9,728-row tile. All runs below use bounded replay and
127,999 uncached input tokens in six passes. Each request generates
64 tokens. PP throughput divides input tokens by summed server pass times.

| Workload | Reader | PP tok/s | Final pass | Final pass weight reads | TTFT |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 128K | Whole layers | 3025.2 | 6.162 s | 77.22 GB | 42.486 s |
| 1 × 128K | Routed | 3125.7 | 4.738 s | 49.72 GB | 41.118 s |
| 4 × 32K | Whole layers | 3070.0 | 6.276 s | 77.03 GB | 41.775 s |
| 4 × 32K | Routed | 3008.3 | 5.565 s | 53.40 GB | 42.639 s |

The final pass includes both the encoder and decoder. The routed portion
alone was 13.75 GB for one slot and 17.72 GB for four slots. Both final
passes were faster with routed reads. In the four-slot run, the first
four encoder groups took 1.55 s longer in total, offsetting that gain.
Each setting ran once. All five long responses retrieved their keys and
matched across the two reader runs. Outputs in the separate interleaved
test differed, though both runs retrieved the requested keys.

A separate TG88 run used `--chunk 10240` with replay and routed reads.
Four 30,720-row groups left a 5,119-row pass for both long workloads.
This removed one encoder traversal. VMM lent PP an extra 184 MiB on
main and 64 MiB on aux compared with the 9,728-row tile.

| Workload | PP tok/s | TTFT | Total reader payload | Aggregate TG tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1 × 128K | 3253.3 | 39.515 s | 193.69 GB | 27.34 |
| 4 × 32K | 3193.6 | 40.169 s | 196.69 GB | 85.96 |

All five keys were retrieved. In the 32K arrival case TTFT increased
from 15.835 to 16.298 s and the ongoing stream delivered 9.08 tok/s
with a 0.913 s maximum gap. The chunk size stays configurable. The
best alignment varies with prompt length. No 4 × 512K run was made
with this new replay setting.
