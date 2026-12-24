# dsx for dual RTX 5070 Ti and Strix Halo

This fork of [lxe/dsx](https://github.com/lxe/dsx) targets **two 16 GB RTX 5070 Ti GPUs** on a Ryzen 9 9950X host
with 64 GB DDR5 and a Crucial T710 NVMe drive. A **Ryzen AI Max+ 395 (Strix Halo)** worker
with 128 GB of unified memory connects over a dedicated USB4 DMA link.
It runs one [DeepSeek-V4.1-Flash-1214 T16](https://huggingface.co/lxe/DeepSeek-V4.1-Flash-1214-dsx-t16) model
with four active slots. Short prompts reached **60.32 tok/s on one stream** and
**74.17 tok/s across four streams** during decode. In an earlier **4 × 512,000-token** test, all four requests returned the
correct retrieval code at **2,333 tokens/s combined prefill** and **48.67 tokens/s combined decode**.

The separate [single-session DSpark profile](bench/usb4/service/README.md#grouped-single-session-prefill)
reached **2,840 tok/s** on a 127,975-token prompt and **2,965 tok/s**
on a 511,976-token prompt using grouped prefill and split attention heads.
The four-slot service remains the default.

The 252 GB model exceeds the primary host's RAM and VRAM combined. During prefill, both GPUs
split encoder attention by head and process multiple prompts together while the NVMe drive
streams upcoming expert weights. During decode, the 9950X and Halo worker compute routed experts
alongside the GPUs. As context grows, the engine reallocates GPU memory from experts to KV caches.

**Decoder replay is now on by default** for ordinary NVIDIA V4.1 Flash 1214 prefill.
Layers 21–39 keep the final 128 prompt positions per request for local attention.
Layer 20 still supplies full compressed history. This approximation can change
generated text. Set `DSX_DECODER_REPLAY=0` before startup for the previous
2,432-row dependency cone. The earlier benchmark figures above predate this
change. See [replay and expert reads](nvidia/README.md#decoder-bounded-replay-and-expert-reads).

## NVIDIA batch prefix cache

Each idle slot keeps its live KV and up to two prompt checkpoints. On admission,
the scheduler matches formatted token IDs against idle slots and chooses the
longest safe continuation. A matching prompt can reuse its raw logits with new
sampling settings. A branch can rewind to a retained prompt boundary. Earlier
divergence requires a cold prefill. Concurrent requests cannot borrow an active
slot. Restarting clears the cache.

The checkpoints store sliding windows and compressor state in pinned host RAM.
Keeping idle KV mapped can reduce GPU expert residency. Set
`DSX_BATCH_PREFIX_CACHE=0` before startup to reclaim KV on completion.
The OpenAI response reports hits in `usage.prompt_tokens_details.cached_tokens`.
Use this configuration with trusted clients sharing a cache domain.

### Incremental prefill on the dual-GPU service

For a single active cache hit with up to 192 new tokens, DSX runs up to eight
consecutive prompt rows per step through causal attention and the decode
expert workers. Only the final row needs vocabulary logits. The scheduler
checks for arrivals between steps. This uses known input tokens and needs
no draft model. Set `DSX_DELTA_ROWS=0` to disable this path.

With `DSX_ROUTED_READS=1`, final continuation passes below 1,024 combined
rows can read just the missing routed experts instead of prefetching entire
layers. `DSX_DELTA_ROUTED=0` restores the earlier prefetch threshold.
Both knobs apply at server startup. The timings depend on SSD traffic,
slot placement, context length and expert reuse.

For these small causal passes, the indexer uses the BF16 tensor-core
scorer on supported hardware. A different reduction order may change
near-tied rankings. With Cake and a remote slot, the GPU holding the
compressed KV computes sparse attention locally. Queries, the short
window, indices and output cross PCIe. Set `DSX_DELTA_INDEX_TC=0` or
`DSX_DELTA_PEER_ATTN=0` to disable either change. `DSX_DELTA_PROFILE=1`
adds synchronized timing per step and affects latency. Indexer and sparse
kernel times are included in the attention total.

The Halo service enables `DSX_HALO_BATCH8=1` with the matching HIP library.
On a cached 128K inventory prompt, six paired variations of a short follow-up
averaged 1.342 s to first token with Halo CPU execution and 1.257 s with HIP.
These are instrumented engine times excluding queueing. Both paths used the
same host routing cost. See the [HIP worker notes](nvidia/hip/README.md).

The USB4 service now enables GPU reduction for fully resident Halo
batches and BF16 transmission of summed results. BF16 can change output
tokens. For a 128K inventory prefix, four varied 158–160 token extensions
averaged 1.184 s to first token with CPU reduction and FP32 replies,
1.141 s with BF16 replies alone and 1.137 s with both changes. The
incremental effect of GPU reduction was within run-to-run variation.
The USB4 service sets `DSX_DELTA_WIDTH=16` for cached single-session
extensions of up to 192 tokens. The engine defaults to 8. Widths 9–16
require the Cake/T16 path and matching rebuilt server, worker and HIP
library. Routing and expert dispatch span the full microbatch. The service
keeps four slots. With `DSX_Q8R4=1`, full 16-token tiles use a native
Q8 kernel for aligned large projections and TP shared experts. The TP
O-A kernel processes four groups per GPU in one launch. Smaller tails
and unsupported projections retain the existing fallback.

Before the native Q8 change, on a warm 127,977-token cached prefix, median server prefill
times for 159 additional tokens were 1138.5, 1108, 1077.5, 1051.5 and
1049.5 ms at widths 8, 10, 12, 14 and 16 (four samples each). With six
different extensions the medians at widths 8, 12 and 16 were 1137, 1080
and 1040 ms. One width-12 request took 4655 ms. These timings exclude
queueing, client overhead and decode.

With width fixed at 16, the following medians come from interleaving
three implementations in one server process on that same cached prefix.
Each cell covers six requests. All returned the expected six-digit code.

| Incremental prefill | Two 8-row tiles | Native Q8 | Native Q8 + grouped O-A |
|---|---:|---:|---:|
| Fixed 159-token suffix | 1070.5 ms | 1001 ms | 977.5 ms |
| Six different suffixes | 1025.5 ms | 958.5 ms | 934 ms |

[The CUDA microbenchmark](bench/delta_q8.cu) compares both paths on
synthetic data and checks bitwise equality, including output padding.

## Current USB4 service profile (TG89)

The [TG89 user services](bench/usb4/service/) use Cake mixed KV, grouped
native BF16 prefill, merged MoE, decoder replay and routed expert reads.
The server binds to loopback on port 18090 with four slots, 512256 context
and 10240 prefill rows. Three short-prompt bursts per width, 256 output
tokens each, yielded median aggregate decode rates of **58.04, 69.08 and
95.08 tok/s** at concurrency 1, 2 and 4. Aggregate decode divides the
completion count excluding each first token by elapsed time from earliest
first to latest last delta. A separate 4 × 32K retrieval burst generated
384 tokens per request at 98.55 tok/s. The first output gap reached 1.53 s
during expert pool restoration. These runs used no speculative decoding.

## Short-context streaming load test

One T16 server handled 46 requests in 14 bursts on 2026-12-23. Each request used a
60-token prompt, zero cached tokens and 128 output tokens at temperature zero. A separate
32-token warm-up was excluded. The eight-client bursts shared four active slots.

| Clients | Completed | Output tok/s end to end | Decode tok/s total | First token median / P95 | Completion P95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 6/6 | 39.37 | 60.32 | 1.146 / 1.186 s | 3.312 s |
| 4 | 24/24 | 49.78 | 74.17 | 3.471 / 3.521 s | 10.391 s |
| 8 | 16/16 | 50.15 | — | 8.538 / 13.707 s | 20.475 s |

All requests reached the 128-token limit, for 5,888 measured output tokens. Eight of
the sixteen requests in the eight-client test queued for over one second, with a maximum
queue time of 10.28 s. Doubling the client count from four to eight added only 0.37 tok/s
of end-to-end throughput. Four active clients are a better fit for interactive use here.

End-to-end throughput divides all generated tokens by summed burst durations, from first
submission to last stream completion. Decode throughput excludes each first token and uses
the interval from the earliest first token to the last completion in each burst. With eight
clients, queueing and prefill overlap generation, so only end-to-end throughput is shown.
First token includes reasoning text. P95 uses nearest rank and represents the maximum for
the six single-client samples and the sixteen eight-client samples.

The run used `--batch 4 --ctx 512256 --chunk 9728 --arena-gb 44`, adaptive placement,
no speculation and the [persistent HIP worker](nvidia/hip/README.md#usb4-wake-timing-for-single-token-decode).
The host set `DSX_TG_PIPE=1 DSX_TG_PUBLISH=1 DSX_PEER_COST_PCT=80 DSX_PEER_WARM=reply`.
The worker can send the 64-byte reply header during the GPU down projection for eligible
single-token calls. Multi-row calls use the existing batch path. The default remains `off`.

Run the [streaming client](bench/usb4/load.py) against an idle local server on port 18090.
The [report](bench/usb4/report.py) reads the client's JSON lines. [Recorded samples](bench/usb4/results.jsonl)
contain timings and usage counts only.

```sh
python3 bench/usb4/load.py > /tmp/dsx-load.jsonl
python3 bench/usb4/report.py < /tmp/dsx-load.jsonl
```

## Long-context results

| Concurrent requests × input per request | Prefill (tok/s total) | Decode (tok/s total) | Decode (tok/s per stream) | Time to first token |
|---|---:|---:|---:|---:|
| 1 × 128K | 2,495 | 35.97 | 35.97 | 51.47 s |
| 4 × 32K | 2,560 | 68.74 | 17.19 | 50.10 s |
| 4 × 512K | 2,333 | 48.67 | 12.17 | 878.65 s |

Each row is one uncached run with 128 generated tokens per request, greedy sampling, full routing
and no speculative decoding. Prefill counts all input tokens over server prefill time. Four-stream
decode counts tokens during the common generation interval. Time to first token runs from the first
request submission until every stream has emitted a token. K denotes 1,000 tokens. The first two runs used 127,999 input
tokens in total each. The last used exactly 2,048,000 across four slots with `--ctx 512256` to allow
room for generation. Each run measured one simultaneous burst.

An earlier single-stream 500K run measured 2,249 tok/s prefill and 31.19 tok/s decode before
the peer transfer and encoder attention changes.

## Fork benchmarks · Dual RTX 5070 Ti + Strix Halo

| Host | Hardware | Work |
|---|---|---|
| Primary | Ryzen 9 9950X, 64 GB DDR5, 2 × RTX 5070 Ti 16 GB, Crucial T710 2 TB NVMe | Model file, 44 GB pinned expert cache, attention and shared experts split across GPUs, local routed experts |
| Expert worker | Ryzen AI Max+ 395 (Strix Halo), Radeon 8060S, 128 GB unified memory | CPU and HIP routed experts, connected over a point-to-point USB4 DMA link |

The long-context runs used `--batch 4 --chunk 9728` with two KV slots per GPU. The 128K and
four-way 32K runs used the same optimized paths as the [four-way 512K build](https://github.com/meokit/dsx/commit/52a978c22f6da787c1dd1d66b93808ea890759a7).
Build with `CUDA_ARCHS=120a` and add the following settings to the two-host configuration below.
See the [NVIDIA runner guide](nvidia/README.md) for hardware requirements and fallback paths.

```sh
export DSX_PREFILL_REUSE_BUFFERS=1 DSX_PP_INDEX_TC=mx DSX_PP_HEAD_TP=1
export DSX_PP_PEER_IO=push DSX_STREAM_MAIN_W=0.65
```

### Earlier short-context measurements

These tests used `--ctx 512000` per slot. Four simultaneous retrieval prompts of 8,625–8,874
tokens returned all four reference numbers correctly.

#### Decode throughput

| Workload | Batch baseline | Adaptive placement only | Adaptive placement + single-stream path |
|---|---:|---:|---:|
| One stream, Chinese history and Python coding | 32.32 | 40.54 | **50.68** |
| One short request | 35.75 | 38.41 | **48.74** |
| Two short requests | 53.04 | 62.66 | **62.12** |
| Four short requests | 58.59 | 67.26 | **69.78** |

Rates are aggregate tokens/s. The first row uses server decode time for 383 steps per prompt, excluding
the first token. The other rows count streamed text events during the common generation interval, with
128 outputs per request. We report harmonic means for the two original prompts and the two four-way runs.
The single-stream path runs only with one active row, primary-GPU KV and position below 8,192.
Multi-row results vary with prior expert placement and generated text. Adaptive placement raised primary
host reads from about 0.21 to 48 MB per generated token on the original prompts.

### Serving existing streams during prefill

With one stream generating, we submitted three retrieval prompts totaling 3,645 tokens. The engine
kept the prefill memory layout, froze expert placement and ran decode steps between layers.
Resident GPU experts stayed active while the CPU and Halo handled the remainder.

| Policy | Prefill pass | Tokens emitted during pass | Longest output gap |
|---|---:|---:|---:|
| Pause generation | 6.26 s | 0 | 6.81 s |
| One step per layer boundary | 6.54 s | 39 | 0.68 s |
| Also decode while waiting for weights | 6.74 s | 90 | 0.48 s |

The original stream had a 96-token budget and finished during the last run. With a 256-token budget,
it produced 92 tokens during 6.78 s of prefill (**13.58 tokens/s**) with a 0.61 s maximum gap.
A separate 15,324-token prefill produced 118 tokens on the existing stream across two passes.
These are individual runs. Short prefills can incur a larger relative overhead.

The following opt-in settings supplement an already configured dual-GPU VMM server and
[Halo worker](nvidia/hip/README.md). The benchmark also required matching expert packs and an
experimental USB4 DMA driver on both hosts.

```sh
export DSX_ATTN_TP=1 DSX_SHARED_TP=1 DSX_TIER=0
export DSX_BATCH_VMM=1 DSX_PP_VMM=1 DSX_BATCH_AUX_KV=2 DSX_PACK_PP=1
export DSX_AUX_ADAPTIVE=1 DSX_ADAPT=12 DSX_ADAPT_AUX=6 DSX_PROMOTE=6
export DSX_BATCH_ADAPT=1 DSX_BATCH_STEP=1 DSX_TG_LOOKAHEAD=0
export DSX_PP_TG_STRIDE=1 DSX_PP_TG_EXTRA=2
```

Set `DSX_PP_TG_STRIDE=0` to disable interleaving. With stride 1, `DSX_PP_TG_EXTRA` allows up to
two additional steps in this configuration when the next layer's weight buffer is still empty.

## Upstream reference system

<p align="center">
<a href="https://huggingface.co/lxe/DeepSeek-V4.1-Flash-1214-dsx-t16"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-1214%20dsx--t16-yellow" alt="Model: 1214 dsx-t16"></a>
<a href="https://x.com/lxe"><img src="docs/assets/twitter-lxe.svg" alt="Follow @lxe on Twitter / X"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
<a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-stable-orange?logo=rust" alt="Rust"></a>
<a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-13-76B900?logo=nvidia" alt="CUDA 13"></a>
</p>

dsx runs **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (and the earlier [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) release)
locally on two RTX 3090s and 128 GB of RAM. It is a Rust and CUDA inference engine with a T16 quantized model,
a browser chat UI, image input, and OpenAI- and Anthropic-compatible APIs for coding agents.

The [current model (`1214`)](https://huggingface.co/lxe/DeepSeek-V4.1-Flash-1214-dsx-t16) is a single 252 GB GGUF with
the T16 experts, native 1214 IQ4_NL Engram memory and tokenizer included (with a 302 GB `Q6_K` Engram build on branch
`q6k-engram`). Empirical-Bayes count-adaptive Hessian shrinkage and OOD-tuned regularization cut untouched Lucebox KL
from 0.196 (`1017` T16 v1) to **0.1714** (`IQ4_NL`) / **0.1704** (`Q6_K`) at the same 141 GB model size. The download
also supplies the 1214 expert ranking and vision tower. [T16](docs/t16-format.md) uses a trellis format designed for
both desktop CPU and GPU execution.

## Quick start

The reference machine has two 24 GB RTX 3090s, an i7-12700K, 128 GB of RAM and an NVMe drive with about 255 GB free.
You need Rust, CUDA 13 and an x86 CPU with AVX2; AVX-VNNI or AVX-512 VNNI is preferred.

Download the model and build the NVIDIA runner:

```bash
hf download lxe/DeepSeek-V4.1-Flash-1214-dsx-t16 --local-dir dsx-t16
CUDA_ARCHS=86 cargo build --release -p dsx --features cuda
```

Use `CUDA_ARCHS=89` for an RTX 4090 or `120` for an RTX 5090. **`CUDA_ARCHS=70` runs on Tesla V100 (Volta) — see [Tesla V100](#tesla-v100-sm70).**

### Tesla V100 (SM70)

`CUDA_ARCHS=70` (with CUDA 12.9) builds for Volta: every SM80-only kernel has an SM70 twin, and SM80+ binaries are
unchanged. Measured on 2x V100-PCIE-32GB with 108 GB of RAM: 21-23 tokens/s decode and 467 tokens/s prefill on a
123K-token prompt. Details and checks: [bench/results/2026-11-01-volta](bench/results/2026-11-01-volta/README.md).

```bash
CUDA_ARCHS=70 cargo build --release -p dsx --features cuda
DSX_GPUS=0,1 ./target/release/dsx-server --model dsx-t16/DeepSeek-V4.1-Flash-1214-dsx-t16.gguf \
  --rank dsx-t16/expert-rank.json --main-gb=-2.0 --arena-gb 85 --ctx 131072
```

Start the server:

```bash
./target/release/dsx-server \
  --model dsx-t16/DeepSeek-V4.1-Flash-1214-dsx-t16.gguf \
  --rank dsx-t16/expert-rank.json \
  --ctx 131072 \
  --arena-gb 110 \
  --defer-rank 3 \
  --host 0.0.0.0 --port 8090
```

Open **http://localhost:8090/** for the chat UI. The server loads `vision.safetensors` beside the model for image input.
Use `--no-vision` for text only.

`--defer-rank 3` lets lower-ranked CPU experts finish one layer late to reduce GPU waiting. It changes the model’s
computation; omit the flag to disable that approximation. See [server configuration](docs/server.md) for all options
and [expert placement](docs/placement.md) for other memory and GPU configurations.

Optional, speculative decoding with the checkpoint's draft layers (DSpark, off by default): download only those
weights (~8 GB, resumable, SHA-256 checked) and pass the directory:

```bash
./target/release/dsx fetch-mtp dsx-mtp
./target/release/dsx-server ... --dspark dsx-mtp
```

It drafts only while the answer repeats its prompt or itself and needs several GB of GPU memory (~8.5 GB at 32 resident draft experts, less at the default 16); see [DSpark](docs/dspark.md).

Or build and run the same server in Docker (NVIDIA Container Toolkit required). The default image carries sm_86,
sm_89 and sm_120 kernels; `--build-arg CUDA_ARCHS=86` narrows the fatbin to one GPU:

```bash
docker build -t dsx .
docker run --gpus all --ipc=host --ulimit memlock=-1:-1 \
  -v "$PWD/dsx-t16:/models:ro" -p 8090:8090 dsx \
  --model /models/DeepSeek-V4.1-Flash-1214-dsx-t16.gguf \
  --rank /models/expert-rank.json --ctx 131072 --arena-gb 110 \
  --host 0.0.0.0 --port 8090
```

`--target amd` builds the MI325X runner instead.

## Coding agents and API

Point an OpenAI-compatible client at `http://localhost:8090/v1`, or an Anthropic-compatible client at
`http://localhost:8090`. The model ID is `deepseek-v4.1-flash`.

For [Pi](https://github.com/badlogic/pi-mono), follow the [provider setup](docs/agents.md), then run:

```bash
pi --provider dsx --model deepseek-v4.1-flash:off
```

Thinking is on at high effort by default. Requests can turn it off or choose another effort. For example:

```bash
curl http://localhost:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "deepseek-v4.1-flash",
    "stream": true,
    "reasoning_effort": "none",
    "messages": [
      {"role": "user", "content": "Write a Python function that merges sorted iterators."}
    ]
  }'
```

The default sampling is temperature 1 and top-p 1. [Thinking controls](docs/server.md#thinking) cover both APIs.
Use `--api-key` to require authentication.

## Performance

On `DeepSeek-V4.1-Flash-1214` (`lxe/DeepSeek-V4.1-Flash-1214-dsx-t16`), sustained exact-T16 generation on two RTX 3090s
and 128 GB RAM (`--ctx 131072 --arena-gb 102`, **without** `--defer-rank`, AVX2 host CPU) measured **30.1–31.9 tokens/s**
across 4.7K–32.8K generated tokens (82.9% GPU expert hit rate, 0.3% file hits), with untouched Lucebox KL **0.1714**
(`IQ4_NL`) / **0.1704** (`Q6_K`) against 1214 FP8.

On the reference two-3090 + i7-12700K machine (1017 T16 weights, identical binary layout), a T16 free-generation run
measured **41.0 tokens/s** with `--defer-rank 3` and optional FP8 Engram projections (`DSX_ENGRAM_FP8=1`). FP8
projections are off by default. This was a 120-token run after 300 tokens; throughput depends on context length, expert
routing and cache warm-up.

The October 25 prefill checkpoint measured **1,008 tokens/s** on an 8,000-token prompt with an 8K chunk,
256K context allocation and the same T16 weights. The [prefill profile and receipts](bench/results/2026-10-25-prefill/README.md)
cover the opt-in kernels, buffer reuse, warm-up and expert placement. This is a separate measurement from the
41 tokens/s generation result above; smaller prompt updates have different throughput.

The [measurement record](docs/current-state.md) gives build identities, quality measurements and open checks.

## How it works

The model selects six of its 384 experts in each layer. dsx keeps frequently used experts on the GPUs and computes
the remaining selected experts on the CPU from RAM. The CPU and GPUs work in parallel, and the main GPU combines
their results. An adaptive cache follows the experts used by the current conversation.

At startup, dsx measures each GPU’s memory and host-link speed to assign its role. During prefill, experts stream
from RAM over the available fast links. Follow-up requests reuse the cached conversation prefix so only new text
needs prefill. [DESIGN.md](DESIGN.md) describes the execution and memory layout.

## Documentation

| Guide | Contents |
|---|---|
| [Server configuration](docs/server.md) | Model files, authentication, sampling, thinking and runtime flags |
| [Coding agents](docs/agents.md) | Pi provider configuration |
| [Expert placement](docs/placement.md) | GPU, RAM and disk placement; tuning for your machine |
| [T16 format](docs/t16-format.md) | Quantization and CPU/GPU decoding |
| [DSpark](docs/dspark.md) | Optional speculative decoding: download, when it drafts, measurements |
| [Overlays](docs/overlays.md) | Small GGUFs that replace a few tensors at load, such as the uncensored overlay |
| [Loop adapter](docs/looped.md) | `--loop`: the Looped-DeepSeek adapter, where its gain comes from, and its merged overlay |
| [Published quants](docs/published-quants.md) | Other V4.1-Flash quants as T16 sources, and what to borrow from them |
| [Long reasoning](docs/overthinking.md) | Why V4.1 thinks for 10-25K tokens: hosted FP8 vs dsx, recommended sampling and effort, per-position KL against FP8 |
| [NVIDIA runner](nvidia/README.md) | CLI tools, build details and debugging |
| [AMD runner](amd/README.md) | The separate MI325X implementation and model |
| [Measurements](docs/current-state.md) | Current runtime status, quality evidence and benchmark history |
| [Findings](FINDINGS.md) | Detailed experiments and optimization results |

MIT license. See [credits](CREDITS.md) for upstream projects, model sources and attribution.
