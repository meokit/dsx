# TG89 default user services

These two units target the existing dual-5070 Ti and Halo installation.
They require the USB4 stream driver and read/write access to /dev/tbstream0
on both hosts. They wait for that endpoint and do not load kernel modules
or modify device permissions. Enable user lingering on both hosts for
startup without a login.

* Halo uses ~/repos/dsx-halo/hip/default with worker.sh, halo-worker-16
  and the tested persistent HIP worker-16.so. Rebuild both together with eight-row
  batch support. Keep the existing expert pack,
  rank and spill files referenced in worker.sh.
* The 9950X host uses ~/repos/ds-infer-research/sup/default with server.sh,
  dsx-server, libdsx_cake.so, full.sha and the 15,360-byte residency flags.
  The digest must match the worker pack. The model, rank and full.index
  use the existing paths in server.sh. Use a separate state directory
  from older KV layouts.

Install each unit in ~/.config/systemd/user on its own host, run
`systemctl --user daemon-reload`, then enable and start dsx-halo.service
first. Once its journal shows the expert pack is ready, enable and start
dsx-server.service. Stop any manually started process before taking over
its device. Check the HTTP health endpoint at http://127.0.0.1:18090/health
and verify a generation and matching Halo activity. Inspect logs with
`journalctl --user -u dsx-server.service` or the corresponding Halo unit.
For manual experiments stop the server service and then the Halo service
with systemctl. Killing the processes directly triggers automatic restarts.

Upgrade the worker and HIP library before enabling BF16 responses on
the host. The service uses DSX_HALO_GPU_SUM=1, DSX_PEER_REPLY_BF16=1 and
DSX_DELTA_WIDTH=16. Set DSX_PEER_REPLY_BF16=0 to request FP32 replies.
The older peer cannot read the BF16 response flag.

Rebuild both endpoints and the HIP library together before enabling widths above eight. The wide Halo path uses DSX_HALO_BATCH8=1 and accepts up to 96 active pairs.

### Single-session DSpark experiment

`dspark-single.sh` is a standalone 32768-context profile for these hosts.
It expects the rebuilt server under `sup/cake12/` and the 1214
draft checkpoint under `mtp1214/`. It shares the GPUs and Halo endpoint
with the four-slot service. Run only while that server is stopped, keeping
the Halo worker active. The test listener uses localhost port 18091.
The profile uses prefix trimming and defaults to three drafts. Set
`DSX_DSPARK_FIXED` to 1–5 for width experiments or set
`DSX_SINGLE_DSPARK=0` for ordinary decoding.

The target uses Cake on both GPUs with an FP8 sliding window (528 bytes
per row) and FP4 compressed latents (288 bytes per row). Index keys and
DSpark's own rings keep their previous formats. The single session
allocates KV up front. It keeps the draft model and KV outside the
expert memory pool. With `DSX_SINGLE_PP_VMM=1`, prefill temporarily
borrows GPU expert pages for scratch and restores the decode allocation
before verification. This path requires one text slot and one cached
session. Decoder replay is enabled
explicitly and may change outputs, as can KV quantization.

For text continuations after a cache hit, `DSX_DELTA_ROWS` defaults to
192 and `DSX_DELTA_WIDTH` to 16. Set the former to 0 to disable this path.
Each chunk updates the draft model's prompt history. Its hidden states
stay separate from the eight-row verification and rollback buffers.

The 5-draft block verifies up to six rows including the current token.
Widths 3, 5 and 6 now specialize the existing Q8 dot product and group
the four TP O-A projections on each GPU. Widths 2 and 4 already have
specialized kernels. In the earlier 8192-context BF16 KV Python LRU test (96 generated
tokens, two warm samples per variant), mean time per verification
window changed from 35.09 to 33.49 ms for two drafts, 44.91 to 42.76 ms
for four and 49.85 to 48.24 ms for five. Draft time is additional.
The auxiliary placement set aside 3.48 GB including room for a head
copy and scratch. GPU expert residency fell from 2114 to 1702.
Outputs varied between runs, so end-to-end rates include acceptance
and generation differences. These results do not measure batch serving.

#### Single-session KV comparison before grouped prefill

The December 24 test used a 32,768-token capacity, a 31,976-token
retrieval prompt and a Python continuation. Incremental times average
two 158-token extensions after 31,978 cached tokens. Decode rates
average two warm 96-token generations at 32,005 prompt tokens.
DSpark used three drafts. All profiles retrieved the requested code.

| Target profile | GPU experts | Cold PP (s) | Incremental PP (s) | TG (tok/s) |
|---|---:|---:|---:|---:|
| BF16 | 2097 | 23.75 | 4.25 | 54.17 |
| Cake + incremental rows | 2110 | 24.11 | 1.63 | 56.83 |
| BF16 + DSpark | 1685 | 25.63 | 4.55 | 59.78 |
| Cake + DSpark | 1697 | 25.69 | 4.28 | 61.05 |
| Cake + DSpark + incremental rows + replay | 1697 | 25.22 | 1.58 | 62.03 |

Ordinary decoding already used bounded replay. For DSpark the first
two variants disabled replay. Mean verification time was 41.92 ms
with BF16 and 42.00 ms with Cake alone. Draft acceptance varied, and
the small sample cannot establish a sustained TG improvement. A second
run of the full profile measured 1.56 s incremental PP and 62.55 tok/s.


#### Grouped single-session prefill

Set `DSX_SINGLE_CTX` for the context limit (default 32768, tested up
to 512256). The launcher groups up to three 10240-row tiles per
layer traversal (`DSX_PP_TILES`, `DSX_SINGLE_CHUNK`). BF16 hidden
states bridge tiles. The two GPUs split attention heads during prefill
and keep mirrored target KV for single-session decode. Only the final
group produces logits. Short cached extensions still use incremental
rows.

On the same 127975-token retrieval prompt with three DSpark drafts,
the following runs changed head splitting and expert computation
independently. Each cell represents one cold prompt after warmup.

| 10240 × 3 | Separate MoE per tile | Merged MoE across tiles |
|---|---:|---:|
| One GPU for attention | 2562.6 tok/s | 2555.7 tok/s |
| Split heads | **2839.5 tok/s** | 2777.1 tok/s |

The launcher sets `DSX_PP_HEAD_TP=1` and `DSX_PP_MERGE_MOE=0`.
Increasing the tile to 14080 rows saved one traversal but took
45.03 s versus 45.07 s and left 20 fewer GPU experts. A separate
3218-row attention check across 21 layers measured a maximum absolute
difference of about 0.00101 against the unsplit reference.

The baseline used 6144-row chunks with the same Cake KV, bounded
replay, three drafts and prompts. Reader GB counts layer payload,
including possible OS cache hits. Wait is exposed layer loading time.
GPU experts are counted after returning to decode.

| Prompt tokens | Schedule | Passes | Reader GB | Wait (s) | PP (s) | PP (tok/s) | GPU experts |
|---:|---|---:|---:|---:|---:|---:|---:|
| 127975 | Original | 21 | 790.4 | 37.45 | 76.22 | 1679.1 | 1668 |
| 127975 | Grouped | 5 | 182.7 | 1.99 | 45.07 | 2839.5 | 2025 |
| 511976 | Original | 84 | 3185.3 | 142.75 | 296.64 | 1725.9 | 1540 |
| 511976 | Grouped | 18 | 668.0 | 2.34 | 172.69 | 2964.8 | 1911 |

Both grouped runs passed the initial retrieval, two cached follow-ups
and two returns to the parent prompt. The two 158–159-token extensions
averaged 1.70 s at 128K and 1.89 s at 512K. Warm decode averaged
51.32 and 32.50 tok/s respectively across two 96-token samples each.
Acceptance varies, so these samples are insufficient to establish a
decode speedup.

#### Adaptive DSpark verification

For an experimental five-proposal cap, set `DSX_DSPARK_FIXED=5`,
`DSX_DSPARK_ADAPT=1` and `DSX_DSPARK_GATE=1` together in the single
profile's environment. The gate samples ordinary steps first and
periodically retries speculation after losing windows. Confidence
selects the prefix to verify. The target still checks every proposed
token that can be accepted. See [DSpark controls](../../../docs/dspark.md).

On a cached 128K prefix, two 128-token greedy generations per cell
gave the following arithmetic means in tok/s. The width sweep reused
a loaded draft model, even for ordinary steps. The controller retained
calibration between requests. The prompts and generated continuations
differ across tasks, and generated text can vary across runs.

| Policy | Python LRU | Chinese explanation |
|---|---:|---:|
| Ordinary steps | 47.01 | 48.81 |
| Fixed 3 | 46.78 | 30.29 |
| Confidence cap 3 | 51.42 | 41.11 |
| Gated cap 3 | 51.61 | 47.24 |
| Gated cap 5 | 53.03 | 48.31 |

The fixed-three Python runs ranged from 38.10 to 55.45 tok/s.
The sample is too small to choose a universal default. All rows use
the compact verification undo buffer. Full session snapshots are unchanged.

#### Verification attention on two 5070 Ti GPUs

The single-session launcher enables grouped four-row O-A with
`DSX_BATCH_OA4=1`. Set it to 0 to compare the original projection.
Sparse attention stays on main by default. The optional
[verification modes](../../../docs/dspark.md#experimental-two-gpu-verification-attention)
split either queries or heads across the two devices.

Each run used three fixed drafts, a warmed 128003-token Python prompt
and three 128-token generations. The 133 full-width forward samples
per run include snapshot overhead. End-to-end TG is the arithmetic
mean across generations. All modes had matching accepted prefix lengths.

| Sparse attention | Four-row O-A | Median forward (ms) | TG (tok/s) |
|---|---|---:|---:|
| Main | Original | 54.38 | 43.68 |
| Split rows | Original | 56.10 | 43.20 |
| Split heads, reassemble | Original | 57.51 | 40.90 |
| Split heads through O-A | Grouped | 53.26 | 44.68 |
| Main | Grouped | 53.15 | 45.06 |

The reassembled-head run overlapped a build. The small difference
between the two grouped variants needs more repetitions to resolve.
These numbers cover a single prompt and do not measure 512K decoding.

#### Single-session verification index

The launcher selects BF16 Tensor Core scoring below 262144 configured
positions and MXFP4 on longer configurations. The crossover is a
heuristic based on 128K and 512K trials. Override with
`DSX_VERIFY_INDEX=off|mask|tc|mx`. The library defaults to the original
scalar scorer. Only the single-session verification path changes.
`DSX_VERIFY_INDEX_PROFILE=1` logs CUDA event times across index layers.

MX keeps BF16 keys for cache compatibility and a packed 80-byte copy
for SM120a scoring. After the candidate layer, it compacts adjacent
eight-key blocks into 16-key tiles and applies the original per-block
mask at Top-K. The launcher reserves an extra 300 MB on main for MX.
The engine falls back to BF16 tensor cores if the copy cannot fit with
64 MiB free. The packed cache added 97.7 MiB at capacity 512256.

A warmed 512004-token Python prompt used three drafts and two 96-token
greedy generations per mode, in forward and reverse order, sharing one
process with the larger reserve throughout. Times are four-row medians.
TG is the arithmetic mean of both runs. Acceptance is pooled.

| Scorer | Index ms | Forward ms | Accepted / verified | TG tok/s |
|---|---:|---:|---:|---:|
| Scalar | 49.60 | 95.68 | 125 / 184 | 29.17 |
| Candidate mask | 21.46 | 60.53 | 120 / 199 | 39.64 |
| BF16 TC | 4.94 | 41.46 | 116 / 210 | 52.03 |
| MXFP4 + compact tiles | 1.25 | 36.88 | 121 / 198 | 61.94 |

At 128K the corresponding index medians were 12.67, 6.32, 1.23 and
0.72 ms. Sampled Top-K checks against scalar scoring on the same inputs
and masks matched at all 311296 compared positions. This check ran at
128K only. Rounding, acceptance and expert cache warming can change
end-to-end results. The 512K sweep preceded the allocation fallback patch.

#### Ordinary decode index

Both launchers set `DSX_TG_INDEX=mx` for ordinary single and batched
decode. Use `tc` for BF16 tensor cores or `off` for the previous paths.
This setting is independent of DSpark verification. MX maps each packed
key copy to the owning BF16 cache address. Restore and prefill invalidate
the packed prefixes. Capacity grows in 16384-key increments. Allocation
pressure releases the TG copies and switches to BF16 TC for the process.
Both profiles allow an additional 300 MB of main GPU headroom for MX.

On ~128K prompts without DSpark, rotating the scorer every 32 positions
within 256-token generations gave these estimated steady-state tok/s.
Transition, warmup, tail and sampled correctness-check intervals were
excluded. The four-request estimate is four divided by the mean per-stream
interval. These are short within-run comparisons, not sustained service rates.

| Active requests | Previous | BF16 TC | MXFP4 |
|---|---:|---:|---:|
| Dedicated single slot | 47.52 | 53.46 | 57.20 |
| One in four-slot service | 39.37 | 39.70 | 42.79 |
| Four in four-slot service | 84.02 | 92.01 | 98.49 |

All 196608 sampled Top-K positions agreed with scalar scoring on the
same inputs. The test build restored the scalar result on sampled steps.

#### Draft length before verification

For variable proposal count set DSX_DSPARK_FIXED=5, DSX_DSPARK_ADAPT=1,
DSX_DSPARK_GROW=1 and DSX_DSPARK_GATE=1. GROW starts at three drafts
and caps the next proposal count at the last verified width (excluding
the anchor) plus one. Set GROW and GATE to 0 for confidence trimming
alone. The prefix path saves last-stage queries and output head rows.
Earlier stages still use the full block.

The 128K cached-prefix sweep used two 192-token greedy continuations
per cell, alternating the order, with shared calibration and draft
weights resident even during ordinary decode. Values are mean tok/s.

| Proposal policy | Python | Chinese prose |
|---|---:|---:|
| Ordinary | 55.75 | 59.08 |
| Fixed three | 63.80 | 46.22 |
| Confidence cap three | 67.61 | 49.44 |
| Confidence cap five | 65.73 | 49.97 |
| Growing cap five | 63.88 | 50.39 |
| Growing cap five with gate | 60.64 | 58.25 |

The gated policy trades some code throughput for smaller losses on
prose. The optimum varies even with generation length.

### Greedy DSpark verification

The single-session launcher defaults to `DSX_DSPARK_ARGMAX=1`. Set it to
`0` for CPU selection or `check` to compare GPU and CPU picks. Sampling
at nonzero temperature still uses the CPU.

With a cached 128K prompt, three draft tokens and four interleaved
192-token runs per setting, mean decode rates and median four-row
verification times were as follows.

| Workload | CPU tok/s | GPU tok/s | CPU ms | GPU ms |
|---|---:|---:|---:|---:|
| Python | 65.42 | 68.95 | 38.61 | 37.33 |
| Chinese prose | 45.61 | 48.75 | 33.84 | 32.90 |

The first CPU run was slower on both prompts and acceptance varied.
Treat throughput differences as preliminary. Separate checks matched
all 284 verification rows sampled.

### Verification expert placement

The single-session launcher accepts `DSX_PEER_BATCH_COST` (default 70).
Lowering the cost encourages assignment of replicated experts to Halo.
It does not change router top-k. The cost is a relative weight, not a
percentage of experts to send.

At 128K with three drafts, sampled median main-stream times in ms per
four-row window at cost 70 were as follows (`DSX_EVPROF=1`).

| Task | Before MoE | Router | Publish + routed | Shared | CPU/Halo wait | Aux wait | Combine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python | 16.55 | 0.81 | 4.08 | 3.90 | 9.70 | 0.09 | 0.38 |
| Chinese prose | 16.92 | 0.81 | 4.51 | 4.02 | 4.52 | 0.09 | 0.38 |

These are exposed waits in stream order. Auxiliary work overlaps the
host wait. The vocabulary projection and draft model are outside these
layer timings. A cost of 50 reduced the sampled host wait to 8.93 and
3.88 ms respectively, but did not consistently improve throughput.

### Four-row DSpark projection scheduling

On the dual 5070 Ti host with Halo, the single-session launcher now
starts the peer Q-B projection during KV and index updates and uses the
eight-row O-A kernel. Other Q8 projections retain four rows per warp.
To reproduce the previous schedule, set `DSX_VERIFY_EARLY_QB=0` and
`DSX_BATCH_OA4=1`.

In an interleaved ABBA BAAB run with cached 128K prompts, greedy
sampling, three drafts and 192 generated tokens per request, the
following results exclude warmup and CUDA event profiling.

| Task | Old mean tok/s | New mean tok/s | Old median verify ms | New median verify ms | Accepted drafts/window old → new |
|---|---:|---:|---:|---:|---:|
| Python | 67.89 | 74.56 | 37.50 | 35.44 | 2.032 → 2.123 |
| Chinese prose | 46.84 | 49.50 | 32.93 | 30.70 | 0.827 → 0.821 |

Each setting had four runs per task. Acceptance varied, particularly
on Python. Separate CUDA event measurements put median pre-MoE time
at 17.23 ms originally, 16.41 ms with O-A tiling alone, 15.31 ms with
early peer reads as well, and 15.49 ms with main-initiated copies.
Warmup comparisons matched the original Q-B projection bit for bit
on 192 four-row windows across all layers. This check covers Q-B only.

### Mirrored O-A output for DSpark

The single-session launcher enables `DSX_VERIFY_OUTPUT=1`. Four-row
verification now publishes the BF16-rounded O-A tiles to both GPUs.
Both ranks wait for all groups before reading their local O-B input.
Set the flag to `0` to restore the previous schedule or `check` to
compare each eligible layer's O-B output with the reference.

Two 128K runs used 192 generated tokens per request, three drafts,
four samples per setting and opposite test orders. The second run
also tested sending upper heads during FP8 rounding. That extra change
did not consistently reduce verification time relative to its baseline,
so the launcher keeps the first version.

| Task | Variant | Mean tok/s before → after | Median verify ms before → after |
|---|---|---:|---:|
| Python | Mirrored O-A | 70.45 → 75.91 | 35.77 → 34.55 |
| Chinese prose | Mirrored O-A | 49.20 → 50.73 | 31.07 → 29.73 |
| Python | Also send upper heads | 74.80 → 74.25 | 35.34 → 34.18 |
| Chinese prose | Also send upper heads | 49.64 → 51.53 | 30.62 → 29.42 |

Draft acceptance varied with request order. Matching identical acceptance
sequences across runs gives eight pairs per task. Across both variants,
mean decode rates rose from 72.63 to 75.08 tok/s on Python and 49.42 to
51.13 on Chinese prose. These paired results combine the two variants.

### DSpark on the four-slot service

Set `DSX_BATCH_DSPARK=1` in the dsx-server user unit to load one shared
draft model. The launcher uses `DSX_BATCH_DSPARK_LIMIT=1` by default.
With two or more ready requests it keeps regular batched decode. At one
it automatically starts verifying three draft tokens per window. Set the
limit to 4 to allow all four slots to speculate in turn. To reclaim draft
VRAM set `DSX_BATCH_DSPARK=0` and restart the service.

A short cached Python test (4 requests × 96 tokens, wall time including
HTTP overhead) measured 114.8 aggregate tok/s without DSpark, 112.0 with
the one-slot threshold and 76.4 with all four speculating. These are
single runs. Verification is serialized across slots. The engine shares
the weights but keeps independent draft rings and hidden histories.
Four 4,527-token retrieval prompts and their cached retries passed with
the four-slot threshold. The 512,256-token setting is a configured limit.
Full concurrent capacity with the draft allocation has not been measured.

### Combined DSpark verification experiment

To combine two to four active sequences, set both
`DSX_BATCH_DSPARK_PAIRS=1` and `DSX_BATCH_DSPARK_LIMIT=4` in the
user unit with DSpark loaded. The target handles two tokens per
sequence in one pass with separate causal windows and rollback.
A lone sequence retains the three-draft schedule. The default
limit remains one because ordinary four-row decode was faster.

| Cached Python, 4 × 96 tokens | Wall seconds | Aggregate tok/s |
|---|---:|---:|
| DSpark loaded, ordinary batch | 3.429 | 112.0 |
| Three drafts per slot in turn | 5.027 | 76.4 |
| One draft per slot, combined | 4.162 | 92.3 |
| Combined with specialized Q8 and GPU greedy picks | 4.023 | 95.5 |

These are individual runs including HTTP overhead. Both the draft
length and verification schedule change between serial and combined
speculation. These runs used serial draft model calls. See
[DSpark scheduling](../../../docs/dspark.md#combined-verification)
for the eligibility conditions.

### Shared draft forward pass

With paired verification enabled, one-token drafts now run together.
Set `DSX_BATCH_DSPARK_DRAFT=0` to restore serial drafting. Four cached
Python requests generated 96 tokens each, alternating four measured
runs per setting in the same process. With target verification fixed
at eight rows, median draft time fell from 11.57 to 4.72 ms per window.
Aggregate throughput rose from 101.72 to 110.40 tok/s. In separate
checks 512 candidate IDs matched the serial picks on the same history.

A second comparison disabled timing logs and alternated ordinary TG
with the complete batched draft and verification path. Rates include
HTTP overhead. The four runs per setting are short and do not establish
a stable win on Python.

| Workload | Ordinary tok/s | Speculative tok/s | Committed inputs per speculative window |
|---|---:|---:|---:|
| Python | 111.65 | 114.32 | 1.87 |
| Chinese prose | 116.78 | 96.43 | 1.57 |

The installed service retains ordinary batching above one active request.
