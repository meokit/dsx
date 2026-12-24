# DSpark speculative decoding

`--dspark DIR` turns on speculative decoding with the draft layers (`mtp.*`) of the official DeepSeek-V4.1-Flash
checkpoint. It is **off unless given**.

## Download

The T16 GGUF does not contain the draft layers. `dsx fetch-mtp DIR` fetches them from the official checkpoint:
`config.json`, the index, and only the shards that hold `mtp.*` tensors (about 8 GB of the ~150 GB checkpoint). It is
resumable (run it again after an interruption; present shards are skipped) and checks each shard against the hub's
SHA-256. It needs `curl` and `sha256sum`; `--repo` picks another repository, `--hub` a mirror.

```
./target/release/dsx fetch-mtp /models/dsx-mtp
./target/release/dsx-server ... --dspark /models/dsx-mtp
```

## What it does

The draft stack proposes a block of tokens; the main model checks them in one pass and keeps the accepted prefix
(greedy: argmax agreement; sampled: the first rejection resamples from the rest, so the output distribution is the
main model's). Requests with images decode without drafts.

Where the stack lives: its memory (~8.5 GB at 32 slots, less at 16; `DSX_DSPARK_SLOTS`, default 16 of 128 draft experts resident; 32 measured 1.5 % slower on prose and 2.3 % on code) is set aside before
the experts are placed — on the aux GPU with the most expert room when the stack takes at most a quarter of it,
otherwise on the main GPU. The draft then runs beside the main GPU; the main GPU only writes the hidden states it needs
(`observe`), and the draft side projects that backlog in batches before it drafts. `DSX_DSPARK_GPU=<ordinal>` picks
the GPU.

## When it drafts

A verify pass is not free on a machine whose decode is bound by expert traffic, so drafting pays only where most of a
block is accepted. In measurements that was where the answer **repeats its prompt or itself** (tests for given code,
refactors, edits); on new prose or new code it cost a few percent. The controller (`nvidia/src/spec.rs`) therefore:

- keeps the trigrams of the prompt and of the output so far; drafting is considered only while the last tokens run
  along seen trigrams (two in a row, `COPY_RUN`). Otherwise neither drafts nor probes run.
- cuts each draft by DSpark's confidence head: per position and confidence bin it learns how often this machine's
  verify pass accepts (the raw scores run overconfident; prior: the sigmoid of the logit) and verifies the prefix with
  the most expected tokens per verify ms. The table is kept in `dspark-control.json`.
- while copying, sizes drafts by the measured per-position hit rate and step time, and compares wall time per token
  with and without drafting in windows of 256 copying tokens (the losing mode is retried every 6 windows).
- remembers what it learned in `DSX_STATE_DIR` (or `DIR`)`/dspark-control.json`. After 30 000 copying tokens in which
  it never paid, the next start leaves the stack unloaded for 7 days, and its memory goes to experts. New text never
  counts toward this, so a mostly-chat workload does not switch it off.

## Measured

DeepSeek-V4.1-Flash, T16 experts, RTX 3090 (210 W) as main GPU + CMP 170HX (64 GB) as aux GPU holding the draft,
automatic expert tiering. A/B/A/B phases of the same server build with `--dspark` off/on, after a warm-up of 25
requests; medians of 9 requests per phase (3 per task); per-task rows are means of the 6 requests per mode.

| Workload | off | on | |
|---|---|---|---|
| Code: write a new function | 42.3 | 42.1 | −0.5 % |
| Code: refactor a given module | 42.4 | 45.5 | +7.4 % |
| Code: write tests for given code | 43.6 | 49.1 | +12.4 % |
| **Code, all three** | **42.4** | **45.4** | **+7.0 %** (both "on" phases above both "off") |
| Prose | 43.3 | 43.0 | −0.8 % (both "off" phases above both "on") |

tokens/s. The remaining prose cost is memory: the reserved stack keeps some experts off the GPU. Earlier versions of
the controller without the copy gate measured −2.2 % and −4.4 % on prose. Numbers come from one machine; on two
identical GPUs, or without a GPU with spare memory, the trade-off may differ.

Later changes, each A/B/A/B on the same machine against the step before (25 warm-up minutes per phase):

| Change | Workload | before | after | |
|---|---|---|---|---|
| 16 instead of 32 resident draft experts | prose | 42.5 | 43.2 | +1.5 % (both phases) |
| | code | 46.5 | 47.5 | +2.3 % (phases overlap) |
| confidence cut | code | 45.9 | 47.2 | +2.8 % (both phases) |
| | prose | 43.0 | 42.9 | −0.1 % (phases overlap) |

## Without `--dspark`

Nothing changes: no draft memory is set aside, multi-token GEMVs (prefill chunks) keep their kernels, and every GPU
loads the kernels as built. The kernel image without FMA is a separate opt-in (`DSX_NOFMA`, feature `nofma`).

## Knobs for development

| | |
|---|---|
| `DSX_DSPARK_GPU=N` | GPU for the draft stack |
| `DSX_DSPARK_ALL_TEXT=1` | Allow probes on novel text too. Speed and confidence controls still apply. Compare decode throughput alongside logged draft windows, verified tokens and accepted tokens. |
| `DSX_DSPARK_FIXED=N` | Benchmark a fixed positive number of draft tokens per eligible step. Bypasses copy, speed and confidence gates, bounded by the draft block and available room. Does not save controller state. Logged draft and verify times are totals in ms, excluding catch-up and post-pass maintenance. |
| `DSX_DSPARK_ADAPT=1` | With a positive fixed width, use that many proposals as a cap. Calibrate confidence against observed acceptances and choose a prefix before verification. At least one proposal is verified once drafted. |
| `DSX_EVPROF=1` | Print main-stream stage timings per verification window on the decode handoff path. `pre_moe` includes attention and Engram. `wait_host` measures exposed CPU and peer wait together. `wait_aux` counts only the remaining auxiliary GPU wait after the host signal. Timings exclude the vocabulary head and work outside the layer markers. Profiling may synchronize the GPU. |
| `DSX_DSPARK_ARGMAX=1` | For zero temperature and a fixed positive draft cap, compute one greedy pick per verification row on GPU. The host compares IDs and commits the prefix. Download the last committed logit vector for session reuse at response end. Set to `check` to compare every pick to CPU sampling or `0` for the original path. |
| `DSX_DSPARK_GROW=1` | With ADAPT and a fixed cap, start with up to three proposals. Request at most one more than the previous verified draft count on subsequent rounds. Use prefix trimming to skip unused last-stage queries and draft head rows. |
| `DSX_DSPARK_GATE=1` | With ADAPT and a positive fixed width, begin each response with six ordinary steps. Compare ten draft windows against the local plain cost per token. If over 5% slower, take 48 ordinary steps before retrying. |
| `DSX_DSPARK_TRACE=1` | Log each window's position, requested and verified widths, accepted and committed counts, confidence logits, draft ms, forward and rollback host timings in µs. The forward timer includes the rollback snapshot. These are host timings without additional GPU synchronization. |
| `DSX_DSPARK_SLOTS=N` | resident draft experts (1–128) |
| `DSX_DSPARK_CUT=0` | verify every chosen draft, without the confidence cut |
| `DSX_DSPARK_PROF=1` | per-draft timing in the log |
| `DSX_DSPARK_DEBUG=1` | norms at fixed points on GPU and in the CPU reference (`core/src/dspark.rs`) for parity checks |
| `DSX_MAIN_GPU=N` | main GPU instead of the measured pick |
| `DSX_Q8R4=1` / `0` | multi-token Q8_0 GEMVs (verify passes, drafts) on `gemv_q8r4`: on with `--dspark`, off without it (main's numerics for prefill chunks) |
| `DSX_NOFMA=1,2` / `auto` | GPU ordinals that load the kernel image built without fused multiply-add, or `auto` for a timing pick per GPU at startup. Off by default; needs a build with `--features cuda,nofma` (a second nvcc pass). A CMP 170HX throttles FFMA and decodes faster without it |
| `dsx spec-draft`, `dsx bench-gemv` | offline acceptance and GEMV measurements |

## Experimental verification on two GPUs

With `DSX_TIER=0`, a pinned arena and a streaming auxiliary GPU,
`DSX_VERIFY_PEER_MIN=N` (positive integer) uses the prefill expert queues during
verification. A resident expert stays on its GPU. Each nonresident expert with
a pinned copy and at least N routed rows in this window is eligible for upload
to one GPU. More heavily reused experts come first. The link weights follow
`DSX_STREAM_MAIN_W`. The CPU computes remaining experts concurrently via the
prefill worker. The default (unset or 0) uses the decode handoff unchanged.

This reuses four staging slots per GPU. It changes the numerical path, including
GEMM and accumulation order, so greedy outputs may differ. It bypasses the
decode worker's route log and CPU forward timer for these windows. Use the
`verify expert groups` log instead: main, peers and cpu count distinct experts
per layer per window. ram_main and ram_peers count uploads within those totals,
ram_uses counts the routed rows they covered, and wait_cpu_us measures the
host wait remaining at the CPU join, not total CPU compute. These counters
include rejected rows. Compare wall time per emitted token as well as acceptance.

### Experimental two-GPU verification attention

These modes require single-slot TP with mirrored Cake KV. The default
keeps sparse attention on the main GPU. The Q-B, O-A and O-B projections
already use both GPUs. Set `DSX_VERIFY_ATTN` before starting the server.

| Value | Behavior |
|---|---|
| `heads` | Run 32 heads on each GPU and reassemble the attention rows on main. |
| `rows` | Split query rows between the GPUs. Each row retains its own causal indices. |
| `oa` | Keep the heads split through inverse RoPE, FP8 rounding and grouped O-A for eligible widths. Join before O-B. |
| `check`, `check_rows`, `check_oa` | Compare the corresponding path to the original computation on the same inputs. These modes synchronize and download tensors. Use only for correctness tests. |

For `oa`, enable `DSX_BATCH_OA4=1` for four rows and `DSX_Q8R4=1`
for three, five and six rows. Other widths or incompatible weight and
adapter configurations fall back to reassembling the heads. To benchmark
grouped O-A alone, set `DSX_BATCH_OA4=1` and leave `DSX_VERIFY_ATTN` unset.

The USB4 single-session launcher uses `DSX_BATCH_OA4=8` for the
eight-output-row O-A kernel and `DSX_VERIFY_EARLY_QB=1`. For four-row
verification with the mixed KV cache, TP, reusable prefill buffers and
a decode-phase memory pool, the peer reads normalized Q-A and computes
its Q-B heads while the main GPU updates KV and the index. Both halves
join before RoPE. LoRA, delta prefill and multi-session batches bypass
this schedule. The peer uses the existing activation buffer. Set
`DSX_VERIFY_EARLY_QB=2` to push the activation from the main GPU, or
`0` for the original schedule. Set `DSX_BATCH_OA4=1` as well to
restore both prior launcher settings.

For four-row verification with the eight-row O-A kernel,
`DSX_VERIFY_OUTPUT=1` rounds O-A results to BF16 inside each tile
and writes them to both GPUs. Each O-B projection consumes its local
copy after both producers finish. The implementation reuses the TP
activation scratch. It requires two compatible Q8 output shards and
bypasses LoRA, delta prefill and multi-session batches. Set the flag
to `0` for the previous path or `check` to compare final O-B values
bit for bit against that path on each eligible layer. Run this check
separately from `DSX_ATTN_TP_CHECK`, which forces the reference path.

With `DSX_EVPROF=1`, the regular mixed-cache TP verification path logs
the nine main-stream intervals before MoE. The Q-B interval includes
the join. Overlapped peer work is not counted twice. The O-A interval
includes inverse RoPE and activation rounding.

Each verification copies the current sliding window and causal indices.
The peer reuses compressed rows preceding the previous verification
window. Its speculative suffix is recopied on the next pass, even after
a partial acceptance. Prefill, restore and reset invalidate that prefix.

## Continuous batching

The CUDA text server accepts `--batch 4 --cache-sessions 1 --no-vision --dspark mtp1214`.
The draft model loads once. Each slot owns its hidden history, draft rings
and target KV. A new request resets its draft history even on a prefix hit.
The next ordinary decode step seeds that history from captured hidden rows.
Packed prompt processing and interleaved prompt-time generation retain
their normal paths.

`DSX_BATCH_DSPARK_LIMIT` caps the number of simultaneous ready sequences
eligible for speculation. Above this limit, the scheduler runs ordinary
batched decode and continues observing target hidden rows. At or below
the limit, each ready slot receives one speculative window in turn.
With `DSX_BATCH_DSPARK_PAIRS=0`, verification batches token positions
within one sequence. The scheduler samples the target in order,
stops on mismatch or retirement, and commits only the consumed inputs.
A slot switch happens after rollback. Non-greedy sampling and nonzero
hesitation penalties use the CPU sampler. For greedy sampling use
`DSX_DSPARK_ARGMAX=1` to return token IDs from the GPU.

The raw server defaults to all slots eligible and a fixed width of three
draft tokens, adjustable via `DSX_DSPARK_FIXED`. The USB4 launcher defaults
to one eligible slot when enabled. The single-session learned controller
and draft-length adaptation do not run inside this scheduler. Look for
`batch DSpark ready` at startup and `batch DSpark done` per request.
The latter counts windows and committed target inputs, including the
initial pending token of each window.

### Combined verification

Set `DSX_BATCH_DSPARK_PAIRS=1` and `DSX_BATCH_DSPARK_LIMIT=4` on the
four-slot launcher. For two to four ready slots the draft stack
predicts one candidate per sequence in a shared forward pass. The target runs one
four-, six- or eight-row pass in slot order. Each slot contributes its
pending input followed by its candidate. Q and output projections,
MoE and the vocabulary head run over the full batch. Causal attention
uses each pair's own previous window, positions and compressed history.
The first prediction is sampled unconditionally. A match allows a
second sample unless the request has already stopped. A mismatch
restores the second ring position and the corresponding compression
carry, counters and Engram history before the next step.

This path requires the sparse Cake VMM decode configuration, two
workspace rows per slot and at most eight total rows. A lone request
uses the regular draft width. Ineligible GPU configurations retain
per-session verification. When all samplers are greedy and no nonzero
hesitation penalty applies, `DSX_DSPARK_ARGMAX=1` transfers one ID per
row. Otherwise the CPU samples only the rows actually consumed.

### Batched one-token drafting

`DSX_BATCH_DSPARK_DRAFT=1` (default) shares draft projections, MoE,
the vocabulary projection and the Markov bias projection across rows.
Each query attends only to its own history and its pending token.
All predecessor embeddings are gathered before any predicted ID is
written. The original single-session bidirectional draft block is
unchanged.

The draft GPU waits on a target-stream event before copying committed
hidden rows over the peer link. Up to eight pending history rows
share a projection pass and are scattered to per-session rings.
Longer backlogs and missing GPU peer access fall back to per-slot
history updates. More active slots than the checkpoint's draft block
capacity use serial drafts.

Set `DSX_BATCH_DSPARK_DRAFT=0` for the serial one-token baseline or
`check` to run both and log candidate differences on the same history.
The comparison adds work and updates expert heat twice. Use
`DSX_DSPARK_TRACE=1` for per-window timing in microseconds. The
scheduler still requires `DSX_BATCH_DSPARK_PAIRS=1` and a sufficient
`DSX_BATCH_DSPARK_LIMIT` to enter this path.

### Experimental mixed verification

With paired verification enabled, set `DSX_BATCH_DSPARK_DYNAMIC=1`
to mix one and two target rows per active request. The planner times
ordinary decode and each verification width separately for each batch
size. It ranks candidates by calibrated DSpark confidence and maximizes
expected emitted tokens per microsecond. All drafted guesses update
the confidence bins against the target sample, including guesses omitted
from verification. No draft token is emitted without a target match.

The first step after a change of active requests runs ordinary decode.
The planner periodically probes other widths and skips seven draft
rounds after sustained predicted losses. During a skip it still records
target hidden states for the next draft. The policy is opt-in and does
not change the single-request path.
