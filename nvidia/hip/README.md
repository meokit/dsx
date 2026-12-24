# Experimental Halo expert worker

The optional gfx1151 HIP library runs a subset of single-token T16 experts on an integrated GPU while the existing CPU pool handles the others. The default path remains CPU-only. By default verification batches stay on CPU. See the optional batch mode below. The library uses stored T16 tiles, groups of 256 for activation quantization, and BF16 rounding after SwiGLU. GPU reduction order can change generated tokens.

Build the existing halo-worker with cargo. On the Halo build the library with

```sh
hipcc -O3 --offload-arch=gfx1151 -shared -fPIC -Wl,-rpath,/opt/rocm/lib worker.hip -o worker.so
```

For a trusted point-to-point link and a worker already configured with validated packs, set these variables before starting the worker.

```sh
export DSX_HALO_HIP=/absolute/path/to/worker.so
export DSX_HALO_RANK=/absolute/path/to/expert-rank.json
export DSX_HALO_GB=48
```

The loader populates immutable 256 MiB managed allocations from the original pack and faults in the remaining CPU weights. The rank file uses the server's list of [layer, expert, frequency] triples. The chosen placement prioritizes ranks 6400 onward for the tested 44 GB main arena and static auxiliary GPU. Other placements may benefit from a different rank boundary. The limit is in decimal GB and is capped at 54 for this experiment. Check host and device memory before scaling up.

The process owns the backend for its lifetime. Initialization compares both layouts against the DSX CPU implementation. A failed check prevents startup. The backend assumes one serial caller and non-overlapping read-only CPU/GPU weights per call. For a CPU-only run restart the worker without DSX_HALO_HIP.

### Optional gfx1151 INT8 path

Compile worker.hip with the same command plus `-DDSX_DOT4`. This uses the native mixed signed/unsigned dot4 instruction, without repacking weights or changing the 256-element activation scale. It changes FP32 accumulation order and is not bit identical to the CPU. The original build still selects the previous kernel.

On that build, `DSX_HALO_DOT4=1` selects the experimental CPU/GPU split. `DSX_HALO_SINGLE=1` also sends single Q4 (2/2.5 bit) experts to HIP if resident. Q3 singletons remain on CPU. Both options are off by default. A resident all-GPU request skips the CPU expert call. The worker still checks for finite results and retains the startup tolerance check.

For contiguous CPU worker lists spanning two CCDs, `DSX_T16_CCD=8` gives workers 0 through 7 one independent queue and barrier and assigns the remaining workers to the second team. Set this on each host independently. This value counts workers, not logical CPU IDs. Only single-token calls with even numbers of experts and nonzero routing weights split. The two teams produce separate outputs for a router-order reduction. Set to 0 or omit to use the unified pool.

### Single-launch T16 expert batches

Build the worker library with both `-DDSX_DOT4 -DDSX_FUSED`. The new worker can opt in with `DSX_HALO_FUSED=1` and the same library, rank and memory settings. The cooperative kernel specializes both quantization layouts for 1 through 6 GPU experts. Each dispatch covers one token and one layer. CPU-only experts still run in parallel. `DSX_HALO_SINGLE=1` allows entirely GPU-resident singleton requests for both layouts in this mode. With that flag off, a single GPU expert can still run concurrently with CPU experts in a larger request.

The grid uses the per-kernel occupancy limit. All blocks participate in all four grid barriers. Global scratch is reused between phases. A refused cooperative launch takes the staged path. In explicit fused mode the Rust startup self-test rejects a staged launch. If this happens later the worker disables HIP for subsequent requests. The runtime histogram indexes actual GPU expert count, independent of the number requested. The CPU backend and HIP backend can differ numerically even when the two HIP variants agree.

### Experimental persistent worker on Strix Halo

Build in this directory on the Halo with ROCm in PATH.

```sh
hipcc -O3 --offload-arch=gfx1151 -DDSX_FUSED -DDSX_DOT4 -DDSX_PERSIST \
  -shared -fPIC -Wl,-rpath,/opt/rocm/lib worker.hip -o leader.so
```

Point DSX_HALO_HIP at the resulting library. Keep the expert packs and DSX_HALO_RANK from the fused setup. The tested configuration uses DSX_HALO_GB=48, DSX_HALO_DOT4=1, DSX_HALO_FUSED=1, DSX_HALO_SINGLE=1, DSX_HALO_PERSISTENT=1, DSX_T16_WIDE=1 and DSX_T16_CCD=8. Persistence is opt-in after fused startup checks. Use an isolated worker. A GPU completion timeout of 500 ms terminates the worker to prevent unsafe buffer reuse.

A single host producer submits one batch at a time. Only the first lane of the first block polls the host sequence while idle. The rest wait at a grid barrier. A reused grid adds zero launches to the counter. The peer pauses the grid on session end or after 150 ms without socket input. The next GPU request starts it again. The tested grid has 80 blocks of 256 threads. The device's reported maximum of 140 stalled during testing. Recheck occupancy and correctness before changing this limit.

### TG10 tuning options

The persistent kernel specializes batches of one and two experts. Larger batches share the dynamic path. The following settings are optional on the Halo worker.

| Environment variable | Default | Effect |
|---|---:|---|
| DSX_HALO_BLOCKS | 80 | Request 40, 60, 72 or 80 workgroups, subject to the occupancy limit. |
| DSX_HALO_BALANCE | 0 | Set to 1 to cap the fused GPU batch at half of the requested expert count rounded up. The CPU runs the remaining experts concurrently. |
| DSX_HALO_SPIN_US | 0 | In persistent mode, poll the stream for up to this many microseconds before blocking. Maximum 2000. |
| DSX_HALO_COALESCE | 0 | Set to 1 to attempt a full single-token read before finishing any short read. Assumes one outstanding request. |

The host can independently use DSX_PEER_SPIN_US. Spinning consumes CPU time. Start with both spin settings at zero. Routing and weight layouts are unchanged. Moving an expert from GPU to CPU can change floating-point roundoff and generated tokens. Use the same backend split when checking transport correctness.

### USB4 reply latency

On the NVIDIA host, `DSX_PEER_TAIL_US=32` enables bounded polling after
the first partial read of a single-token, single-row reply. The default
is zero. The limit is 100 µs. Later fragments do not restart the timer.
With `DSX_PEER_SPIN_US=0`, the initial wait still blocks during remote
compute. The tail window uses the later of the initial and tail deadlines.
The stream format, FP32 results, validation and CPU fallback are unchanged.

On a 20 Gb/s single-lane link with a 10,304-byte BF16 request and a
20,544-byte FP32 reply, the average number of blocking poll calls fell
from 4.72 to 1.00 for requests with no local experts. Time from the first
successful read to completion fell from 13.97 to 12.61 µs. Spinning
consumes CPU time. Measure full decode throughput before enabling it.

### USB4 wake timing for single-token decode

Set `DSX_PEER_WARM` on the NVIDIA server. The default is `off`. Deploy the
matching Halo worker first. The existing stream kernel module is sufficient.

| Mode | Effect |
|---|---|
| `request` | After TP O-B completes, signal the host handoff thread to try a nonblocking 64-byte wake before routing finishes. |
| `reply` | Request early publication of the normal 64-byte reply header for summed single-token calls. |
| `both` | Enable both directions. |

The request marker is a separate frame. Old workers cannot consume it.
Only one may be outstanding, even across layers served entirely locally.
An interrupted or busy write skips the hint. A partial write ends the
session. The receiver handles fragmented frames and coalesced reads.

Reply mode requires the persistent HIP build with `dsx_arm_down` and
`dsx_wait_down`. Older libraries fall back to ordinary replies. The
request uses bytes 56 through 63 after the six single-token weights.
The GPU signals the down projection to the host through coherent memory.
The CPU can then send the echoed header while the GPU and CPU experts
finish. The validated FP32 payload follows in the usual order. No extra
reply bytes are sent. Split replies retain the existing prefix protocol.
Measure generation throughput alongside peer wait time. The request
marker and the additional GPU stream operation have a cost even if the
next layer needs no remote expert.

### Stream GPU results during CPU compute

Set DSX_HALO_PIPE=1 on the Halo worker to send an early response prefix over
the normal byte stream. This is opt-in. Only split single-token batches that
begin with one or more GPU rows and include CPU work are eligible. The CPU
pool coordinator waits for the HIP result while the workers compute the CPU
rows. After the entire GPU result passes the finite check, the coordinator
writes the original header and the longest contiguous prefix in router order.
The rest follows after the CPU workers join. The host reads exactly the same
byte sequence. A failed prefix write closes the connection without retrying
the response. There is no new wire format or host option.

### Single-token and batch HIP on the same worker

Build both paths together and restart the worker with the new Rust binary
and matching library. Keep the existing expert pack and memory settings.

```sh
hipcc -std=c++17 -O3 --offload-arch=gfx1151 -DDSX_DOT4 -DDSX_FUSED \
  -DDSX_PERSIST -DDSX_BATCH -DDSX_T16_PACK16 -shared -fPIC -Wl,-rpath,/opt/rocm/lib worker.hip -o worker.so
export DSX_HALO_HIP="$PWD/worker.so" DSX_HALO_BATCH=1 DSX_HALO_PERSISTENT=1
export DSX_HALO_SINGLE=1 DSX_HALO_BALANCE=1 DSX_HALO_BLOCKS=80
```

On gfx1151, `DSX_T16_PACK16` uses two unsigned 16-bit lanes for the
T16 codebook multiply in both single-token and batch DOT4 kernels.
Each lane keeps exactly the low 16 product bits. Expert files, activations
and the dot-product reduction order stay unchanged. Omit this build flag
for the scalar multiply path. Install the library by atomic rename while
the worker is stopped, then start the worker to load the new library.

When one token selects one or two GPU experts, adjacent lanes load neighboring
columns of a stored T16 gate/up tile. The workgroup restores the original lane
order in shared memory before summing. With balancing enabled, two eligible
experts usually split one per processor. A nonresident expert stays on CPU.
The batch entry point stops the persistent grid before allocating or waiting
on the device. The next single-token GPU submission starts it again. This
transition has a cost when batch widths change rapidly. Both modes use
the same serial producer. CPU and HIP can produce different rounded results.

### Sparse batch decode on gfx1151

Build the optional worker library from this directory with

```sh
hipcc -std=c++17 -O3 -DDSX_DOT4 -DDSX_BATCH --offload-arch=gfx1151 \
  -shared -fPIC -Wl,-rpath,/opt/rocm/lib worker.hip -o worker.so
export DSX_HALO_BATCH=1
```

Set the library path, rank and memory budget as above. Batch-only mode uses
the CPU for single-token calls. With a matching rebuilt library and worker,
set `DSX_HALO_BATCH8=1` to extend the four-row default to sixteen rows.
Startup checks a sparse four-row example and, with this flag, all 96 active
pairs using distinct input rows. Both T16 formats are compared with CPU. As with single-token HIP, rounding differences may
change the generated sequence.

For two to sixteen tokens the worker compacts nonzero routes in expert-major
order, up to 96 active pairs. Experts selected by more than four rows use
up to four adjacent groups and read each weight tile once per group. A thread group decodes one weight tile for
one to four selected rows. There is a dedicated path when all experts have
one active row. The worker runs nonresident experts on CPU and combines
results in the original order. The spill pack remains CPU-only. The HIP
batch stats report calls with GPU work, resident experts dispatched,
concurrent CPU experts and active GPU pairs per 500 calls.

### Directly mapping immutable weight packs

With the rebuilt HIP library and worker, DSX_HALO_MAP=1 selects HIP
registration of the primary and extra read-only mappings. The spill mapping
stays on the CPU. DSX_HALO_GB caps registered bytes in decimal GB (maximum
110 in this mode). Budget enough RAM for the mapped files, spill working set,
OS and other processes. The GPU must support registration with identical
host and device addresses. On failure the worker tries smaller prefixes and
only schedules whole experts inside successfully registered intervals. The
startup log records coverage. A successful registration means addressability,
not a guarantee that the OS keeps every page resident.

For an optional scheduling hint, set DSX_HALO_RESIDENCY_OUT to a new file
on the worker. Copy this file to the main host and set DSX_PEER_RESIDENCY
to its path. The file contains 15360 bytes in layer-major order, each 0 or 1.
Regenerate it if placement changes. The batched dispatcher prefers resident
experts among duplicates without changing the number of offloaded experts.
Both variables are optional and the wire format is unchanged.

### Two-row verification on Halo

With DSX_HALO_BATCH=1, set DSX_HALO_BATCH_CPU=2 on the Halo worker
to overlap single-use experts on the CPU with HIP projection work.
The default is 0 (only compulsory CPU work). Values are capped at 3.
The scheduler counts nonresident experts against the budget and never
voluntarily assigns more than half of the distinct experts to the CPU.
GPU-resident experts used by both rows stay on the GPU. The policy applies
to two-row requests, including two active sessions, regardless of the caller.
It preserves routing and accumulation order. CPU and HIP arithmetic may
differ slightly.

The gfx1151 batch library specializes two-row projection launches. For
Q4 gate/up it reads neighboring tile columns together and transposes
partial sums in shared memory before the existing wave reduction.
Rebuild both the batch library and the worker for the combined path.

DSX_HALO_BATCH_DYNAMIC=1 enables online CPU budget selection for two-row
batches. DSX_HALO_BATCH_CPU then sets an upper bound (default 3).
The worker groups measurements by gate format, distinct expert count
and number of shared experts. It samples each feasible budget five times,
then normally uses the lowest smoothed submit-to-completion time, trying
one rotating budget every 64 calls per group. Forced CPU work uses the
static policy and does not train the estimator.

DSX_HALO_MERGE_PCT=0 disables approximate routing (default). A positive
integer up to 100 allows one substitution per layer in a tagged single-session
two-token verification request with summed output. Rebuild both ends.
Older senders, compressed batches of unrelated sessions and split responses
are excluded. The limit is a percentage of row 1's total gate weight sent
to Halo, not the full layer or a bound on output error. The selected
row-1-only expert is replaced by a resident row-0-only expert with a
gate coefficient within 25% of the larger coefficient. Row 1 retains its
own activation and coefficient. Scores do not measure parameter similarity.
This changes the target distribution and can change subsequent tokens.
Keep disabled for faithful speculative verification.

### Fused batch reduction

With DSX_HALO_GPU_SUM=1 the matching worker library exports
dsx_batch_sum_submit. Each workgroup handles a tile of one output row.
It applies the final Hadamard transform and scale per selected expert,
then accumulates FP32 values in expert order. All-GPU summed batches
use this path. Mixed layers retain the host merge so CPU contributions
stay in order. The split protocol still returns individual FP32 results.
The single-token persistent path is unchanged.

The host requests optional BF16 sums using bit 6 of byte 19. Wire payloads
are 10240 bytes per token (plus 64 bytes per response), rounded once with
ties to even after summation. Activate this only after upgrading both
peers. The receiver expands each value into FP32 before the local merge.
