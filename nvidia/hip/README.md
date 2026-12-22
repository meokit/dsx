# Experimental Halo expert worker

The optional gfx1151 HIP library runs a subset of single-token T16 experts on an integrated GPU while the existing CPU pool handles the others. The default path remains CPU-only. Verification batches stay on CPU. The library uses stored T16 tiles, groups of 256 for activation quantization, and BF16 rounding after SwiGLU. GPU reduction order can change generated tokens.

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
