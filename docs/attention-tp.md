# Dual-GPU attention for V4.1 Flash

Enable with `DSX_ATTN_TP=1`. The default is off. Select exactly two GPUs with CUDA peer access in both directions and enable the auxiliary store. Tested with two RTX 5070 Ti cards and the DSX T16 GGUF with Q8_0 attention. CPU and Halo expert routing remain active. No NCCL is needed.

The loader validates the attention geometry and weight types before splitting the payload and Q8 scales. Use the standard Q8 decode settings. Loop adapters, dense requantization, the old attention kernel and the optional fused Q-B RoPE path are unsupported. The build remains the usual CUDA build.

## Data flow

- Each device stores half the rows of Q-B, O-A and O-B. The main GPU computes Q-A, KV, compressor and indexer. CUDA events order the two streams. Each device runs 32 heads and four groups in decode.
- A second stream on the auxiliary GPU mirrors the sliding window and compressed KV. Prefill, reset and restore invalidate the mirror. The next decode rebuilds it before incremental updates resume.
- The two devices exchange 4096 FP32 O-A outputs in each direction. Each O-B shard produces 2560 complete values, preserving dot product order. The auxiliary device sends its half to the main device before the residual update.
- Verification and tiny prefill batches of at most eight rows run all three projections on both devices. The auxiliary GPU copies activations locally and writes disjoint output columns through peer access. Sparse attention for these batches runs on the main device.
- Larger prefill batches reassemble the three matrices in reusable one-layer buffers on the main device for the original GEMMs. This costs about 2.5 GB of peer traffic per full 40-layer pass. The main GPU also reserves about 119 MiB of scratch for these weights. Expert capacity is calculated after allocations. Sparse experts remain distributed by expert.

## Diagnostics

Set `DSX_ATTN_TP_CHECK=1` together with TP for correctness tests. Decode checks every FP32 O-B output against full-width attention on the same inputs. Small verification batches check the three projections independently. A mismatch fails the request. Look for `TP exact pos=` and `TP verification exact n=` after the last layer. Run both a short request and a long prompt, then exercise DSpark. Disable the check for performance tests since it reconstructs weights, synchronizes and downloads outputs.

Set `DSX_EVPROF=1 DSX_TIMING_LOG=1` on both sides of a profiling comparison. Device event intervals on the main GPU include waits for the other GPU. Use separate uninstrumented runs to compare throughput.

## Shared expert and exchange direction

`DSX_TP_PUSH=1` queues the O-A copies on the producing GPU before the cross-stream events. The default queues them on the receiver after waiting. Both transfer two 16 KiB halves per layer.

`DSX_SHARED_TP=1` additionally distributes the Q8 shared expert and requires `DSX_ATTN_TP=1`. The loader assigns 1152 Gate and Up rows and 2560 Down rows to each device. With the normal CPU handoff enabled, the second GPU starts its fused Gate, Up and SwiGLU after router publication. Both exchange 1152 FP32 values and compute complete Down rows. Only the second half of Down needs to return to the main GPU. The two launches use different streams from the auxiliary routed expert store.

For two to eight verification rows, both GPUs write disjoint columns of Gate and Up. The main GPU runs SwiGLU and sends the activations to the peer for Down. The kernels preserve the full-width GEMV summation order even with fewer rows. Larger prefill batches and the serial reference path use the reassembled Q8 matrices. This adds about 36 MiB of main scratch and up to 752 MB of peer transfers per full prefill pass.

With the check flag, the shared expert compares the result of Down to a full-width computation on the same input. Look for `shared TP exact pos=` and `shared TP verification exact n=`. All three TP switches default to off. T16 routed expert placement is unchanged.
