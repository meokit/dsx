# FlashInfer Cake SM120 mixed KV

Experimental Linux plugin for DeepSeek V4.1 Flash on two SM120 GPUs.
The plugin links FlashInfer's generated H32 and H64 single, dual and merge launchers.
It uses CUDA runtime streams on DSX primary contexts. PyTorch and TVM are
not required. The native ABI is internal. Rebuild both sides together.

From the dsx repository, using CUDA 13.2 and a clean output directory:

```sh
rev=2a56e6ea1e4745ba2dfe129267356e1cf6c64b79
curl -fL "https://codeload.github.com/flashinfer-ai/flashinfer/tar.gz/$rev" -o fi.tar.gz
tar xf fi.tar.gz
bash nvidia/cake/build.sh "flashinfer-$rev" cake-build
export DSX_CAKE_LIB="$PWD/cake-build/libdsx_cake.so"
export DSX_BATCH_VMM=1 DSX_BATCH_SPARSE=1 DSX_ATTN_TP=1
export CUDA_MODULE_LOADING=EAGER DSX_PP_HEAD_TP=1
export DSX_BATCH_STAGE=11 DSX_BATCH_OVERLAP=3 DSX_BATCH_OA4=8
```

Use a separate state directory and the existing multi-slot continuous batch
server. Leave DSpark off. Unset DSX_CAKE_LIB and restart to return to the
original layout. Never share cache snapshots across layouts. Both GPUs are
warmed before CPU/GPU handoffs to avoid library loading during stream waits.

The main ring stores E4M3 bytes and 16 UE8M0 scales per row. Extra rows
store packed E2M1 with 32 E4M3 scales. Single-row pages give a contiguous
528/288-byte layout. Index keys remain separate. DSX previously emulated
both quantizers, then stored the reconstructed values as BF16. Cake uses
BF16 queries and output and a different softmax reduction, so end-to-end
results can differ.

This implementation reuses the sparse partial buffers as per-device
scratch. PP uses the packed window plus the new chunk. TG launches one
request per slot on its owning device. Eligible long PP chunks use 32
heads per card with one packed history copy to the other GPU. Cake
handles the sparse merge. Q/O projections retain the DSX TP paths.

For the single-stream TP mirror and interleaved decoding use

```sh
export DSX_BATCH_STEP=1 DSX_BATCH_ADAPT=1 DSX_TG_PUBLISH=1 DSX_TG_PIPE=1
export DSX_PP_TG_STRIDE=1 DSX_PP_TG_EXTRA=2 DSX_TG_LOOKAHEAD=0
```

The peer initially receives the packed history. A slot change or PP
invalidates the mirror. While it stays fresh, each step publishes the new
window row, any new compressed row and selected indices before the peer
starts its 32 heads. The continuous VMM single-step path caps the mirror
at 8,192 tokens. Longer standalone requests use the batch path.
Interleaved decoding can also use the packed cache between PP layers.
For diagnostics, DSX_ATTN_TP_CHECK=1 replays all 64 heads from the
primary cache and checks the output projection against the split result.
Disable this extra work when measuring throughput.
