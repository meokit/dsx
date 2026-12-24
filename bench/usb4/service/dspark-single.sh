#!/bin/bash
set -euo pipefail
cd "$HOME/repos/ds-infer-research"
root=$PWD/sup/default
export DSX_PEER_SHA="$(cat "$root/full.sha")"
export DSX_PEER_INDEX=sup/tg13/full.index DSX_PEER_RESIDENCY="$root/flags"
export DSX_PEER_REPLY_BF16=1 DSX_DELTA_WIDTH="${DSX_DELTA_WIDTH:-16}"
export DSX_PEER_SUM=1 DSX_PEER_VERIFY=1 DSX_PEER_PRUNE=0 DSX_PEER_BALANCE=1
export DSX_PEER_COST_PCT=80 DSX_PEER_BATCH_COST="${DSX_PEER_BATCH_COST:-70}" DSX_PEER_TAIL_US=0 DSX_PEER_WARM=reply
export DSX_ADAPT=12 DSX_ADAPT_AUX=6 DSX_AUX_ADAPTIVE=1 DSX_PROMOTE=6 DSX_TIER=0
export DSX_TG_INDEX="${DSX_TG_INDEX:-mx}"
export DSX_TG_IO=buffered DSX_EXPERT_WILLNEED=0 DSX_GPUS=0,1 DSX_MAIN_GPU=1
export DSX_T16_CCD=8 DSX_T16_BATCH_CCD=0 DSX_T16_WIDE_BATCH=1 DSX_T16_WIDE=1
export DSX_T16_WARP_HAD=1 DSX_T16_FUSED_POST_GU=1 DSX_T16_SPECIALIZED_DQ=1
export DSX_ATTN_TP=1 DSX_SHARED_TP=1 DSX_TP_PUSH=1 DSX_TG_PIPE=1 DSX_TG_PUBLISH=1
export DSX_TG_LOOKAHEAD=0 DSX_TG_LOOKAHEAD_K=2 DSX_Q8R4=1 DSX_Q8_QUAD_ROWS=4
# At long context reserve space for the 80-byte/key verification cache.
ctx=${DSX_SINGLE_CTX:-32768}
index=tc
if (( ctx >= 262144 )); then index=mx; fi
export DSX_VERIFY_INDEX="${DSX_VERIFY_INDEX:-$index}"
main_reserve=-0.75
if [[ $DSX_VERIFY_INDEX == mx || $DSX_TG_INDEX == mx ]]; then main_reserve=-1.05; fi
export DSX_VERIFY_EARLY_QB="${DSX_VERIFY_EARLY_QB:-1}"
export DSX_VERIFY_OUTPUT="${DSX_VERIFY_OUTPUT:-1}"
export DSX_BATCH_OA4="${DSX_BATCH_OA4:-8}"
export DSX_PREFILL_REUSE_BUFFERS=1 DSX_LAYER_PREFETCH=1 DSX_ROUTED_READS=1
export DSX_ENGRAM_FP8=1 DSX_PP_HEAD_TP="${DSX_PP_HEAD_TP:-1}" DSX_STREAM_MAIN_W=0.65 DSX_PP_INDEX_TC=mx
export DSX_PP_PEER_IO=push DSX_PP_TG_STRIDE=1 DSX_PP_TG_EXTRA=2 DSX_PP_TILES="${DSX_PP_TILES:-3}"
export DSX_PP_HC_BF16=1 DSX_PP_MERGE_MOE="${DSX_PP_MERGE_MOE:-0}" DSX_DECODER_REPLAY=1 DSX_REPLAY_READS=routed
export CUDA_MODULE_LOADING=EAGER
unset DSX_PP_VMM
export DSX_SINGLE_PP_VMM=1 DSX_PP_OVERLAY=1 DSX_BATCH_UNIQUE=1
export DSX_CAKE_LIB="$root/libdsx_cake.so"
draft=()
if [[ ${DSX_SINGLE_DSPARK:-1} == 1 ]]; then
    draft=(--dspark mtp1214)
fi
export DSX_STATE_DIR="$PWD/sup/cake12/state" DSX_TIMING_LOG=1 RUST_LOG=info
export DSX_DSPARK_ARGMAX="${DSX_DSPARK_ARGMAX:-1}"
export DSX_DSPARK_GPU=0 DSX_DSPARK_TRIM=prefix DSX_DSPARK_FIXED="${DSX_DSPARK_FIXED:-3}"
mkdir -p "$DSX_STATE_DIR"
echo "$$" >sup/cake12/server.pid
exec "$PWD/sup/cake12/dsx-server" "${draft[@]}" --model model/DeepSeek-V4.1-Flash-1214-dsx-t16.gguf \
    --rank sup/tg4/both.json --batch 1 --ctx "${DSX_SINGLE_CTX:-32768}" --chunk "${DSX_SINGLE_CHUNK:-10240}" --arena-gb 44 \
    --main-gb="$main_reserve" --aux-gb=-0.6 --cache-sessions 1 --no-vision --host 127.0.0.1 --port 18091
