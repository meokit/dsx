#!/bin/bash
set -euo pipefail
cd "$HOME/repos/dsx-halo"
root=$PWD/hip/default
export DSX_HALO_PERSISTENT=1 DSX_HALO_FUSED=1 DSX_HALO_SINGLE=1 DSX_HALO_BLOCKS=80 DSX_HALO_BALANCE=1
export DSX_T16_WIDE_BATCH=1 DSX_T16_BATCH_CCD=0 DSX_HALO_COALESCE=1 DSX_T16_CCD=8 DSX_T16_WIDE=1 DSX_PEER_EXTRA=sup/halo-v1.bin DSX_PEER_SPILL=hip/tg13/halo-v1.bin DSX_PEER_HOT_MIB=14336 DSX_PEER_WARM_RANK=hip/tg13/warm.json
export DSX_HALO_GPU_SUM=1 DSX_HALO_BATCH8=1 DSX_HALO_FUSE4=1 DSX_HALO_HIP=$PWD/hip/default/worker-16.so DSX_HALO_BATCH=1 DSX_HALO_RANK=$PWD/hip/expert-rank.json DSX_HALO_MAP=1 DSX_HALO_GB=110
echo "$$" >halo-worker.pid
exec "$root/halo-worker-16" halo-v1.bin "$(cat hip/tg13/full.sha)"
