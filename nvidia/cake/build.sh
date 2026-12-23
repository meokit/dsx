#!/bin/bash
set -eu
src=$(realpath "$1")/csrc/cake_dsv4/sm_120a
out=$(realpath -m "$2")
mkdir -p "$out"
p=cake_sparse_mla_dsv41_mixed
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
for kind in dual_default_heads_h32_64_96_128 single_default_heads_h32_64_96_128 merge_default_heads_h8_16_32_48_64_80_96_112_128;do
 f=$src/${p}_${kind}_fold.cu
 obj=$out/$kind.o
 if [[ ! -f $obj || $f -nt $obj || $src/${p}_kernels.h -nt $obj ]];then
 "$nvcc" -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -c "$f" -o "$obj"
 fi
done
"$nvcc" -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC --extended-lambda --shared -I"$src" "$(dirname "$0")/bridge.cu" "$out"/*_heads_*.o -o "$out/libdsx_cake.so"
