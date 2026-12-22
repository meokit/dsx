// Include after t16_dot.hip. No software grid barrier or unbounded spin.
#include <hip/hip_cooperative_groups.h>
namespace cg = cooperative_groups;
template <int Q, int E>
__global__ void expert_grid(Group g, const float *x, float *a, float *b,
                            float *out) {
  __shared__ float tmp[256];
  auto grid = cg::this_grid();
  constexpr int GL = Q == 4 ? 16 : 8;
  const int rank = blockIdx.x, step = gridDim.x;
  for (int i = rank; i < E * 2 * D / 256; i += step) {
    pre_tile<Q>(g, x, a, 0, i, tmp);
    __syncthreads();
  }
  grid.sync();
  for (int i = rank; i < E * 2 * I * GL / 256; i += step)
    gemv_tile<Q, D, I, true>(g, a, b, 0, i);
  grid.sync();
  for (int i = rank; i < E * I / 256; i += step) {
    mid_tile<Q>(g, b, a, 0, i, tmp);
    __syncthreads();
  }
  grid.sync();
  for (int i = rank; i < E * D * 8 / 256; i += step)
    gemv_tile<Q + 1, I, D, false>(g, a, b, 0, i);
  grid.sync();
  for (int i = rank; i < E * D / 256; i += step) {
    post_tile<Q>(g, b, out, 0, i, tmp);
    __syncthreads();
  }
}
template <int Q, int E> int capacity() {
  hipDeviceProp_t p{};
  int dev = 0, blocks = 0;
  if (hipGetDevice(&dev) != hipSuccess ||
      hipGetDeviceProperties(&p, dev) != hipSuccess || !p.cooperativeLaunch ||
      p.warpSize != 32 ||
      hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, expert_grid<Q, E>,
                                                   256, 0) != hipSuccess)
    return 0;
  return blocks * p.multiProcessorCount;
}
template <int Q, int E>
bool launch_fused(Group &g, float *x, float *a, float *b, float *out) {
  static const int cap = capacity<Q, E>();
  if (cap <= 0)
    return false;
  int blocks = cap;
  void *args[] = {&g, &x, &a, &b, &out};
  auto rc = hipLaunchCooperativeKernel(expert_grid<Q, E>, dim3(blocks),
                                       dim3(256), args, 0, nullptr);
  if (rc != hipSuccess)
    return false;
  return true;
}
template <int Q>
bool dispatch_fused(Group &g, int n, float *x, float *a, float *b, float *out) {
  switch (n) {
#define TRY(n)                                                                 \
  case n:                                                                      \
    return launch_fused<Q, n>(g, x, a, b, out)
    TRY(1);
    TRY(2);
    TRY(3);
    TRY(4);
    TRY(5);
    TRY(6);
#undef TRY
  default:
    return false;
  }
}
